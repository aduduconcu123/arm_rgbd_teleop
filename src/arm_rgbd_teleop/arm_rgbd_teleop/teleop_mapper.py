"""Home/clutch state machine and safe relative Cartesian robot commands."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from statistics import median

import numpy as np
from scipy.spatial.transform import Rotation

from .filters import GripperHysteresis, OneEuroFilter, PoseFilter, quaternion_angle, unit_quaternion
from .hand_rgbd_tracker import HandObservation


class TeleopState(str, Enum):
    """Operator-controlled mapping states."""

    IDLE = "IDLE"
    HOMING = "HOMING"
    TRACKING = "TRACKING"
    PAUSED = "PAUSED"


@dataclass(frozen=True)
class RobotTarget:
    """Cartesian target for a future ROS 2 / Pinocchio IK adapter."""

    position_m: np.ndarray
    quaternion_xyzw: np.ndarray
    gripper: str | float
    timestamp: float
    hand_lost: bool = False
    wrist_pitch_delta: float | None = None
    wrist_roll_delta: float | None = None
    gripper_close: float | None = None


class RobotCommandSink(ABC):
    """Replace this interface with the B601 robot command transport."""

    @abstractmethod
    def send(self, target: RobotTarget) -> None:
        """Accept a validated Cartesian target for downstream IK."""


class DummyRobotSink(RobotCommandSink):
    """Keep the latest command for visualization without moving hardware."""

    def __init__(self) -> None:
        self.last_target: RobotTarget | None = None
        self.last_raw_target_position_m: np.ndarray | None = None

    def send(self, target: RobotTarget) -> None:
        """Record a command in memory."""
        self.last_target = target


class TeleopMapper:
    """Map stable hand deltas onto a bounded robot workspace."""

    def __init__(self, config: dict, sink: RobotCommandSink | None = None):
        self.config = config
        self.mapper = config["mapper"]
        self.state = TeleopState.IDLE
        self.sink = sink if sink is not None else DummyRobotSink()
        if hasattr(self.sink, "_ik_step") or hasattr(self.sink, "mujoco_sink"):
            self.sink.ik_config = config.get("mujoco", {})
        self.filter = PoseFilter(config["filters"], enable_rotation_stabilizer=False)
        self.gripper = GripperHysteresis(config["filters"]["gripper_debounce_frames"])
        self.axis = np.asarray(self.mapper["axis_presets"][self.mapper["camera_preset"]], dtype=float)
        if self.axis.shape != (3, 3) or not np.allclose(self.axis @ self.axis.T, np.eye(3), atol=1e-6):
            raise ValueError("Axis preset must be an orthogonal 3x3 matrix")
        self.home_hand_pos: np.ndarray | None = None
        self.home_hand_quat: np.ndarray | None = None
        self.home_palm_axes: tuple[np.ndarray, np.ndarray] | None = None
        self.home_jaw_roll_rad: float | None = None
        self.home_knuckle_roll_2d: float | None = None
        self.home_wrist_pitch_3d: float | None = None
        self.home_wrist_roll_3d: float | None = None
        self.home_robot_pos = np.asarray(self.mapper["home_position_m"], dtype=float)
        self.home_robot_quat = unit_quaternion(self.mapper["home_quaternion_xyzw"])
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self._jaw_roll_samples: list[float | None] = []
        self._wrist_pitch_3d_samples: list[float | None] = []
        self._wrist_roll_3d_samples: list[float | None] = []
        self.last_target: RobotTarget | None = None
        self.last_raw_target_position_m: np.ndarray | None = None
        self.last_workspace_clamped = False
        self.hand_lost = False
        self._hand_lost_since: float | None = None
        self._calib_pose_since: float | None = None
        self._wrist_raw_reference = np.zeros(2, dtype=np.float32)
        self._wrist_deltas = np.zeros(2, dtype=np.float32)
        self._wrist_deadzone = np.array([
            float(self.mapper.get("pitch_deadzone_rad", self.mapper.get("wrist_deadzone_rad", 0.05))),
            float(self.mapper.get("roll_deadzone_rad", self.mapper.get("wrist_deadzone_rad", 0.04))),
        ], dtype=float)
        self._wrist_step = np.array([
            float(self.mapper.get("pitch_max_step_rad", 0.14)),
            float(self.mapper.get("roll_max_step_rad", 0.18)),
        ], dtype=float)
        filters_cfg = config.get("filters", {})
        self._pitch_one_euro = OneEuroFilter(
            float(self.mapper.get("pitch_min_cutoff", 1.0)),
            float(self.mapper.get("pitch_beta", 1.5)),
            float(self.mapper.get("pitch_d_cutoff", filters_cfg.get("d_cutoff", 1.0))))
        self._roll_one_euro = OneEuroFilter(
            float(self.mapper.get("roll_min_cutoff", filters_cfg.get("min_cutoff", 1.1))),
            float(self.mapper.get("roll_beta", filters_cfg.get("beta", 1.8))),
            float(self.mapper.get("roll_d_cutoff", filters_cfg.get("d_cutoff", 1.0))))
        self._roll_hard_locked = False
        self._roll_reanchor_on_next = False
        self._reset_wrist_state()
        self._reset_adaptive_state()

    def _reset_adaptive_state(
        self,
        hand_pos: np.ndarray | None = None,
        robot_pos: np.ndarray | None = None,
    ) -> None:
        """Reset Safe Velocity-Adaptive Incremental Scaling state on Home/Clutch/Reset."""
        self._adapt_prev_hand_pos: np.ndarray | None = (
            None if hand_pos is None else np.asarray(hand_pos, dtype=float).copy()
        )
        self._adapt_prev_time: float | None = None
        med_win = max(1, int(self.mapper.get("adaptive_speed_median_window", 4)))
        self._adapt_speed_buf: deque[float] = deque(maxlen=med_win)
        self._adapt_gain: float = float(self.mapper.get("adaptive_scale_min", 0.90))
        self._adapt_last_gain: float = self._adapt_gain
        self._adapt_target_accum: np.ndarray = (
            self.home_robot_pos.copy()
            if robot_pos is None else np.asarray(robot_pos, dtype=float).copy()
        )

    @property
    def adaptive_gain(self) -> float:
        """Latest effective gain applied by Velocity-Adaptive Incremental Scaling."""
        return float(self._adapt_last_gain)

    @property
    def roll_lock_state(self) -> str:
        """Detailed HUD status label for J6 roll lock ('ROT', 'LOCK:dR', 'LOCK:SPAN', 'LOCK:PSPD', 'LOCK:HSPD')."""
        if self._roll_hard_locked:
            return "HARD"
        if self._roll_lock_state == "ROTATING":
            return "ROT"
        return f"LOCK:{self._roll_lock_reason}"

    @property
    def roll_raw_deg(self) -> float | None:
        """Latest raw relative roll angle in degrees for HUD diagnostics."""
        return self._roll_raw_deg

    def toggle_roll_lock(self) -> bool:
        """Toggle manual hard lock on wrist roll J6 at its current angle (or 0.0)."""
        self._roll_hard_locked = not self._roll_hard_locked
        self._roll_unlock_streak = 0
        self._roll_settle_since = None
        self._roll_lock_state = "LOCKED"
        self._roll_locked_output_rad = float(self._wrist_deltas[1])
        self._roll_reanchor_on_next = not self._roll_hard_locked
        return self._roll_hard_locked

    def _reset_wrist_state(self) -> None:
        self._prev_roll_rad: float | None = None
        self._roll_window = deque([0.0, 0.0], maxlen=3)
        self._wrist_raw_reference.fill(0.0)
        self._wrist_deltas.fill(0.0)
        self._pitch_one_euro.reset()
        self._roll_one_euro.reset()
        self._roll_lock_state = "LOCKED"
        self._roll_lock_reason = "dR"
        self._roll_raw_deg: float | None = None
        self._roll_locked_input_rad = 0.0
        self._roll_locked_output_rad = 0.0
        self._roll_unlock_streak = 0
        self._roll_settle_since: float | None = None
        self._prev_hand_pos_for_roll: np.ndarray | None = None
        self._prev_hand_time_for_roll: float | None = None
        self._prev_pitch_for_roll: float | None = None
        self._roll_reanchor_on_next = False

    def reset(self) -> None:
        """Enter IDLE and clear all tracking and filter history."""
        self.state = TeleopState.IDLE
        self.samples.clear()
        self._jaw_roll_samples.clear()
        self._wrist_pitch_3d_samples.clear()
        self._wrist_roll_3d_samples.clear()
        self.home_hand_pos = self.home_hand_quat = None
        self.home_palm_axes = None
        self.home_jaw_roll_rad = None
        self.home_knuckle_roll_2d = None
        self.home_wrist_pitch_3d = None
        self.home_wrist_roll_3d = None
        self.home_robot_pos = np.asarray(self.mapper["home_position_m"], dtype=float)
        self.home_robot_quat = unit_quaternion(self.mapper["home_quaternion_xyzw"])
        self.last_target = None
        self.last_raw_target_position_m = None
        self.last_workspace_clamped = False
        self.hand_lost = False
        self._hand_lost_since = None
        self._calib_pose_since = None
        self._roll_hard_locked = False
        self._reset_wrist_state()
        self._reset_adaptive_state(hand_pos=None, robot_pos=self.home_robot_pos)
        self.filter.reset()
        self.gripper = GripperHysteresis(self.config["filters"]["gripper_debounce_frames"])

    def start_homing(self) -> None:
        """Collect ten stable frames against the current robot pose."""
        self._calib_pose_since = None
        self._hand_lost_since = None
        if hasattr(self.sink, "robot_home_pose"):
            self.home_robot_pos, self.home_robot_quat = self.sink.robot_home_pose()
        elif self.last_target is not None:
            self.home_robot_pos = self.last_target.position_m.copy()
            self.home_robot_quat = self.last_target.quaternion_xyzw.copy()
        self.samples.clear()
        self._jaw_roll_samples.clear()
        self._wrist_pitch_3d_samples.clear()
        self._wrist_roll_3d_samples.clear()
        self.home_palm_axes = None
        self.home_jaw_roll_rad = None
        self.home_knuckle_roll_2d = None
        self.home_wrist_pitch_3d = None
        self.home_wrist_roll_3d = None
        self.filter.reset()
        self._reset_wrist_state()
        self._reset_adaptive_state(hand_pos=None, robot_pos=self.home_robot_pos)
        self.state = TeleopState.HOMING

    def toggle_clutch(self, observation: HandObservation | None = None) -> None:
        """Pause, or resume with a new hand home at the held robot target."""
        if self.state == TeleopState.TRACKING:
            self.state = TeleopState.PAUSED
        elif (self.state == TeleopState.PAUSED and observation is not None and
              observation.position_m is not None and observation.quaternion_xyzw is not None and
              (observation.orientation_mode != "hybrid_palm_plane" or observation.mp_ok)):
            self.home_hand_pos = observation.position_m.copy()
            self.home_hand_quat = unit_quaternion(observation.quaternion_xyzw)
            self.home_palm_axes = self._palm_axes(observation)
            self.home_jaw_roll_rad = observation.jaw_roll_rad
            self.home_knuckle_roll_2d = (
                float(observation.jaw_roll_rad)
                if observation.jaw_roll_rad is not None and math.isfinite(observation.jaw_roll_rad)
                else None
            )
            self.home_wrist_pitch_3d = observation.wrist_pitch_3d_rad
            self.home_wrist_roll_3d = observation.wrist_roll_3d_rad
            if hasattr(self.sink, "robot_home_pose"):
                self.home_robot_pos, self.home_robot_quat = self.sink.robot_home_pose()
            elif self.last_target is not None:
                self.home_robot_pos = self.last_target.position_m.copy()
                self.home_robot_quat = self.last_target.quaternion_xyzw.copy()
            self.filter.reset()
            self._reset_wrist_state()
            self._reset_adaptive_state(hand_pos=self.home_hand_pos, robot_pos=self.home_robot_pos)
            self._hand_lost_since = None
            self.last_raw_target_position_m = None
            self.state = TeleopState.TRACKING

    def _clamp_workspace(self, pos: np.ndarray) -> np.ndarray:
        """Keep the target inside Cartesian and optional radial bounds while always admitting home_robot_pos."""
        bounds = self.mapper["workspace_m"]
        lo = np.asarray(bounds["min"], dtype=float).copy()
        hi = np.asarray(bounds["max"], dtype=float).copy()
        home = np.asarray(self.home_robot_pos, dtype=float)
        if home.shape == (3,) and np.all(np.isfinite(home)):
            lo = np.minimum(lo, home)
            hi = np.maximum(hi, home)
        out = np.clip(pos, lo, hi)
        if "workspace_radius_m" in self.mapper:
            r_min, r_max = self.mapper["workspace_radius_m"]
            if home.shape == (3,) and np.all(np.isfinite(home)):
                r_home = math.hypot(float(home[0]), float(home[1]))
                r_min = min(float(r_min), r_home)
                r_max = max(float(r_max), r_home)
            r = math.hypot(out[0], out[1])
            if r > 1e-6:
                out[:2] *= float(np.clip(r, r_min, r_max)) / r
        self.last_workspace_clamped = bool(np.linalg.norm(out - np.asarray(pos, dtype=float)) > 1e-6)
        return out

    @staticmethod
    def _palm_axes(observation: HandObservation) -> tuple[np.ndarray, np.ndarray] | None:
        """Use wrist, index MCP, middle MCP, and pinky MCP only."""
        if observation.palm_landmarks is None:
            return None
        points = np.asarray(observation.palm_landmarks, dtype=np.float32)
        if points.shape != (4, 3) or not np.all(np.isfinite(points)):
            return None
        up = points[2] - points[0]
        side = points[1] - points[3]
        up_norm = np.linalg.norm(up)
        if up_norm < 1e-6:
            return None
        up /= up_norm
        side -= up * np.dot(up, side)
        side_norm = np.linalg.norm(side)
        if side_norm < 1e-6:
            return None
        side /= side_norm
        return up, side

    def _collect_home(self, observation: HandObservation) -> None:
        pos = observation.position_m
        if (pos is None or observation.quaternion_xyzw is None or
                (observation.orientation_mode == "hybrid_palm_plane" and not observation.mp_ok)):
            self.samples.clear()
            self._jaw_roll_samples.clear()
            self._wrist_pitch_3d_samples.clear()
            self._wrist_roll_3d_samples.clear()
            return
        quat = unit_quaternion(observation.quaternion_xyzw)
        self.samples.append((pos.copy(), quat))
        self._jaw_roll_samples.append(
            float(observation.jaw_roll_rad)
            if observation.jaw_roll_rad is not None and math.isfinite(observation.jaw_roll_rad)
            else None)
        self._wrist_pitch_3d_samples.append(
            float(observation.wrist_pitch_3d_rad)
            if observation.wrist_pitch_3d_rad is not None and math.isfinite(observation.wrist_pitch_3d_rad)
            else None)
        self._wrist_roll_3d_samples.append(
            float(observation.wrist_roll_3d_rad)
            if observation.wrist_roll_3d_rad is not None and math.isfinite(observation.wrist_roll_3d_rad)
            else None)
        if len(self.samples) > self.mapper["homing_frames"]:
            self.samples.pop(0)
            self._jaw_roll_samples.pop(0)
            self._wrist_pitch_3d_samples.pop(0)
            self._wrist_roll_3d_samples.pop(0)
        positions = np.array([p for p, _ in self.samples])
        spread = float(np.max(np.linalg.norm(positions - np.median(positions, axis=0), axis=1)))
        angles = [math.degrees(quaternion_angle(q, self.samples[0][1])) for _, q in self.samples]
        if spread > self.mapper["homing_max_spread_m"] or max(angles) > self.mapper["homing_max_angle_deg"]:
            self.samples = [self.samples[-1]]
            self._jaw_roll_samples = [self._jaw_roll_samples[-1]]
            self._wrist_pitch_3d_samples = [self._wrist_pitch_3d_samples[-1]]
            self._wrist_roll_3d_samples = [self._wrist_roll_3d_samples[-1]]
            return
        if len(self.samples) == self.mapper["homing_frames"]:
            self.home_hand_pos = np.median(positions, axis=0)
            reference = self.samples[0][1]
            aligned = [q if np.dot(q, reference) >= 0 else -q for _, q in self.samples]
            self.home_hand_quat = unit_quaternion(np.mean(aligned, axis=0))
            self.home_palm_axes = self._palm_axes(observation)
            valid_jaw = [a for a in self._jaw_roll_samples if a is not None]
            self.home_jaw_roll_rad = (
                math.atan2(float(np.mean([math.sin(a) for a in valid_jaw])),
                           float(np.mean([math.cos(a) for a in valid_jaw])))
                if valid_jaw else None)
            self.home_knuckle_roll_2d = self.home_jaw_roll_rad
            valid_p3d = [a for a in self._wrist_pitch_3d_samples if a is not None]
            self.home_wrist_pitch_3d = (
                math.atan2(float(np.mean([math.sin(a) for a in valid_p3d])),
                           float(np.mean([math.cos(a) for a in valid_p3d])))
                if valid_p3d else None)
            valid_r3d = [a for a in self._wrist_roll_3d_samples if a is not None]
            self.home_wrist_roll_3d = (
                math.atan2(float(np.mean([math.sin(a) for a in valid_r3d])),
                           float(np.mean([math.cos(a) for a in valid_r3d])))
                if valid_r3d else None)
            if hasattr(self.sink, "robot_home_pose"):
                self.home_robot_pos, self.home_robot_quat = self.sink.robot_home_pose()
            elif self.last_target is not None:
                self.home_robot_pos = self.last_target.position_m.copy()
                self.home_robot_quat = self.last_target.quaternion_xyzw.copy()
            self.filter.reset()
            self._reset_wrist_state()
            self._reset_adaptive_state(hand_pos=self.home_hand_pos, robot_pos=self.home_robot_pos)
            self.state = TeleopState.TRACKING

    def update(self, observation: HandObservation, timestamp: float) -> RobotTarget | None:
        """Return a held or new target; never emit junk after hand loss."""
        self.hand_lost = observation.position_m is None
        if self.state == TeleopState.IDLE and self.mapper.get("calib_auto", True):
            if (observation.is_calib_pose and observation.position_m is not None and
                    observation.quaternion_xyzw is not None):
                if self._calib_pose_since is None:
                    self._calib_pose_since = timestamp
                if timestamp - self._calib_pose_since >= float(self.mapper.get("calib_auto_hold_s", 0.6)):
                    if hasattr(self.sink, "robot_home_pose"):
                        self.home_robot_pos, self.home_robot_quat = self.sink.robot_home_pose()
                    self.home_hand_pos = observation.position_m.copy()
                    self.home_hand_quat = unit_quaternion(observation.quaternion_xyzw)
                    self.home_palm_axes = self._palm_axes(observation)
                    self.home_jaw_roll_rad = observation.jaw_roll_rad
                    self.home_knuckle_roll_2d = (
                        float(observation.jaw_roll_rad)
                        if observation.jaw_roll_rad is not None and math.isfinite(observation.jaw_roll_rad)
                        else None
                    )
                    self.samples.clear()
                    self._jaw_roll_samples.clear()
                    self.last_target = None
                    self.last_raw_target_position_m = None
                    self.filter.reset()
                    self._reset_wrist_state()
                    self._reset_adaptive_state(hand_pos=self.home_hand_pos, robot_pos=self.home_robot_pos)
                    self.state = TeleopState.TRACKING
                    self._calib_pose_since = None
            else:
                self._calib_pose_since = None
        if self.state != TeleopState.TRACKING or self.hand_lost:
            self.last_raw_target_position_m = None
        if self.state == TeleopState.HOMING:
            self._collect_home(observation)
            if hasattr(self.sink, "hold"):
                self.sink.hold()
            return self.last_target
        if self.state != TeleopState.TRACKING:
            if hasattr(self.sink, "hold"):
                self.sink.hold()
            return self.last_target
        if observation.position_m is None or self.home_hand_pos is None:
            self._prev_hand_pos_for_roll = None
            self._prev_hand_time_for_roll = None
            self._prev_pitch_for_roll = None
            self._roll_unlock_streak = 0
            self._adapt_prev_hand_pos = None
            self._adapt_prev_time = None
            self._adapt_speed_buf.clear()
            if self._hand_lost_since is None:
                self._hand_lost_since = timestamp
            auto_pause_s = float(self.mapper.get("auto_pause_on_loss_s", 0.6))
            if auto_pause_s > 0.0 and (timestamp - self._hand_lost_since) >= auto_pause_s:
                self.state = TeleopState.PAUSED
                self._hand_lost_since = None
            if hasattr(self.sink, "hold"):
                self.sink.hold()
            if self.last_target is not None:
                return RobotTarget(self.last_target.position_m, self.last_target.quaternion_xyzw,
                                   self.last_target.gripper, timestamp, True,
                                   self.last_target.wrist_pitch_delta,
                                   self.last_target.wrist_roll_delta,
                                   self.last_target.gripper_close)
            return None
        self._hand_lost_since = None
        if bool(self.mapper.get("adaptive_scaling_enabled", False)):
            p_hand_cur = np.asarray(observation.position_m, dtype=float)
            if self._adapt_target_accum is None:
                self._adapt_target_accum = self.home_robot_pos.copy()
            scale_min = float(self.mapper.get("adaptive_scale_min", 0.90))
            scale_max = float(self.mapper.get("adaptive_scale_max", 1.85))
            v_low = float(self.mapper.get("adaptive_speed_low_m_s", 0.05))
            v_high = float(self.mapper.get("adaptive_speed_high_m_s", 0.18))
            med_win = max(1, int(self.mapper.get("adaptive_speed_median_window", 4)))
            if self._adapt_speed_buf.maxlen != med_win:
                self._adapt_speed_buf = deque(self._adapt_speed_buf, maxlen=med_win)
            ramp_up = max(0.05, float(self.mapper.get("adaptive_gain_ramp_up_per_s", 1.5)))
            ramp_down = max(0.05, float(self.mapper.get("adaptive_gain_ramp_down_per_s", 4.5)))
            x_fixed_scale = float(self.mapper.get("adaptive_x_fixed_scale", 1.35))
            z_boost = float(self.mapper.get("adaptive_z_boost", 1.25))
            prec_factor = float(self.mapper.get("adaptive_grasp_precision_factor", 0.75))
            max_step_m = max(0.005, float(self.mapper.get("adaptive_max_step_m", 0.035)))

            if self._adapt_prev_hand_pos is None:
                self._adapt_prev_hand_pos = p_hand_cur.copy()
                self._adapt_prev_time = float(timestamp)
                position = self._clamp_workspace(self._adapt_target_accum)
            else:
                dp_hand = p_hand_cur - self._adapt_prev_hand_pos
                dt_adapt = (
                    float(np.clip(float(timestamp) - self._adapt_prev_time, 0.01, 0.20))
                    if self._adapt_prev_time is not None else 0.04
                )
                if float(np.linalg.norm(dp_hand)) <= 1e-12:
                    # Tay đứng yên trong quả cầu vùng chết -> p_target_accum đứng yên tuyệt đối 0.000 mm.
                    self._adapt_speed_buf.append(0.0)
                    self._adapt_gain = max(scale_min, self._adapt_gain - ramp_down * dt_adapt)
                    self._adapt_last_gain = float(self._adapt_gain)
                    self._adapt_prev_time = float(timestamp)
                    position = self._clamp_workspace(self._adapt_target_accum)
                else:
                    d_rob = self.axis @ dp_hand
                    # Tính tốc độ CHỈ từ 2 trục 2D sạch (Y trái/phải, Z lên/xuống) -> miễn nhiễm 100% nhiễu depth X.
                    v_yz = math.hypot(float(d_rob[1]), float(d_rob[2])) / dt_adapt
                    self._adapt_speed_buf.append(v_yz)
                    v_med = float(np.median(np.asarray(self._adapt_speed_buf, dtype=float)))
                    t_norm = float(np.clip((v_med - v_low) / max(v_high - v_low, 1e-6), 0.0, 1.0))
                    s = t_norm * t_norm * (3.0 - 2.0 * t_norm)
                    target_gain = scale_min + (scale_max - scale_min) * s
                    # Ramp-up chậm mượt, ramp-down nhanh khi phanh tay để không vọt lố.
                    if target_gain > self._adapt_gain:
                        self._adapt_gain = min(target_gain, self._adapt_gain + ramp_up * dt_adapt)
                    else:
                        self._adapt_gain = max(target_gain, self._adapt_gain - ramp_down * dt_adapt)
                    if observation.gripper is not None:
                        grip_open = float(observation.gripper)
                    elif observation.gripper_close is not None:
                        grip_open = 1.0 - float(observation.gripper_close)
                    else:
                        grip_open = 1.0
                    in_precision = bool(grip_open < 0.75 or float(self._adapt_target_accum[2]) < 0.24)
                    eff_gain = self._adapt_gain * prec_factor if in_precision else self._adapt_gain
                    self._adapt_last_gain = float(eff_gain)
                    # Trục X (từ depth) LUÔN dùng scale cố định x_fixed_scale (giảm nhẹ 0.85 khi gắp), không nhân eff_gain.
                    x_scale = x_fixed_scale * (0.85 if in_precision else 1.0)
                    d_x = float(np.clip(x_scale * float(d_rob[0]), -max_step_m, max_step_m))
                    d_y = float(np.clip(eff_gain * float(d_rob[1]), -max_step_m, max_step_m))
                    d_z = float(np.clip(eff_gain * z_boost * float(d_rob[2]), -max_step_m, max_step_m))
                    self._adapt_target_accum = self._clamp_workspace(
                        self._adapt_target_accum + np.array([d_x, d_y, d_z], dtype=float)
                    )
                    self._adapt_prev_hand_pos = p_hand_cur.copy()
                    self._adapt_prev_time = float(timestamp)
                    position = self._adapt_target_accum.copy()
        else:
            delta_pos = observation.position_m - self.home_hand_pos
            delta_pos[np.abs(delta_pos) < float(self.config["filters"].get("pos_deadzone_m", 0.004))] = 0.
            pos_scale_xyz = self.mapper.get("position_scale_xyz")
            if pos_scale_xyz is not None and len(pos_scale_xyz) == 3:
                scale_vec = np.asarray(pos_scale_xyz, dtype=float)
            else:
                scale_vec = np.full(3, float(self.mapper.get("position_scale", 1.0)), dtype=float)
            position = self.home_robot_pos + scale_vec * (self.axis @ delta_pos)
            position = self._clamp_workspace(position)
        raw_ws_clamped = self.last_workspace_clamped
        self.last_raw_target_position_m = position.copy()
        mj_cfg = self.config.get("mujoco", {})
        lock_wrist_roll = bool(mj_cfg.get("lock_wrist_roll", False))
        direct_pitch = bool(mj_cfg.get("direct_wrist_pitch_joint", False))
        raw_direct_roll = bool(mj_cfg.get("direct_wrist_roll_joint", False))
        direct_roll = raw_direct_roll and not lock_wrist_roll
        d_pitch = d_roll = None
        wrist_ori_mode = str(self.mapper.get("wrist_orientation_mode", "relative_frame")).lower()
        use_relative_frame = (
            wrist_ori_mode == "relative_frame"
            and self.home_hand_quat is not None
            and observation.quaternion_xyzw is not None
        )
        use_world_3d = (
            wrist_ori_mode == "world_3d"
            and observation.wrist_pitch_3d_rad is not None
            and observation.wrist_roll_3d_rad is not None
            and math.isfinite(observation.wrist_pitch_3d_rad)
            and math.isfinite(observation.wrist_roll_3d_rad)
        )
        direct_wrist_active = direct_pitch or direct_roll or (raw_direct_roll and lock_wrist_roll)
        if direct_wrist_active and (use_relative_frame or use_world_3d):
            if use_relative_frame:
                r_home = Rotation.from_quat(self.home_hand_quat).as_matrix()
                r_hand = Rotation.from_quat(unit_quaternion(observation.quaternion_xyzw)).as_matrix()
                r_rel = r_home.T @ r_hand
                # R_rel = R_z(yaw) @ R_y(-pitch) @ R_x(roll) -> row 2 = [sin(p), cos(p)sin(r), cos(p)cos(r)].
                p_rel = math.asin(float(np.clip(r_rel[2, 0], -1.0, 1.0)))
                r_rel_angle = math.atan2(float(r_rel[2, 1]), float(r_rel[2, 2]))
                pitch_abs_rad = abs(p_rel)
            else:
                if self.home_wrist_pitch_3d is None:
                    self.home_wrist_pitch_3d = float(observation.wrist_pitch_3d_rad)
                if self.home_wrist_roll_3d is None:
                    self.home_wrist_roll_3d = float(observation.wrist_roll_3d_rad)
                if bool(self.mapper.get("absolute_wrist_angles", False)):
                    p_diff = float(observation.wrist_pitch_3d_rad)
                    r_diff = float(observation.wrist_roll_3d_rad)
                else:
                    p_diff = float(observation.wrist_pitch_3d_rad) - self.home_wrist_pitch_3d
                    r_diff = float(observation.wrist_roll_3d_rad) - self.home_wrist_roll_3d
                p_rel = math.atan2(math.sin(p_diff), math.cos(p_diff))
                r_rel_angle = math.atan2(math.sin(r_diff), math.cos(r_diff))
                pitch_abs_rad = abs(float(observation.wrist_pitch_3d_rad))

            p_sign = float(self.mapper.get("wrist_pitch_sign", self.mapper.get("pitch_sign", 1.0)))
            r_sign = float(self.mapper.get("wrist_roll_sign", self.mapper.get("roll_sign", 1.0)))
            p_lim = math.radians(float(self.mapper.get("wrist_pitch_limit_deg", 87.0)))
            r_lim = math.radians(float(self.mapper.get("wrist_roll_limit_deg", 110.0)))
            default_ema = float(np.clip(self.mapper.get("wrist_angle_ema_alpha", 0.22), 0.05, 1.0))
            p_ema = float(np.clip(self.mapper.get("wrist_pitch_ema_alpha", default_ema), 0.05, 1.0))
            r_ema = float(np.clip(self.mapper.get("wrist_roll_ema_alpha", default_ema), 0.05, 1.0))
            default_db = float(max(0.0, self.mapper.get("wrist_deadzone_deg", 4.0)))
            p_db_rad = math.radians(float(max(0.0, self.mapper.get("wrist_pitch_deadzone_deg", default_db))))
            r_db_rad = math.radians(float(max(0.0, self.mapper.get("wrist_roll_deadzone_deg", default_db))))

            if direct_pitch:
                # Apply pitch deadzone BEFORE scaling so crossing the threshold starts smoothly at 0 deg.
                p_signed = p_rel * p_sign
                p_excess = 0.0 if abs(p_signed) <= p_db_rad else p_signed - math.copysign(p_db_rad, p_signed)
                db_p = float(np.clip(p_excess * float(self.mapper.get("pitch_scale", 1.0)), -p_lim, p_lim))
                prev_p = float(self._wrist_deltas[0])
                cand_p = prev_p + p_ema * (db_p - prev_p)
                p_hold_band = min(0.35 * p_db_rad, math.radians(0.8))
                if prev_p != 0.0 and abs(db_p - prev_p) < p_hold_band and abs(db_p) > 1e-6:
                    cand_p = prev_p
                p_step = float(self._wrist_step[0])
                if math.isfinite(p_step):
                    cand_p = float(np.clip(cand_p, prev_p - p_step, prev_p + p_step))
                cand_p = float(np.clip(cand_p, -p_lim, p_lim))
                self._wrist_deltas[0] = cand_p
                d_pitch = cand_p
            else:
                d_pitch = None

            if direct_roll:
                roll_source = str(self.mapper.get("roll_source", "knuckle_2d")).lower()
                roll_scale = float(self.mapper.get("roll_scale", 1.0))
                roll_unlock_rad = math.radians(float(self.mapper.get("roll_unlock_deg", 16.0)))
                roll_unlock_frames = max(1, int(self.mapper.get("roll_unlock_frames", 3)))
                roll_settle_rad = math.radians(float(self.mapper.get("roll_settle_deg", 4.5)))
                roll_settle_time_s = float(self.mapper.get("roll_settle_time_s", 0.18))
                roll_suppress_speed = float(self.mapper.get("roll_suppress_hand_speed_m_s", 0.16))
                roll_suppress_pitch_speed = float(self.mapper.get("roll_suppress_pitch_speed_deg_s", 45.0))
                prev_r = float(self._wrist_deltas[1])

                # Tính vận tốc tịnh tiến tay và tốc độ thay đổi Pitch để chặn mở khóa J6 ngoài ý muốn.
                hand_pos_now = np.asarray(observation.position_m, dtype=float)
                cur_pitch_rad = float(d_pitch) if d_pitch is not None else 0.0
                if self._prev_hand_pos_for_roll is not None and self._prev_hand_time_for_roll is not None:
                    dt_roll = float(timestamp - self._prev_hand_time_for_roll)
                    hand_speed_m_s = (
                        float(np.linalg.norm(hand_pos_now - self._prev_hand_pos_for_roll) / dt_roll)
                        if dt_roll > 1e-4 else 0.0
                    )
                    pitch_speed_deg_s = (
                        abs(math.degrees(cur_pitch_rad - self._prev_pitch_for_roll)) / dt_roll
                        if (self._prev_pitch_for_roll is not None and dt_roll > 1e-4) else 0.0
                    )
                else:
                    hand_speed_m_s = 0.0
                    pitch_speed_deg_s = 0.0
                self._prev_hand_pos_for_roll = hand_pos_now.copy()
                self._prev_hand_time_for_roll = float(timestamp)
                self._prev_pitch_for_roll = cur_pitch_rad

                r_rel_raw: float | None = None
                span_ok = True
                r_alpha = r_ema
                if roll_source in ("knuckle_2d", "jaw_2d"):
                    # Dùng góc 2D từ trục càng cua dài (p_fingers - p_thumb) miễn nhiễm ảo giác lật 3D.
                    jaw_ang = observation.jaw_roll_rad
                    has_2d_span = bool(observation.landmarks_uv is not None or observation.jaw_span_px > 0.0)
                    span_ok = bool(observation.jaw_span_ok) if has_2d_span else True
                    if jaw_ang is not None and math.isfinite(jaw_ang):
                        ang = float(jaw_ang)
                        if self.home_knuckle_roll_2d is None:
                            self.home_knuckle_roll_2d = ang
                        r_rel_raw = math.atan2(
                            math.sin(ang - self.home_knuckle_roll_2d),
                            math.cos(ang - self.home_knuckle_roll_2d),
                        )
                    else:
                        span_ok = False
                else:
                    high_p_deg = float(self.mapper.get("wrist_roll_high_pitch_deg", 70.0))
                    gimbal_hold_deg = float(self.mapper.get("wrist_roll_gimbal_hold_deg", 78.0))
                    abs_p_deg = math.degrees(pitch_abs_rad)
                    if not (use_relative_frame and abs_p_deg > gimbal_hold_deg):
                        r_rel_raw = r_rel_angle
                        if abs_p_deg > high_p_deg:
                            r_alpha = r_ema * max(0.15, 1.0 - (abs_p_deg - high_p_deg) / 25.0)

                if r_rel_raw is not None:
                    raw_in = r_rel_raw * roll_scale * r_sign
                    self._roll_raw_deg = math.degrees(raw_in)
                else:
                    raw_in = None
                    self._roll_raw_deg = None

                if self._roll_hard_locked:
                    self._roll_lock_state = "LOCKED"
                    self._roll_lock_reason = "dR"
                    self._roll_unlock_streak = 0
                    self._roll_settle_since = None
                    cand_r = self._roll_locked_output_rad
                elif raw_in is None or not span_ok:
                    self._roll_lock_reason = "SPAN"
                    self._roll_unlock_streak = max(0, self._roll_unlock_streak - 1)
                    cand_r = self._roll_locked_output_rad if self._roll_lock_state == "LOCKED" else prev_r
                else:
                    if self._roll_reanchor_on_next:
                        self._roll_locked_input_rad = raw_in
                        self._roll_reanchor_on_next = False
                        self._roll_unlock_streak = 0
                    if self._roll_lock_state == "LOCKED":
                        delta_from_lock = raw_in - self._roll_locked_input_rad
                        if abs(roll_scale - 1.0) < 1e-6:
                            delta_from_lock = math.atan2(math.sin(delta_from_lock), math.cos(delta_from_lock))
                        if hand_speed_m_s > roll_suppress_speed:
                            self._roll_lock_reason = "HSPD"
                            self._roll_unlock_streak = max(0, self._roll_unlock_streak - 1)
                        elif pitch_speed_deg_s > roll_suppress_pitch_speed:
                            self._roll_lock_reason = "PSPD"
                            self._roll_unlock_streak = max(0, self._roll_unlock_streak - 1)
                        elif abs(delta_from_lock) < roll_unlock_rad:
                            self._roll_lock_reason = "dR"
                            self._roll_unlock_streak = max(0, self._roll_unlock_streak - 1)
                        else:
                            self._roll_lock_reason = "dR"
                            self._roll_unlock_streak += 1
                            if self._roll_unlock_streak >= roll_unlock_frames:
                                self._roll_lock_state = "ROTATING"
                                self._roll_unlock_streak = 0
                                self._roll_settle_since = None
                                # Dịch mốc khóa tới mép ngưỡng mở khóa để quay mượt từ 0 độ dư, không nhảy bậc.
                                self._roll_locked_input_rad = self._roll_locked_input_rad + math.copysign(
                                    roll_unlock_rad, delta_from_lock
                                )
                        cand_r = self._roll_locked_output_rad
                    else:
                        rel_from_unlock = raw_in - self._roll_locked_input_rad
                        if abs(roll_scale - 1.0) < 1e-6:
                            rel_from_unlock = math.atan2(math.sin(rel_from_unlock), math.cos(rel_from_unlock))
                        target_r = float(np.clip(
                            self._roll_locked_output_rad + rel_from_unlock,
                            -r_lim, r_lim,
                        ))
                        cand_r = prev_r + r_alpha * (target_r - prev_r)
                        r_step = float(self._wrist_step[1])
                        if math.isfinite(r_step):
                            cand_r = float(np.clip(cand_r, prev_r - r_step, prev_r + r_step))
                        cand_r = float(np.clip(cand_r, -r_lim, r_lim))
                        if abs(target_r - cand_r) < roll_settle_rad:
                            if self._roll_settle_since is None:
                                self._roll_settle_since = float(timestamp)
                            elif float(timestamp) - self._roll_settle_since >= roll_settle_time_s:
                                # Giữ nguyên góc cand_r vừa xoay được khi khóa lại (không giật về 0).
                                self._roll_lock_state = "LOCKED"
                                self._roll_lock_reason = "dR"
                                self._roll_locked_output_rad = cand_r
                                self._roll_locked_input_rad = raw_in
                                self._roll_settle_since = None
                                self._roll_unlock_streak = 0
                        else:
                            self._roll_settle_since = None
                self._wrist_deltas[1] = cand_r
                d_roll = cand_r
            elif lock_wrist_roll:
                self._wrist_raw_reference[1] = 0.0
                self._wrist_deltas[1] = 0.0
                self._roll_lock_state = "LOCKED"
                self._roll_locked_output_rad = 0.0
                d_roll = 0.0
            else:
                d_roll = None
            quaternion = self.home_robot_quat.copy()
        elif direct_wrist_active:
            jaw_angle = observation.jaw_roll_rad
            use_jaw_roll = direct_roll and jaw_angle is not None and math.isfinite(jaw_angle)
            if observation.quaternion_xyzw is not None and self.home_hand_quat is not None:
                home = Rotation.from_quat(self.home_hand_quat)
                hand = Rotation.from_quat(unit_quaternion(observation.quaternion_xyzw))
                base, current = home.as_matrix(), hand.as_matrix()
                u0, s0 = base[:, 0], base[:, 1]
                u, side = current[:, 0], current[:, 1]
                have_axes = True
            else:
                axes = self._palm_axes(observation)
                have_axes = axes is not None and self.home_palm_axes is not None
                if have_axes:
                    u0, s0 = self.home_palm_axes
                    u, side = axes
            pitch_limit = float(self.mapper.get("max_pitch_rad", 1.25))
            roll_limit = float(self.mapper.get("max_roll_rad", 2.60))
            raw_pitch: float | None = None
            raw_roll: float | None = None
            if have_axes:
                # Camera +Y points down. Roll about the palm axis preserves elevation.
                pitch = (math.atan2(u0[1], math.hypot(u0[0], u0[2]))
                         - math.atan2(u[1], math.hypot(u[0], u[2])))
                raw_pitch = float(np.clip(
                    pitch * float(self.mapper.get("pitch_scale", 1.0))
                    * float(self.mapper.get("pitch_sign", 1.0)),
                    -pitch_limit, pitch_limit))
                if direct_roll and not use_jaw_roll:
                    # Remove camera heading before undoing the shortest elevation swing.
                    # A single diagonal swing leaves geometric twist after yaw + pitch.
                    previous = self._prev_roll_rad or 0.0
                    roll = previous
                    if min(math.hypot(u0[0], u0[2]), math.hypot(u[0], u[2])) > 1e-5:
                        yaw = math.atan2(u[0], u[2]) - math.atan2(u0[0], u[2])
                        unyaw = Rotation.from_rotvec([0., -yaw, 0.])
                        u_level, side_level = unyaw.apply([u, side])
                    else:
                        u_level, side_level = u, side
                    axis = np.cross(u_level, u0)
                    cosine = float(np.dot(u_level, u0))
                    if cosine > -1.0 + 1e-7:
                        # Rodrigues' shortest-arc formula, including parallel axes.
                        cross = np.cross(axis, side_level)
                        unpitched = side_level + cross + np.cross(axis, cross) / (1.0 + cosine)
                        angle = math.atan2(np.dot(unpitched, np.cross(u0, s0)), np.dot(unpitched, s0))
                        roll = previous + math.remainder(angle - previous, 2.0 * math.pi)
                    self._prev_roll_rad = roll
                    raw_roll = float(np.clip(
                        roll * float(self.mapper.get("roll_scale", 1.0))
                        * float(self.mapper.get("roll_sign", 1.0)),
                        -roll_limit, roll_limit))
            if use_jaw_roll:
                # A closed claw can hide the direction throughout homing.
                if self.home_jaw_roll_rad is None:
                    self.home_jaw_roll_rad = jaw_angle
                diff = jaw_angle - self.home_jaw_roll_rad
                jaw_diff = math.atan2(math.sin(diff), math.cos(diff))
                raw_roll = float(np.clip(
                    jaw_diff * float(self.mapper.get("roll_scale", 1.0))
                    * float(self.mapper.get("roll_sign", 1.0)),
                    -roll_limit, roll_limit))
            if direct_pitch:
                if raw_pitch is not None:
                    pitch_db = float(self._wrist_deadzone[0])
                    deadbanded_pitch = (
                        0.0 if abs(raw_pitch) <= pitch_db
                        else raw_pitch - math.copysign(pitch_db, raw_pitch))
                    self._wrist_raw_reference[0] = deadbanded_pitch
                else:
                    deadbanded_pitch = float(self._wrist_raw_reference[0])
                smooth_pitch = float(np.clip(
                    self._pitch_one_euro.update(deadbanded_pitch, timestamp),
                    -pitch_limit, pitch_limit))
                pitch_step_limit = float(self._wrist_step[0])
                if math.isfinite(pitch_step_limit):
                    prev_p_delta = float(self._wrist_deltas[0])
                    smooth_pitch = float(np.clip(
                        smooth_pitch,
                        prev_p_delta - pitch_step_limit,
                        prev_p_delta + pitch_step_limit))
                self._wrist_deltas[0] = smooth_pitch
                d_pitch = smooth_pitch
            else:
                d_pitch = None
            if direct_roll:
                if raw_roll is not None:
                    self._roll_window.append(raw_roll)
                    roll = median(self._roll_window)
                    roll_db = float(self._wrist_deadzone[1])
                    # Fade in above the deadband and retain 1:1 angles beyond twice its width.
                    if roll_db > 0.0 and abs(roll) < 2.0 * roll_db:
                        fraction = max(0.0, abs(roll) / roll_db - 1.0)
                        roll *= fraction ** 2 * (3.0 - 2.0 * fraction)
                    self._wrist_raw_reference[1] = roll
                smooth_roll = float(np.clip(
                    self._roll_one_euro.update(float(self._wrist_raw_reference[1]), timestamp),
                    -roll_limit, roll_limit))
                roll_step_limit = float(self._wrist_step[1])
                if math.isfinite(roll_step_limit):
                    prev_r_delta = float(self._wrist_deltas[1])
                    smooth_roll = float(np.clip(
                        smooth_roll,
                        prev_r_delta - roll_step_limit,
                        prev_r_delta + roll_step_limit))
                self._wrist_deltas[1] = smooth_roll
                d_roll = smooth_roll
            elif lock_wrist_roll:
                self._wrist_raw_reference[1] = 0.0
                self._wrist_deltas[1] = 0.0
                d_roll = 0.0
            else:
                d_roll = None
            quaternion = self.home_robot_quat.copy()
        elif self.mapper["lock_wrist_orientation"]:
            quaternion = self.home_robot_quat.copy()
        else:
            home_hand = Rotation.from_quat(self.home_hand_quat)
            hand = (Rotation.from_quat(unit_quaternion(observation.quaternion_xyzw))
                    if observation.quaternion_xyzw is not None else home_hand)
            r_cam_delta = hand * home_hand.inv()
            r_robot_delta = Rotation.from_matrix(
                self.axis @ r_cam_delta.as_matrix() @ self.axis.T)
            rotvec = r_robot_delta.as_rotvec() * float(self.mapper["rot_scale"])
            enabled = np.asarray(self.mapper.get("rotation_axes_enabled", [True, True, True]), dtype=bool)
            rotvec[~enabled] = 0.0
            limit = math.radians(float(self.mapper.get("max_wrist_angle_deg", 175.0)))
            norm = float(np.linalg.norm(rotvec))
            if norm > limit > 0.0:
                rotvec *= limit / norm
            r_robot_delta_clamped = Rotation.from_rotvec(rotvec)
            quaternion = (r_robot_delta_clamped *
                          Rotation.from_quat(self.home_robot_quat)).as_quat()
        pose = self.filter.update(position, quaternion, timestamp)
        safe_position = self._clamp_workspace(pose.position_m)
        self.last_workspace_clamped = bool(raw_ws_clamped or self.last_workspace_clamped)
        if observation.gripper_close is not None:
            gripper_close = float(np.clip(observation.gripper_close, 0.0, 1.0))
            gripper: str | float = gripper_close
            self.gripper.state = "CLOSE" if gripper_close > 0.5 else "OPEN"
        elif self.last_target is not None:
            gripper = self.last_target.gripper
            gripper_close = (float(gripper)
                             if isinstance(gripper, (int, float, np.floating))
                             else self.last_target.gripper_close)
        else:
            gripper_close = 0.0
            gripper = 0.0
        target = RobotTarget(safe_position, pose.quaternion_xyzw, gripper, timestamp,
                             wrist_pitch_delta=d_pitch, wrist_roll_delta=d_roll,
                             gripper_close=gripper_close)
        self.last_target = target
        self.sink.send(target)
        return target
