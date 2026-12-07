"""Home/clutch state machine and safe relative Cartesian robot commands."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .filters import GripperHysteresis, PoseFilter, quaternion_angle, unit_quaternion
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
        if hasattr(self.sink, "_ik_step"):
            self.sink.ik_config = config.get("mujoco", {})
        self.filter = PoseFilter(config["filters"], enable_rotation_stabilizer=False)
        self.gripper = GripperHysteresis(config["filters"]["gripper_debounce_frames"])
        self.axis = np.asarray(self.mapper["axis_presets"][self.mapper["camera_preset"]], dtype=float)
        if self.axis.shape != (3, 3) or not np.allclose(self.axis @ self.axis.T, np.eye(3), atol=1e-6):
            raise ValueError("Axis preset must be an orthogonal 3x3 matrix")
        self.home_hand_pos: np.ndarray | None = None
        self.home_hand_quat: np.ndarray | None = None
        self.home_palm_axes: tuple[np.ndarray, np.ndarray] | None = None
        self.home_robot_pos = np.asarray(self.mapper["home_position_m"], dtype=float)
        self.home_robot_quat = unit_quaternion(self.mapper["home_quaternion_xyzw"])
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.last_target: RobotTarget | None = None
        self.last_raw_target_position_m: np.ndarray | None = None
        self.hand_lost = False
        self._calib_pose_since: float | None = None
        self._wrist_raw_reference = np.zeros(2, dtype=np.float32)
        self._wrist_deltas = np.zeros(2, dtype=np.float32)

    def reset(self) -> None:
        """Enter IDLE and clear all tracking and filter history."""
        self.state = TeleopState.IDLE
        self.samples.clear()
        self.home_hand_pos = self.home_hand_quat = None
        self.home_palm_axes = None
        self.home_robot_pos = np.asarray(self.mapper["home_position_m"], dtype=float)
        self.home_robot_quat = unit_quaternion(self.mapper["home_quaternion_xyzw"])
        self.last_target = None
        self.last_raw_target_position_m = None
        self.hand_lost = False
        self._calib_pose_since = None
        self._wrist_raw_reference.fill(0.0)
        self._wrist_deltas.fill(0.0)
        self.filter.reset()
        self.gripper = GripperHysteresis(self.config["filters"]["gripper_debounce_frames"])

    def start_homing(self) -> None:
        """Collect ten stable frames against the current robot pose."""
        self._calib_pose_since = None
        if hasattr(self.sink, "robot_home_pose"):
            self.home_robot_pos, self.home_robot_quat = self.sink.robot_home_pose()
        elif self.last_target is not None:
            self.home_robot_pos = self.last_target.position_m.copy()
            self.home_robot_quat = self.last_target.quaternion_xyzw.copy()
        self.samples.clear()
        self.home_palm_axes = None
        self.filter.reset()
        self._wrist_raw_reference.fill(0.0)
        self._wrist_deltas.fill(0.0)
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
            if hasattr(self.sink, "robot_home_pose"):
                self.home_robot_pos, self.home_robot_quat = self.sink.robot_home_pose()
            elif self.last_target is not None:
                self.home_robot_pos = self.last_target.position_m.copy()
                self.home_robot_quat = self.last_target.quaternion_xyzw.copy()
            self.filter.reset()
            self._wrist_raw_reference.fill(0.0)
            self._wrist_deltas.fill(0.0)
            self.last_raw_target_position_m = None
            self.state = TeleopState.TRACKING

    def _clamp_workspace(self, pos: np.ndarray) -> np.ndarray:
        """Keep the target inside Cartesian and optional radial bounds."""
        bounds = self.mapper["workspace_m"]
        out = np.clip(pos, bounds["min"], bounds["max"])
        if "workspace_radius_m" in self.mapper:
            r_min, r_max = self.mapper["workspace_radius_m"]
            r = math.hypot(out[0], out[1])
            if r > 1e-6:
                out[:2] *= float(np.clip(r, r_min, r_max)) / r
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
            return
        quat = unit_quaternion(observation.quaternion_xyzw)
        self.samples.append((pos.copy(), quat))
        if len(self.samples) > self.mapper["homing_frames"]:
            self.samples.pop(0)
        positions = np.array([p for p, _ in self.samples])
        spread = float(np.max(np.linalg.norm(positions - np.median(positions, axis=0), axis=1)))
        angles = [math.degrees(quaternion_angle(q, self.samples[0][1])) for _, q in self.samples]
        if spread > self.mapper["homing_max_spread_m"] or max(angles) > self.mapper["homing_max_angle_deg"]:
            self.samples = [self.samples[-1]]
            return
        if len(self.samples) == self.mapper["homing_frames"]:
            self.home_hand_pos = np.median(positions, axis=0)
            reference = self.samples[0][1]
            aligned = [q if np.dot(q, reference) >= 0 else -q for _, q in self.samples]
            self.home_hand_quat = unit_quaternion(np.mean(aligned, axis=0))
            self.home_palm_axes = self._palm_axes(observation)
            if hasattr(self.sink, "robot_home_pose"):
                self.home_robot_pos, self.home_robot_quat = self.sink.robot_home_pose()
            elif self.last_target is not None:
                self.home_robot_pos = self.last_target.position_m.copy()
                self.home_robot_quat = self.last_target.quaternion_xyzw.copy()
            self.filter.reset()
            self._wrist_raw_reference.fill(0.0)
            self._wrist_deltas.fill(0.0)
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
                    self.samples.clear()
                    self.last_target = None
                    self.last_raw_target_position_m = None
                    self.filter.reset()
                    self._wrist_raw_reference.fill(0.0)
                    self._wrist_deltas.fill(0.0)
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
            if hasattr(self.sink, "hold"):
                self.sink.hold()
            if self.last_target is not None:
                return RobotTarget(self.last_target.position_m, self.last_target.quaternion_xyzw,
                                   self.last_target.gripper, timestamp, True,
                                   self.last_target.wrist_pitch_delta,
                                   self.last_target.wrist_roll_delta,
                                   self.last_target.gripper_close)
            return None
        delta_pos = observation.position_m - self.home_hand_pos
        delta_pos[np.abs(delta_pos) < float(self.config["filters"].get("pos_deadzone_m", 0.004))] = 0.
        position = self.home_robot_pos + float(self.mapper["position_scale"]) * self.axis @ delta_pos
        position = self._clamp_workspace(position)
        self.last_raw_target_position_m = position.copy()
        direct_pitch = bool(self.config.get("mujoco", {}).get("direct_wrist_pitch_joint", False))
        direct_roll = bool(self.config.get("mujoco", {}).get("direct_wrist_roll_joint", False))
        d_pitch = d_roll = None
        if direct_pitch or direct_roll:
            palm_axes = self._palm_axes(observation)
            if palm_axes is not None and self.home_palm_axes is not None:
                u0, s0 = self.home_palm_axes
                u1, s1 = palm_axes
            else:
                base_frame = Rotation.from_quat(self.home_hand_quat).as_matrix()
                hand_frame = (Rotation.from_quat(unit_quaternion(observation.quaternion_xyzw)).as_matrix()
                              if observation.quaternion_xyzw is not None else base_frame)
                u0, s0 = base_frame[:, 0], base_frame[:, 1]
                u1, s1 = hand_frame[:, 0], hand_frame[:, 1]
            if direct_pitch:
                elev = np.arctan2(u1[1], np.hypot(u1[0], u1[2]))
                elev_base = np.arctan2(u0[1], np.hypot(u0[0], u0[2]))
                d_pitch = float(np.clip(
                    (elev - elev_base) * float(self.mapper.get("pitch_scale", 1.0))
                    * float(self.mapper.get("pitch_sign", 1.0)),
                    -float(self.mapper.get("max_pitch_rad", 1.25)),
                    float(self.mapper.get("max_pitch_rad", 1.25))))
            if direct_roll:
                roll_now = np.arctan2(s1[1], s1[0])
                roll_base = np.arctan2(s0[1], s0[0])
                roll = np.arctan2(np.sin(roll_now - roll_base),
                                  np.cos(roll_now - roll_base))
                d_roll = float(np.clip(
                    roll * float(self.mapper.get("roll_scale", 1.0))
                    * float(self.mapper.get("roll_sign", 1.0)),
                    -float(self.mapper.get("max_roll_rad", 1.57)),
                    float(self.mapper.get("max_roll_rad", 1.57))))
            raw = np.array([0.0 if d_pitch is None else d_pitch,
                            0.0 if d_roll is None else d_roll], dtype=np.float32)
            deadzone = float(self.mapper.get("wrist_deadzone_rad", 0.04))
            raw[np.abs(raw) < deadzone] = 0.0
            changed = np.abs(raw - self._wrist_raw_reference) >= deadzone
            self._wrist_raw_reference[changed] = raw[changed]
            alpha = float(self.mapper.get("wrist_smooth_alpha", 0.25))
            self._wrist_deltas += alpha * (self._wrist_raw_reference - self._wrist_deltas)
            if direct_pitch:
                d_pitch = float(self._wrist_deltas[0])
            if direct_roll:
                d_roll = float(self._wrist_deltas[1])
            quaternion = self.home_robot_quat.copy()
        elif self.mapper["lock_wrist_orientation"]:
            quaternion = self.home_robot_quat.copy()
        else:
            home_hand = Rotation.from_quat(self.home_hand_quat)
            hand = (Rotation.from_quat(unit_quaternion(observation.quaternion_xyzw))
                    if observation.quaternion_xyzw is not None else home_hand)
            relative = home_hand.inv() * hand
            rotvec = relative.as_rotvec() * float(self.mapper["rot_scale"])
            mapped = self.axis @ Rotation.from_rotvec(rotvec).as_matrix() @ self.axis.T
            euler = Rotation.from_matrix(mapped).as_euler("xyz")
            enabled = self.mapper["rotation_axes_enabled"]
            limit = math.radians(float(self.mapper["max_wrist_angle_deg"]))
            euler = np.array([np.clip(a, -limit, limit) if active else 0.
                              for a, active in zip(euler, enabled)])
            quaternion = (Rotation.from_quat(self.home_robot_quat) *
                          Rotation.from_euler("xyz", euler)).as_quat()
        pose = self.filter.update(position, quaternion, timestamp)
        safe_position = self._clamp_workspace(pose.position_m)
        legacy_gripper = self.gripper.update(observation.gesture_raw)
        gripper = (float(np.clip(observation.gripper_close, 0.0, 1.0))
                   if self.config.get("gesture", {}).get("continuous_gripper", False)
                   and observation.gripper_close is not None else legacy_gripper)
        target = RobotTarget(safe_position, pose.quaternion_xyzw, gripper, timestamp,
                             wrist_pitch_delta=d_pitch, wrist_roll_delta=d_roll,
                             gripper_close=gripper if isinstance(gripper, float) else None)
        self.last_target = target
        self.sink.send(target)
        return target
