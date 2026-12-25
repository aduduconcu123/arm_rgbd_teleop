"""Safe slow-speed Seeed reBot Arm B601-RS (RobStride CAN IDs 1..7) hardware sink with MuJoCo preview."""

from __future__ import annotations

import atexit
import csv
from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from .teleop_mapper import RobotCommandSink, RobotTarget

ROBS_PARAM_MECH_POS = 0x7019
DEFAULT_FEEDBACK_ID = 0xFD
DEFAULT_ARM_MODELS = ("rs-06", "rs-06", "rs-06", "rs-00", "rs-00", "rs-00")
DEFAULT_GRIPPER_MODEL = "rs-00"

# Official URDF limits for B601-RS J1..J6 with safety margins against mechanical hard stops.
# J2 and J3 are strictly one-sided [0.0, 3.10] rad (0..177.6 deg) so commands never drive into the 0 deg stop.
DEFAULT_ARM_LIMITS_RAD = (
    (-2.75, 2.75),
    (0.0, 3.10),
    (0.0, 3.10),
    (-1.54, 1.54),
    (-1.54, 1.54),
    (-3.10, 3.10),
)
STARTUP_SANITY_MARGIN_RAD = 0.25
IFF_UP = 0x1


@dataclass
class RobStrideMotorHealth:
    """Startup / live health snapshot for one RobStride CAN actuator."""

    motor_id: int
    joint_name: str
    model: str
    position_rad: float
    angle_deg: float
    temperature_c: float
    status_code: int
    fault_mask: int


def check_socketcan_interface(channel: str) -> tuple[bool, str]:
    """Verify SocketCAN interface exists and is UP without spawning subprocesses."""
    sysfs_dir = Path("/sys/class/net") / channel
    if not sysfs_dir.exists():
        return (
            False,
            f"Khong tim thay giao dien CAN '{channel}'. "
            "Hay kiem tra cap USB-CAN (pcan_usb / gs_usb) cua tay may B601-RS.",
        )
    try:
        flags_hex = (sysfs_dir / "flags").read_text(encoding="utf-8").strip()
        flags = int(flags_hex, 16)
    except OSError as exc:
        return False, f"Khong doc duoc trang thai giao dien CAN '{channel}': {exc}"
    if not (flags & IFF_UP):
        return (
            False,
            f"Giao dien CAN '{channel}' dang o trang thai DOWN. "
            f"Hay bat bus CAN 1 Mbps truoc:\n"
            f"  sudo ip link set {channel} up type can bitrate 1000000",
        )
    return True, "OK"


def find_conflicting_rs_controllers() -> list[int]:
    """Detect running ROS 2 reBotArmController processes that already own can0."""
    own_pid = os.getpid()
    pids: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return pids
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == own_pid:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
        except OSError:
            continue
        if "reBotArmController" in cmdline:
            pids.append(pid)
    return sorted(pids)


class B601RsCanBus:
    """Thread-safe SocketCAN wrapper around motorbridge for B601-RS RobStride IDs 1..7."""

    def __init__(
        self,
        channel: str = "can0",
        arm_ids: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
        arm_models: tuple[str, ...] = DEFAULT_ARM_MODELS,
        gripper_id: int | None = 7,
        gripper_model: str = DEFAULT_GRIPPER_MODEL,
        feedback_id: int = DEFAULT_FEEDBACK_ID,
        can_timeout_ms: int = 0,
        controller: Any | None = None,
        skip_interface_check: bool = False,
        mode_settle_s: float = 0.03,
    ):
        self.channel = str(channel)
        self.arm_ids = tuple(int(x) for x in arm_ids)
        if len(self.arm_ids) != 6:
            raise ValueError("B601-RS requires 6 arm motor IDs for joint1..joint6")
        self.arm_models = tuple(str(m) for m in arm_models)
        if len(self.arm_models) != 6:
            raise ValueError("arm_models must list 6 RobStride model strings")
        self.gripper_id = None if gripper_id is None else int(gripper_id)
        self.gripper_model = str(gripper_model)
        self.feedback_id = int(feedback_id)
        self._mode_settle_s = 0.0 if controller is not None else float(max(0.0, mode_settle_s))
        self._lock = threading.RLock()
        self._closed = False

        if controller is None and not skip_interface_check:
            ok, msg = check_socketcan_interface(self.channel)
            if not ok:
                raise RuntimeError(msg)
            conflicts = find_conflicting_rs_controllers()
            if conflicts:
                raise RuntimeError(
                    f"Phat hien reBotArmController dang chay (PID {conflicts}) va chiem '{self.channel}'. "
                    "Hay tat controller cu truoc khi chay teleop truc tiep de tranh xung dot CAN!"
                )

        if controller is not None:
            self._ctrl = controller
            self._mode_mit = 1
        else:
            from motorbridge import Controller, Mode

            self._ctrl = Controller(self.channel)
            self._mode_mit = Mode.MIT

        self._motors: dict[int, Any] = {}
        self._joint_names: dict[int, str] = {}
        self._models: dict[int, str] = {}
        try:
            for idx, (mid, mdl) in enumerate(zip(self.arm_ids, self.arm_models)):
                mot = self._ctrl.add_robstride_motor(mid, self.feedback_id, mdl)
                if can_timeout_ms > 0 and hasattr(mot, "set_can_timeout_ms"):
                    try:
                        mot.set_can_timeout_ms(int(can_timeout_ms))
                    except Exception:
                        pass
                self._motors[mid] = mot
                self._joint_names[mid] = f"joint{idx + 1}"
                self._models[mid] = mdl

            if self.gripper_id is not None:
                g_mot = self._ctrl.add_robstride_motor(
                    self.gripper_id, self.feedback_id, self.gripper_model
                )
                if can_timeout_ms > 0 and hasattr(g_mot, "set_can_timeout_ms"):
                    try:
                        g_mot.set_can_timeout_ms(int(can_timeout_ms))
                    except Exception:
                        pass
                self._motors[self.gripper_id] = g_mot
                self._joint_names[self.gripper_id] = "gripper"
                self._models[self.gripper_id] = self.gripper_model
        except Exception:
            self.close()
            raise

    @property
    def all_motor_ids(self) -> tuple[int, ...]:
        if self.gripper_id is not None:
            return (*self.arm_ids, self.gripper_id)
        return self.arm_ids

    def inspect_motor(self, motor_id: int) -> RobStrideMotorHealth:
        """Query exact mechanical angle (0x7019) and status/fault telemetry for one motor."""
        with self._lock:
            mot = self._motors[int(motor_id)]
            pos_rad = float(mot.robstride_get_param_f32(ROBS_PARAM_MECH_POS))
            if not math.isfinite(pos_rad):
                raise RuntimeError(f"RobStride ID {motor_id} tra ve goc khong hop le (NaN/Inf)")
            try:
                mot.request_feedback()
                self._ctrl.poll_feedback_once()
            except Exception:
                pass
            st = mot.get_state()
            temp_c = float(st.t_mos) if st is not None else 0.0
            status_code = int(st.status_code) if st is not None else 0
            fault_mask = 0
            if hasattr(mot, "robstride_get_fault_report"):
                try:
                    fault_info = mot.robstride_get_fault_report()
                    if isinstance(fault_info, tuple) and len(fault_info) >= 1:
                        fault_mask = int(fault_info[0])
                except Exception:
                    fault_mask = 0
            return RobStrideMotorHealth(
                motor_id=int(motor_id),
                joint_name=self._joint_names[int(motor_id)],
                model=self._models[int(motor_id)],
                position_rad=pos_rad,
                angle_deg=math.degrees(pos_rad),
                temperature_c=temp_c,
                status_code=status_code,
                fault_mask=fault_mask,
            )

    def read_mech_positions(self, motor_ids: tuple[int, ...] | None = None) -> dict[int, float]:
        """Synchronously read load-side mechanical position (0x7019) in radians (startup/homing only)."""
        ids = self.all_motor_ids if motor_ids is None else tuple(int(x) for x in motor_ids)
        out: dict[int, float] = {}
        with self._lock:
            for mid in ids:
                val = float(self._motors[mid].robstride_get_param_f32(ROBS_PARAM_MECH_POS))
                if not math.isfinite(val):
                    raise RuntimeError(f"RobStride ID {mid} mechPos khong hop le: {val}")
                out[mid] = val
            try:
                self._ctrl.poll_feedback_once()
            except Exception:
                pass
        return out

    def poll_cached_positions(self) -> dict[int, float]:
        """Drain received CAN frames without transmitting extra queries (safe inside 125 Hz loop)."""
        out: dict[int, float] = {}
        with self._lock:
            self._ctrl.poll_feedback_once()
            for mid, mot in self._motors.items():
                st = mot.get_state()
                if st is not None and math.isfinite(st.pos):
                    out[mid] = float(st.pos)
        return out

    def enter_mit_and_enable(
        self,
        arm_pos: np.ndarray,
        arm_kp: np.ndarray,
        arm_kd: np.ndarray,
        arm_tau: np.ndarray,
        gripper_pos: float | None = None,
        gripper_kp: float = 20.0,
        gripper_kd: float = 2.0,
    ) -> None:
        """Switch every motor to MIT mode (matching reBotArm SDK settle timing), pre-load pose + FF, then enable."""
        with self._lock:
            for idx, mid in enumerate(self.arm_ids):
                mot = self._motors[mid]
                mot.ensure_mode(self._mode_mit, 1000)
                if self._mode_settle_s > 0.0:
                    time.sleep(self._mode_settle_s)
            if self.gripper_id is not None and gripper_pos is not None:
                g_mot = self._motors[self.gripper_id]
                g_mot.ensure_mode(self._mode_mit, 1000)
                if self._mode_settle_s > 0.0:
                    time.sleep(self._mode_settle_s)
            if self._mode_settle_s > 0.0:
                time.sleep(min(0.15, 4.0 * self._mode_settle_s))

            # Pre-load exact measured pose + gravity feedforward before enabling torque.
            for idx, mid in enumerate(self.arm_ids):
                self._motors[mid].send_mit(
                    float(arm_pos[idx]),
                    0.0,
                    float(arm_kp[idx]),
                    float(arm_kd[idx]),
                    float(arm_tau[idx]),
                )
            if self.gripper_id is not None and gripper_pos is not None:
                self._motors[self.gripper_id].send_mit(
                    float(gripper_pos), 0.0, float(gripper_kp), float(gripper_kd), 0.0
                )

            # Enable each motor individually with short settle to avoid CAN burst drops across 7 RobStride IDs.
            used_per_motor = False
            for mid in self.all_motor_ids:
                mot = self._motors[mid]
                if hasattr(mot, "enable"):
                    mot.enable()
                    used_per_motor = True
                    if self._mode_settle_s > 0.0:
                        time.sleep(max(0.015, self._mode_settle_s))
            if not used_per_motor:
                self._ctrl.enable_all()
            if self._mode_settle_s > 0.0:
                time.sleep(max(0.03, self._mode_settle_s))

            # Re-send immediately after enable in case firmware ignored pre-enable setpoints.
            for idx, mid in enumerate(self.arm_ids):
                self._motors[mid].send_mit(
                    float(arm_pos[idx]),
                    0.0,
                    float(arm_kp[idx]),
                    float(arm_kd[idx]),
                    float(arm_tau[idx]),
                )
            if self.gripper_id is not None and gripper_pos is not None:
                self._motors[self.gripper_id].send_mit(
                    float(gripper_pos), 0.0, float(gripper_kp), float(gripper_kd), 0.0
                )
            self._ctrl.poll_feedback_once()

    def send_mit_cycle(
        self,
        arm_pos: np.ndarray,
        arm_kp: np.ndarray,
        arm_kd: np.ndarray,
        arm_tau: np.ndarray,
        enabled_joints: np.ndarray,
        gripper_pos: float | None = None,
        gripper_kp: float = 20.0,
        gripper_kd: float = 2.0,
        arm_vel: np.ndarray | None = None,
    ) -> dict[int, float]:
        """Transmit one 125 Hz MIT frame batch (with optional velocity feedforward) and drain feedback queue."""
        out: dict[int, float] = {}
        with self._lock:
            for idx, mid in enumerate(self.arm_ids):
                if not enabled_joints[idx]:
                    continue
                v_des = float(arm_vel[idx]) if arm_vel is not None else 0.0
                self._motors[mid].send_mit(
                    float(arm_pos[idx]),
                    v_des,
                    float(arm_kp[idx]),
                    float(arm_kd[idx]),
                    float(arm_tau[idx]),
                )
            if self.gripper_id is not None and gripper_pos is not None:
                self._motors[self.gripper_id].send_mit(
                    float(gripper_pos),
                    0.0,
                    float(gripper_kp),
                    float(gripper_kd),
                    0.0,
                )
            self._ctrl.poll_feedback_once()
            for mid, mot in self._motors.items():
                st = mot.get_state()
                if st is not None and math.isfinite(st.pos):
                    out[mid] = float(st.pos)
        return out

    def disable_all(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._ctrl.disable_all()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._ctrl.disable_all()
            except Exception:
                pass
            time.sleep(0.05)
            try:
                self._ctrl.shutdown()
            except Exception:
                pass
            try:
                self._ctrl.close()
            except Exception:
                pass


class B601RsCanSink(RobotCommandSink):
    """Drive the real 7-motor Seeed reBot Arm B601-RS (IDs 1..7) safely with deg/s speed limiting."""

    def __init__(
        self,
        mujoco_sink,
        rs_config: dict,
        bus: B601RsCanBus | None = None,
        dry_run: bool = False,
    ):
        self.mujoco_sink = mujoco_sink
        self.cfg = dict(rs_config or {})
        self.dry_run = bool(dry_run)

        self.channel = str(self.cfg.get("channel", "can0"))
        self.arm_motor_ids = tuple(int(x) for x in self.cfg.get("arm_motor_ids", [1, 2, 3, 4, 5, 6]))
        if len(self.arm_motor_ids) != 6:
            raise ValueError("b601_rs.arm_motor_ids must list 6 motor IDs [1, 2, 3, 4, 5, 6]")
        self.arm_motor_models = tuple(
            str(m) for m in self.cfg.get("arm_motor_models", list(DEFAULT_ARM_MODELS))
        )
        self.enable_gripper = bool(self.cfg.get("enable_gripper", True))
        raw_gid = self.cfg.get("gripper_motor_id", 7)
        self.gripper_motor_id = (
            int(raw_gid) if (self.enable_gripper and raw_gid is not None) else None
        )
        self.gripper_motor_model = str(self.cfg.get("gripper_motor_model", DEFAULT_GRIPPER_MODEL))
        self.feedback_id = int(self.cfg.get("feedback_id", DEFAULT_FEEDBACK_ID))

        self.joint_signs = np.asarray(self.cfg.get("joint_signs", [1, 1, 1, 1, 1, 1]), dtype=float)
        if self.joint_signs.shape != (6,) or not np.all(np.isin(self.joint_signs, (-1.0, 1.0))):
            raise ValueError("b601_rs.joint_signs must be 6 values of +1 or -1")
        if "joint_offsets_deg" in self.cfg and "joint_offsets_rad" not in self.cfg:
            self.joint_offsets_rad = np.radians(
                np.asarray(self.cfg["joint_offsets_deg"], dtype=float)
            )
        else:
            self.joint_offsets_rad = np.asarray(
                self.cfg.get("joint_offsets_rad", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dtype=float
            )
        if self.joint_offsets_rad.shape != (6,) or not np.all(np.isfinite(self.joint_offsets_rad)):
            raise ValueError("b601_rs.joint_offsets_rad must be 6 finite numbers")
        self.joint_offsets_rad = self.joint_offsets_rad.copy()
        self.auto_zero_j6_at_startup = bool(self.cfg.get("auto_zero_j6_at_startup", False))
        self.enabled_joints = np.asarray(
            self.cfg.get("enabled_joints", [True, True, True, True, True, True]), dtype=bool
        )
        if self.enabled_joints.shape != (6,):
            raise ValueError("b601_rs.enabled_joints must have 6 booleans")

        if "joint_limits_deg" in self.cfg and "joint_limits_rad" not in self.cfg:
            limits_arr = np.radians(np.asarray(self.cfg["joint_limits_deg"], dtype=float))
        else:
            limits_cfg = self.cfg.get("joint_limits_rad", list(DEFAULT_ARM_LIMITS_RAD))
            limits_arr = np.asarray(limits_cfg, dtype=float)
        if limits_arr.shape != (6, 2) or np.any(limits_arr[:, 0] >= limits_arr[:, 1]):
            raise ValueError("b601_rs.joint_limits_rad must have shape (6, 2) with low < high")
        self.joint_lower_rad = limits_arr[:, 0].copy()
        self.joint_upper_rad = limits_arr[:, 1].copy()

        # Official rebotarm_hardware.yaml MIT gains + gravity feedforward protection
        self.mit_kp = np.asarray(
            self.cfg.get("mit_kp", [80.0, 150.0, 150.0, 50.0, 50.0, 50.0]), dtype=float
        )
        self.mit_kd = np.asarray(
            self.cfg.get("mit_kd", [5.0, 10.0, 10.0, 5.0, 4.0, 4.0]), dtype=float
        )
        if self.mit_kp.shape != (6,) or self.mit_kd.shape != (6,):
            raise ValueError("b601_rs.mit_kp and mit_kd must each have 6 elements")
        self.use_gravity_feedforward = bool(self.cfg.get("use_gravity_feedforward", True))
        self.gravity_scale = np.asarray(
            self.cfg.get("gravity_scale", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), dtype=float
        )
        self.gravity_torque_limit_nm = np.asarray(
            self.cfg.get("gravity_torque_limit_nm", [10.0, 24.0, 18.0, 6.0, 4.0, 2.0]), dtype=float
        )

        # Gripper (ID 7): open = 5.0 rad (~286.5 deg), close = 0.0 rad (0 deg) on B601-RS hardware.
        if "gripper_open_deg" in self.cfg and "gripper_open_rad" not in self.cfg:
            self.gripper_open_rad = math.radians(float(self.cfg["gripper_open_deg"]))
        else:
            self.gripper_open_rad = float(self.cfg.get("gripper_open_rad", 5.0))
        if "gripper_close_deg" in self.cfg and "gripper_close_rad" not in self.cfg:
            self.gripper_close_rad = math.radians(float(self.cfg["gripper_close_deg"]))
        else:
            self.gripper_close_rad = float(self.cfg.get("gripper_close_rad", 0.0))
        self.gripper_mit_kp = float(self.cfg.get("gripper_mit_kp", 20.0))
        self.gripper_mit_kd = float(self.cfg.get("gripper_mit_kd", 2.0))
        self.gripper_max_speed_rad_s = float(
            np.clip(self.cfg.get("gripper_max_speed_rad_s", 3.5), 0.3, 5.0)
        )

        # High-precision slow startup angular speed (~10 deg/s); increase live via '+' key.
        self.control_hz = float(np.clip(self.cfg.get("control_hz", 125.0), 25.0, 200.0))
        self.min_speed_deg_s = float(np.clip(self.cfg.get("min_speed_deg_s", 5.0), 2.0, 30.0))
        self.max_speed_ceiling_deg_s = float(
            np.clip(self.cfg.get("max_speed_ceiling_deg_s", 90.0), 15.0, 120.0)
        )
        self.max_accel_deg_s2 = float(np.clip(self.cfg.get("max_accel_deg_s2", 32.0), 5.0, 400.0))
        self.max_accel_rad_s2 = math.radians(self.max_accel_deg_s2)
        self.target_smooth_tau_s = float(np.clip(self.cfg.get("target_smooth_tau_s", 0.085), 0.0, 0.5))
        self.tau_ff_ema_alpha = float(np.clip(self.cfg.get("tau_ff_ema_alpha", 0.25), 0.02, 1.0))
        self.use_vel_feedforward = bool(self.cfg.get("use_vel_feedforward", True))
        self.max_ik_jump_rad = float(np.clip(self.cfg.get("max_ik_jump_rad", 0.45), 0.10, 1.50))
        self.max_step_rad = float(np.clip(self.cfg.get("max_step_rad", 0.03), 0.002, 0.15))
        self.max_speed_deg_s = 10.0
        self.max_speed_rad_s = math.radians(10.0)
        self._set_speed_deg_s_unlocked(float(self.cfg.get("max_speed_deg_s", 10.0)))

        self.safe_home_on_exit = bool(self.cfg.get("safe_home_on_exit", True))
        self.safe_home_speed_deg_s = float(
            np.clip(self.cfg.get("safe_home_speed_deg_s", 20.0), 8.0, 45.0)
        )
        self.safe_home_tolerance_rad = math.radians(
            float(np.clip(self.cfg.get("safe_home_tolerance_deg", 2.5), 1.0, 8.0))
        )
        self.safe_home_timeout_s = float(np.clip(self.cfg.get("safe_home_timeout_s", 12.0), 2.0, 25.0))
        self.release_torque_on_exit = bool(self.cfg.get("release_torque_on_exit", True))

        self.bus: B601RsCanBus | None = None
        if not self.dry_run:
            self.bus = bus if bus is not None else B601RsCanBus(
                channel=self.channel,
                arm_ids=self.arm_motor_ids,
                arm_models=self.arm_motor_models,
                gripper_id=self.gripper_motor_id,
                gripper_model=self.gripper_motor_model,
                feedback_id=self.feedback_id,
                can_timeout_ms=int(self.cfg.get("can_timeout_ms", 0)),
            )

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._closed = False
        self.torque_armed = False
        self._tracking_active = False
        self._returning_home = False
        self._consecutive_can_errors = 0
        self.last_fault = ""
        self.last_can_error = ""
        self.health: dict[int, RobStrideMotorHealth] = {}
        self._diag_log_file = None
        self._diag_log_writer = None
        self._diag_log_path: Path | None = None
        self._last_diag_write_t = 0.0
        self._last_sim_q = np.zeros(6, dtype=float)
        self._has_prev_sim_q = False
        self._last_tau_ff = np.zeros(6, dtype=float)
        self._tau_ff_filtered: np.ndarray | None = None
        self._last_motor_cmd_q = np.zeros(6, dtype=float)
        self._last_motor_cmd_vel = np.zeros(6, dtype=float)
        self._arm_vel_rad_s = np.zeros(6, dtype=float)
        self.last_ik_jump_rejected = False
        self.last_max_dq_deg_s = 0.0
        self._gripper_turn_offset_rad = 0.0
        if not self.dry_run and bus is None and bool(self.cfg.get("auto_session_log", True)):
            self._open_session_log()

        init_arm_q, init_grip_rad = self._verify_all_motors_and_read_initial()
        self._measured_arm_q = init_arm_q.copy()
        self._current_cmd_q = np.clip(init_arm_q, self.joint_lower_rad, self.joint_upper_rad)
        self._desired_q = self._current_cmd_q.copy()
        self._filtered_desired_q = self._current_cmd_q.copy()
        self._measured_gripper_rad = init_grip_rad
        self._current_cmd_gripper_rad = init_grip_rad
        self._desired_gripper_rad = init_grip_rad
        self._last_step_monotonic = time.monotonic()

        # Sync MuJoCo digital twin immediately to the physical B601-RS startup pose.
        if hasattr(self.mujoco_sink, "sync_joint_positions"):
            self.mujoco_sink.sync_joint_positions(
                self._current_cmd_q, self._rad_to_gripper_close(init_grip_rad)
            )

        atexit.register(self._atexit_shutdown)
        self._worker: threading.Thread | None = None
        if not getattr(self.mujoco_sink, "_headless", False):
            self._worker = threading.Thread(
                target=self._control_loop, name="b601_rs_can", daemon=True
            )
            self._worker.start()

    # Delegate MuJoCo telemetry attributes expected by run_hand_tracker_demo.py and TeleopMapper
    @property
    def ik_config(self) -> dict:
        return self.mujoco_sink.ik_config

    @ik_config.setter
    def ik_config(self, value: dict) -> None:
        self.mujoco_sink.ik_config = value

    @property
    def model(self):
        return self.mujoco_sink.model

    @property
    def arm_joint_names(self):
        return self.mujoco_sink.arm_joint_names

    @property
    def gripper_joint_names(self):
        return self.mujoco_sink.gripper_joint_names

    @property
    def gripper_actuator_names(self):
        return self.mujoco_sink.gripper_actuator_names

    @property
    def last_arm_goal(self):
        return self.mujoco_sink.last_arm_goal

    @property
    def all_motor_ids(self) -> tuple[int, ...]:
        if self.gripper_motor_id is not None:
            return (*self.arm_motor_ids, self.gripper_motor_id)
        return self.arm_motor_ids

    def telemetry_snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        return self.mujoco_sink.telemetry_snapshot()

    def ik_diagnostics(self) -> dict[str, float | bool]:
        diag: dict[str, float | bool] = {
            "tcp_err_mm": 0.0,
            "singularity_damped": False,
            "sigma_min": 1.0,
            "branch_rejected": False,
        }
        if hasattr(self.mujoco_sink, "ik_diagnostics"):
            diag.update(self.mujoco_sink.ik_diagnostics())
        with self._lock:
            diag["max_dq_deg_s"] = float(self.last_max_dq_deg_s)
            diag["ik_jump_rejected"] = bool(self.last_ik_jump_rejected)
        return diag

    def _set_speed_deg_s_unlocked(self, speed_deg_s: float) -> float:
        self.max_speed_deg_s = float(
            np.clip(speed_deg_s, self.min_speed_deg_s, self.max_speed_ceiling_deg_s)
        )
        self.max_speed_rad_s = math.radians(self.max_speed_deg_s)
        return self.max_speed_deg_s

    def adjust_speed_deg_s(self, delta_deg_s: float) -> float:
        """Adjust live max angular speed (+/- deg/s) just like Feetech mode."""
        with self._lock:
            return self._set_speed_deg_s_unlocked(self.max_speed_deg_s + float(delta_deg_s))

    def leader_status_summary(self) -> str:
        """Short HUD status string for OpenCV window."""
        if self.last_fault:
            return f"B601:FAULT({self.last_fault[:16]})"
        if self.dry_run:
            return f"B601:DRY({self.max_speed_deg_s:.0f}d/s)"
        if self.torque_armed:
            tag = "HOME" if self._returning_home else "ON"
            return f"B601:{tag}({self.max_speed_deg_s:.0f}d/s)"
        return f"B601:FREE({self.max_speed_deg_s:.0f}d/s,press h)"

    def _open_session_log(self) -> None:
        try:
            log_dir = Path(__file__).resolve().parents[3] / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._diag_log_path = log_dir / f"b601_rs_session_{ts}.csv"
            self._diag_log_file = self._diag_log_path.open("w", newline="", encoding="utf-8")
            fields = [
                "timestamp", "armed", "tracking", "speed_deg_s", "max_dq_deg_s",
                "tcp_err_mm", "singularity_damped", "ik_jump_rejected", "last_fault",
            ]
            for i in range(1, 7):
                fields.extend([f"sim_j{i}_deg", f"cmd_j{i}_deg", f"meas_j{i}_deg", f"tau_j{i}_nm"])
            fields.extend(["grip_cmd_rad", "grip_meas_rad"])
            self._diag_log_writer = csv.DictWriter(self._diag_log_file, fieldnames=fields)
            self._diag_log_writer.writeheader()
            self._diag_log_file.flush()
            print(f"[B601-RS] Auto diagnostic log -> {self._diag_log_path}")
        except Exception:
            self._diag_log_file = None
            self._diag_log_writer = None

    def _write_session_log_locked(self, now: float) -> None:
        if self._diag_log_writer is None or self._diag_log_file is None:
            return
        if now - self._last_diag_write_t < 0.10:
            return
        self._last_diag_write_t = now
        ik_diag = (
            self.mujoco_sink.ik_diagnostics()
            if hasattr(self.mujoco_sink, "ik_diagnostics")
            else {}
        )
        row: dict[str, Any] = {
            "timestamp": round(time.time(), 3),
            "armed": int(self.torque_armed),
            "tracking": int(self._tracking_active),
            "speed_deg_s": round(self.max_speed_deg_s, 1),
            "max_dq_deg_s": round(self.last_max_dq_deg_s, 2),
            "tcp_err_mm": round(float(ik_diag.get("tcp_err_mm", 0.0)), 2),
            "singularity_damped": int(bool(ik_diag.get("singularity_damped", False))),
            "ik_jump_rejected": int(self.last_ik_jump_rejected),
            "last_fault": self.last_fault,
            "grip_cmd_rad": round(self._current_cmd_gripper_rad, 4),
            "grip_meas_rad": round(self._measured_gripper_rad, 4),
        }
        for idx in range(6):
            j = idx + 1
            row[f"sim_j{j}_deg"] = round(math.degrees(float(self._last_sim_q[idx])), 2)
            row[f"cmd_j{j}_deg"] = round(math.degrees(float(self._last_motor_cmd_q[idx])), 2)
            row[f"meas_j{j}_deg"] = round(math.degrees(float(self._measured_arm_q[idx])), 2)
            row[f"tau_j{j}_nm"] = round(float(self._last_tau_ff[idx]), 2)
        try:
            self._diag_log_writer.writerow(row)
            self._diag_log_file.flush()
        except Exception:
            pass

    def _gripper_close_to_rad(self, gripper_close: float) -> float:
        c = float(np.clip(gripper_close, 0.0, 1.0))
        target = self.gripper_open_rad + c * (self.gripper_close_rad - self.gripper_open_rad)
        lo = min(self.gripper_close_rad, self.gripper_open_rad)
        hi = max(self.gripper_close_rad, self.gripper_open_rad)
        return float(np.clip(target, lo, hi))

    def _rad_to_gripper_close(self, pos_rad: float) -> float:
        span = self.gripper_close_rad - self.gripper_open_rad
        if abs(span) < 1e-6:
            return 0.0
        return float(np.clip((pos_rad - self.gripper_open_rad) / span, 0.0, 1.0))

    def _motor_to_urdf_arm(self, motor_arm_q: np.ndarray) -> np.ndarray:
        """Convert motor-frame angles [rad] -> URDF/MuJoCo frame: (q_motor - offset) * sign."""
        return (np.asarray(motor_arm_q, dtype=float) - self.joint_offsets_rad) * self.joint_signs

    def _urdf_to_motor_arm(self, urdf_arm_q: np.ndarray) -> np.ndarray:
        """Convert URDF/MuJoCo frame angles [rad] -> motor frame: q_urdf * sign + offset."""
        return np.asarray(urdf_arm_q, dtype=float) * self.joint_signs + self.joint_offsets_rad

    def _compute_motor_gravity_torques(self, urdf_arm_q: np.ndarray) -> np.ndarray:
        if not self.use_gravity_feedforward:
            return np.zeros(6, dtype=float)
        if hasattr(self.mujoco_sink, "compute_gravity_torques"):
            tau_urdf = self.mujoco_sink.compute_gravity_torques(urdf_arm_q)
        else:
            tau_urdf = np.zeros(6, dtype=float)
        tau_motor = tau_urdf * self.joint_signs * self.gravity_scale
        return np.clip(tau_motor, -self.gravity_torque_limit_nm, self.gravity_torque_limit_nm)

    def _verify_all_motors_and_read_initial(self) -> tuple[np.ndarray, float]:
        """Verify all 7 RobStride motors (IDs 1..7) respond cleanly with no faults or lost zero."""
        if self.dry_run or self.bus is None:
            sim_q, _ = self.mujoco_sink.telemetry_snapshot()
            return sim_q.copy(), self.gripper_open_rad

        motor_arm_q = np.zeros(6, dtype=float)
        for idx, mid in enumerate(self.arm_motor_ids):
            try:
                info = self.bus.inspect_motor(mid)
            except Exception as exc:
                raise RuntimeError(
                    f"Khong doc duoc motor RobStride ID {mid} (joint{idx + 1}, {self.arm_motor_models[idx]}) "
                    f"tren '{self.channel}': {exc}"
                ) from exc
            self.health[mid] = info
            if info.fault_mask != 0:
                raise RuntimeError(
                    f"Motor RobStride ID {mid} (joint{idx + 1}) dang bao loi fault_mask=0x{info.fault_mask:X}. "
                    "Hay kiem tra nguon 48V va xoa loi truoc khi van hanh!"
                )
            motor_arm_q[idx] = info.position_rad

        # Tùy chọn tự lấy góc encoder J6 thực tế lúc bật ở Base làm gốc 0.0 độ (tare runtime, không hardcode offset).
        if self.auto_zero_j6_at_startup:
            raw_j6 = float(motor_arm_q[5])
            self.joint_offsets_rad[5] = raw_j6
            print(
                f"[B601-RS] Auto-zero J6 at startup: encoder={raw_j6:+.3f} rad "
                f"({math.degrees(raw_j6):+.1f} deg) -> tare = 0.0 deg (Base)"
            )

        urdf_q = self._motor_to_urdf_arm(motor_arm_q)
        for idx in range(6):
            lo = self.joint_lower_rad[idx] - STARTUP_SANITY_MARGIN_RAD
            hi = self.joint_upper_rad[idx] + STARTUP_SANITY_MARGIN_RAD
            if not (lo <= urdf_q[idx] <= hi):
                raise RuntimeError(
                    f"Goc khoi dong cua joint{idx + 1} (ID {self.arm_motor_ids[idx]}) = "
                    f"{urdf_q[idx]:+.3f} rad ({math.degrees(urdf_q[idx]):+.1f} deg) nam ngoai gioi han an toan "
                    f"[{lo:+.2f}, {hi:+.2f}] rad. Hay kiem tra lai diem Zero cua tay may B601-RS!"
                )

        grip_rad = self.gripper_open_rad
        if self.gripper_motor_id is not None:
            try:
                g_info = self.bus.inspect_motor(self.gripper_motor_id)
            except Exception as exc:
                raise RuntimeError(
                    f"Khong doc duoc motor Gripper ID {self.gripper_motor_id} ({self.gripper_motor_model}) "
                    f"tren '{self.channel}': {exc}"
                ) from exc
            self.health[self.gripper_motor_id] = g_info
            if g_info.fault_mask != 0:
                raise RuntimeError(
                    f"Motor Gripper ID {self.gripper_motor_id} dang bao loi fault_mask=0x{g_info.fault_mask:X}."
                )
            g_lo = min(self.gripper_close_rad, self.gripper_open_rad) - 0.8
            g_hi = max(self.gripper_close_rad, self.gripper_open_rad) + 0.8
            raw_g = float(g_info.position_rad)
            turn_offset = 0.0
            if not (g_lo <= raw_g <= g_hi):
                # RobStride single-turn boot encoder wraps angles > pi by -2*pi when powered on open.
                if g_lo <= raw_g + 2.0 * math.pi <= g_hi:
                    turn_offset = -2.0 * math.pi
                elif g_lo <= raw_g - 2.0 * math.pi <= g_hi:
                    turn_offset = 2.0 * math.pi
                else:
                    raise RuntimeError(
                        f"Gripper ID {self.gripper_motor_id} co goc={raw_g:+.3f} rad "
                        f"ngoai pham vi an toan [{g_lo:+.2f}, {g_hi:+.2f}] rad. Hay kiem tra Zero tay gap!"
                    )
            self._gripper_turn_offset_rad = turn_offset
            logical_g = raw_g - self._gripper_turn_offset_rad
            if abs(self._gripper_turn_offset_rad) > 1e-6:
                print(
                    f"[B601-RS] Gripper ID {self.gripper_motor_id} boot wrap detected: "
                    f"raw={raw_g:+.3f} rad -> logical={logical_g:+.3f} rad "
                    f"(turn_offset={self._gripper_turn_offset_rad:+.3f} rad)"
                )
            grip_rad = float(
                np.clip(
                    logical_g,
                    min(self.gripper_close_rad, self.gripper_open_rad),
                    max(self.gripper_close_rad, self.gripper_open_rad),
                )
            )
        return urdf_q, grip_rad

    def _arm_motors_at_current_pose_locked(self) -> tuple[np.ndarray, float]:
        """Read fresh physical angles on IDs 1..7, pre-load MIT + gravity FF, and enable zero-jump."""
        if self.dry_run or self.bus is None:
            self._filtered_desired_q = self._current_cmd_q.copy()
            self._tau_ff_filtered = None
            self._last_motor_cmd_vel[:] = 0.0
            self.torque_armed = True
            self.last_fault = ""
            return self._current_cmd_q.copy(), self._current_cmd_gripper_rad

        pos_map = self.bus.read_mech_positions()
        motor_q = np.array([pos_map[mid] for mid in self.arm_motor_ids], dtype=float)
        urdf_q = self._motor_to_urdf_arm(motor_q)
        for idx in range(6):
            lo = self.joint_lower_rad[idx] - STARTUP_SANITY_MARGIN_RAD
            hi = self.joint_upper_rad[idx] + STARTUP_SANITY_MARGIN_RAD
            if not (lo <= urdf_q[idx] <= hi):
                raise RuntimeError(
                    f"Khong the cap luc: joint{idx + 1} (ID {self.arm_motor_ids[idx]}) = "
                    f"{urdf_q[idx]:+.3f} rad nam ngoai gioi han [{lo:+.2f}, {hi:+.2f}] rad!"
                )
        urdf_q_clamped = np.clip(urdf_q, self.joint_lower_rad, self.joint_upper_rad)
        motor_cmd_q = self._urdf_to_motor_arm(urdf_q_clamped)
        tau_ff = self._compute_motor_gravity_torques(urdf_q_clamped)

        grip_rad = self._current_cmd_gripper_rad
        if self.gripper_motor_id is not None and self.gripper_motor_id in pos_map:
            grip_rad = float(
                np.clip(
                    pos_map[self.gripper_motor_id] - self._gripper_turn_offset_rad,
                    min(self.gripper_close_rad, self.gripper_open_rad),
                    max(self.gripper_close_rad, self.gripper_open_rad),
                )
            )

        self.bus.enter_mit_and_enable(
            arm_pos=motor_cmd_q,
            arm_kp=self.mit_kp,
            arm_kd=self.mit_kd,
            arm_tau=tau_ff,
            gripper_pos=(
                grip_rad + self._gripper_turn_offset_rad
                if self.gripper_motor_id is not None
                else None
            ),
            gripper_kp=self.gripper_mit_kp,
            gripper_kd=self.gripper_mit_kd,
        )
        self._measured_arm_q = urdf_q_clamped.copy()
        self._current_cmd_q = urdf_q_clamped.copy()
        self._desired_q = urdf_q_clamped.copy()
        self._filtered_desired_q = urdf_q_clamped.copy()
        self._tau_ff_filtered = tau_ff.copy()
        self._last_motor_cmd_vel[:] = 0.0
        self._arm_vel_rad_s[:] = 0.0
        self._has_prev_sim_q = False
        self.last_ik_jump_rejected = False
        self.last_max_dq_deg_s = 0.0
        self._measured_gripper_rad = grip_rad
        self._current_cmd_gripper_rad = grip_rad
        self._desired_gripper_rad = grip_rad
        self._tracking_active = False
        self._returning_home = False
        self._consecutive_can_errors = 0
        self.last_fault = ""
        self.torque_armed = True
        self._last_step_monotonic = time.monotonic()
        return urdf_q_clamped.copy(), grip_rad

    def safe_home_blocking(self, timeout_s: float | None = None) -> bool:
        """Smoothly slew J1..J6 back to [0..0] (preserving J7 gripper pose) before torque release."""
        with self._lock:
            if not self.torque_armed:
                return True
            self._tracking_active = False
            self._desired_q = np.zeros(6, dtype=float)
            self._filtered_desired_q = np.zeros(6, dtype=float)
            self._returning_home = True
            prev_speed = self.max_speed_deg_s
            # Ensure safe_home progresses at a calm, predictable speed even if user set 5 deg/s or 80 deg/s.
            home_speed = max(min(prev_speed, self.safe_home_speed_deg_s), min(15.0, self.safe_home_speed_deg_s))
            self._set_speed_deg_s_unlocked(home_speed)

        wait_s = self.safe_home_timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + max(0.2, wait_s)
        headless = getattr(self.mujoco_sink, "_headless", False)
        try:
            if hasattr(self.mujoco_sink, "reset_to_home"):
                self.mujoco_sink.reset_to_home()
            while time.monotonic() < deadline:
                if headless or self._worker is None or not self._worker.is_alive():
                    self.step_hardware(1.0 / self.control_hz)
                with self._lock:
                    cmd_done = bool(np.all(np.abs(self._current_cmd_q) <= self.safe_home_tolerance_rad))
                    meas_done = bool(np.all(np.abs(self._measured_arm_q) <= self.safe_home_tolerance_rad * 1.6))
                if cmd_done and (self.dry_run or meas_done):
                    return True
                time.sleep(0.01 if not headless else 0.002)
            return False
        finally:
            with self._lock:
                self._returning_home = False
                self._set_speed_deg_s_unlocked(prev_speed)

    def _soft_fade_and_disable_locked(self) -> None:
        """Gently ramp MIT stiffness down before disabling so motors never snap on release."""
        if not self.dry_run and self.bus is not None:
            motor_cmd_q = self._urdf_to_motor_arm(self._current_cmd_q)
            tau_ff = self._compute_motor_gravity_torques(self._current_cmd_q)
            for scale in (0.5, 0.2):
                try:
                    self.bus.send_mit_cycle(
                        arm_pos=motor_cmd_q,
                        arm_kp=self.mit_kp * scale,
                        arm_kd=self.mit_kd,
                        arm_tau=tau_ff * scale,
                        enabled_joints=self.enabled_joints,
                        gripper_pos=(
                            self._current_cmd_gripper_rad + self._gripper_turn_offset_rad
                            if self.gripper_motor_id is not None
                            else None
                        ),
                        gripper_kp=self.gripper_mit_kp * scale,
                        gripper_kd=self.gripper_mit_kd,
                    )
                except Exception:
                    break
                time.sleep(0.03)
            try:
                self.bus.disable_all()
            except Exception:
                pass
        self.torque_armed = False
        self._tracking_active = False
        self._returning_home = False
        self._filtered_desired_q = self._current_cmd_q.copy()
        self._tau_ff_filtered = None
        self._last_motor_cmd_vel[:] = 0.0
        self._arm_vel_rad_s[:] = 0.0
        self._has_prev_sim_q = False
        self.last_max_dq_deg_s = 0.0

    def release_torque(self, park_home_first: bool = True) -> None:
        """Safely park B601-RS to [0..0] (preventing mid-air drop!) and disable RobStride torque."""
        if park_home_first and self.torque_armed:
            with self._lock:
                needs_park = bool(np.any(np.abs(self._current_cmd_q) > self.safe_home_tolerance_rad))
            if needs_park:
                print("[B601-RS] Dang dua tay may ve Home [0..0] an toan truoc khi nha torque...")
                self.safe_home_blocking()
        with self._lock:
            self._soft_fade_and_disable_locked()

    def toggle_torque(self) -> bool:
        """Hotkey 't': safely park & release torque if armed, or arm & hold current pose if FREE."""
        if self.torque_armed:
            self.release_torque(park_home_first=True)
            return False
        with self._lock:
            urdf_q, grip_rad = self._arm_motors_at_current_pose_locked()
        if hasattr(self.mujoco_sink, "sync_joint_positions"):
            self.mujoco_sink.sync_joint_positions(urdf_q, self._rad_to_gripper_close(grip_rad))
        return True

    def reset_to_home(self) -> None:
        """Hotkey 'r': return both MuJoCo and real B601-RS smoothly to [0..0] while preserving J7."""
        if hasattr(self.mujoco_sink, "reset_to_home"):
            self.mujoco_sink.reset_to_home()
        with self._lock:
            self._tracking_active = False
            self._desired_q = np.zeros(6, dtype=float)
            self._filtered_desired_q = np.zeros(6, dtype=float)
            self._returning_home = True
            self._arm_vel_rad_s[:] = 0.0
            self._has_prev_sim_q = False
            self._last_step_monotonic = time.monotonic()

    def robot_home_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Arm on first 'h' Home (or re-align on Clutch resume 'Space') with exact 0.000 rad jump."""
        with self._lock:
            if not self.torque_armed:
                align_q, grip_rad = self._arm_motors_at_current_pose_locked()
            else:
                self._tracking_active = False
                self._returning_home = False
                self._desired_q = self._current_cmd_q.copy()
                self._filtered_desired_q = self._current_cmd_q.copy()
                self._desired_gripper_rad = self._current_cmd_gripper_rad
                self._last_motor_cmd_vel[:] = 0.0
                self._arm_vel_rad_s[:] = 0.0
                self._has_prev_sim_q = False
                align_q = self._current_cmd_q.copy()
                grip_rad = self._current_cmd_gripper_rad
                self._last_step_monotonic = time.monotonic()

        if hasattr(self.mujoco_sink, "sync_joint_positions"):
            return self.mujoco_sink.sync_joint_positions(
                align_q, self._rad_to_gripper_close(grip_rad)
            )
        return self.mujoco_sink.robot_home_pose()

    def step_hardware(self, dt: float | None = None) -> tuple[np.ndarray, float]:
        """Advance velocity-limited J1..J6 + J7 references by one cycle and send MIT + gravity FF."""
        with self._lock:
            now = time.monotonic()
            if dt is None:
                dt = now - self._last_step_monotonic
            self._last_step_monotonic = now
            dt_clamped = float(np.clip(dt, 5e-4, 0.08))

            if not self.torque_armed:
                return self._current_cmd_q.copy(), self._current_cmd_gripper_rad

            if self._tracking_active and not self._returning_home:
                if getattr(self.mujoco_sink, "_headless", False):
                    sim_q = np.asarray(self.mujoco_sink.last_arm_goal, dtype=float)
                else:
                    sim_q, _ = self.mujoco_sink.telemetry_snapshot()
                if self._has_prev_sim_q and np.max(np.abs(sim_q - self._last_sim_q)) > self.max_ik_jump_rad:
                    # Reject abnormal single-frame IK branch flips and hold continuous motion.
                    self.last_ik_jump_rejected = True
                else:
                    self.last_ik_jump_rejected = False
                    self._last_sim_q = sim_q.copy()
                    self._has_prev_sim_q = True
                    self._desired_q = np.clip(sim_q, self.joint_lower_rad, self.joint_upper_rad)

            # 1. 125 Hz first-order LPF on desired joint target (turns ~10 Hz camera steps into smooth curve;
            #    bypassed during Safe Home so return to [0..0] has zero extra lag) + velocity/accel limiter.
            desired_clamped = np.clip(self._desired_q, self.joint_lower_rad, self.joint_upper_rad)
            if self._returning_home or self.target_smooth_tau_s <= 1e-6:
                self._filtered_desired_q = desired_clamped.copy()
            else:
                alpha_q = dt_clamped / (self.target_smooth_tau_s + dt_clamped)
                self._filtered_desired_q = np.clip(
                    self._filtered_desired_q + alpha_q * (desired_clamped - self._filtered_desired_q),
                    self.joint_lower_rad,
                    self.joint_upper_rad,
                )
            arm_delta = self._filtered_desired_q - self._current_cmd_q
            max_vel = self.max_speed_rad_s
            max_accel = self.max_accel_rad_s2
            v_stop = np.sqrt(2.0 * max_accel * np.abs(arm_delta))
            v_target = np.sign(arm_delta) * np.minimum(max_vel, v_stop)
            dv = np.clip(v_target - self._arm_vel_rad_s, -max_accel * dt_clamped, max_accel * dt_clamped)
            self._arm_vel_rad_s = np.clip(self._arm_vel_rad_s + dv, -max_vel, max_vel)
            max_arm_step = min(max_vel * dt_clamped, self.max_step_rad)
            step = np.clip(self._arm_vel_rad_s * dt_clamped, -max_arm_step, max_arm_step)
            reached = np.abs(arm_delta) <= np.abs(step)
            step = np.where(reached, arm_delta, step)
            self._arm_vel_rad_s = np.where(reached, 0.0, self._arm_vel_rad_s)
            prev_cmd = self._current_cmd_q.copy()
            self._current_cmd_q = np.clip(
                self._current_cmd_q + step,
                self.joint_lower_rad,
                self.joint_upper_rad,
            )
            self.last_max_dq_deg_s = float(
                np.degrees(np.max(np.abs(self._current_cmd_q - prev_cmd)) / dt_clamped)
            )
            if self._returning_home and np.all(np.abs(self._current_cmd_q) <= 1e-4):
                self._current_cmd_q[:] = 0.0
                self._filtered_desired_q[:] = 0.0
                self._arm_vel_rad_s[:] = 0.0
                self._returning_home = False

            # 2. Smooth velocity-limited gripper step (scales gently with session speed, capped at 3.5 rad/s)
            grip_vlim = min(max(1.2, self.max_speed_rad_s * 6.0), self.gripper_max_speed_rad_s)
            max_grip_step = grip_vlim * dt_clamped
            grip_lo = min(self.gripper_close_rad, self.gripper_open_rad)
            grip_hi = max(self.gripper_close_rad, self.gripper_open_rad)
            desired_grip = float(np.clip(self._desired_gripper_rad, grip_lo, grip_hi))
            grip_delta = desired_grip - self._current_cmd_gripper_rad
            self._current_cmd_gripper_rad = float(
                np.clip(
                    self._current_cmd_gripper_rad + np.clip(grip_delta, -max_grip_step, max_grip_step),
                    grip_lo,
                    grip_hi,
                )
            )

            # 3. Gravity feedforward g(q) using fresh feedback when close & valid, smoothed with 125 Hz EMA
            q_for_gravity = self._current_cmd_q.copy()
            close_mask = np.abs(self._measured_arm_q - self._current_cmd_q) < 0.40
            q_for_gravity = np.where(close_mask, self._measured_arm_q, self._current_cmd_q)
            raw_tau_ff = self._compute_motor_gravity_torques(q_for_gravity)
            if self._tau_ff_filtered is None:
                self._tau_ff_filtered = raw_tau_ff.copy()
            else:
                a_tau = self.tau_ff_ema_alpha
                self._tau_ff_filtered = a_tau * raw_tau_ff + (1.0 - a_tau) * self._tau_ff_filtered
            tau_ff = np.clip(
                self._tau_ff_filtered,
                -self.gravity_torque_limit_nm,
                self.gravity_torque_limit_nm,
            )
            motor_cmd_q = self._urdf_to_motor_arm(self._current_cmd_q)
            motor_cmd_vel = (
                np.clip(self._arm_vel_rad_s, -self.max_speed_rad_s, self.max_speed_rad_s) * self.joint_signs
                if self.use_vel_feedforward
                else np.zeros(6, dtype=float)
            )
            self._last_tau_ff = tau_ff.copy()
            self._last_motor_cmd_q = motor_cmd_q.copy()
            self._last_motor_cmd_vel = motor_cmd_vel.copy()

            if not self.dry_run and self.bus is not None:
                fb = self.bus.send_mit_cycle(
                    arm_pos=motor_cmd_q,
                    arm_kp=self.mit_kp,
                    arm_kd=self.mit_kd,
                    arm_tau=tau_ff,
                    enabled_joints=self.enabled_joints,
                    gripper_pos=(
                        self._current_cmd_gripper_rad + self._gripper_turn_offset_rad
                        if self.gripper_motor_id is not None
                        else None
                    ),
                    gripper_kp=self.gripper_mit_kp,
                    gripper_kd=self.gripper_mit_kd,
                    arm_vel=(motor_cmd_vel if self.use_vel_feedforward else None),
                )
                for idx, mid in enumerate(self.arm_motor_ids):
                    if mid in fb:
                        self._measured_arm_q[idx] = (
                            (fb[mid] - self.joint_offsets_rad[idx]) * self.joint_signs[idx]
                        )
                if self.gripper_motor_id is not None and self.gripper_motor_id in fb:
                    self._measured_gripper_rad = fb[self.gripper_motor_id] - self._gripper_turn_offset_rad
            else:
                self._measured_arm_q = self._current_cmd_q.copy()
                self._measured_gripper_rad = self._current_cmd_gripper_rad

            self._write_session_log_locked(now)
            return self._current_cmd_q.copy(), self._current_cmd_gripper_rad

    def _control_loop(self) -> None:
        period = 1.0 / self.control_hz
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                self.step_hardware()
                with self._lock:
                    self._consecutive_can_errors = 0
            except Exception as exc:
                with self._lock:
                    self._consecutive_can_errors += 1
                    err_str = f"{type(exc).__name__}: {exc}"
                    if err_str != self.last_can_error:
                        self.last_can_error = err_str
                        print(f"[B601-RS CAN ERROR] {err_str}")
                    if self._consecutive_can_errors >= 25:
                        self.last_fault = type(exc).__name__
                        self.torque_armed = False
            elapsed = time.monotonic() - started
            if elapsed < period:
                self._stop_event.wait(period - elapsed)

    def send(self, target: RobotTarget) -> None:
        """Solve IK in MuJoCo and stream bounded J1..J6 + J7 gripper targets to B601-RS."""
        self.mujoco_sink.send(target)
        with self._lock:
            self._returning_home = False
            if target.hand_lost:
                # Immediately freeze physical arm & gripper on hand loss instead of drifting.
                self._tracking_active = False
                self._desired_q = self._current_cmd_q.copy()
                self._filtered_desired_q = self._current_cmd_q.copy()
                self._desired_gripper_rad = self._current_cmd_gripper_rad
                self._last_motor_cmd_vel[:] = 0.0
                self._arm_vel_rad_s[:] = 0.0
                self._has_prev_sim_q = False
            else:
                self._tracking_active = True
                grip_close = (
                    target.gripper_close
                    if target.gripper_close is not None
                    else (
                        float(target.gripper)
                        if isinstance(target.gripper, (int, float, np.floating))
                        else (0.0 if target.gripper == "OPEN" else 1.0)
                    )
                )
                self._desired_gripper_rad = self._gripper_close_to_rad(float(grip_close))
        if getattr(self.mujoco_sink, "_headless", False):
            self.step_hardware(1.0 / self.control_hz)

    def hold(self) -> None:
        """Freeze physical B601-RS immediately on Pause/Idle (unless executing 'r' reset_to_home)."""
        self.mujoco_sink.hold()
        with self._lock:
            self._tracking_active = False
            if not self._returning_home:
                self._desired_q = self._current_cmd_q.copy()
                self._filtered_desired_q = self._current_cmd_q.copy()
                self._desired_gripper_rad = self._current_cmd_gripper_rad
                self._last_motor_cmd_vel[:] = 0.0
                self._arm_vel_rad_s[:] = 0.0
                self._has_prev_sim_q = False
        if getattr(self.mujoco_sink, "_headless", False):
            self.step_hardware(1.0 / self.control_hz)

    def _atexit_shutdown(self) -> None:
        if not self._closed:
            try:
                self.close()
            except Exception:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.torque_armed and self.release_torque_on_exit:
            try:
                self.release_torque(park_home_first=self.safe_home_on_exit)
            except Exception:
                pass
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None
        if self.bus is not None:
            self.bus.close()
        if self._diag_log_file is not None:
            try:
                self._diag_log_file.close()
            except Exception:
                pass
            self._diag_log_file = None
            self._diag_log_writer = None
        self.mujoco_sink.close()
