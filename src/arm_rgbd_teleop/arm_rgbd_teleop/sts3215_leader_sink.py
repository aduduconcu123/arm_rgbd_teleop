"""Safe slow-speed Feetech STS3215 6-DOF leader arm sink (no gripper) with MuJoCo preview."""

from __future__ import annotations

import atexit
import glob
import math
import os
import select
import threading
import time
from dataclasses import dataclass

import numpy as np

from .teleop_mapper import RobotCommandSink, RobotTarget

# Feetech STS3215 protocol constants & register addresses
HEADER = b"\xFF\xFF"
BROADCAST_ID = 0xFE
INSTR_PING = 0x01
INSTR_READ = 0x02
INSTR_WRITE = 0x03
INSTR_SYNC_WRITE = 0x83

REG_OPERATING_MODE = 33      # 1B EEPROM: 0 = single-turn position servo (0..4095)
REG_TORQUE_ENABLE = 40       # 1B RAM: 0 = limp, 1 = hold
REG_ACCELERATION = 41        # 1B RAM: 1..254 (unit ~8.79 deg/s^2)
REG_GOAL_POSITION = 42       # 2B LE RAM: 0..4095
REG_GOAL_TIME = 44           # 2B LE RAM: 0
REG_GOAL_VELOCITY = 46       # 2B LE RAM: steps/s (WARNING: 0 means unlimited speed on STS!)
REG_TORQUE_LIMIT = 48        # 2B LE RAM: 0..1000 (permille of max torque)
REG_LOCK = 55                # 1B RAM: 1 = lock EEPROM writes
REG_PRESENT_POSITION = 56    # 2B LE RAM: 0..4095
REG_PRESENT_LOAD = 60        # 2B LE RAM
REG_PRESENT_VOLTAGE = 62     # 1B RAM: 0.1 V
REG_PRESENT_TEMPERATURE = 63 # 1B RAM: deg C

TICKS_PER_REV = 4096
TICKS_PER_RAD = TICKS_PER_REV / (2.0 * math.pi)
TICKS_PER_DEG = TICKS_PER_REV / 360.0
MIN_SINGLE_TURN_TICKS = 0
MAX_SINGLE_TURN_TICKS = 4095


def sts_checksum(body_without_header: bytes | list[int]) -> int:
    """Compute Feetech bitwise-NOT checksum over [ID, LEN, INSTR, *PARAMS]."""
    return (~sum(body_without_header)) & 0xFF


def build_sts_packet(servo_id: int, instruction: int, params: bytes | list[int] = b"") -> bytes:
    """Build a framed Feetech STS UART packet."""
    param_bytes = bytes(params)
    length = len(param_bytes) + 2
    core = bytes([servo_id & 0xFF, length & 0xFF, instruction & 0xFF]) + param_bytes
    return HEADER + core + bytes([sts_checksum(core)])


def build_sync_write_pos_speed(entries: list[tuple[int, int, int]]) -> bytes:
    """Build one atomic SYNC_WRITE (0x83) packet for Reg 42..47 (pos, time=0, speed)."""
    if not entries:
        return b""
    data_len = 6
    payload = bytearray([REG_GOAL_POSITION, data_len])
    for servo_id, pos_ticks, speed_ticks_s in entries:
        pos = int(np.clip(round(pos_ticks), MIN_SINGLE_TURN_TICKS, MAX_SINGLE_TURN_TICKS))
        # Never send speed=0 to STS3215 in position mode because 0 means UNLIMITED speed!
        spd = int(np.clip(round(speed_ticks_s), 20, 2000))
        payload.extend([
            servo_id & 0xFF,
            pos & 0xFF, (pos >> 8) & 0xFF,
            0, 0,
            spd & 0xFF, (spd >> 8) & 0xFF,
        ])
    return build_sts_packet(BROADCAST_ID, INSTR_SYNC_WRITE, payload)


class PosixSerialPort:
    """Zero-dependency Linux termios UART transport supporting 1,000,000 baud 8N1."""

    def __init__(self, port: str, baudrate: int = 1000000, timeout_s: float = 0.04):
        import termios

        baud_map = {
            9600: termios.B9600,
            57600: termios.B57600,
            115200: termios.B115200,
            500000: getattr(termios, "B500000", 0o010005),
            1000000: getattr(termios, "B1000000", 0o010010),
        }
        if baudrate not in baud_map:
            raise ValueError(f"Unsupported baudrate {baudrate}")
        self._termios = termios
        self.port = port
        self.timeout_s = float(timeout_s)
        self._fd: int | None = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            attrs = termios.tcgetattr(self._fd)
            b_const = baud_map[baudrate]
            attrs[0] = 0  # iflag: raw input, no IXON/ICRNL
            attrs[1] = 0  # oflag: raw output
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL  # cflag: 8N1
            attrs[3] = 0  # lflag: non-canonical, no echo
            attrs[4] = b_const
            attrs[5] = b_const
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(self._fd, termios.TCSANOW, attrs)
            termios.tcflush(self._fd, termios.TCIOFLUSH)
        except Exception:
            self.close()
            raise

    @property
    def is_open(self) -> bool:
        return self._fd is not None

    def reset_input_buffer(self) -> None:
        if self._fd is not None:
            self._termios.tcflush(self._fd, self._termios.TCIFLUSH)

    def write(self, data: bytes) -> int:
        if self._fd is None:
            raise RuntimeError("Serial port is closed")
        view = memoryview(data)
        written = 0
        deadline = time.monotonic() + max(self.timeout_s, 0.05)
        while written < len(data):
            _, writable, _ = select.select([], [self._fd], [], max(0.0, deadline - time.monotonic()))
            if not writable:
                raise TimeoutError("Serial write timed out")
            written += os.write(self._fd, view[written:])
        self._termios.tcdrain(self._fd)
        return written

    def read(self, size: int, timeout_s: float | None = None) -> bytes:
        if self._fd is None or size <= 0:
            return b""
        wait_total = self.timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + max(0.0, wait_total)
        buf = bytearray()
        while len(buf) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            readable, _, _ = select.select([self._fd], [], [], remaining)
            if not readable:
                break
            try:
                chunk = os.read(self._fd, size - len(buf))
            except BlockingIOError:
                continue
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            try:
                os.close(fd)
            except OSError:
                pass


def candidate_serial_ports() -> list[str]:
    """Return deduplicated candidate USB-UART device paths on Linux."""
    seen: set[str] = set()
    ordered: list[str] = []
    for pattern in ("/dev/serial/by-id/*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        for path in sorted(glob.glob(pattern)):
            real = os.path.realpath(path)
            if real not in seen:
                seen.add(real)
                ordered.append(path)
    return ordered


@dataclass
class ServoHealth:
    """Startup / live health snapshot for one Feetech STS3215 servo."""

    servo_id: int
    mode: int
    raw_ticks: int
    angle_deg: float
    voltage_v: float
    temperature_c: int
    near_wrap_edge: bool


class FeetechSts3215Bus:
    """Thread-safe half-duplex Feetech STS3215 bus interface."""

    MAX_HEADER_SCAN = 32

    def __init__(self, port: str = "auto", baudrate: int = 1000000, timeout_s: float = 0.04,
                 transport=None, probe_ids: tuple[int, ...] = (1, 2, 3, 4, 5, 6)):
        self.baudrate = int(baudrate)
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        if transport is not None:
            self._port = transport
            self.port_name = getattr(transport, "port", str(port))
        else:
            self._port, self.port_name = self._open_port(port, probe_ids)

    def _open_port(self, port: str, probe_ids: tuple[int, ...]):
        if port and port != "auto":
            return PosixSerialPort(port, self.baudrate, self.timeout_s), port
        ports = candidate_serial_ports()
        if not ports:
            raise RuntimeError(
                "Khong tim thay cong USB-UART (/dev/ttyACM* hoac /dev/ttyUSB*). "
                "Hay cam cap USB mach servo STS3215 hoac dung --leader-dry-run."
            )
        errors: list[str] = []
        check_ids = tuple(probe_ids) if probe_ids else (1, 2, 3, 4, 5, 6)
        for candidate in ports:
            try:
                ser = PosixSerialPort(candidate, self.baudrate, self.timeout_s)
            except OSError as exc:
                errors.append(f"{candidate}: {exc}")
                continue
            self._port = ser
            found = [sid for sid in check_ids if self.ping(sid)]
            if found:
                return ser, candidate
            ser.close()
            errors.append(f"{candidate}: no STS3215 response on IDs {list(check_ids)}")
        raise RuntimeError("Khong tim thay servo STS3215 tren cac cong: " + "; ".join(errors))

    def close(self) -> None:
        with self._lock:
            if self._port is not None:
                self._port.close()

    def _read_reply(self, expected_id: int, timeout_s: float | None = None) -> bytes:
        ff_count = 0
        for _ in range(self.MAX_HEADER_SCAN):
            b = self._port.read(1, timeout_s)
            if not b:
                raise TimeoutError(f"Servo ID {expected_id} did not respond")
            ff_count = ff_count + 1 if b[0] == 0xFF else 0
            if ff_count == 2:
                break
        else:
            raise RuntimeError(f"Invalid header from servo ID {expected_id}")

        meta = self._port.read(2, timeout_s)
        if len(meta) != 2:
            raise TimeoutError(f"Incomplete header from servo ID {expected_id}")
        sid, length = meta[0], meta[1]
        if sid != expected_id or length < 2:
            raise RuntimeError(f"Unexpected reply ID {sid} (expected {expected_id})")
        body = self._port.read(length, timeout_s)
        if len(body) != length:
            raise TimeoutError(f"Incomplete payload from servo ID {expected_id}")
        if sts_checksum(bytes([sid, length]) + body[:-1]) != body[-1]:
            raise RuntimeError(f"Checksum mismatch from servo ID {expected_id}")
        err = body[0]
        if err != 0:
            raise RuntimeError(f"Servo ID {expected_id} hardware status error 0x{err:02X}")
        return body[1:-1]

    def ping(self, servo_id: int) -> bool:
        pkt = build_sts_packet(servo_id, INSTR_PING)
        with self._lock:
            try:
                self._port.reset_input_buffer()
                self._port.write(pkt)
                self._read_reply(servo_id)
                return True
            except (TimeoutError, RuntimeError, OSError):
                return False

    def read_reg(self, servo_id: int, address: int, size: int) -> bytes:
        pkt = build_sts_packet(servo_id, INSTR_READ, [address & 0xFF, size & 0xFF])
        with self._lock:
            self._port.reset_input_buffer()
            self._port.write(pkt)
            data = self._read_reply(servo_id)
        if len(data) != size:
            raise RuntimeError(f"Servo ID {servo_id}: expected {size}B at reg {address}, got {len(data)}B")
        return data

    def write_reg(self, servo_id: int, address: int, values: list[int] | bytes) -> None:
        """Write register(s) and drain optional status reply (compatible with Reg 8 = 0 or 1)."""
        pkt = build_sts_packet(servo_id, INSTR_WRITE, bytes([address & 0xFF]) + bytes(values))
        with self._lock:
            self._port.reset_input_buffer()
            self._port.write(pkt)
            if servo_id != BROADCAST_ID:
                try:
                    self._read_reply(servo_id, timeout_s=0.004)
                except TimeoutError:
                    pass

    def sync_write_pos_speed(self, entries: list[tuple[int, int, int]]) -> None:
        pkt = build_sync_write_pos_speed(entries)
        if not pkt:
            return
        with self._lock:
            self._port.write(pkt)

    def read_position_ticks(self, servo_id: int) -> int:
        raw = int.from_bytes(self.read_reg(servo_id, REG_PRESENT_POSITION, 2), "little")
        return raw

    def inspect_servo(self, servo_id: int) -> ServoHealth:
        mode = self.read_reg(servo_id, REG_OPERATING_MODE, 1)[0]
        raw = self.read_position_ticks(servo_id)
        volt = self.read_reg(servo_id, REG_PRESENT_VOLTAGE, 1)[0] / 10.0
        temp = self.read_reg(servo_id, REG_PRESENT_TEMPERATURE, 1)[0]
        near_edge = raw < 220 or raw > (MAX_SINGLE_TURN_TICKS - 220)
        return ServoHealth(
            servo_id=servo_id,
            mode=mode,
            raw_ticks=raw,
            angle_deg=raw * 360.0 / TICKS_PER_REV,
            voltage_v=volt,
            temperature_c=temp,
            near_wrap_edge=near_edge,
        )


class Sts3215LeaderSink(RobotCommandSink):
    """Drive a 6-DOF STS3215 leader arm (no gripper) slowly in sync with MuJoCo IK."""

    def __init__(self, mujoco_sink, leader_config: dict, bus: FeetechSts3215Bus | None = None,
                 dry_run: bool = False):
        self.mujoco_sink = mujoco_sink
        self.cfg = dict(leader_config or {})
        self.dry_run = bool(dry_run)

        self.servo_ids = tuple(int(x) for x in self.cfg.get("servo_ids", [1, 2, 3, 4, 5, 6]))
        if len(self.servo_ids) != 6:
            raise ValueError("leader_sts3215.servo_ids must list 6 entries for J1..J6")
        self.hold_servo_ids = tuple(
            int(x) for x in self.cfg.get("hold_servo_ids", []) if int(x) not in self.servo_ids
        )
        self.joint_signs = np.asarray(self.cfg.get("joint_signs", [1, 1, 1, 1, 1, 1]), dtype=float)
        self.gear_ratios = np.asarray(self.cfg.get("gear_ratios", [1, 1, 1, 1, 1, 1]), dtype=float)
        self.enabled_joints = np.asarray(
            self.cfg.get("enabled_joints", [True, True, True, True, True, True]), dtype=bool)
        if self.joint_signs.shape != (6,) or self.gear_ratios.shape != (6,) or self.enabled_joints.shape != (6,):
            raise ValueError("joint_signs, gear_ratios, and enabled_joints must each have 6 elements")

        # Strict speed, acceleration, torque, and excursion limits (no gripper ever driven).
        self.control_hz = float(np.clip(self.cfg.get("control_hz", 30.0), 5.0, 60.0))
        self.hw_speed_headroom = float(np.clip(self.cfg.get("hw_speed_headroom", 1.35), 1.0, 2.0))
        self.max_speed_deg_s = 28.0
        self.max_speed_ticks_s = 319
        self.hw_speed_ticks_s = 430
        self._set_speed_deg_s_unlocked(float(self.cfg.get("max_speed_deg_s", 28.0)))
        self.acceleration_reg = int(np.clip(self.cfg.get("acceleration_reg", 15), 1, 120))
        tq_cfg = self.cfg.get("torque_limit_permille", [650, 900, 750, 600, 500, 500])
        if isinstance(tq_cfg, (int, float, np.floating)):
            self.torque_limits_permille = np.full(6, int(np.clip(tq_cfg, 100, 1000)), dtype=int)
        else:
            tq_arr = np.asarray(tq_cfg, dtype=int)
            if tq_arr.shape != (6,):
                raise ValueError("torque_limit_permille must be a scalar or 6-element list")
            self.torque_limits_permille = np.clip(tq_arr, 100, 1000)
        self.hold_torque_permille = int(np.clip(self.cfg.get("hold_torque_permille", 500), 100, 1000))
        excursion_cfg = self.cfg.get("max_excursion_deg", [45.0, 40.0, 45.0, 45.0, 15.0, 60.0])
        if isinstance(excursion_cfg, (int, float, np.floating)):
            self.max_excursion_ticks = np.full(6, float(excursion_cfg) * TICKS_PER_DEG, dtype=float)
        else:
            arr = np.asarray(excursion_cfg, dtype=float)
            if arr.shape != (6,):
                raise ValueError("max_excursion_deg must be a scalar or 6-element list")
            self.max_excursion_ticks = np.clip(arr, 2.0, 160.0) * TICKS_PER_DEG

        self.raw_min_ticks = int(np.clip(self.cfg.get("raw_min_ticks", 120), 20, 1500))
        self.raw_max_ticks = int(np.clip(self.cfg.get("raw_max_ticks", 3975), 2595, 4075))
        self.release_torque_on_exit = bool(self.cfg.get("release_torque_on_exit", True))

        active_ids = tuple(sid for sid, en in zip(self.servo_ids, self.enabled_joints) if en)
        self.bus: FeetechSts3215Bus | None = None
        if not self.dry_run:
            self.bus = bus if bus is not None else FeetechSts3215Bus(
                port=str(self.cfg.get("port", "auto")),
                baudrate=int(self.cfg.get("baudrate", 1000000)),
                timeout_s=float(self.cfg.get("timeout_s", 0.04)),
                probe_ids=active_ids,
            )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed = False
        self.torque_armed = False
        self.health: dict[int, ServoHealth] = {}
        self._active_hold_ticks: dict[int, int] = {}

        initial_raw = self._read_all_positions_and_verify()
        self._initial_raw = initial_raw.copy()
        self._anchor_raw = initial_raw.copy()
        self._current_cmd_raw = initial_raw.copy()
        self._desired_raw = initial_raw.copy()
        sim_q, _ = self.mujoco_sink.telemetry_snapshot()
        self._sim_anchor_qpos = sim_q.copy()
        self._last_step_monotonic = time.monotonic()

        atexit.register(self._atexit_release)
        self._worker: threading.Thread | None = None
        if not getattr(self.mujoco_sink, "_headless", False):
            self._worker = threading.Thread(target=self._control_loop, name="sts3215_leader", daemon=True)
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

    def telemetry_snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        return self.mujoco_sink.telemetry_snapshot()

    def _set_speed_deg_s_unlocked(self, speed_deg_s: float) -> float:
        self.max_speed_deg_s = float(np.clip(speed_deg_s, 2.0, 90.0))
        self.max_speed_ticks_s = max(20, int(round(self.max_speed_deg_s * TICKS_PER_DEG)))
        self.hw_speed_ticks_s = max(
            self.max_speed_ticks_s,
            int(round(self.max_speed_ticks_s * self.hw_speed_headroom)),
        )
        return self.max_speed_deg_s

    def adjust_speed_deg_s(self, delta_deg_s: float) -> float:
        """Adjust live max joint velocity (+/- deg/s) while keeping safe bounds [5, 90] deg/s."""
        with self._lock:
            return self._set_speed_deg_s_unlocked(self.max_speed_deg_s + float(delta_deg_s))

    def leader_status_summary(self) -> str:
        """Short HUD status string for OpenCV window."""
        if self.dry_run:
            state = "DRY"
        elif self.torque_armed:
            state = f"ON({self.max_speed_deg_s:.0f}d/s,J2:{int(self.torque_limits_permille[1]) // 10}%)"
        else:
            state = "FREE(press h)"
        return f"3215:{state}"

    def _read_all_positions_and_verify(self) -> np.ndarray:
        """Verify every enabled STS3215 is online, in Mode 0, and within single-turn bounds."""
        if self.dry_run or self.bus is None:
            return np.full(6, 2048.0, dtype=float)
        positions = np.full(6, 2048.0, dtype=float)
        for idx, (sid, enabled) in enumerate(zip(self.servo_ids, self.enabled_joints)):
            if not enabled:
                continue
            if not self.bus.ping(sid):
                raise RuntimeError(
                    f"Khong ping duoc servo STS3215 ID {sid} (khop J{idx + 1}) tren {self.bus.port_name}"
                )
            info = self.bus.inspect_servo(sid)
            self.health[sid] = info
            if info.mode != 0:
                raise RuntimeError(
                    f"Servo ID {sid} (J{idx + 1}) dang o mode={info.mode} (khong phai Position Mode 0). "
                    "Tu choi cap luc de bao ve co khi!"
                )
            if not (MIN_SINGLE_TURN_TICKS <= info.raw_ticks <= MAX_SINGLE_TURN_TICKS):
                raise RuntimeError(
                    f"Servo ID {sid} (J{idx + 1}) co raw={info.raw_ticks} ngoai pham vi 0..4095."
                )
            # Keep torque OFF during IDLE startup so operator can position the leader arm freely.
            self.bus.write_reg(sid, REG_TORQUE_ENABLE, [0])
            positions[idx] = float(info.raw_ticks)
        self._active_hold_ticks.clear()
        for h_sid in self.hold_servo_ids:
            if not self.bus.ping(h_sid):
                continue
            h_info = self.bus.inspect_servo(h_sid)
            if h_info.mode == 0 and MIN_SINGLE_TURN_TICKS <= h_info.raw_ticks <= MAX_SINGLE_TURN_TICKS:
                self.health[h_sid] = h_info
                self.bus.write_reg(h_sid, REG_TORQUE_ENABLE, [0])
                self._active_hold_ticks[h_sid] = int(h_info.raw_ticks)
        return positions

    def _arm_servos_at_current_positions(self) -> np.ndarray:
        """Read fresh physical positions, pre-load soft limits + goal=present, then enable torque."""
        if self.dry_run or self.bus is None:
            self.torque_armed = True
            return self._current_cmd_raw.copy()
        fresh = self._current_cmd_raw.copy()
        spd = self.hw_speed_ticks_s
        acc = self.acceleration_reg
        for idx, (sid, enabled) in enumerate(zip(self.servo_ids, self.enabled_joints)):
            if not enabled:
                continue
            raw = self.bus.read_position_ticks(sid)
            if not (MIN_SINGLE_TURN_TICKS <= raw <= MAX_SINGLE_TURN_TICKS):
                raise RuntimeError(f"Servo ID {sid} raw={raw} ngoai 0..4095 khi arm")
            fresh[idx] = float(raw)
            tq = int(self.torque_limits_permille[idx])
            # Pre-load torque cap, acceleration, speed, and exact current position BEFORE torque=1!
            self.bus.write_reg(sid, REG_TORQUE_LIMIT, [tq & 0xFF, (tq >> 8) & 0xFF])
            self.bus.write_reg(sid, REG_ACCELERATION, [acc & 0xFF])
            self.bus.write_reg(sid, REG_GOAL_VELOCITY, [spd & 0xFF, (spd >> 8) & 0xFF])
            self.bus.write_reg(sid, REG_GOAL_POSITION, [raw & 0xFF, (raw >> 8) & 0xFF])
            self.bus.write_reg(sid, REG_TORQUE_ENABLE, [1])
        for h_sid in list(self._active_hold_ticks):
            h_raw = self.bus.read_position_ticks(h_sid)
            if MIN_SINGLE_TURN_TICKS <= h_raw <= MAX_SINGLE_TURN_TICKS:
                self._active_hold_ticks[h_sid] = int(h_raw)
                htq = int(self.hold_torque_permille)
                self.bus.write_reg(h_sid, REG_TORQUE_LIMIT, [htq & 0xFF, (htq >> 8) & 0xFF])
                self.bus.write_reg(h_sid, REG_ACCELERATION, [acc & 0xFF])
                self.bus.write_reg(h_sid, REG_GOAL_VELOCITY, [spd & 0xFF, (spd >> 8) & 0xFF])
                self.bus.write_reg(h_sid, REG_GOAL_POSITION, [h_raw & 0xFF, (h_raw >> 8) & 0xFF])
                self.bus.write_reg(h_sid, REG_TORQUE_ENABLE, [1])
        self.torque_armed = True
        return fresh

    def release_torque(self) -> None:
        """Immediately cut torque (Reg 40 = 0) on all enabled STS3215 servos."""
        with self._lock:
            self.torque_armed = False
            if self.dry_run or self.bus is None:
                return
            release_ids = [sid for sid, en in zip(self.servo_ids, self.enabled_joints) if en]
            release_ids.extend(self._active_hold_ticks.keys())
            for sid in release_ids:
                for _ in range(2):
                    try:
                        self.bus.write_reg(sid, REG_TORQUE_ENABLE, [0])
                        break
                    except Exception:
                        pass

    def toggle_torque(self) -> bool:
        """Emergency hotkey 't': toggle between limp (FREE) and held at current physical pose."""
        if self.torque_armed:
            self.release_torque()
            return False
        with self._lock:
            fresh = self._arm_servos_at_current_positions()
            self._initial_raw = fresh.copy()
            self._anchor_raw = fresh.copy()
            self._current_cmd_raw = fresh.copy()
            self._desired_raw = fresh.copy()
            sim_q, _ = self.mujoco_sink.telemetry_snapshot()
            self._sim_anchor_qpos = sim_q.copy()
            self._last_step_monotonic = time.monotonic()
            return True

    def reset_to_home(self) -> None:
        """Return MuJoCo to [0..0] Home and smoothly slew STS3215 back to its startup Home pose."""
        if hasattr(self.mujoco_sink, "reset_to_home"):
            self.mujoco_sink.reset_to_home()
        with self._lock:
            self._anchor_raw = self._initial_raw.copy()
            self._desired_raw = self._initial_raw.copy()
            self._sim_anchor_qpos = np.zeros(6, dtype=float)
            self._last_step_monotonic = time.monotonic()

    def robot_home_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Re-anchor relative mapping on Home ('h') or Clutch resume ('Space') with zero jump."""
        pos, quat = self.mujoco_sink.robot_home_pose()
        sim_q, _ = self.mujoco_sink.telemetry_snapshot()
        with self._lock:
            if not self.torque_armed:
                fresh = self._arm_servos_at_current_positions()
                self._initial_raw = fresh.copy()
                self._current_cmd_raw = fresh.copy()
            self._anchor_raw = self._current_cmd_raw.copy()
            self._desired_raw = self._current_cmd_raw.copy()
            self._sim_anchor_qpos = sim_q.copy()
            self._last_step_monotonic = time.monotonic()
        return pos, quat

    def _compute_bounded_desired_raw(self, sim_qpos: np.ndarray) -> np.ndarray:
        """Convert relative MuJoCo joint delta into bounded, non-wrapping STS3215 target ticks."""
        delta_rad = np.asarray(sim_qpos, dtype=float) - self._sim_anchor_qpos
        delta_ticks = delta_rad * self.joint_signs * self.gear_ratios * TICKS_PER_RAD
        candidate = self._anchor_raw + delta_ticks
        # 1. Clamp relative excursion around the physical startup pose.
        candidate = np.clip(
            candidate,
            self._initial_raw - self.max_excursion_ticks,
            self._initial_raw + self.max_excursion_ticks,
        )
        # 2. Clamp strictly inside single-turn bounds without modulo-4096 wrap!
        # Expand gently if the servo started slightly outside [raw_min_ticks, raw_max_ticks],
        # while always keeping >= 20 ticks from 0 and 4095.
        low = np.maximum(20.0, np.minimum(float(self.raw_min_ticks), self._initial_raw - 70.0))
        high = np.minimum(4075.0, np.maximum(float(self.raw_max_ticks), self._initial_raw + 70.0))
        return np.clip(candidate, low, high)

    def step_hardware(self, dt: float | None = None) -> np.ndarray:
        """Advance slew-rate-limited joint commands by one cycle and transmit SYNC_WRITE."""
        with self._lock:
            now = time.monotonic()
            if dt is None:
                dt = now - self._last_step_monotonic
            self._last_step_monotonic = now
            # Bound dt so a paused thread can never catch up with a large jump.
            dt_clamped = float(np.clip(dt, 1e-3, 0.08))
            sim_q, _ = self.mujoco_sink.telemetry_snapshot()
            self._desired_raw = self._compute_bounded_desired_raw(sim_q)
            if not self.torque_armed:
                return self._current_cmd_raw.copy()
            max_delta = float(self.max_speed_ticks_s) * dt_clamped
            step = np.clip(self._desired_raw - self._current_cmd_raw, -max_delta, max_delta)
            self._current_cmd_raw = self._current_cmd_raw + step
            if not self.dry_run and self.bus is not None:
                entries = [
                    (sid, int(round(raw)), self.hw_speed_ticks_s)
                    for sid, raw, enabled in zip(self.servo_ids, self._current_cmd_raw, self.enabled_joints)
                    if enabled
                ]
                self.bus.sync_write_pos_speed(entries)
            return self._current_cmd_raw.copy()

    def _control_loop(self) -> None:
        period = 1.0 / self.control_hz
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                self.step_hardware()
            except Exception:
                # On serial bus fault, disarm torque flag rather than crashing viewer thread.
                with self._lock:
                    self.torque_armed = False
            elapsed = time.monotonic() - started
            if elapsed < period:
                self._stop_event.wait(period - elapsed)

    def send(self, target: RobotTarget) -> None:
        """Forward Cartesian IK target (ignoring gripper on leader) to MuJoCo + STS3215."""
        # Leader arm has no gripper; pass neutral 0.0 gripper to keep visualization calm,
        # or pass target with gripper=0.0 while completely omitting any STS3215 gripper servo.
        arm_only_target = RobotTarget(
            position_m=target.position_m,
            quaternion_xyzw=target.quaternion_xyzw,
            gripper=0.0,
            timestamp=target.timestamp,
            hand_lost=target.hand_lost,
            wrist_pitch_delta=target.wrist_pitch_delta,
            wrist_roll_delta=target.wrist_roll_delta,
            gripper_close=0.0,
        )
        self.mujoco_sink.send(arm_only_target)
        if getattr(self.mujoco_sink, "_headless", False):
            self.step_hardware(1.0 / self.control_hz)

    def hold(self) -> None:
        self.mujoco_sink.hold()
        if getattr(self.mujoco_sink, "_headless", False):
            self.step_hardware(1.0 / self.control_hz)

    def _atexit_release(self) -> None:
        if not self._closed and self.release_torque_on_exit:
            try:
                self.release_torque()
            except Exception:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None
        if self.release_torque_on_exit:
            self.release_torque()
        if self.bus is not None:
            self.bus.close()
        self.mujoco_sink.close()
