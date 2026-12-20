#!/usr/bin/env python3
"""Scan Feetech STS3215 leader servos (IDs 1..12) and optionally test-jog one joint +/-5 deg slowly."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "src" / "arm_rgbd_teleop"))

from arm_rgbd_teleop.sts3215_leader_sink import (  # noqa: E402
    FeetechSts3215Bus,
    REG_ACCELERATION,
    REG_GOAL_POSITION,
    REG_GOAL_VELOCITY,
    REG_TORQUE_ENABLE,
    REG_TORQUE_LIMIT,
    TICKS_PER_DEG,
    candidate_serial_ports,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=str, default="auto",
                        help="Serial port (e.g. /dev/ttyACM0 or /dev/ttyUSB0; default: auto)")
    parser.add_argument("--baudrate", type=int, default=1000000)
    parser.add_argument("--max-id", type=int, default=12, help="Highest servo ID to scan (default: 12)")
    parser.add_argument("--jog-id", type=int, default=None,
                        help="Optional single servo ID to gently jog and return, then release torque")
    parser.add_argument("--jog-deg", type=float, default=5.0,
                        help="Small test jog angle in degrees (clamped to [-12, +12], default: 5.0)")
    parser.add_argument("--torque", type=int, default=850,
                        help="Torque limit permille (100..1000) during jog test (default: 850 for heavy shoulder joints)")
    args = parser.parse_args()

    ports = [args.port] if args.port != "auto" else candidate_serial_ports()
    if not ports:
        print("Khong tim thay cong USB-UART (/dev/ttyACM* hoac /dev/ttyUSB*).")
        print("-> Hay cam cap USB mach dieu khien STS3215 vao may roi chay lai lenh nay.")
        sys.exit(1)

    scan_ids = tuple(range(1, max(2, args.max_id) + 1))
    bus = FeetechSts3215Bus(port=args.port, baudrate=args.baudrate, probe_ids=scan_ids)
    try:
        print(f"Da ket noi cong: {bus.port_name} @ {args.baudrate} baud")
        print(f"{'ID':>3} | {'Mode':>4} | {'Raw':>5} | {'Deg':>7} | {'Volt':>6} | {'Temp':>4} | Note")
        print("-" * 64)
        found_ids: list[int] = []
        for sid in scan_ids:
            if not bus.ping(sid):
                continue
            found_ids.append(sid)
            info = bus.inspect_servo(sid)
            notes = []
            if info.mode != 0:
                notes.append("MODE!=0 (CAN CHUYEN VE MODE 0!)")
            if info.near_wrap_edge:
                notes.append("GAN BIEN 0/4095 (<220 hoac >3875)")
            note_str = ", ".join(notes) if notes else "OK"
            print(
                f"{sid:>3} | {info.mode:>4} | {info.raw_ticks:>5} | {info.angle_deg:>6.1f}d | "
                f"{info.voltage_v:>5.1f}V | {info.temperature_c:>3}C | {note_str}"
            )
        print("-" * 64)
        print(f"Tong cong tim thay {len(found_ids)} servo STS3215: IDs = {found_ids}")

        if args.jog_id is not None:
            sid = int(args.jog_id)
            if sid not in found_ids:
                raise RuntimeError(f"Servo ID {sid} khong phan hoi tren bus.")
            info = bus.inspect_servo(sid)
            if info.mode != 0:
                raise RuntimeError(f"Servo ID {sid} dang o mode={info.mode}, khong phai Position Mode 0.")
            jog_deg = max(-12.0, min(12.0, float(args.jog_deg)))
            step_ticks = int(round(jog_deg * TICKS_PER_DEG))
            target = max(120, min(3975, info.raw_ticks + step_ticks))
            speed_ticks = max(20, int(round(8.0 * TICKS_PER_DEG)))  # ~8 deg/s ultra-slow
            torque_permille = max(100, min(1000, int(args.torque)))
            print(
                f"[JOG TEST] ID {sid}: raw {info.raw_ticks} -> {target} "
                f"({jog_deg:+.1f} deg @ 8 deg/s, torque {torque_permille / 10:.0f}%)..."
            )
            try:
                bus.write_reg(sid, REG_TORQUE_LIMIT, [torque_permille & 0xFF, (torque_permille >> 8) & 0xFF])
                bus.write_reg(sid, REG_ACCELERATION, [6])
                bus.write_reg(sid, REG_GOAL_VELOCITY, [speed_ticks & 0xFF, (speed_ticks >> 8) & 0xFF])
                bus.write_reg(sid, REG_GOAL_POSITION, [info.raw_ticks & 0xFF, (info.raw_ticks >> 8) & 0xFF])
                bus.write_reg(sid, REG_TORQUE_ENABLE, [1])
                bus.write_reg(sid, REG_GOAL_POSITION, [target & 0xFF, (target >> 8) & 0xFF])
                time.sleep(1.2)
                mid_raw = bus.read_position_ticks(sid)
                print(f"  Vi tri dat duoc: {mid_raw} ticks ({(mid_raw - info.raw_ticks) / TICKS_PER_DEG:+.1f} deg)")
                bus.write_reg(sid, REG_GOAL_POSITION, [info.raw_ticks & 0xFF, (info.raw_ticks >> 8) & 0xFF])
                time.sleep(1.2)
                end_raw = bus.read_position_ticks(sid)
                print(f"  Da quay ve vi tri goc: {end_raw} ticks")
            finally:
                bus.write_reg(sid, REG_TORQUE_ENABLE, [0])
                print(f"  Da nha torque (FREE) cho ID {sid}.")
    finally:
        bus.close()


if __name__ == "__main__":
    main()
