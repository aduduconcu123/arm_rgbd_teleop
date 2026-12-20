#!/usr/bin/env python3
"""Read-only SocketCAN preflight check for Seeed reBot Arm B601-RS RobStride motors (IDs 1..7)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "src" / "arm_rgbd_teleop"))

from arm_rgbd_teleop.b601_rs_can_sink import (  # noqa: E402
    B601RsCanBus,
    DEFAULT_ARM_LIMITS_RAD,
    DEFAULT_ARM_MODELS,
    DEFAULT_GRIPPER_MODEL,
    STARTUP_SANITY_MARGIN_RAD,
    check_socketcan_interface,
    find_conflicting_rs_controllers,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", type=str, default="can0", help="SocketCAN channel (default: can0)")
    parser.add_argument(
        "--arm-ids",
        type=int,
        nargs=6,
        default=[1, 2, 3, 4, 5, 6],
        help="6 RobStride motor IDs for joint1..joint6 (default: 1 2 3 4 5 6)",
    )
    parser.add_argument(
        "--gripper-id",
        type=int,
        default=7,
        help="Gripper RobStride motor ID (default: 7; pass 0 to skip gripper)",
    )
    args = parser.parse_args()

    ok, msg = check_socketcan_interface(args.channel)
    if not ok:
        print(f"[CAN CHECK FAILED] {msg}")
        sys.exit(1)

    conflicts = find_conflicting_rs_controllers()
    if conflicts:
        print(
            f"[CAN CONFLICT] Phat hien reBotArmController dang chay (PID {conflicts}). "
            "Hay dung process do truoc khi dieu khien truc tiep!"
        )
        sys.exit(1)

    gripper_id = int(args.gripper_id) if int(args.gripper_id) > 0 else None
    arm_ids = tuple(int(x) for x in args.arm_ids)
    bus = B601RsCanBus(
        channel=args.channel,
        arm_ids=arm_ids,
        arm_models=DEFAULT_ARM_MODELS,
        gripper_id=gripper_id,
        gripper_model=DEFAULT_GRIPPER_MODEL,
    )
    try:
        print(f"Da ket noi SocketCAN: {args.channel} @ 1 Mbps | Kiem tra motor IDs = {list(bus.all_motor_ids)}")
        print(
            f"{'ID':>3} | {'Joint':<8} | {'Model':<6} | {'Rad':>8} | {'Deg':>8} | {'MOS T':>6} | {'Fault':>6} | Note"
        )
        print("-" * 78)
        all_ok = True
        for idx, mid in enumerate(bus.all_motor_ids):
            try:
                info = bus.inspect_motor(mid)
            except Exception as exc:
                all_ok = False
                jname = f"joint{idx + 1}" if idx < 6 else "gripper"
                mdl = DEFAULT_ARM_MODELS[idx] if idx < 6 else DEFAULT_GRIPPER_MODEL
                print(f"{mid:>3} | {jname:<8} | {mdl:<6} | {'--':>8} | {'--':>8} | {'--':>6} | {'ERR':>6} | {exc}")
                continue

            notes: list[str] = []
            if info.fault_mask != 0:
                all_ok = False
                notes.append(f"FAULT=0x{info.fault_mask:X}")
            if idx < 6:
                lo, hi = DEFAULT_ARM_LIMITS_RAD[idx]
                if not (lo - STARTUP_SANITY_MARGIN_RAD <= info.position_rad <= hi + STARTUP_SANITY_MARGIN_RAD):
                    all_ok = False
                    notes.append(f"NGOAI GIOI HAN [{lo:+.2f},{hi:+.2f}]")
            else:
                if not (-0.8 <= info.position_rad <= 5.8):
                    all_ok = False
                    notes.append("NGOAI GIOI HAN [-0.8,+5.8]")
            note_str = ", ".join(notes) if notes else "OK"
            print(
                f"{info.motor_id:>3} | {info.joint_name:<8} | {info.model:<6} | "
                f"{info.position_rad:>+8.3f} | {info.angle_deg:>+7.1f}d | "
                f"{info.temperature_c:>5.1f}C | 0x{info.fault_mask:04X} | {note_str}"
            )
        print("-" * 78)
        if not all_ok:
            print("[KET QUA] Co motor chua san sang hoac can kiem tra nguon 48V / diem Zero.")
            sys.exit(2)
        print("[KET QUA] Tat ca 7 motor B601-RS (IDs 1..7) phan hoi tot! San sang chay teleop.")
    finally:
        bus.close()


if __name__ == "__main__":
    main()
