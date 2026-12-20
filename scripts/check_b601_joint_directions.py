#!/usr/bin/env python3
"""Safe two-mode verification tool for Seeed reBot Arm B601-RS (IDs 1..7) joint signs & motion.

Modes:
  1) --read-only (DEFAULT):
     Disables torque on all 7 motors and streams live J1..J7 angles (rad & deg + delta from start).
     Move J2 up / J3 out / J7 open-close gently by hand to verify real hardware +/- signs!

  2) --nudge-joint <1..7> --deg <5..10>:
     Requires explicit Enter confirmation, then slowly nudges ONLY the chosen joint by at most
     +/-10 deg at 10..15 deg/s (with gravity feedforward hold), prints actual achieved angle,
     smoothly returns to start, and disables torque.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import yaml

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "src" / "arm_rgbd_teleop"))

from arm_rgbd_teleop.b601_rs_can_sink import (  # noqa: E402
    B601RsCanBus,
    DEFAULT_ARM_LIMITS_RAD,
    DEFAULT_ARM_MODELS,
    DEFAULT_GRIPPER_MODEL,
    ROBS_PARAM_MECH_POS,
    check_socketcan_interface,
    find_conflicting_rs_controllers,
)


def _read_optional_param_f32(mot, param_id: int) -> float | None:
    try:
        val = float(mot.robstride_get_param_f32(param_id, 300))
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _run_read_only(bus: B601RsCanBus, signs: np.ndarray, offsets: np.ndarray, hz: float = 5.0) -> None:
    bus.disable_all()
    time.sleep(0.1)
    start_pos = bus.read_mech_positions()
    print("=" * 84)
    print("CHE DO --read-only (DA TAT LUC / DISABLE TOAN BO 7 MOTOR)")
    print("Hay dung tay nang nhe J2 (vai) len, mo J3 (khuyu) ra, va mo/khep J7 (kep)")
    print("de kiem tra dau +/- thuc te cua tung khop. Nhan Ctrl+C de thoat.")
    print("=" * 84)
    print(f"Cac dau hien tai trong YAML (J1..J6): {[int(s) for s in signs]}")
    print("-" * 84)
    period = 1.0 / max(1.0, float(hz))
    try:
        while True:
            t0 = time.monotonic()
            cur = bus.read_mech_positions()
            parts: list[str] = []
            for idx, mid in enumerate(bus.arm_ids):
                m_rad = cur[mid]
                u_rad = (m_rad - offsets[idx]) * signs[idx]
                d_deg = math.degrees(m_rad - start_pos[mid])
                parts.append(
                    f"J{idx + 1}(ID{mid}): {m_rad:+.3f}rad ({math.degrees(m_rad):+6.1f}d, "
                    f"dM={d_deg:+5.1f}d, URDF={math.degrees(u_rad):+6.1f}d)"
                )
            if bus.gripper_id is not None:
                g_rad = cur[bus.gripper_id]
                dg_deg = math.degrees(g_rad - start_pos[bus.gripper_id])
                parts.append(
                    f"J7(ID{bus.gripper_id}): {g_rad:+.3f}rad ({math.degrees(g_rad):+6.1f}d, dM={dg_deg:+5.1f}d)"
                )
            print("\033[H\033[J" if sys.stdout.isatty() else "", end="")
            print("B601-RS LIVE READ-ONLY (TORQUE OFF) — Ctrl+C de dung:")
            for line in parts:
                print("  " + line)
            print("\nGoi y kiem tra:")
            print("  * Nang vai J2 len: neu dM > 0 -> joint_signs[1] = +1; neu dM < 0 -> doi thanh -1")
            print("  * Mo khuyu J3 len: neu dM > 0 -> joint_signs[2] = +1; neu dM < 0 -> doi thanh -1")
            print("  * J7 mo het co thuong ~ +5.0 rad (+286 deg), khep kin ~ 0.0 rad (0 deg)")
            elapsed = time.monotonic() - t0
            if elapsed < period:
                time.sleep(period - elapsed)
    except KeyboardInterrupt:
        print("\nDa dung che do --read-only (motors van dang DISABLE).")


_GRAVITY_MODEL_CACHE: dict[str, tuple] = {}


def _compute_gravity_ff(model_path: str, urdf_q: np.ndarray, signs: np.ndarray, limit_nm: np.ndarray) -> np.ndarray:
    try:
        import mujoco

        key = str(Path(model_path).expanduser())
        cached = _GRAVITY_MODEL_CACHE.get(key)
        if cached is None:
            model = mujoco.MjModel.from_xml_path(key)
            data = mujoco.MjData(model)
            _GRAVITY_MODEL_CACHE[key] = (model, data)
        else:
            model, data = cached
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        data.qacc[:] = 0.0
        data.qpos[:6] = urdf_q
        mujoco.mj_forward(model, data)
        tau_motor = data.qfrc_bias[:6].copy() * signs
        return np.clip(tau_motor, -limit_nm, limit_nm)
    except Exception:
        return np.zeros(6, dtype=float)


def _run_nudge_joint(
    bus: B601RsCanBus,
    rs_cfg: dict,
    model_path: str,
    joint_id: int,
    deg: float,
    speed_deg_s: float,
) -> None:
    if joint_id not in bus.all_motor_ids:
        raise RuntimeError(f"Khong co motor ID {joint_id} trong danh sach {list(bus.all_motor_ids)}")
    if abs(deg) < 0.5:
        raise RuntimeError("Goc --deg phai khac 0 (toi thieu 0.5 deg, toi da 10.0 deg).")
    clamped_deg = float(np.clip(deg, -10.0, 10.0))
    if abs(clamped_deg - deg) > 1e-6:
        print(f"[AN TOAN] Da kep --deg tu {deg:+.1f} deg ve {clamped_deg:+.1f} deg (gioi han +/-10 deg).")
    clamped_speed = float(np.clip(speed_deg_s, 5.0, 15.0))
    if abs(clamped_speed - speed_deg_s) > 1e-6:
        print(f"[AN TOAN] Da kep --speed-deg-s ve {clamped_speed:.1f} deg/s (gioi han 5..15 deg/s).")

    signs = np.asarray(rs_cfg.get("joint_signs", [1, 1, 1, 1, 1, 1]), dtype=float)
    offsets = np.asarray(rs_cfg.get("joint_offsets_rad", [0.0] * 6), dtype=float)
    mit_kp = np.asarray(rs_cfg.get("mit_kp", [80.0, 150.0, 150.0, 50.0, 50.0, 50.0]), dtype=float)
    mit_kd = np.asarray(rs_cfg.get("mit_kd", [5.0, 10.0, 10.0, 5.0, 4.0, 4.0]), dtype=float)
    g_lim = np.asarray(rs_cfg.get("gravity_torque_limit_nm", [10.0, 24.0, 18.0, 6.0, 4.0, 2.0]), dtype=float)
    grip_kp = float(rs_cfg.get("gripper_mit_kp", 20.0))
    grip_kd = float(rs_cfg.get("gripper_mit_kd", 2.0))
    limits_arr = np.asarray(rs_cfg.get("joint_limits_rad", list(DEFAULT_ARM_LIMITS_RAD)), dtype=float)

    bus.disable_all()
    time.sleep(0.1)
    q_map = bus.read_mech_positions()
    motor_q0 = np.array([q_map[mid] for mid in bus.arm_ids], dtype=float)
    urdf_q0 = (motor_q0 - offsets) * signs
    grip_q0 = float(q_map[bus.gripper_id]) if bus.gripper_id is not None else 0.0

    is_gripper = bus.gripper_id is not None and joint_id == bus.gripper_id
    delta_rad = math.radians(clamped_deg)

    if not is_gripper:
        j_idx = bus.arm_ids.index(joint_id)
        target_urdf = urdf_q0.copy()
        target_urdf[j_idx] = urdf_q0[j_idx] + delta_rad
        lo, hi = float(limits_arr[j_idx, 0]), float(limits_arr[j_idx, 1])
        if target_urdf[j_idx] < lo - 0.02 or target_urdf[j_idx] > hi + 0.02:
            raise RuntimeError(
                f"TU CHOI NHICH: J{j_idx + 1} (ID {joint_id}) dang o {math.degrees(urdf_q0[j_idx]):+.1f} deg, "
                f"nhich {clamped_deg:+.1f} deg se vuot gioi han an toan "
                f"[{math.degrees(lo):+.1f}, {math.degrees(hi):+.1f}] deg (nguy co ep vao cu co khi)!"
            )
        target_motor = target_urdf * signs + offsets
        target_grip = grip_q0
        tau_ff = _compute_gravity_ff(model_path, np.clip(urdf_q0, limits_arr[:, 0], limits_arr[:, 1]), signs, g_lim)
    else:
        j_idx = -1
        target_motor = motor_q0.copy()
        target_grip = float(np.clip(grip_q0 + delta_rad, 0.0, 5.0))
        tau_ff = _compute_gravity_ff(model_path, np.clip(urdf_q0, limits_arr[:, 0], limits_arr[:, 1]), signs, g_lim)

    mot = bus._motors[joint_id]
    vbus = _read_optional_param_f32(mot, 0x701C)
    lim_tq = _read_optional_param_f32(mot, 0x700B)
    lim_cur = _read_optional_param_f32(mot, 0x7018)
    print("=" * 78)
    print(f"XAC NHAN NHICH THU 1 KHOP DUY NHAT: ID {joint_id} ({bus._joint_names[joint_id]}, {bus._models[joint_id]})")
    print(f"  Dien ap VBUS={vbus:.1f}V | lim_tq={lim_tq} Nm | lim_cur={lim_cur} A" if vbus else "  (khong doc duoc VBUS)")
    if not is_gripper:
        print(
            f"  Goc motor hien tai: {motor_q0[j_idx]:+.3f} rad ({math.degrees(motor_q0[j_idx]):+.1f} deg) "
            f"-> dich: {target_motor[j_idx]:+.3f} rad ({math.degrees(target_motor[j_idx]):+.1f} deg)"
        )
        print(
            f"  Sign YAML={int(signs[j_idx]):+d} | kp={mit_kp[j_idx]:.1f} | kd={mit_kd[j_idx]:.1f} | "
            f"tau_ff={tau_ff[j_idx]:+.2f} Nm | toc do={clamped_speed:.1f} deg/s"
        )
    else:
        print(
            f"  Goc gripper hien tai: {grip_q0:+.3f} rad ({math.degrees(grip_q0):+.1f} deg) "
            f"-> dich: {target_grip:+.3f} rad ({math.degrees(target_grip):+.1f} deg) | toc do={clamped_speed:.1f} deg/s"
        )
    print("  Luu y: Giu tay san sang nut dung khan cap (E-Stop) va dam bao xung quanh thong thoang.")
    print("=" * 78)
    reply = input("Nhan Enter de bat dau nhich thu (hoac go 'n' / Ctrl+C de huy): ").strip().lower()
    if reply not in ("", "y", "yes"):
        print("Da huy lenh nhich thu (chua cap luc).")
        return

    hz = 100.0
    dt = 1.0 / hz
    step_rad_s = math.radians(clamped_speed)
    ramp_s = max(0.4, abs(delta_rad) / max(step_rad_s, 1e-3))
    n_ramp = max(10, int(round(ramp_s * hz)))
    enabled_mask = np.ones(6, dtype=bool)

    try:
        bus.enter_mit_and_enable(
            arm_pos=motor_q0,
            arm_kp=mit_kp,
            arm_kd=mit_kd,
            arm_tau=tau_ff,
            gripper_pos=grip_q0 if bus.gripper_id is not None else None,
            gripper_kp=grip_kp,
            gripper_kd=grip_kd,
        )
        # 1. Smoothly ramp forward to target
        for k in range(1, n_ramp + 1):
            frac = k / float(n_ramp)
            cmd_arm = motor_q0 + frac * (target_motor - motor_q0)
            cmd_grip = grip_q0 + frac * (target_grip - grip_q0)
            cmd_urdf = (cmd_arm - offsets) * signs
            ff = _compute_gravity_ff(model_path, np.clip(cmd_urdf, limits_arr[:, 0], limits_arr[:, 1]), signs, g_lim)
            bus.send_mit_cycle(cmd_arm, mit_kp, mit_kd, ff, enabled_mask, cmd_grip if bus.gripper_id else None, grip_kp, grip_kd)
            time.sleep(dt)
        # Hold briefly and read actual achieved mechanical angle (0x7019), live current iqf (0x701A), and fault
        for _ in range(30):
            bus.send_mit_cycle(target_motor, mit_kp, mit_kd, ff, enabled_mask, target_grip if bus.gripper_id else None, grip_kp, grip_kd)
            time.sleep(dt)
        mid_rad = float(mot.robstride_get_param_f32(ROBS_PARAM_MECH_POS))
        iqf_a = _read_optional_param_f32(mot, 0x701A)
        fault_after = None
        if hasattr(mot, "robstride_get_fault_report"):
            try:
                fault_after = mot.robstride_get_fault_report()
            except Exception:
                fault_after = None
        start_rad = grip_q0 if is_gripper else float(motor_q0[j_idx])
        goal_rad = target_grip if is_gripper else float(target_motor[j_idx])
        actual_delta_deg = math.degrees(mid_rad - start_rad)
        cmd_delta_deg = math.degrees(goal_rad - start_rad)
        iqf_str = f"{iqf_a:+.2f}A" if iqf_a is not None else "--"
        print(
            f"[KET QUA TAI DICH] ID {joint_id}: dat {mid_rad:+.3f} rad ({math.degrees(mid_rad):+.1f} deg) | "
            f"thuc te dM={actual_delta_deg:+.2f} deg vs lenh={cmd_delta_deg:+.2f} deg | "
            f"iqf={iqf_str} | lim_cur={lim_cur}A | fault={fault_after}"
        )
        if abs(actual_delta_deg) < 0.35 * abs(cmd_delta_deg):
            print(
                "  [CANH BAO] Khop di chuyen qua it (<35% lenh)! Kiem tra: "
                "(1) iqf co dang bi chan o muc lim_cur (vd 3.6A) khong, "
                "(2) co dang ep vao cu co khi 0 deg do nguoc sign khong, "
                "(3) fault_after co khac (0, 0) khong."
            )

        # 2. Smoothly ramp back to original pose before disabling
        for k in range(1, n_ramp + 1):
            frac = 1.0 - (k / float(n_ramp))
            cmd_arm = motor_q0 + frac * (target_motor - motor_q0)
            cmd_grip = grip_q0 + frac * (target_grip - grip_q0)
            cmd_urdf = (cmd_arm - offsets) * signs
            ff = _compute_gravity_ff(model_path, np.clip(cmd_urdf, limits_arr[:, 0], limits_arr[:, 1]), signs, g_lim)
            bus.send_mit_cycle(cmd_arm, mit_kp, mit_kd, ff, enabled_mask, cmd_grip if bus.gripper_id else None, grip_kp, grip_kd)
            time.sleep(dt)
        end_rad = float(mot.robstride_get_param_f32(ROBS_PARAM_MECH_POS))
        print(f"[DA QUAY VE GOC BAN DAU] ID {joint_id}: {end_rad:+.3f} rad ({math.degrees(end_rad):+.1f} deg)")
    finally:
        bus.disable_all()
        print("Da tat luc (DISABLE) toan bo 7 motor an toan.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=WORKSPACE / "config" / "hand_teleop.yaml",
        help="B601-RS YAML config path",
    )
    parser.add_argument("--channel", type=str, default=None, help="Override SocketCAN channel (default from YAML)")
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Disable all motors and print live J1..J7 rad/deg continuously (default when --nudge-joint is omitted)",
    )
    parser.add_argument(
        "--nudge-joint",
        type=int,
        default=None,
        choices=[1, 2, 3, 4, 5, 6, 7],
        help="Safely nudge a single motor ID (1..7) after Enter confirmation",
    )
    parser.add_argument(
        "--deg",
        type=float,
        default=5.0,
        help="Nudge delta in degrees (clamped to [-10, +10], default: +5.0)",
    )
    parser.add_argument(
        "--speed-deg-s",
        type=float,
        default=12.0,
        help="Nudge speed in deg/s (clamped to [5, 15], default: 12.0)",
    )
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    rs_cfg = dict(cfg.get("b601_rs", {}))
    channel = args.channel or str(rs_cfg.get("channel", "can0"))

    ok, msg = check_socketcan_interface(channel)
    if not ok:
        print(f"[CAN CHECK FAILED] {msg}")
        sys.exit(1)
    conflicts = find_conflicting_rs_controllers()
    if conflicts:
        print(f"[CAN CONFLICT] Phat hien reBotArmController dang chay (PID {conflicts}). Hay tat truoc!")
        sys.exit(1)

    arm_ids = tuple(int(x) for x in rs_cfg.get("arm_motor_ids", [1, 2, 3, 4, 5, 6]))
    arm_models = tuple(str(m) for m in rs_cfg.get("arm_motor_models", list(DEFAULT_ARM_MODELS)))
    grip_id = int(rs_cfg.get("gripper_motor_id", 7)) if rs_cfg.get("enable_gripper", True) else None
    grip_model = str(rs_cfg.get("gripper_motor_model", DEFAULT_GRIPPER_MODEL))

    bus = B601RsCanBus(
        channel=channel,
        arm_ids=arm_ids,
        arm_models=arm_models,
        gripper_id=grip_id,
        gripper_model=grip_model,
        feedback_id=int(rs_cfg.get("feedback_id", 0xFD)),
        can_timeout_ms=0,
    )
    try:
        if args.nudge_joint is not None and not args.read_only:
            model_path = str(cfg.get("mujoco", {}).get("model_path", ""))
            _run_nudge_joint(bus, rs_cfg, model_path, int(args.nudge_joint), float(args.deg), float(args.speed_deg_s))
        else:
            signs = np.asarray(rs_cfg.get("joint_signs", [1, 1, 1, 1, 1, 1]), dtype=float)
            offsets = np.asarray(rs_cfg.get("joint_offsets_rad", [0.0] * 6), dtype=float)
            _run_read_only(bus, signs, offsets)
    finally:
        bus.close()


if __name__ == "__main__":
    main()
