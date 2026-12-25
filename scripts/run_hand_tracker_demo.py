#!/usr/bin/env python3
"""Four-panel live D435 hand tracker with CSV measurements and keyboard control."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "src" / "arm_rgbd_teleop"))

from arm_rgbd_teleop.camera_depth import CameraIntrinsics, RealSenseDepthCamera
from arm_rgbd_teleop.hand_rgbd_tracker import HandRGBDTracker, HandObservation
from arm_rgbd_teleop.teleop_mapper import TeleopMapper

HAND_CONNECTIONS = ((0, 1), (1, 2), (2, 3), (3, 4),
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12),
                    (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))


def label(image: np.ndarray, message: str, x: int, y: int,
          color: tuple[int, int, int] = (255, 255, 255), scale: float = 0.55) -> None:
    """Draw readable text on either image or dark metrics background."""
    cv2.putText(image, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def transform_aligned_frames(color: np.ndarray, raw: np.ndarray, filtered: np.ndarray,
                             intr: CameraIntrinsics, camera_config: dict
                             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, CameraIntrinsics]:
    """Flip RGB and both aligned depth maps together, preserving pixel intrinsics."""
    horizontal = bool(camera_config.get("flip_horizontal", False))
    vertical = bool(camera_config.get("flip_vertical", False))
    if not (horizontal or vertical):
        return color, raw, filtered, intr
    flip_code = -1 if horizontal and vertical else (1 if horizontal else 0)
    h, w = raw.shape
    flipped_intr = CameraIntrinsics(intr.fx, intr.fy,
                                    w - 1 - intr.ppx if horizontal else intr.ppx,
                                    h - 1 - intr.ppy if vertical else intr.ppy)
    return (cv2.flip(color, flip_code), cv2.flip(raw, flip_code),
            cv2.flip(filtered, flip_code), flipped_intr)


def draw_rgb(color: np.ndarray, obs: HandObservation, intr: CameraIntrinsics,
             axis_length_px: int = 55, show_debug: bool = False) -> np.ndarray:
    """Draw the palm center and projected finger, thumb, and palm axes."""
    panel = color.copy()
    if show_debug:
        if obs.palm_core_roi is not None:
            x0, y0, core = obs.palm_core_roi
            region = panel[y0:y0 + core.shape[0], x0:x0 + core.shape[1]]
            pixels = core > 0
            region[pixels] = (0.55 * region[pixels] +
                              0.45 * np.array([0, 255, 0], dtype=np.float32)).astype(np.uint8)
        if obs.roi_box is not None:
            x0, y0, x1, y1 = obs.roi_box
            roi_color = ((0, 255, 255) if obs.tracking_mode == "TRACK" else
                         (0, 0, 255) if obs.tracking_mode == "SEARCH" else (0, 165, 255))
            cv2.rectangle(panel, (x0, y0), (x1 - 1, y1 - 1), roi_color, 2)
        if obs.landmarks_uv is not None and obs.landmarks_uv.shape == (21, 2):
            points = np.rint(obs.landmarks_uv).astype(np.int32)
            for first, second in HAND_CONNECTIONS:
                cv2.line(panel, tuple(points[first]), tuple(points[second]), (255, 255, 0), 1)
            for point in points:
                cv2.circle(panel, tuple(point), 2, (255, 0, 255), -1)
    if obs.center_uv is not None:
        cv2.circle(panel, obs.center_uv, int(obs.palm_radius_px), (255, 255, 255), 2)
        cv2.circle(panel, obs.center_uv, 4, (0, 0, 255), -1)
    if obs.anchor_uv is not None:
        anchor = (int(round(obs.anchor_uv[0])), int(round(obs.anchor_uv[1])))
        cv2.circle(panel, anchor, 12, (255, 0, 0), 1, cv2.LINE_AA)
    if obs.position_m is not None and obs.quaternion_xyzw is not None:
        rot = Rotation.from_quat(obs.quaternion_xyzw).as_matrix()
        origin = obs.position_m
        for axis, (color_bgr, name) in enumerate(zip(
                ((0, 0, 255), (0, 255, 0), (255, 0, 0)),
                ("4-Fingers", "Thumb", "Palm-Out"))):
            endpoint = origin + 0.05 * rot[:, axis]
            if endpoint[2] > 0:
                u = int(round(intr.fx * endpoint[0] / endpoint[2] + intr.ppx))
                v = int(round(intr.fy * endpoint[1] / endpoint[2] + intr.ppy))
                direction = np.array([u - (intr.fx * origin[0] / origin[2] + intr.ppx),
                                      v - (intr.fy * origin[1] / origin[2] + intr.ppy)])
                length = np.linalg.norm(direction)
                if length >= 3.:
                    tip = tuple(np.rint(np.asarray(obs.center_uv) + direction / length * axis_length_px).astype(int))
                    cv2.line(panel, obs.center_uv, tip, color_bgr, 3)
                    label(panel, name, tip[0] + 5, tip[1] - 5, color_bgr, 0.65)
                else:
                    # An axis pointing at the camera has almost no 2D projection.
                    cv2.circle(panel, obs.center_uv, 10 + 4 * axis, color_bgr, 2)
                    label(panel, name, obs.center_uv[0] + 15, obs.center_uv[1] + 15 + 18 * axis,
                          color_bgr, 0.65)
    if (obs.claw_thumb_tip_uv is not None and obs.claw_four_tips_uv is not None
            and obs.tracking_mode != "DEPTH_RESCUE" and obs.sphere_ratio is None):
        open_ratio = (
            float(np.clip(obs.gripper, 0.0, 1.0))
            if obs.gripper is not None
            else (1.0 - float(np.clip(obs.gripper_close, 0.0, 1.0)) if obs.gripper_close is not None else 1.0)
        )
        pt_t = (int(round(obs.claw_thumb_tip_uv[0])), int(round(obs.claw_thumb_tip_uv[1])))
        pt_4f = (int(round(obs.claw_four_tips_uv[0])), int(round(obs.claw_four_tips_uv[1])))
        mid_uv = ((pt_t[0] + pt_4f[0]) // 2, (pt_t[1] + pt_4f[1]) // 2)
        if obs.thumb_occluded:
            occ_bgr = (0, 255, 255)
            # Draw dashed yellow connector when thumb is occluded and 4-finger backup drives grip.
            dist_px = max(1, int(round(np.hypot(pt_4f[0] - pt_t[0], pt_4f[1] - pt_t[1]))))
            n_seg = max(4, dist_px // 10)
            for s in range(0, n_seg, 2):
                a = s / n_seg
                b = min(1.0, (s + 1) / n_seg)
                p1 = (int(round(pt_t[0] + a * (pt_4f[0] - pt_t[0]))),
                      int(round(pt_t[1] + a * (pt_4f[1] - pt_t[1]))))
                p2 = (int(round(pt_t[0] + b * (pt_4f[0] - pt_t[0]))),
                      int(round(pt_t[1] + b * (pt_4f[1] - pt_t[1]))))
                cv2.line(panel, p1, p2, occ_bgr, 2, cv2.LINE_AA)
            cv2.circle(panel, pt_t, 5, occ_bgr, 1, cv2.LINE_AA)
            cv2.circle(panel, pt_4f, 6, occ_bgr, -1, cv2.LINE_AA)
            label(panel, f"THUMB_OCC Open:{open_ratio:.2f}",
                  max(8, mid_uv[0] - 58), max(22, mid_uv[1] - 10), occ_bgr, 0.48)
        else:
            claw_bgr = (
                0,
                int(round(50 + 185 * open_ratio)),
                int(round(255 * (1.0 - open_ratio) + 40 * open_ratio)),
            )
            cv2.line(panel, pt_t, pt_4f, claw_bgr, 3, cv2.LINE_AA)
            cv2.circle(panel, pt_t, 5, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(panel, pt_4f, 5, (0, 0, 255), -1, cv2.LINE_AA)
            claw_val = f"{obs.claw_ratio:.2f}" if obs.claw_ratio is not None else "--"
            label(panel, f"Claw:{claw_val} Open:{open_ratio:.2f}",
                  max(8, mid_uv[0] - 52), max(22, mid_uv[1] - 10), claw_bgr, 0.48)
    elif obs.sphere_ratio is not None and obs.sphere_center_uv is not None and obs.sphere_radius_px is not None:
        open_ratio = (
            float(np.clip(obs.gripper, 0.0, 1.0))
            if obs.gripper is not None
            else (1.0 - float(np.clip(obs.gripper_close, 0.0, 1.0)) if obs.gripper_close is not None else 1.0)
        )
        # Smooth color transition: green (open=1.0) -> orange -> red (closed=0.0)
        sphere_bgr = (
            0,
            int(round(50 + 185 * open_ratio)),
            int(round(255 * (1.0 - open_ratio) + 40 * open_ratio)),
        )
        sc = (int(round(obs.sphere_center_uv[0])), int(round(obs.sphere_center_uv[1])))
        sr = max(8, int(round(obs.sphere_radius_px)))
        cv2.circle(panel, sc, sr, sphere_bgr, 2, cv2.LINE_AA)
        cv2.circle(panel, sc, 4, sphere_bgr, -1, cv2.LINE_AA)
        if obs.tracking_mode == "DEPTH_RESCUE":
            rescue_bgr = (255, 240, 100)
            cv2.circle(panel, sc, sr + 3, rescue_bgr, 1, cv2.LINE_AA)
            label(panel, f"RESCUE R:{obs.sphere_ratio * 100:.1f}cm Open:{open_ratio:.2f}",
                  max(8, sc[0] - 68), max(22, sc[1] - sr - 8), rescue_bgr, 0.48)
        else:
            label(panel, f"S:{obs.sphere_ratio:.2f} Open:{open_ratio:.2f}",
                  max(8, sc[0] - 48), max(22, sc[1] - sr - 8), sphere_bgr, 0.48)
    elif obs.jaw_thumb_uv is not None and obs.jaw_fingers_uv is not None:
        pt_t = (int(round(obs.jaw_thumb_uv[0])), int(round(obs.jaw_thumb_uv[1])))
        pt_4f = (int(round(obs.jaw_fingers_uv[0])), int(round(obs.jaw_fingers_uv[1])))
        cv2.line(panel, pt_t, pt_4f, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(panel, pt_t, 5, (0, 255, 0), -1, cv2.LINE_AA)
        label(panel, "T", pt_t[0] + 7, pt_t[1] - 6, (0, 255, 0), 0.55)
        cv2.circle(panel, pt_4f, 5, (0, 0, 255), -1, cv2.LINE_AA)
        label(panel, "4F", pt_4f[0] + 7, pt_4f[1] - 6, (0, 0, 255), 0.55)
    label(panel, "RGB | Red 4-Fingers  Green Thumb  Blue Palm-Out", 10, 24)
    return panel


def draw_depth(depth: np.ndarray, low: float, high: float) -> np.ndarray:
    """Show filtered depth with pixels outside the working range marked gray."""
    if depth.shape != (360, 640):
        depth = cv2.resize(depth, (640, 360), interpolation=cv2.INTER_NEAREST)
    valid = np.isfinite(depth) & (depth >= low) & (depth <= high)
    norm = np.clip((depth - low) / (high - low), 0, 1)
    panel = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_JET)
    panel[~valid] = (45, 45, 45)
    label(panel, f"Depth {low:.2f}-{high:.2f} m | gray = outside range", 10, 24)
    return panel


def draw_metrics(obs: HandObservation, mapper: TeleopMapper, fps: float) -> np.ndarray:
    """Render histogram, threshold markers, measures and target pose."""
    panel = np.full((480, 640, 3), (30, 30, 30), np.uint8)
    status = "HAND LOST" if mapper.hand_lost else "HAND OK"
    if mapper.state.value == "HOMING":
        status += f"  Home {len(mapper.samples)}/{mapper.mapper['homing_frames']}"
    label(panel, f"State: {mapper.state.value}  {status}", 15, 30,
          (0, 0, 255) if mapper.hand_lost else (255, 255, 255))
    label(panel, f"Mode: {obs.orientation_mode}", 15, 60)
    label(panel, f"MP: {'OK' if obs.mp_ok else 'LOST'}  Gripper: {mapper.gripper.state}  FPS: {fps:.1f}",
          15, 90, (255, 255, 255) if obs.mp_ok else (0, 165, 255))
    label(panel, f"Area: {obs.area_px} px   Solidity: {obs.solidity:.3f}", 15, 120)
    label(panel, f"Defects: {obs.defect_count}   Circularity: {obs.circularity:.3f}", 15, 150)
    if obs.quaternion_xyzw is not None:
        hand_rpy = Rotation.from_quat(obs.quaternion_xyzw).as_euler("xyz", degrees=True)
        label(panel, f"Hand RPY deg: {hand_rpy[0]:+.1f} {hand_rpy[1]:+.1f} {hand_rpy[2]:+.1f}", 15, 180)
    if mapper.last_target is not None:
        target = mapper.last_target
        xyz = target.position_m
        rpy = Rotation.from_quat(target.quaternion_xyzw).as_euler("xyz", degrees=True)
        label(panel, f"Target XYZ m: {xyz[0]:+.3f} {xyz[1]:+.3f} {xyz[2]:+.3f}", 15, 205)
        label(panel, f"Target RPY deg: {rpy[0]:+.1f} {rpy[1]:+.1f} {rpy[2]:+.1f}", 15, 230)
    if obs.histogram is not None and obs.histogram_edges is not None:
        hist = obs.histogram
        left, right, top, bottom = 40, 610, 275, 390
        cv2.rectangle(panel, (left, top), (right, bottom), (90, 90, 90), 1)
        maximum = max(1, int(hist.max()))
        for i, value in enumerate(hist):
            x0 = left + int(i * (right - left) / len(hist))
            x1 = left + int((i + 1) * (right - left) / len(hist))
            height = int(value / maximum * (bottom - top - 5))
            cv2.rectangle(panel, (x0, bottom - height), (max(x0 + 1, x1 - 1), bottom), (200, 170, 50), -1)
        if obs.depth_cut_m is not None:
            z0, z1 = obs.histogram_edges[0], obs.histogram_edges[-1]
            for depth_cut in obs.depth_cut_m:
                x = left + int((depth_cut - z0) / (z1 - z0) * (right - left))
                cv2.line(panel, (x, top), (x, bottom), (0, 0, 255), 2)
        label(panel, f"Depth histogram {obs.histogram_edges[0]:.2f}-{obs.histogram_edges[-1]:.2f} m", 40, 265)
    label(panel, "h Home  Space Clutch  r Reset  f Filter  m Mode", 15, 430, scale=0.48)
    label(panel, "l CSV log  q/Esc Quit", 15, 458, scale=0.48)
    return panel


CSV_FIELDS = ["timestamp", "frame_id", "raw_hole_ratio", "filtered_hole_ratio",
              "hand_x_m", "hand_y_m", "hand_z_m",
              "hand_qx", "hand_qy", "hand_qz", "hand_qw",
              "raw_target_x_m", "raw_target_y_m", "raw_target_z_m",
              "filtered_target_x_m", "filtered_target_y_m", "filtered_target_z_m",
              "target_qx", "target_qy", "target_qz", "target_qw",
              "wrist_pitch_delta_rad", "wrist_roll_delta_rad", "gripper_close",
              "solidity", "defect_count", "gripper_state",
              "state", "tracking_mode", "mp_ok", "hand_lost",
              "segmentation_ms", "geometry_ms", "orientation_ms", "total_ms"]


def log_row(writer: csv.DictWriter, timestamp: float, raw: np.ndarray, filtered: np.ndarray,
            obs: HandObservation, mapper: TeleopMapper, total_ms: float,
            frame_id: int | None = None, sink=None) -> None:
    """Write hand, target, and optional MuJoCo joint telemetry in one row."""
    p = obs.position_m if obs.position_m is not None else (None, None, None)
    hand_q = obs.quaternion_xyzw if obs.quaternion_xyzw is not None else (None,) * 4
    raw_target = (mapper.last_raw_target_position_m if mapper.last_raw_target_position_m is not None
                  else (None, None, None))
    target = mapper.last_target
    q = target.position_m if target is not None else (None, None, None)
    target_q = target.quaternion_xyzw if target is not None else (None,) * 4
    timings = obs.timings_ms or {}
    row = dict(zip(CSV_FIELDS, [timestamp, frame_id, float(np.mean(raw == 0)),
                                float(np.mean(filtered == 0)), *p, *hand_q, *raw_target, *q,
                                *target_q,
                                target.wrist_pitch_delta if target is not None else None,
                                target.wrist_roll_delta if target is not None else None,
                                target.gripper_close if target is not None else obs.gripper_close,
                                obs.solidity, obs.defect_count, mapper.gripper.state,
                                mapper.state.value, obs.tracking_mode, int(obs.mp_ok),
                                int(mapper.hand_lost), timings.get("segmentation"),
                                timings.get("geometry"), timings.get("orientation"), total_ms]))
    if sink is not None and hasattr(sink, "telemetry_snapshot"):
        qpos, ctrl = sink.telemetry_snapshot()
        for index, value in enumerate(qpos):
            row[f"arm_qpos_{index}"] = float(value)
        for index, value in enumerate(getattr(sink, "last_arm_goal", ())):
            row[f"arm_goal_{index}"] = float(value)
        for index, value in enumerate(ctrl):
            row[f"ctrl_{index}"] = float(value)
    writer.writerow(row)


def telemetry_fields(sink) -> list[str]:
    """Append stable MuJoCo fields while retaining CSV compatibility without MuJoCo."""
    fields = list(CSV_FIELDS)
    if sink is not None and hasattr(sink, "model"):
        fields += [f"arm_qpos_{i}" for i in range(6)]
        fields += [f"arm_goal_{i}" for i in range(6)]
        fields += [f"ctrl_{i}" for i in range(int(sink.model.nu))]
    return fields


def main() -> None:
    """Run the visual demo and always close camera, tracker, CSV and windows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None,
                        help="YAML config path (uses the active B601-RS config when omitted)")
    parser.add_argument("--sim-mujoco", action="store_true", help="Open the B601-RS MuJoCo viewer")
    parser.add_argument("--b601-rs", action="store_true",
                        help="Drive the real 7-motor Seeed reBot Arm B601-RS (CAN IDs 1..7) with MuJoCo preview")
    parser.add_argument("--can-channel", type=str, default=None,
                        help="Override SocketCAN channel for B601-RS (default from YAML: can0)")
    parser.add_argument("--b601-speed-deg-s", type=float, default=None,
                        help="Override startup max B601-RS speed in deg/s (default from YAML: 15.0)")
    parser.add_argument("--b601-dry-run", action="store_true",
                        help="Run D435i + MuJoCo + B601-RS rate limiter & gravity FF without opening SocketCAN")
    parser.add_argument("--leader-3215", action="store_true",
                        help="Drive the 6-DOF Feetech STS3215 leader arm (no gripper) slowly with MuJoCo preview")
    parser.add_argument("--leader-port", type=str, default=None,
                        help="Override STS3215 serial port (e.g. /dev/ttyACM0 or /dev/ttyUSB0; default: auto)")
    parser.add_argument("--leader-speed-deg-s", type=float, default=None,
                        help="Override max STS3215 speed in deg/s (default from YAML: 15.0)")
    parser.add_argument("--leader-dry-run", action="store_true",
                        help="Run D435i + MuJoCo + STS3215 rate limiter without opening a serial port")
    parser.add_argument("--headless-mujoco", action="store_true",
                        help="Solve MuJoCo IK without opening the 3D MuJoCo viewer window")
    parser.add_argument("--record-telemetry", action="store_true",
                        help="Start a CSV log immediately, including MuJoCo qpos/ctrl when enabled")
    args = parser.parse_args()
    use_b601_rs = bool(args.b601_rs or args.b601_dry_run)
    use_leader = bool(args.leader_3215 or args.leader_dry_run)
    if use_b601_rs and use_leader:
        parser.error("Chi chon mot che do phan cung: --b601-rs HOAC --leader-3215.")
    if args.config is not None:
        config_path = args.config
    elif use_b601_rs:
        config_path = WORKSPACE / "config" / "hand_teleop.yaml"
    elif use_leader:
        config_path = WORKSPACE / "config" / "hand_teleop_leader_3215.yaml"
    else:
        config_path = WORKSPACE / "config" / "hand_teleop.yaml"
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    is_pure_sim = bool(args.sim_mujoco and not use_b601_rs and not use_leader)
    if is_pure_sim and isinstance(config.get("sim_overrides"), dict):
        sim_ovr = config["sim_overrides"]
        config.setdefault("segmentation", {}).update(sim_ovr.get("segmentation", {}))
        config.setdefault("filters", {}).update(sim_ovr.get("filters", {}))
        config.setdefault("mujoco", {}).update(sim_ovr.get("mujoco", {}))
        config.setdefault("pose_decoupler", {}).update(sim_ovr.get("pose_decoupler", {}))
        print("[SIM MODE] Fast real-time tracking enabled (speed limit unlocked; B601-RS hardware limits untouched)")
    camera = tracker = log_file = None
    sink = None
    hw_tag = "B601-RS" if use_b601_rs else "STS3215"
    if args.sim_mujoco or use_leader or use_b601_rs:
        from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink
        sim = config.get("mujoco", {})
        mujoco_sink = MujocoB601Sink(
            model_path=sim["model_path"],
            headless=bool(args.headless_mujoco),
            max_dq_rad=sim.get("max_dq_rad", 0.08),
            position_only=bool(config["mapper"].get("lock_wrist_orientation", False)),
            wrist_bind_joints=tuple(sim.get("wrist_bind_joints", [4, 5])),
            initial_qpos=sim.get("initial_qpos"),
        )
        mujoco_sink.ik_config = sim
        if use_b601_rs:
            from arm_rgbd_teleop.b601_rs_can_sink import B601RsCanSink
            rs_cfg = dict(config.get("b601_rs", {}))
            if args.can_channel:
                rs_cfg["channel"] = args.can_channel
            if args.b601_speed_deg_s is not None:
                rs_cfg["max_speed_deg_s"] = float(args.b601_speed_deg_s)
            try:
                sink = B601RsCanSink(mujoco_sink, rs_cfg, dry_run=bool(args.b601_dry_run))
            except Exception:
                mujoco_sink.close()
                raise
            chan_msg = "DRY-RUN" if args.b601_dry_run else sink.channel
            print(
                f"[B601-RS SAFE MODE] can={chan_msg} IDs={list(sink.all_motor_ids)} "
                f"max_speed={sink.max_speed_deg_s:.1f} deg/s (+/- to adjust) "
                f"gripper={'ID ' + str(sink.gripper_motor_id) if sink.gripper_motor_id else 'OFF'} | "
                "Arm starts FREE until you press 'h' (Home). Press 't' or 'q' to safely park [0..0] & release torque."
            )
            for mid, info in sink.health.items():
                print(
                    f"  ID {mid} ({info.joint_name:<7} {info.model}): "
                    f"pos={info.position_rad:+.3f} rad ({info.angle_deg:+6.1f} deg) "
                    f"T_mos={info.temperature_c:.1f}C fault=0x{info.fault_mask:04X}"
                )
        elif use_leader:
            from arm_rgbd_teleop.sts3215_leader_sink import Sts3215LeaderSink
            leader_cfg = dict(config.get("leader_sts3215", {}))
            if args.leader_port:
                leader_cfg["port"] = args.leader_port
            if args.leader_speed_deg_s is not None:
                leader_cfg["max_speed_deg_s"] = float(args.leader_speed_deg_s)
            try:
                sink = Sts3215LeaderSink(mujoco_sink, leader_cfg, dry_run=bool(args.leader_dry_run))
            except Exception:
                mujoco_sink.close()
                raise
            port_msg = "DRY-RUN" if args.leader_dry_run else sink.bus.port_name
            tq_pct = [int(round(x / 10)) for x in sink.torque_limits_permille]
            print(
                f"[STS3215 SAFE MODE] port={port_msg} IDs={list(sink.servo_ids)} "
                f"max_speed={sink.max_speed_deg_s:.1f} deg/s torque%={tq_pct} "
                "gripper=DISABLED | Arm starts FREE (limp) until you press 'h' (Home). Press 't' anytime to release torque."
            )
            for sid, info in sink.health.items():
                warn = " [NEAR 0/4095 WRAP EDGE!]" if info.near_wrap_edge else ""
                print(
                    f"  ID {sid}: raw={info.raw_ticks:4d} ({info.angle_deg:6.1f} deg) "
                    f"V={info.voltage_v:.1f}V T={info.temperature_c}C{warn}"
                )
        else:
            sink = mujoco_sink
    mapper = TeleopMapper(config, sink=sink)
    writer = None
    active_fields = telemetry_fields(sink)
    previous_time = time.perf_counter()
    fps = 0.
    last_draw = -float("inf")
    last_diag_print = -float("inf")
    title = "Virtual Vive Tracker | D435"
    try:
        camera = RealSenseDepthCamera(config["camera"], config["depth"])
        title = f"Virtual Vive Tracker | {getattr(camera, 'device_name', 'RealSense')}"
        tracker = HandRGBDTracker(config)
        if args.record_telemetry:
            log_dir = WORKSPACE / "logs"
            log_dir.mkdir(exist_ok=True)
            log_file = (log_dir / f"hand_telemetry_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv").open(
                "w", newline="", encoding="utf-8")
            writer = csv.DictWriter(log_file, fieldnames=active_fields)
            writer.writeheader()
            if sink is not None:
                metadata_path = Path(log_file.name).with_suffix(".joints.txt")
                metadata_path.write_text(
                    "arm_joint_names=" + repr(sink.arm_joint_names) + "\n" +
                    "gripper_joint_names=" + repr(sink.gripper_joint_names) + "\n" +
                    "gripper_actuator_names=" + repr(sink.gripper_actuator_names) + "\n",
                    encoding="utf-8")
        while True:
            started = time.perf_counter()
            color, raw, filtered, intr = camera.get_frames()
            color, raw, filtered, intr = transform_aligned_frames(
                color, raw, filtered, intr, config["camera"])
            obs = tracker.process(color, filtered, intr)
            mapper.update(obs, started)
            frame_time = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(1e-4, frame_time - previous_time)
            previous_time = frame_time
            if writer is not None:
                log_row(writer, started, raw, filtered, obs, mapper,
                        (frame_time - started) * 1000, camera.last_frame_id, sink)
                log_file.flush()
            if frame_time - last_draw >= 1 / 15:
                rgb = draw_rgb(color, obs, intr,
                               config["orientation"].get("axis_display_length_px", 55),
                               tracker.debug_overlay)
                is_rescue = obs.tracking_mode == "DEPTH_RESCUE"
                hand_status = "LOST" if mapper.hand_lost else ("RESCUE" if is_rescue else "OK")
                open_ratio = (
                    float(obs.gripper) if obs.gripper is not None
                    else (1.0 - float(obs.gripper_close) if obs.gripper_close is not None else None)
                )
                grip_open_txt = f"{open_ratio:.2f}" if open_ratio is not None else "--"
                claw_txt = f"{obs.claw_ratio:.2f}" if obs.claw_ratio is not None else "--"
                filt_tag = ("LOCK" if obs.gripper_filter_state == "LOCKED"
                            else ("MOVE" if obs.gripper_filter_state == "MOVING" else "--"))
                thumb_tag = "OCC" if obs.thumb_occluded else "OK"
                target = mapper.last_target
                if mapper.state.value in ("IDLE", "HOMING"):
                    pitch = "--"
                    roll = "--"
                else:
                    if target is not None and target.wrist_pitch_delta is not None:
                        pitch = f"{np.degrees(target.wrist_pitch_delta):+.1f}"
                    else:
                        pitch = "--"
                    if target is not None and target.wrist_roll_delta is not None:
                        roll = f"{np.degrees(target.wrist_roll_delta):+.1f}"
                    else:
                        roll = "--"
                roll_tag = mapper.roll_lock_state
                raw_r_val = mapper.roll_raw_deg
                raw_r_txt = f" rawR={raw_r_val:+.0f}d" if raw_r_val is not None else ""
                z_hold_tag = " [Z:HOLD-P]" if getattr(obs, "pitch_z_hold_active", False) else ""
                edge_hold_tag = " [EDGE-HOLD]" if getattr(obs, "orientation_frozen", False) else ""
                pos_tags = "".join(
                    f" [{tag}]" for tag, on in (
                        ("POS:UNTRUST", bool(getattr(obs, "pos_untrusted", False))),
                        ("POS:LOCK-3D", bool(getattr(obs, "rot_lock_active", False))),
                        ("POS:SPHERE", bool(getattr(obs, "sphere_holding", False))),
                    ) if on
                )
                status = (f"{mapper.state.value} ({hand_status}) | Open:{grip_open_txt} [{filt_tag}] | "
                          f"Thumb:{thumb_tag} | P:{pitch}d R:{roll}d [{roll_tag}{raw_r_txt}] | FPS:{fps:.1f}")
                if mapper.state.value == "HOMING":
                    status += f" | Home {len(mapper.samples)}/{mapper.mapper['homing_frames']}"
                status_color = (0, 0, 255) if mapper.hand_lost else ((255, 240, 100) if is_rescue else (0, 255, 255))
                label(rgb, status, 10, 48, status_color, 0.44)
                ik_diag = sink.ik_diagnostics() if (sink is not None and hasattr(sink, "ik_diagnostics")) else {}
                raw_z_txt = f"{obs.raw_position_m[2]:.3f}" if obs.raw_position_m is not None else "--"
                flt_z_txt = f"{obs.position_m[2]:.3f}" if obs.position_m is not None else "--"
                tcp_err_mm = float(ik_diag.get("tcp_err_mm", 0.0))
                max_dq_s = float(ik_diag.get("max_dq_deg_s", 0.0))
                sing_flag = bool(ik_diag.get("singularity_damped", False))
                ws_flag = bool(getattr(mapper, "last_workspace_clamped", False))
                flags_str = " ".join(
                    tag for tag, on in (
                        ("POS:UNTRUST", bool(getattr(obs, "pos_untrusted", False))),
                        ("POS:LOCK-3D", bool(getattr(obs, "rot_lock_active", False))),
                        ("POS:SPHERE", bool(getattr(obs, "sphere_holding", False))),
                        ("EDGE-HOLD", bool(getattr(obs, "orientation_frozen", False) or getattr(obs, "orientation_edge_clipped", False))),
                        ("Z:HOLD-P", bool(getattr(obs, "pitch_z_hold_active", False))),
                        ("WS_CLAMP", ws_flag),
                        ("SING_DAMP", sing_flag),
                        ("IK_GUARD", bool(ik_diag.get("ik_jump_rejected", False) or ik_diag.get("branch_rejected", False))),
                    ) if on
                )
                if sink is not None or tracker.debug_overlay:
                    spd_txt = (f" | Speed:{sink.max_speed_deg_s:.0f}d/s"
                               if (sink is not None and hasattr(sink, "max_speed_deg_s")) else "")
                    diag_line = f"TCPerr:{tcp_err_mm:.1f}mm{spd_txt} | Z:{flt_z_txt}m"
                    if flags_str:
                        diag_line += f" | [{flags_str}]"
                    diag_color = (0, 165, 255) if flags_str else (180, 255, 180)
                    label(rgb, diag_line, 10, 70, diag_color, 0.43)
                if tracker.debug_overlay:
                    grip_text = f"{obs.gripper_close:.2f}" if obs.gripper_close is not None else "--"
                    claw_text = f"{obs.claw_ratio:.2f}" if obs.claw_ratio is not None else "--"
                    hud = (f"Latency:{(frame_time - started) * 1000:.1f}ms "
                           f"Mode:{obs.tracking_mode} Valid:{obs.valid_depth_pixels} "
                           f"Z:{obs.depth_status or '--'} Grip:{grip_text} "
                           f"[{obs.gripper_filter_state or '--'}] ClawR:{claw_text} "
                           f"P/R:{pitch}/{roll}")
                    label(rgb, hud, 10, 94, (0, 255, 255), 0.43)
                if use_b601_rs and mapper.state.value == "TRACKING" and frame_time - last_diag_print >= 2.0:
                    last_diag_print = frame_time
                    print(
                        f"[B601-DIAG] Zraw={raw_z_txt}m Zflt={flt_z_txt}m "
                        f"TCPerr={tcp_err_mm:.2f}mm MaxDQ={max_dq_s:.1f}deg/s "
                        f"ws_clamp={int(ws_flag)} sing_damp={int(sing_flag)}"
                    )
                hotkeys = "h:Home  t:SafeHome  q:Quit"
                if hasattr(sink, "adjust_speed_deg_s"):
                    hotkeys = "h:Home  -/+:Speed  t:SafeHome+TorqueOff  q:Quit+TorqueOff"
                label(rgb, hotkeys, 10,
                      rgb.shape[0] - 12, (220, 220, 220), 0.44)
                cv2.imshow(title, rgb)
                last_draw = frame_time
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("h"):
                tracker.reset_pitch_z_offset()
                tracker.reset_pose_decoupler_home()
                mapper.start_homing()
            elif key == ord("t"):
                if use_b601_rs and hasattr(sink, "release_torque"):
                    sink.release_torque(park_home_first=True)
                    mapper.reset()
                    print(f"[{hw_tag}] Safe Home [0..0] complete & torque RELEASED (FREE). Tracking stopped.")
                elif hasattr(sink, "release_torque"):
                    sink.release_torque()
                    mapper.reset()
                    print(f"[{hw_tag}] Torque RELEASED (FREE). Tracking stopped.")
                else:
                    mapper.reset()
                    tracker.reset()
                    if hasattr(sink, "reset_to_home"):
                        sink.reset_to_home()
                    print("[SIM] Reset to Safe Home [0..0].")
            elif key in (ord("-"), ord("_"), ord("[")) and hasattr(sink, "adjust_speed_deg_s"):
                new_spd = sink.adjust_speed_deg_s(-5.0)
                print(f"[{hw_tag}] Max speed -> {new_spd:.0f} deg/s")
            elif key in (ord("+"), ord("="), ord("]")) and hasattr(sink, "adjust_speed_deg_s"):
                new_spd = sink.adjust_speed_deg_s(5.0)
                print(f"[{hw_tag}] Max speed -> {new_spd:.0f} deg/s")
    finally:
        if log_file is not None:
            log_file.close()
        if tracker is not None:
            tracker.close()
        if camera is not None:
            camera.stop()
        if sink is not None:
            sink.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
