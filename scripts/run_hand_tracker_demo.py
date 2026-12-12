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
                direction = np.array([u - obs.center_uv[0], v - obs.center_uv[1]], dtype=float)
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
    parser.add_argument("--config", type=Path, default=WORKSPACE / "config" / "hand_teleop.yaml")
    parser.add_argument("--sim-mujoco", action="store_true", help="Open the B601-RS MuJoCo viewer")
    parser.add_argument("--record-telemetry", action="store_true",
                        help="Start a CSV log immediately, including MuJoCo qpos/ctrl when enabled")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    camera = tracker = log_file = None
    sink = None
    if args.sim_mujoco:
        from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink
        sim = config.get("mujoco", {})
        sink = MujocoB601Sink(model_path=sim["model_path"],
                             max_dq_rad=sim.get("max_dq_rad", 0.08),
                             position_only=bool(config["mapper"].get("lock_wrist_orientation", False)),
                             wrist_bind_joints=tuple(sim.get("wrist_bind_joints", [4, 5])))
    mapper = TeleopMapper(config, sink=sink)
    writer = None
    active_fields = telemetry_fields(sink)
    previous_time = time.perf_counter()
    fps = 0.
    last_draw = -float("inf")
    title = "Virtual Vive Tracker | D435"
    try:
        camera = RealSenseDepthCamera(config["camera"], config["depth"])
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
                hand_status = "LOST" if mapper.hand_lost else "OK"
                grip_pct = f"{100 * obs.gripper_close:.0f}%" if obs.gripper_close is not None else "--"
                target = mapper.last_target
                pitch = (f"{np.degrees(target.wrist_pitch_delta):+.1f}"
                         if target is not None and target.wrist_pitch_delta is not None else "--")
                roll = (f"{np.degrees(target.wrist_roll_delta):+.1f}"
                        if target is not None and target.wrist_roll_delta is not None else "--")
                status = (f"{mapper.state.value} ({hand_status}) | Grip: {grip_pct} | "
                          f"Pitch: {pitch} | Roll: {roll} | FPS:{fps:.1f}")
                if mapper.state.value == "HOMING":
                    status += f" | Home {len(mapper.samples)}/{mapper.mapper['homing_frames']}"
                label(rgb, status, 10, 50, (0, 0, 255) if mapper.hand_lost else (0, 255, 255), 0.45)
                if tracker.debug_overlay:
                    z_text = f"{obs.position_m[2]:.3f}" if obs.position_m is not None else "--"
                    grip_text = f"{obs.gripper_close:.2f}" if obs.gripper_close is not None else "--"
                    hud = (f"FPS:{fps:.1f} Latency:{(frame_time - started) * 1000:.1f}ms "
                           f"Mode:{obs.tracking_mode} Z:{z_text}m "
                           f"Valid:{obs.valid_depth_pixels} Grip:{grip_text}")
                    label(rgb, hud, 10, 74, (0, 255, 255), 0.43)
                label(rgb, "h:Home  Space:Clutch  r:Reset  v:Debug  q:Quit", 10,
                      rgb.shape[0] - 12, (220, 220, 220), 0.48)
                cv2.imshow(title, rgb)
                last_draw = frame_time
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("h"):
                mapper.start_homing()
            elif key == ord(" "):
                mapper.toggle_clutch(obs)
            elif key == ord("r"):
                mapper.reset()
            elif key == ord("f"):
                camera.enable_filter = not camera.enable_filter
            elif key == ord("m"):
                mode = "pca_3d" if tracker.orientation_mode == "hybrid_palm_plane" else "hybrid_palm_plane"
                tracker.set_orientation_mode(mode)
            elif key == ord("v"):
                tracker.debug_overlay = not tracker.debug_overlay
            elif key == ord("l"):
                if log_file is not None:
                    log_file.close()
                    log_file = writer = None
                else:
                    log_dir = WORKSPACE / "logs"
                    log_dir.mkdir(exist_ok=True)
                    log_file = (log_dir / f"hand_teleop_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv").open("w", newline="", encoding="utf-8")
                    writer = csv.DictWriter(log_file, fieldnames=active_fields)
                    writer.writeheader()
                    if sink is not None:
                        Path(log_file.name).with_suffix(".joints.txt").write_text(
                            "arm_joint_names=" + repr(sink.arm_joint_names) + "\n" +
                            "gripper_joint_names=" + repr(sink.gripper_joint_names) + "\n" +
                            "gripper_actuator_names=" + repr(sink.gripper_actuator_names) + "\n",
                            encoding="utf-8")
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
