#!/usr/bin/env python3
"""Save dashboard still frames and per-frame data for a guided hand-tilt test."""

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

from arm_rgbd_teleop.camera_depth import RealSenseDepthCamera
from arm_rgbd_teleop.hand_rgbd_tracker import HandRGBDTracker
from arm_rgbd_teleop.filters import VerticalMotionDetector
from arm_rgbd_teleop.teleop_mapper import TeleopMapper
from run_hand_tracker_demo import (draw_depth, draw_metrics, draw_rgb, label,
                                   transform_aligned_frames)


FIELDS = ["frame", "elapsed_s", "phase", "frame_file", "mp_ok", "hand_detected", "center_u", "center_v",
          "hand_x_m", "hand_y_m", "hand_z_m", "quat_x", "quat_y", "quat_z", "quat_w",
          "roll_deg", "pitch_deg", "yaw_deg", "delta_roll_deg", "delta_pitch_deg",
          "delta_yaw_deg", "delta_angle_deg", "mask_area_px", "palm_radius_px",
          "segmentation_ms", "geometry_ms", "orientation_ms", "frame_ms",
          "measured_vertical_motion", "vertical_displacement_up_m", "vertical_speed_up_m_s"]


def phases(move_seconds: float, rest_seconds: float,
           baseline_seconds: float = 5.) -> list[tuple[str, float]]:
    """Return the six requested movements with neutral gaps between them."""
    result = [("NEUTRAL_BASELINE", baseline_seconds)]
    movements = ("LEFT_1", "LEFT_2", "RIGHT_1", "RIGHT_2", "DOWN_1", "DOWN_2")
    for index, name in enumerate(movements):
        result.append((name, move_seconds))
        if index < len(movements) - 1:
            result.append(("RETURN_NEUTRAL", rest_seconds))
    return result


def current_phase(elapsed_s: float, countdown_s: float,
                  schedule: list[tuple[str, float]]) -> tuple[str | None, float]:
    """Find the active instruction and remaining seconds."""
    if elapsed_s < countdown_s:
        return "PREPARE", countdown_s - elapsed_s
    elapsed_s -= countdown_s
    for name, duration in schedule:
        if elapsed_s < duration:
            return name, duration - elapsed_s
        elapsed_s -= duration
    return None, 0.


def average_quaternion(samples: list[np.ndarray]) -> np.ndarray | None:
    """Average baseline quaternions after aligning antipodal signs."""
    if not samples:
        return None
    reference = samples[0]
    aligned = [q if np.dot(q, reference) >= 0 else -q for q in samples]
    mean = np.mean(aligned, axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 1e-9 else None


def print_detection_summary(csv_path: Path) -> None:
    """Report angle response and coverage without claiming directional accuracy."""
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    baseline_rows = [row for row in rows if row["phase"] == "NEUTRAL_BASELINE"]
    baseline_ok = sum(row["mp_ok"] == "1" for row in baseline_rows)
    baseline_confident = baseline_ok >= 15 and baseline_ok / max(1, len(baseline_rows)) >= 0.7
    print(f"Baseline MP: {baseline_ok}/{len(baseline_rows)} "
          f"({'OK' if baseline_confident else 'LOW CONFIDENCE'})", flush=True)
    print("PROMPT is the timed instruction; MEASURED is the palm-motion classifier.", flush=True)
    print("Angle response only (p90 from neutral; check direction in saved frames):", flush=True)
    local_components: dict[str, np.ndarray] = {}
    for movement in ("LEFT_1", "LEFT_2", "RIGHT_1", "RIGHT_2", "DOWN_1", "DOWN_2"):
        phase_rows = [row for row in rows if row["phase"] == movement]
        usable = [row for row in phase_rows if row["mp_ok"] == "1" and row["delta_angle_deg"]]
        if not phase_rows or not usable:
            print(f"  {movement}: NO USABLE ORIENTATION", flush=True)
            continue
        angles = np.array([float(row["delta_angle_deg"]) for row in usable])
        median_rpy = np.median([[float(row[key]) for key in
                                 ("delta_roll_deg", "delta_pitch_deg", "delta_yaw_deg")]
                                for row in usable], axis=0)
        p90 = float(np.percentile(angles, 90))
        coverage = len(usable) / len(phase_rows)
        status = "ANGLE RESPONSE" if p90 >= 8. else "WEAK RESPONSE"
        if coverage < 0.7 or not baseline_confident:
            status = "UNRELIABLE ANGLE (LOW MP COVERAGE)"
        if p90 > 150.:
            status += ", POSSIBLE 180-DEG FLIP"
        measured_counts = {label: sum(row.get("measured_vertical_motion") == label
                                      for row in phase_rows)
                           for label in ("UP", "DOWN", "STILL", "LOST")}
        measured_text = (f", measured UP/DOWN={measured_counts['UP']}/{measured_counts['DOWN']}"
                         if "measured_vertical_motion" in phase_rows[0] else "")
        start_s = float(phase_rows[0]["elapsed_s"])
        preceding = [row for row in rows if start_s - 1.5 <= float(row["elapsed_s"]) < start_s
                     and row["mp_ok"] == "1" and row["quat_w"]]
        local_text = "local baseline unavailable"
        if preceding:
            baseline_quat = average_quaternion([
                np.array([float(row[key]) for key in ("quat_x", "quat_y", "quat_z", "quat_w")])
                for row in preceding])
            active = [row for row in usable if float(row["elapsed_s"]) >= start_s + 1.]
            if baseline_quat is not None and active:
                baseline_rotation = Rotation.from_quat(baseline_quat)
                local_vectors = [np.degrees((baseline_rotation.inv() * Rotation.from_quat(
                    [float(row[key]) for key in ("quat_x", "quat_y", "quat_z", "quat_w")])).as_rotvec())
                    for row in active]
                local_components[movement] = np.median(local_vectors, axis=0)
                vector = local_components[movement]
                local_text = f"local dXYZ=({vector[0]:+.1f}, {vector[1]:+.1f}, {vector[2]:+.1f}) deg"
        print(f"  {movement}: {status}, p90={p90:.1f} deg, "
              f"MP={len(usable)}/{len(phase_rows)}, median dRPY="
              f"({median_rpy[0]:+.1f}, {median_rpy[1]:+.1f}, {median_rpy[2]:+.1f}) deg, "
              f"{local_text}{measured_text}",
              flush=True)
    if len(local_components) == 6:
        left = [local_components[name][0] for name in ("LEFT_1", "LEFT_2")]
        right = [local_components[name][0] for name in ("RIGHT_1", "RIGHT_2")]
        down = [local_components[name][1] for name in ("DOWN_1", "DOWN_2")]
        opposite = (min(left) > 8. and max(right) < -8.) or (max(left) < -8. and min(right) > 8.)
        repeated_down = min(down) > 8. or max(down) < -8.
        print(f"Directional pattern: left/right opposite on local X = {opposite}; "
              f"both down on local Y = {repeated_down}. Check saved frames for pose quality.", flush=True)


def frame_filename(frame_number: int, phase: str, elapsed_s: float) -> str:
    """Keep image names sortable and traceable to the CSV row."""
    return f"frames/frame_{frame_number:06d}_{phase}_{int(elapsed_s * 1000):06d}ms.jpg"


def should_save_frame(elapsed_s: float, phase: str, last_saved_s: float,
                      last_saved_phase: str | None, interval_s: float) -> bool:
    """Sample regularly and keep the first image of each prompted phase."""
    return phase != last_saved_phase or elapsed_s - last_saved_s >= interval_s


def main() -> None:
    """Capture a guided session; always close camera and MediaPipe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=WORKSPACE / "config" / "hand_teleop.yaml")
    parser.add_argument("--countdown", type=float, default=8., help="Preparation time before baseline, seconds")
    parser.add_argument("--move-seconds", type=float, default=3.5, help="Time per tilt, seconds")
    parser.add_argument("--rest-seconds", type=float, default=1.5, help="Neutral return between tilts, seconds")
    parser.add_argument("--baseline-seconds", type=float, default=5., help="Initial neutral pose, seconds")
    parser.add_argument("--no-window", action="store_true", help="Record without an OpenCV window")
    parser.add_argument("--frame-interval-s", type=float, default=0.2,
                        help="Seconds between saved dashboard JPGs (default: 0.2)")
    args = parser.parse_args()
    if min(args.countdown, args.move_seconds, args.rest_seconds, args.baseline_seconds) <= 0:
        parser.error("All durations must be positive")
    if args.frame_interval_s <= 0:
        parser.error("--frame-interval-s must be positive")
    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    schedule = phases(args.move_seconds, args.rest_seconds, args.baseline_seconds)
    total_s = args.countdown + sum(duration for _, duration in schedule)
    output_dir = WORKSPACE / "logs" / f"tilt_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "frames").mkdir()
    csv_path = output_dir / "frames.csv"
    camera = tracker = None
    window = "Hand tilt test | q or Esc to stop"
    baseline_samples: list[np.ndarray] = []
    baseline_frames = 0
    baseline: np.ndarray | None = None
    previous_phase = None
    previous_time = time.perf_counter()
    fps = 0.
    frame_number = 0
    saved_frames = 0
    last_saved_s = -float("inf")
    last_saved_phase: str | None = None
    mapper = TeleopMapper(config)  # Dashboard only; remains IDLE with DummyRobotSink.
    motion = VerticalMotionDetector(config["vertical_motion"])
    neutral_positions: list[np.ndarray] = []
    try:
        camera = RealSenseDepthCamera(config["camera"], config["depth"])
        tracker = HandRGBDTracker(config)
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            csv_writer = csv.DictWriter(stream, fieldnames=FIELDS)
            csv_writer.writeheader()
            started = time.perf_counter()
            while True:
                frame_started = time.perf_counter()
                phase, remaining = current_phase(frame_started - started, args.countdown, schedule)
                if phase is None:
                    break
                if phase != previous_phase:
                    print(f"{phase}: {remaining:.1f}s", flush=True)
                    if previous_phase == "NEUTRAL_BASELINE":
                        baseline = average_quaternion(baseline_samples)
                        quality = ("OK" if len(baseline_samples) >= 15 and
                                   len(baseline_samples) / max(1, baseline_frames) >= 0.7 else
                                   "LOW CONFIDENCE" if baseline is not None else "MISSING MEDIAPIPE HAND")
                        print(f"Baseline: {quality} ({len(baseline_samples)}/{baseline_frames} MP frames)", flush=True)
                    if phase in ("NEUTRAL_BASELINE", "RETURN_NEUTRAL"):
                        neutral_positions.clear()
                        motion.reset()
                    elif phase not in ("PREPARE",) and neutral_positions:
                        motion.set_baseline(np.median(np.asarray(neutral_positions), axis=0))
                    previous_phase = phase
                color, raw, depth, intr = camera.get_frames()
                color, raw, depth, intr = transform_aligned_frames(
                    color, raw, depth, intr, config["camera"])
                obs = tracker.process(color, depth, intr)
                mapper.update(obs, frame_started)
                if phase in ("NEUTRAL_BASELINE", "RETURN_NEUTRAL") and obs.position_m is not None:
                    neutral_positions.append(obs.position_m.copy())
                measured = motion.update(obs.position_m, frame_started)
                if phase == "NEUTRAL_BASELINE" and obs.mp_ok and obs.quaternion_xyzw is not None:
                    baseline_samples.append(obs.quaternion_xyzw.copy())
                if phase == "NEUTRAL_BASELINE":
                    baseline_frames += 1
                hand_rpy = (Rotation.from_quat(obs.quaternion_xyzw).as_euler("xyz", degrees=True)
                            if obs.quaternion_xyzw is not None else [None] * 3)
                delta_rpy: list[float | None] = [None, None, None]
                delta_angle = None
                if baseline is not None and obs.quaternion_xyzw is not None:
                    relative = Rotation.from_quat(baseline).inv() * Rotation.from_quat(obs.quaternion_xyzw)
                    delta_rpy = list(relative.as_euler("xyz", degrees=True))
                    delta_angle = float(np.degrees(relative.magnitude()))
                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(1e-4, now - previous_time)
                previous_time = now
                rgb = draw_rgb(color, obs, intr, config["orientation"].get("axis_display_length_px", 55))
                depth_panel = draw_depth(depth, config["depth"]["z_min"], config["depth"]["z_max"])
                mask_panel = cv2.cvtColor(obs.mask, cv2.COLOR_GRAY2BGR)
                label(mask_panel, f"Mask area {obs.area_px} px | center {obs.center_uv}", 10, 24)
                metrics = draw_metrics(obs, mapper, fps)
                if delta_angle is not None:
                    label(metrics, f"From neutral: {delta_angle:.1f} deg", 15, 230)
                panels = [cv2.resize(panel, (640, 360), interpolation=cv2.INTER_AREA)
                          for panel in (rgb, depth_panel, mask_panel, metrics)]
                display = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
                motion_color = {"UP": (0, 255, 0), "DOWN": (0, 165, 255),
                                "STILL": (255, 255, 255), "LOST": (0, 0, 255)}[measured.label]
                label(display, f"MEASURED palm motion: {measured.label}", 15, 60,
                      motion_color, 0.72)
                label(display, f"PROMPT: {phase.replace('_', ' ')}  {remaining:.1f}s", 15, 90,
                      (0, 255, 255), 0.8)
                if phase in ("PREPARE", "NEUTRAL_BASELINE", "RETURN_NEUTRAL"):
                    label(display, "Palm centered, 0.40-0.60 m, hold still", 15, 120,
                          (0, 255, 255), 0.62)
                label(display, f"Elapsed {frame_started - started:.1f}/{total_s:.1f}s  Frame {frame_number}",
                      850, 350, (255, 255, 255), 0.55)
                elapsed_s = frame_started - started
                image_name = ""
                if should_save_frame(elapsed_s, phase, last_saved_s, last_saved_phase,
                                     args.frame_interval_s):
                    image_name = frame_filename(frame_number, phase, elapsed_s)
                    if not cv2.imwrite(str(output_dir / image_name), display,
                                       [cv2.IMWRITE_JPEG_QUALITY, 90]):
                        raise RuntimeError(f"Cannot save frame: {output_dir / image_name}")
                    last_saved_s, last_saved_phase = elapsed_s, phase
                    saved_frames += 1
                position = obs.position_m if obs.position_m is not None else [None] * 3
                quaternion = obs.quaternion_xyzw if obs.quaternion_xyzw is not None else [None] * 4
                timing = obs.timings_ms or {}
                csv_writer.writerow(dict(zip(FIELDS, [
                    frame_number, round(elapsed_s, 4), phase, image_name,
                    int(obs.mp_ok), int(obs.position_m is not None),
                    obs.center_uv[0] if obs.center_uv is not None else None,
                    obs.center_uv[1] if obs.center_uv is not None else None,
                    *position, *quaternion, *hand_rpy, *delta_rpy, delta_angle,
                    obs.area_px, obs.palm_radius_px,
                    timing.get("segmentation"), timing.get("geometry"),
                    timing.get("orientation"), (time.perf_counter() - frame_started) * 1000,
                    measured.label, measured.displacement_up_m, measured.speed_up_m_s,
                ])))
                frame_number += 1
                if not args.no_window:
                    cv2.imshow(window, display)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
    except KeyboardInterrupt:
        print("Stopped by keyboard; partial recording saved.", flush=True)
    finally:
        if tracker is not None:
            tracker.close()
        if camera is not None:
            camera.stop()
        cv2.destroyAllWindows()
    print(f"Saved {saved_frames} dashboard images from {frame_number} measurements: {output_dir / 'frames'}", flush=True)
    print(f"Per-frame measurements: {csv_path}", flush=True)
    if csv_path.exists():
        print_detection_summary(csv_path)


if __name__ == "__main__":
    main()
