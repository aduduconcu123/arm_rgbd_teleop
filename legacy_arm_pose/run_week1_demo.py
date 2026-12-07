#!/usr/bin/env python3
"""Live RGB-D arm pose and calibration demo for an Intel RealSense D435i."""

import sys
from pathlib import Path

import cv2
import numpy as np


# Make the source package importable when this script is run directly.
WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from legacy_arm_pose.calibration import ArmCalibrator, DEFAULT_CALIBRATION_PATH
from legacy_arm_pose.camera_depth import RealSenseDepthCamera
from legacy_arm_pose.pose_3d import ArmPose3DEstimator


JOINT_COLORS = {"shoulder": (0, 255, 0), "elbow": (0, 255, 255),
                "wrist": (0, 128, 255), "opp_shoulder": (255, 255, 0)}


def draw_text(image: np.ndarray, text: str, x: int, y: int,
              color: tuple = (255, 255, 255)) -> None:
    """Draw legible text with a dark outline."""
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, color, 1, cv2.LINE_AA)


def draw_demo(color: np.ndarray, clean_depth_m: np.ndarray, joints: dict,
              calibrator: ArmCalibrator, collecting: bool,
              filtering: bool, arm_side: str) -> np.ndarray:
    """Render RGB skeleton and depth ROI panels."""
    height, width = color.shape[:2]
    if clean_depth_m.shape != (height, width):
        raise ValueError("color and aligned depth dimensions must match")
    rgb_panel = color.copy()
    depth_8 = np.clip(clean_depth_m / 1.5 * 255, 0, 255).astype(np.uint8)
    depth_panel = cv2.applyColorMap(depth_8, cv2.COLORMAP_JET)
    depth_panel[clean_depth_m <= 0] = 0

    for start, end in (("shoulder", "elbow"), ("elbow", "wrist")):
        a, b = joints[start], joints[end]
        if a["valid"] and b["valid"]:
            cv2.line(rgb_panel, a["pixel"], b["pixel"], (255, 255, 255), 2)

    for name, joint in joints.items():
        pixel = joint["pixel"]
        if pixel is None:
            continue
        u, v = pixel
        if 0 <= u < width and 0 <= v < height:
            cv2.rectangle(depth_panel, (u - 4, v - 4), (u + 4, v + 4),
                          JOINT_COLORS[name], 2)
            if joint["valid"]:
                cv2.circle(rgb_panel, pixel, 5, JOINT_COLORS[name], -1)

    y = 22
    draw_text(rgb_panel, f"{arm_side.title()} arm  |  Filter {'ON' if filtering else 'OFF'}", 10, y)
    for name in ("shoulder", "elbow", "wrist"):
        y += 24
        joint = joints[name]
        if joint["valid"]:
            xyz = joint["point_3d"]
            label = f"{name}: ({xyz[0]*100:.1f}, {xyz[1]*100:.1f}, {xyz[2]*100:.1f}) cm"
        else:
            label = f"{name}: unavailable"
        draw_text(rgb_panel, label, 10, y, JOINT_COLORS[name])

    a, b, c = (joints[name] for name in ("shoulder", "elbow", "wrist"))
    if all(j["valid"] for j in (a, b, c)):
        l1 = np.linalg.norm(np.subtract(b["point_3d"], a["point_3d"]))
        l2 = np.linalg.norm(np.subtract(c["point_3d"], b["point_3d"]))
        lengths = f"L1 {l1*100:.1f} cm  L2 {l2*100:.1f} cm"
    else:
        lengths = "L1 / L2: unavailable"
    draw_text(rgb_panel, lengths, 10, y + 26)

    if collecting:
        status = f"Calibrating {calibrator.count}/{calibrator.target_frames}"
    elif calibrator.calibration is not None:
        status = "Calibrated"
    else:
        status = "Not Calibrated"
    draw_text(rgb_panel, status, 10, height - 38)
    draw_text(rgb_panel, "c calibrate  f filter  s switch  q quit", 10, height - 12)
    draw_text(depth_panel, "Filtered depth (m) | 9x9 joint ROIs", 10, 22)
    return np.hstack((rgb_panel, depth_panel))


def main() -> None:
    """Run until q or the window is closed, releasing camera resources."""
    camera = None
    estimator = None
    calibrator = ArmCalibrator()
    collecting = False
    try:
        if DEFAULT_CALIBRATION_PATH.exists():
            calibrator.load_calibration()
        camera = RealSenseDepthCamera()
        estimator = ArmPose3DEstimator()
        while True:
            color, _, depth, _ = camera.get_frames()
            joints = estimator.estimate(color, depth, camera.intrinsics)
            if collecting and calibrator.add_frame(joints) and calibrator.complete:
                calibrator.finalize()
                calibrator.save_calibration()
                collecting = False
            panel = draw_demo(color, depth, joints, calibrator, collecting,
                              camera.enable_filter, estimator.arm_side)
            display = cv2.resize(panel, None, fx=1.5, fy=1.5,
                                 interpolation=cv2.INTER_LINEAR)
            cv2.imshow("Week 1 RGB-D arm pose", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                calibrator.reset()
                collecting = True
            elif key == ord("f"):
                camera.enable_filter = not camera.enable_filter
            elif key == ord("s"):
                estimator.set_arm_side("left" if estimator.arm_side == "right" else "right")
                calibrator.reset()
                collecting = False
            if cv2.getWindowProperty("Week 1 RGB-D arm pose", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if estimator is not None:
            estimator.close()
        if camera is not None:
            camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
