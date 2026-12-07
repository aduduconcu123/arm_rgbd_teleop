"""MediaPipe 2D arm landmarks combined with measured RealSense depth."""

import cv2
import mediapipe as mp
import numpy as np
import pyrealsense2 as rs


def extract_robust_depth(depth_m: np.ndarray, u: int, v: int,
                         patch_size: int = 9) -> float | None:
    """Estimate measured foreground depth from a clipped pixel patch."""
    if depth_m.ndim != 2 or patch_size < 1 or patch_size % 2 != 1:
        raise ValueError("depth_m must be 2D and patch_size must be positive and odd")
    height, width = depth_m.shape
    u, v = int(u), int(v)
    if not (0 <= u < width and 0 <= v < height):
        return None
    radius = patch_size // 2
    patch = depth_m[max(0, v - radius):min(height, v + radius + 1),
                    max(0, u - radius):min(width, u + radius + 1)]
    values = patch[np.isfinite(patch) & (patch >= 0.35) & (patch <= 1.6)]
    if values.size == 0:
        return None
    values = values.astype(np.float32)
    if values.size >= 6 and np.ptp(values) > 0:
        _, labels, centers = cv2.kmeans(
            values.reshape(-1, 1), 2, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
            5, cv2.KMEANS_PP_CENTERS)
        if abs(float(centers[0, 0] - centers[1, 0])) > 0.08:
            values = values[labels.ravel() == int(np.argmin(centers[:, 0]))]
    return float(np.median(values)) if values.size else None


class ArmPose3DEstimator:
    """Estimate camera-frame arm points from 2D pose and sensor depth."""

    def __init__(self, arm_side: str = "right", min_visibility: float = 0.5):
        if not hasattr(mp, "solutions"):
            raise RuntimeError("MediaPipe solutions API is required; install mediapipe==0.10.21")
        self.pose = mp.solutions.pose.Pose()
        self.min_visibility = min_visibility
        self.arm_side = "right"
        self.set_arm_side(arm_side)

    def set_arm_side(self, arm_side: str) -> None:
        """Choose which arm's shoulder, elbow, and wrist to track."""
        if arm_side not in ("left", "right"):
            raise ValueError("arm_side must be 'left' or 'right'")
        self.arm_side = arm_side

    def estimate(self, color_bgr: np.ndarray, clean_depth_m: np.ndarray,
                 intrinsics) -> dict:
        """Return pixel, camera-frame 3D, visibility, and validity per joint."""
        if color_bgr.shape[:2] != clean_depth_m.shape:
            raise ValueError("color and depth dimensions must match")
        rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        landmarks = result.pose_landmarks.landmark if result.pose_landmarks else None
        side = self.arm_side.upper()
        opposite = "LEFT" if side == "RIGHT" else "RIGHT"
        pose_landmark = mp.solutions.pose.PoseLandmark
        names = {
            "shoulder": getattr(pose_landmark, side + "_SHOULDER"),
            "elbow": getattr(pose_landmark, side + "_ELBOW"),
            "wrist": getattr(pose_landmark, side + "_WRIST"),
            "opp_shoulder": getattr(pose_landmark, opposite + "_SHOULDER"),
        }
        height, width = color_bgr.shape[:2]
        joints = {}
        for name, index in names.items():
            joint = {"pixel": None, "point_3d": None, "visibility": 0.0,
                     "valid": False}
            if landmarks is not None:
                landmark = landmarks[index.value]
                u = int(round(landmark.x * (width - 1)))
                v = int(round(landmark.y * (height - 1)))
                joint["pixel"] = (u, v)
                joint["visibility"] = float(landmark.visibility)
                if (joint["visibility"] >= self.min_visibility and
                        0 <= u < width and 0 <= v < height):
                    z_m = extract_robust_depth(clean_depth_m, u, v)
                    if z_m is not None and intrinsics is not None:
                        xyz = rs.rs2_deproject_pixel_to_point(
                            intrinsics, [float(u), float(v)], float(z_m))
                        joint["point_3d"] = tuple(float(x) for x in xyz)
                        joint["valid"] = True
            joints[name] = joint
        return joints

    def close(self) -> None:
        """Release the MediaPipe graph."""
        self.pose.close()
