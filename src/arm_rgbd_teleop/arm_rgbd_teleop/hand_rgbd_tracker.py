"""RGB-D hand segmentation, metric palm pose, and geometric gestures."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from concurrent.futures import Future, ThreadPoolExecutor
import math
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .camera_depth import CameraIntrinsics
from .filters import QuaternionStabilizer, quaternion_angle, quaternion_slerp
from .pose_decoupler import PoseDecoupler


# Lưu toàn bộ kết quả ước lượng bàn tay trong 1 frame (vị trí 3D, hướng, kẹp, dữ liệu debug).
@dataclass
class HandObservation:
    """One hand estimate; missing position means the hand is not tracked."""

    mask: np.ndarray
    position_m: np.ndarray | None = None
    raw_position_m: np.ndarray | None = None
    quaternion_xyzw: np.ndarray | None = None
    center_uv: tuple[int, int] | None = None
    palm_radius_px: float = 0.
    area_px: int = 0
    solidity: float = 0.
    circularity: float = 0.
    defect_count: int = 0
    defect_points: tuple[tuple[int, int], ...] = ()
    contour: np.ndarray | None = None
    hull: np.ndarray | None = None
    gesture_raw: str | None = None
    depth_cut_m: tuple[float, float] | None = None
    histogram: np.ndarray | None = None
    histogram_edges: np.ndarray | None = None
    timings_ms: dict[str, float] | None = None
    orientation_mode: str = ""
    mp_ok: bool = False
    gripper: float | None = None
    gripper_close: float | None = None
    palm_landmarks: np.ndarray | None = None
    is_calib_pose: bool = False
    is_holding: bool = False
    tracking_mode: str = "SEARCH"
    roi_box: tuple[int, int, int, int] | None = None
    landmarks_uv: np.ndarray | None = None
    palm_core_roi: tuple[int, int, np.ndarray] | None = None
    valid_depth_pixels: int = 0
    jaw_thumb_uv: tuple[float, float] | None = None
    jaw_fingers_uv: tuple[float, float] | None = None
    jaw_roll_rad: float | None = None
    jaw_span_px: float = 0.0
    jaw_span_ok: bool = False
    pitch_z_hold_active: bool = False
    orientation_edge_clipped: bool = False
    orientation_frozen: bool = False
    pos_untrusted: bool = False
    rot_lock_active: bool = False
    sphere_holding: bool = False
    claw_ratio: float | None = None
    claw_thumb_tip_uv: tuple[float, float] | None = None
    claw_four_tips_uv: tuple[float, float] | None = None
    thumb_visibility: float = 1.0
    thumb_occluded: bool = False
    sphere_ratio: float | None = None
    sphere_center_uv: tuple[float, float] | None = None
    sphere_radius_px: float | None = None
    wrist_pitch_3d_rad: float | None = None
    wrist_roll_3d_rad: float | None = None
    anchor_uv: tuple[float, float] | None = None
    depth_status: str = ""
    raw_depth_m: float | None = None
    gripper_filter_state: str = ""


# Chiếu điểm ảnh (u, v) kèm độ sâu z sang tọa độ 3D (x, y, z) hệ camera (mét).
def deproject(u: int, v: int, z: float, intr: CameraIntrinsics) -> np.ndarray:
    """Project an aligned pixel into camera coordinates in meters."""
    if intr.fx <= 0 or intr.fy <= 0 or z <= 0 or not math.isfinite(z):
        raise ValueError("Invalid depth or intrinsics")
    return np.array([(u - intr.ppx) * z / intr.fx,
                     (v - intr.ppy) * z / intr.fy, z], dtype=float)


# Lấy các điểm độ sâu hợp lệ ở lõi lòng bàn tay và loại ngoại lai bằng MAD.
def _core_depth_samples(mask: np.ndarray, depth: np.ndarray, config: dict
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Keep valid depth in the inner palm and reject outliers by MAD."""
    padded = cv2.copyMakeBorder((mask > 0).astype(np.uint8), 1, 1, 1, 1,
                                cv2.BORDER_CONSTANT, value=0)
    distances = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    radius = float(cv2.minMaxLoc(distances)[1])
    if radius < 1.0:
        return None
    valid = ((mask > 0) & np.isfinite(depth) &
             (depth >= float(config.get("z_min", 0.0))) &
             (depth <= float(config.get("z_max", np.inf))) & (depth > 0))
    core = valid & (distances >= float(config.get("palm_core_fraction", 0.55)) * radius)
    ys, xs = np.nonzero(core)
    minimum = int(config.get("palm_min_valid_pixels", 15))
    if len(xs) < minimum:
        ys, xs = np.nonzero(valid & (distances > 0))
        if len(xs) < minimum:
            return None
    zs = depth[ys, xs].astype(np.float32)
    median = np.median(zs)
    mad = np.median(np.abs(zs - median))
    tolerance = float(np.clip(float(config.get("palm_mad_sigma", 3.0)) * 1.4826 * mad,
                              float(config.get("palm_min_inlier_delta_m", 0.006)),
                              float(config.get("palm_max_inlier_delta_m", 0.04))))
    keep = np.abs(zs - median) <= tolerance
    if np.count_nonzero(keep) < minimum:
        return None
    return ys[keep], xs[keep], zs[keep], distances, radius


# Tính tâm 3D của lòng bàn tay từ vùng lõi đã lọc nhiễu (trọng số theo bình phương khoảng cách).
def palm_center(mask: np.ndarray, depth_m: np.ndarray, intr: CameraIntrinsics,
                previous_uv: tuple[int, int] | None = None,
                core_config: dict | None = None, debug: dict | None = None
                ) -> tuple[tuple[int, int], float, np.ndarray] | None:
    """Deproject a MAD-cleaned palm core with aligned camera intrinsics."""
    if mask.shape != depth_m.shape or not np.any(mask):
        return None
    mask_y, mask_x = np.nonzero(mask)
    x0, x1 = int(mask_x.min()), int(mask_x.max()) + 1
    y0, y1 = int(mask_y.min()), int(mask_y.max()) + 1
    cached = None if debug is None else debug.get("precomputed")
    if cached is None:
        samples = _core_depth_samples(mask[y0:y1, x0:x1], depth_m[y0:y1, x0:x1],
                                      core_config or {})
    else:
        x0, y0, samples = cached
        y1 = y0 + samples[3].shape[0]
        x1 = x0 + samples[3].shape[1]
    if samples is None:
        return None
    ys, xs, zs, distances, radius = samples
    weights = distances[ys, xs].astype(np.float32) ** 2
    weight_sum = float(np.sum(weights))
    if weight_sum <= 1e-12:
        return None
    xs, ys = xs + x0, ys + y0
    u = float(np.sum(weights * xs) / weight_sum)
    v = float(np.sum(weights * ys) / weight_sum)
    percentile = float(np.clip((core_config or {}).get("depth_percentile", 50.0), 0.0, 100.0))
    z = float(np.percentile(zs, percentile))
    x_m = (u - intr.ppx) * z / intr.fx
    y_m = (v - intr.ppy) * z / intr.fy
    if debug is not None:
        debug["valid_pixels"] = len(zs)
        if debug.get("capture_mask", False):
            core_mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            core_mask[ys - y0, xs - x0] = 255
            debug["core_roi"] = (x0, y0, core_mask)
    return (int(round(u)), int(round(v))), radius, np.array([x_m, y_m, z], dtype=np.float32)


# Đo đặc trưng hình học contour (độ đặc, độ tròn, khuyết lõm) để nhận diện cử chỉ cổ điển.
def gesture_features(mask: np.ndarray, radius: float, config: dict
                     ) -> tuple[float, float, int, tuple[tuple[int, int], ...], np.ndarray | None, np.ndarray | None, str | None]:
    """Measure solidity, circularity and deep acute convexity defects."""
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0., 0., 0, (), None, None, None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    perimeter = cv2.arcLength(contour, True)
    solidity = float(area / hull_area) if hull_area > 0 else 0.
    circularity = float(4 * math.pi * area / perimeter ** 2) if perimeter > 0 else 0.
    points: list[tuple[int, int]] = []
    if len(contour) >= 4:
        indices = cv2.convexHull(contour, returnPoints=False)
        if indices is not None and len(indices) >= 3 and len(contour) >= 4:
            try:
                defects = cv2.convexityDefects(contour, indices)
            except cv2.error:
                defects = None
            if defects is not None:
                for start, end, far, depth_fixed in defects.reshape(-1, 4):
                    a, b, c = (contour[i, 0].astype(float) for i in (start, end, far))
                    va, vb = a - c, b - c
                    denom = np.linalg.norm(va) * np.linalg.norm(vb)
                    angle = math.degrees(math.acos(float(np.clip(np.dot(va, vb) / denom, -1., 1.)))) if denom > 1e-9 else 180.
                    if angle < 90. and depth_fixed / 256. > config.get("defect_depth_ratio", 0.4) * radius:
                        points.append(tuple(contour[far, 0]))
    count = len(points)
    if solidity > config.get("close_solidity", 0.84) and count <= config.get("close_max_defects", 1):
        gesture = "CLOSE"
    elif solidity < config.get("open_solidity", 0.72) or count >= config.get("open_min_defects", 2):
        gesture = "OPEN"
    else:
        gesture = None
    return solidity, circularity, count, tuple(points), contour, hull, gesture


# Dựng hệ trục hướng mặt phẳng lòng bàn tay từ 3 điểm mốc 3D (0, 5, 17).
def palm_plane_orientation(points: tuple[np.ndarray, np.ndarray, np.ndarray],
                           previous_rotation: np.ndarray | None = None,
                           min_span_m: float = 0.015) -> np.ndarray | None:
    """Choose the continuous right-handed palm frame while allowing full tilt."""
    p0, p5, p17 = points
    v1, v2 = p5 - p0, p17 - p0
    if min(np.linalg.norm(v1), np.linalg.norm(v2), np.linalg.norm(p5 - p17)) < min_span_m:
        return None
    y = 0.5 * (p5 + p17) - p0
    side = p5 - p17
    z = np.cross(side, y)
    if (np.linalg.norm(z) < 1e-7 or np.linalg.norm(y) < 1e-7 or
            np.linalg.norm(z) / (np.linalg.norm(side) * np.linalg.norm(y)) < 0.15):
        return None
    z, y = z / np.linalg.norm(z), y / np.linalg.norm(y)
    if previous_rotation is not None and np.dot(z, Rotation.from_quat(previous_rotation).as_matrix()[:, 2]) < 0:
        z = -z
    x = np.cross(y, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Rotation.from_matrix(np.column_stack((x, y, z))).as_quat()


# Tính tỉ lệ bán kính hình cầu 5 đầu ngón chia kích thước lòng bàn tay (bất biến khoảng cách).
def compute_bounding_sphere_ratio(landmarks: np.ndarray) -> tuple[float, float, float] | None:
    """Compute scale-invariant fingertip bounding-sphere ratio R_sphere / L_palm in 3D."""
    lm = np.asarray(landmarks, dtype=np.float32)
    if lm.shape != (21, 3) or not np.all(np.isfinite(lm)):
        return None
    p_palm = np.mean(lm[[0, 5, 9, 13, 17]], axis=0)
    l_palm = float(np.mean(np.linalg.norm(lm[[5, 9, 13, 17]] - lm[0], axis=1)))
    if l_palm < 1e-6:
        return None
    tip_dists = np.linalg.norm(lm[[4, 8, 12, 16, 20]] - p_palm, axis=1)
    r_sphere = float(np.mean(tip_dists))
    sphere_ratio = r_sphere / max(l_palm, 1e-6)
    return float(sphere_ratio), float(r_sphere), float(l_palm)


# Tính góc cụp/ngửa (Pitch) và xoay cổ tay đã khử chéo (Roll) từ khung xương bàn tay 3D.
def compute_wrist_pitch_roll_3d(
    landmarks: np.ndarray, handedness: str | None = None
) -> tuple[float, float] | None:
    """Compute decoupled 3D wrist pitch (J4) and pitch-compensated roll (J6) from rigid palm skeleton.

    MediaPipe camera frame (+X right, +Y down, +Z into scene away from camera):
      - Horizontal pointing at camera: v_fwd = (0, 0, -1) -> pitch = 0 rad
      - Wrist pitched up (palm faces camera, fingers up): v_fwd = (0, -1, 0) -> pitch = +pi/2
      - Wrist pitched down (back of hand faces camera, fingers down): v_fwd = (0, +1, 0) -> pitch = -pi/2
    """
    lm = np.asarray(landmarks, dtype=np.float32)
    if lm.shape != (21, 3) or not np.all(np.isfinite(lm)):
        return None
    v_fwd = np.mean(lm[[5, 9, 13, 17]], axis=0) - lm[0]
    fwd_norm = float(np.linalg.norm(v_fwd))
    if fwd_norm < 1e-6:
        return None
    v_fwd = v_fwd / fwd_norm
    pitch_rad = math.asin(float(np.clip(-float(v_fwd[1]), -1.0, 1.0)))

    v_side = lm[5] - lm[17]
    side_norm = float(np.linalg.norm(v_side))
    if side_norm < 1e-6:
        return None
    v_side /= side_norm
    if handedness == "Left":
        v_side = -v_side
    c, s = math.cos(pitch_rad), math.sin(pitch_rad)
    side_y = c * float(v_side[1]) - s * float(v_side[2])
    roll_rad = math.atan2(side_y, float(v_side[0]))
    return float(pitch_rad), float(roll_rad)


# Dựng ma trận quay 3 trục trực chuẩn của bàn tay và đo độ mở càng cua 3D.
def hand_frame(landmarks: np.ndarray, handedness: str | None = None,
               previous_palm: np.ndarray | None = None
               ) -> tuple[np.ndarray, bool, float] | None:
    """Measure palm orientation and relative claw aperture in 3D."""
    lm = np.asarray(landmarks, dtype=np.float32)
    if lm.shape != (21, 3) or not np.all(np.isfinite(lm)):
        return None
    x_fwd = np.mean(lm[[5, 9, 13, 17]], axis=0) - lm[0]
    x_len = np.linalg.norm(x_fwd)
    if x_len < 1e-7:
        return None
    x_fwd /= x_len
    # Giữ Y_thumb luôn bám thẳng theo LM[5] - LM[17] (hướng về ngón cái thật), không tự lật theo handedness.
    y_thumb = lm[5] - lm[17]
    y_thumb -= np.dot(y_thumb, x_fwd) * x_fwd
    side_len = np.linalg.norm(y_thumb)
    if side_len < 1e-7:
        return None
    y_thumb /= side_len
    z_back = np.cross(x_fwd, y_thumb)
    z_len = np.linalg.norm(z_back)
    if z_len < 1e-7:
        return None
    z_back /= z_len
    rotation = np.column_stack((x_fwd, y_thumb, z_back)).astype(np.float32)
    calib_pose = bool(x_fwd[2] < -0.75 and abs(x_fwd[1]) < 0.35)
    palm_scale = max(float(np.linalg.norm(lm[9] - lm[0])), 1e-4)
    d_3d = min(float(np.linalg.norm(lm[4] - lm[8])),
               float(np.linalg.norm(lm[4] - lm[12]))) / palm_scale
    return Rotation.from_matrix(rotation).as_quat(), calib_pose, float(d_3d)


# Lấy trung vị độ sâu trong vòng tròn quanh 1 landmark, kẹp gần độ sâu lòng bàn tay.
def landmark_depth(mask: np.ndarray, depth_m: np.ndarray, u: int, v: int,
                   palm_depth_m: float, radius_px: int = 8,
                   max_delta_m: float = 0.08) -> float | None:
    """Median depth inside a circular hand-mask patch, clamped to palm depth."""
    if mask.shape != depth_m.shape or not (0 <= u < mask.shape[1] and 0 <= v < mask.shape[0]):
        return None
    y0, y1 = max(0, v - radius_px), min(mask.shape[0], v + radius_px + 1)
    x0, x1 = max(0, u - radius_px), min(mask.shape[1], u + radius_px + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    circle = (xx - u) ** 2 + (yy - v) ** 2 <= radius_px ** 2
    patch = depth_m[y0:y1, x0:x1]
    valid = circle & (mask[y0:y1, x0:x1] > 0) & np.isfinite(patch) & (patch > 0)
    values = patch[valid]
    if values.size < 3:
        return None
    estimate = float(np.median(values))
    return palm_depth_m if abs(estimate - palm_depth_m) > max_delta_m else estimate


# Hòa trộn hướng cổ tay thích nghi từ mặt phẳng lòng bàn tay depth bằng SVD (giảm nén góc MediaPipe khi cụp sâu).
def fuse_palm_plane_svd(depth_m: np.ndarray, palm_mask: np.ndarray,
                        palm_depth_m: float, intr: CameraIntrinsics,
                        world_quat: np.ndarray, config: dict
                        ) -> tuple[np.ndarray, float, float]:
    """Fuse MediaPipe palm orientation with an SVD-fitted metric 3D depth plane on SO(3)."""
    if (palm_mask.shape != depth_m.shape or intr.fx <= 0 or intr.fy <= 0 or
            not math.isfinite(palm_depth_m) or palm_depth_m <= 0.0 or
            not np.all(np.isfinite(world_quat)) or float(np.linalg.norm(world_quat)) < 1e-8):
        return world_quat, 0.0, 0.0
    stride = max(1, int(config.get("plane_stride", 2)))
    min_points = int(config.get("plane_min_points", 40))
    max_delta = float(config.get("plane_max_depth_delta_m", 0.06))
    sub_mask = palm_mask[::stride, ::stride]
    sub_depth = depth_m[::stride, ::stride]
    valid = ((sub_mask > 0) & np.isfinite(sub_depth) & (sub_depth > 0.0) &
             (np.abs(sub_depth - palm_depth_m) <= max_delta))
    ys, xs = np.nonzero(valid)
    if xs.size < min_points:
        return world_quat, 0.0, 0.0
    u = (xs * stride).astype(np.float32)
    v = (ys * stride).astype(np.float32)
    z = sub_depth[ys, xs].astype(np.float32)
    points = np.column_stack(((u - intr.ppx) * z / intr.fx,
                              (v - intr.ppy) * z / intr.fy, z)).astype(np.float32)
    med_z = float(np.median(z))
    mad_z = float(np.median(np.abs(z - med_z)))
    z_tol = max(0.012, 2.5 * 1.4826 * mad_z)
    keep = np.abs(z - med_z) <= z_tol
    points = points[keep]
    if points.shape[0] < min_points:
        return world_quat, 0.0, 0.0
    center = np.mean(points, axis=0)
    _, s, vt = np.linalg.svd(points - center, full_matrices=False)
    if s.size < 3 or not (np.all(np.isfinite(s)) and np.all(np.isfinite(vt))):
        return world_quat, 0.0, 0.0
    aspect = float(s[1] / max(float(s[0]), 1e-6))
    planarity = float(1.0 - float(s[2]) / max(float(s[1]), 1e-6))
    min_pl = float(config.get("plane_min_planarity", 0.65))
    if aspect < 0.25 or planarity < min_pl:
        return world_quat, planarity, 0.0
    z_new = vt[2].astype(np.float64)
    z_norm = float(np.linalg.norm(z_new))
    if z_norm < 1e-6:
        return world_quat, planarity, 0.0
    z_new /= z_norm
    r_mp = Rotation.from_quat(world_quat).as_matrix()
    if float(np.dot(z_new, r_mp[:, 2])) < 0.0:
        z_new = -z_new
    if abs(float(z_new[2])) < float(config.get("plane_min_facing_z", 0.45)):
        return world_quat, planarity, 0.0
    x_mp = r_mp[:, 0].astype(np.float64)
    x_new = x_mp - float(np.dot(x_mp, z_new)) * z_new
    x_norm = float(np.linalg.norm(x_new))
    if x_norm < 1e-4:
        return world_quat, planarity, 0.0
    x_new /= x_norm
    y_new = np.cross(z_new, x_new)
    y_norm = float(np.linalg.norm(y_new))
    if y_norm < 1e-6:
        return world_quat, planarity, 0.0
    y_new /= y_norm
    q_plane = Rotation.from_matrix(np.column_stack((x_new, y_new, z_new))).as_quat()
    max_angle = np.deg2rad(float(config.get("plane_max_angle_deg", 55.0)))
    if quaternion_angle(q_plane, world_quat) > max_angle:
        return world_quat, planarity, 0.0
    conf = float(np.clip((planarity - min_pl) / max(0.92 - min_pl, 1e-3), 0.0, 1.0))
    w = float(np.clip(float(config.get("plane_fusion_alpha_max", 0.78)), 0.0, 0.90)) * conf
    return quaternion_slerp(world_quat, q_plane, w), planarity, w


# Hiệu chỉnh nhẹ hướng bàn tay MediaPipe bằng tọa độ 3D đo thực từ cảm biến độ sâu.
def fuse_palm_orientation(world_points: np.ndarray, pixels_uv: np.ndarray,
                          depth_m: np.ndarray, palm_mask: np.ndarray,
                          palm_depth_m: float, intr: CameraIntrinsics,
                          world_quat: np.ndarray, config: dict
                          ) -> np.ndarray:
    """Use consistent metric palm samples to gently correct a world-landmark frame."""
    if (world_points.shape != (5, 3) or pixels_uv.shape != (5, 2) or
            intr.fx <= 0 or intr.fy <= 0 or not np.all(np.isfinite(world_points)) or
            not np.all(np.isfinite(pixels_uv))):
        return world_quat
    radius = int(config.get("landmark_depth_radius_px", 8))
    max_delta = float(config.get("landmark_max_depth_delta_m", 0.08))
    sampled_z = []
    for uv in pixels_uv:
        u, v = np.rint(uv).astype(int)
        sampled_z.append(landmark_depth(palm_mask, depth_m, u, v,
                                         palm_depth_m, radius, max_delta))
    measured_ok = np.array([z is not None for z in sampled_z])
    if np.count_nonzero(measured_ok) < int(config.get("fusion_min_landmarks", 4)):
        return world_quat
    observed_z = np.asarray([z for z in sampled_z if z is not None], dtype=np.float32)
    if np.ptp(observed_z) > float(config.get("fusion_max_depth_spread_m", 0.08)):
        return world_quat
    # Missing knuckles inherit the measured palm depth plus MediaPipe's relative Z.
    world_z_ref = float(np.median(world_points[measured_ok, 2]))
    z = np.asarray([sample if sample is not None else
                    palm_depth_m + float(world_points[i, 2]) - world_z_ref
                    for i, sample in enumerate(sampled_z)], dtype=np.float32)
    measured = np.column_stack(((pixels_uv[:, 0] - intr.ppx) * z / intr.fx,
                                (pixels_uv[:, 1] - intr.ppy) * z / intr.fy, z)).astype(np.float32)
    x = world_points - np.mean(world_points, axis=0)
    y = measured - np.mean(measured, axis=0)
    u, singular, vt = np.linalg.svd(x.T @ y)
    if singular[1] < 1e-8:
        return world_quat
    correction = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    if not np.all(np.isfinite(correction)):
        return world_quat
    candidate = (Rotation.from_matrix(correction.T) * Rotation.from_quat(world_quat)).as_quat()
    max_angle = np.deg2rad(float(config.get("fusion_max_angle_deg", 25.0)))
    if quaternion_angle(candidate, world_quat) > max_angle:
        return world_quat
    return quaternion_slerp(world_quat, candidate,
                            float(np.clip(config.get("fusion_alpha", 0.20), 0.0, 1.0)))


# Lớp chính theo dõi 1 bàn tay từ ảnh RGB-D và ước lượng tư thế 6-DOF + trạng thái kẹp.
class HandRGBDTracker:
    """Track one foreground hand and estimate its camera-frame six-DOF pose."""

    # Khởi tạo trạng thái tracking, các bộ lọc mượt và nạp MediaPipe Hands nếu cần.
    def __init__(self, config: dict):
        self.config = config
        self.orientation_mode = config["orientation"]["mode"]
        self.previous_rotation: np.ndarray | None = None
        self.rotation_filter = QuaternionStabilizer(config["filters"])
        self._hands = None
        self._executor: ThreadPoolExecutor | None = None
        self._future: Future | None = None
        self._landmarks: tuple[tuple[float, float], ...] | None = None
        self._last_mp_points: np.ndarray | None = None
        self._mp_cache_age: int = 0
        self._last_mp_frame: np.ndarray | None = None
        self._last_landmarks_uv: np.ndarray | None = None
        self._last_world_landmarks: np.ndarray | None = None
        self._blend_landmarks_uv: np.ndarray | None = None
        self._blend_world_landmarks: np.ndarray | None = None
        self._blend_position_m: np.ndarray | None = None
        self._reacquire_blend_remaining = 0
        self._reacquire_pos_blend_remaining = 0
        self._had_track_loss = False
        med_win = max(1, int(config["segmentation"].get("position_median_window", 5)))
        self._position_median_buf: deque[np.ndarray] = deque(maxlen=med_win)
        self._gripper_open_buf: deque[float] = deque(maxlen=7)
        self._last_jaw_roll_rad: float | None = None
        self._jaw_roll_glitch_frames = 0
        self._jaw_roll_glitch_candidate: float | None = None
        self._last_plane_planarity: float = 0.0
        self._last_plane_weight: float = 0.0
        self._pending_core: tuple[int, int, tuple] | None = None
        self._last_palm_world_5: np.ndarray | None = None
        self._roi_velocity_uv = np.zeros(2, dtype=np.float32)
        self._roi_velocity_z = 0.0
        self._velocity_center_uv: tuple[int, int] | None = None
        self._velocity_depth_m: float | None = None
        self._detection_gap_frames = 1
        self._roi_bbox: tuple[int, int, int, int] | None = None
        self._current_roi_box: tuple[int, int, int, int] | None = None
        self._current_tracking_mode = "SEARCH"
        self.lost_frames = 0
        self.debug_overlay = bool(config.get("debug", {}).get("show_overlay", False))
        self._core_config = {**config["segmentation"],
                             "z_min": config["depth"]["z_min"],
                             "z_max": config["depth"]["z_max"]}
        self._stable_handedness: str | None = None
        self._handedness_candidate: str | None = None
        self._handedness_votes = 0
        self._prev_e_palm: np.ndarray | None = None
        self._last_gripper: float | None = None
        self._last_gripper_close: float | None = None
        self._last_claw_ratio: float | None = None
        self._last_sphere_ratio: float | None = None
        self._last_wrist_pitch_3d: float | None = None
        self._last_wrist_roll_3d: float | None = None
        self._last_pitch_angle: float | None = None
        self._last_roll_angle: float | None = None
        self._pitch_glitch_frames = 0
        self._roll_glitch_frames = 0
        self._pitch_angle_buf: deque[float] = deque(maxlen=5)
        self._roll_angle_buf: deque[float] = deque(maxlen=5)
        self._pitch_filtered: float | None = None
        self._roll_filtered: float | None = None
        self._last_palm_landmarks: np.ndarray | None = None
        self._grip_closed = False
        self._grip_latched = False
        self._grip_release_count = 0
        self._gripper_filter_state = "LOCKED"
        self._gripper_settle_since: float | None = None
        self._gripper_last_update_t: float | None = None
        self._prev_thumb_tip_3d: np.ndarray | None = None
        self._prev_four_tips_3d: np.ndarray | None = None
        self._thumb_visibility: float = 1.0
        self._thumb_occluded: bool = False
        self._prev_open_4f_backup: float | None = None
        self._occ_ref_4f: float | None = None
        self._last_calib_pose = False
        self._last_valid_pose: tuple | None = None
        self._last_valid_time: float | None = None
        self.previous_center_uv: tuple[int, int] | None = None
        self.previous_depth_m: float | None = None
        self._pending_anchor: tuple[float, float, float, int, str] | None = None
        self._depth_glitch_frames = 0
        self._anchor_uv: tuple[float, float] | None = None
        self._depth_status = ""
        self._raw_depth_last: float | None = None
        self._filtered_depth_last: float | None = None
        self._pitch_z_hold_active: bool = False
        self._pitch_z_hold_val: float | None = None
        self._pitch_z_last_out: float | None = None
        self._z_pitch_offset: float = 0.0
        self._pitch_z_hist: deque[tuple[float, float]] = deque(maxlen=12)
        self._pitch_z_settle_since: float | None = None
        self._clean_orient_buf: deque[tuple[np.ndarray, float | None, float | None, float | None]] = deque(maxlen=3)
        self._orient_frozen: bool = False
        self._frozen_orient: tuple[np.ndarray, float | None, float | None, float | None] | None = None
        self._orient_safe_streak: int = 0
        self._prev_mp_ok: bool = False
        self._pose_decoupler = PoseDecoupler(config.get("pose_decoupler", {}))
        grip_cfg = config.get("gripper", {})
        self._pc_radius_open_m = float(grip_cfg.get("rescue_open_radius_m", 0.095))
        self._pc_radius_closed_m = float(grip_cfg.get("rescue_closed_radius_m", 0.052))
        self._rescue_active = False
        self._rescue_sphere_center_uv: tuple[float, float] | None = None
        self._rescue_sphere_radius_px: float | None = None
        self._rescue_center_uv: tuple[float, float] | None = None
        self._rescue_depth_m: float | None = None
        self._pc_cal_counter = 0
        self._active_intr: CameraIntrinsics | None = None
        self.previous_palm_radius_px = 0.
        self.lock_misses = 0
        self._landmark_depth_offsets_m: list[float | None] = [None, None, None]
        self._mp_calls = 0
        if (self.orientation_mode == "hybrid_palm_plane" or
                config["segmentation"].get("mode") == "mediapipe_depth"):
            self._init_hands()

    # Nạp model MediaPipe Hands và tạo luồng chạy nền (nếu bật bất đồng bộ).
    def _init_hands(self) -> None:
        try:
            import mediapipe as mp
            seg_cfg = self.config.get("segmentation", {})
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=int(seg_cfg.get("max_num_hands", 1)),
                model_complexity=int(seg_cfg.get("mp_model_complexity", 0)),
                min_detection_confidence=float(seg_cfg.get("mp_min_detection_confidence", 0.30)),
                min_tracking_confidence=float(seg_cfg.get("mp_min_tracking_confidence", 0.25)),
            )
            if self.config["orientation"].get("landmark_async", True):
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="palm_landmarks")
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("MediaPipe Hands is required for hybrid_palm_plane") from exc

    # Đổi chế độ ước lượng hướng tay (MediaPipe / PCA / tắt) và xóa lịch sử cũ.
    def set_orientation_mode(self, mode: str) -> None:
        """Switch between landmark palm plane and depth-only PCA."""
        if mode not in ("hybrid_palm_plane", "pca_3d", "none"):
            raise ValueError("Unsupported orientation mode")
        self.orientation_mode = mode
        self.previous_rotation = None
        self.rotation_filter.reset()
        self._landmarks = None
        self._last_mp_points = None
        self._mp_cache_age = 0
        self._last_mp_frame = None
        self._last_landmarks_uv = None
        self._last_world_landmarks = None
        self._blend_landmarks_uv = None
        self._blend_world_landmarks = None
        self._blend_position_m = None
        self._reacquire_blend_remaining = 0
        self._reacquire_pos_blend_remaining = 0
        self._had_track_loss = False
        self._position_median_buf.clear()
        self._last_jaw_roll_rad = None
        self._jaw_roll_glitch_frames = 0
        self._jaw_roll_glitch_candidate = None
        self._pending_core = None
        self._last_palm_world_5 = None
        self._roi_velocity_uv[:] = 0
        self._roi_velocity_z = 0.0
        self._velocity_center_uv = None
        self._velocity_depth_m = None
        self._detection_gap_frames = 1
        self._roi_bbox = None
        self._current_roi_box = None
        self._current_tracking_mode = "SEARCH"
        self.lost_frames = 0
        self._stable_handedness = None
        self._handedness_candidate = None
        self._handedness_votes = 0
        self._prev_e_palm = None
        self._last_gripper = None
        self._last_gripper_close = None
        self._last_claw_ratio = None
        self._last_sphere_ratio = None
        self._last_wrist_pitch_3d = None
        self._last_wrist_roll_3d = None
        self._last_pitch_angle = None
        self._last_roll_angle = None
        self._pitch_glitch_frames = 0
        self._roll_glitch_frames = 0
        self._pitch_angle_buf.clear()
        self._roll_angle_buf.clear()
        self._pitch_filtered = None
        self._roll_filtered = None
        self._last_palm_landmarks = None
        self._grip_closed = False
        self._grip_latched = False
        self._grip_release_count = 0
        self._gripper_open_buf.clear()
        self._gripper_filter_state = "LOCKED"
        self._gripper_settle_since = None
        self._gripper_last_update_t = None
        self._prev_thumb_tip_3d = None
        self._prev_four_tips_3d = None
        self._thumb_visibility = 1.0
        self._thumb_occluded = False
        self._prev_open_4f_backup = None
        self._occ_ref_4f = None
        self._last_calib_pose = False
        self._last_valid_pose = None
        self._last_valid_time = None
        self._landmark_depth_offsets_m = [None, None, None]
        self._pending_anchor = None
        self._depth_glitch_frames = 0
        self._anchor_uv = None
        self._depth_status = ""
        self._raw_depth_last = None
        self._filtered_depth_last = None
        self.reset_pitch_z_offset()
        self._reset_edge_orient_freeze()
        self._rescue_active = False
        self._rescue_sphere_center_uv = None
        self._rescue_sphere_radius_px = None
        self._rescue_center_uv = None
        self._rescue_depth_m = None
        if mode == "hybrid_palm_plane" and self._hands is None:
            self._init_hands()

    # Giải phóng tài nguyên MediaPipe và thread pool khi tắt chương trình.
    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    # Xóa sạch toàn bộ lịch sử tracking, bộ lọc mượt và trạng thái kẹp.
    def reset(self) -> None:
        """Clear tracking, landmark, and orientation history."""
        self.previous_rotation = None
        self.rotation_filter.reset()
        self._landmarks = None
        self._last_mp_points = None
        self._mp_cache_age = 0
        self._last_mp_frame = None
        self._last_landmarks_uv = None
        self._last_world_landmarks = None
        self._blend_landmarks_uv = None
        self._blend_world_landmarks = None
        self._blend_position_m = None
        self._reacquire_blend_remaining = 0
        self._reacquire_pos_blend_remaining = 0
        self._had_track_loss = False
        self._position_median_buf.clear()
        self._last_jaw_roll_rad = None
        self._jaw_roll_glitch_frames = 0
        self._jaw_roll_glitch_candidate = None
        self._pending_core = None
        self._last_palm_world_5 = None
        self._roi_velocity_uv[:] = 0
        self._roi_velocity_z = 0.0
        self._velocity_center_uv = None
        self._velocity_depth_m = None
        self._detection_gap_frames = 1
        self._roi_bbox = None
        self._current_roi_box = None
        self._current_tracking_mode = "SEARCH"
        self.lost_frames = 0
        self._stable_handedness = None
        self._handedness_candidate = None
        self._handedness_votes = 0
        self._prev_e_palm = None
        self._last_gripper = None
        self._last_gripper_close = None
        self._last_claw_ratio = None
        self._last_sphere_ratio = None
        self._last_wrist_pitch_3d = None
        self._last_wrist_roll_3d = None
        self._last_pitch_angle = None
        self._last_roll_angle = None
        self._pitch_glitch_frames = 0
        self._roll_glitch_frames = 0
        self._pitch_angle_buf.clear()
        self._roll_angle_buf.clear()
        self._pitch_filtered = None
        self._roll_filtered = None
        self._last_palm_landmarks = None
        self._grip_closed = False
        self._grip_latched = False
        self._grip_release_count = 0
        self._gripper_open_buf.clear()
        self._gripper_filter_state = "LOCKED"
        self._gripper_settle_since = None
        self._gripper_last_update_t = None
        self._prev_thumb_tip_3d = None
        self._prev_four_tips_3d = None
        self._thumb_visibility = 1.0
        self._thumb_occluded = False
        self._prev_open_4f_backup = None
        self._occ_ref_4f = None
        self._last_calib_pose = False
        self._last_valid_pose = None
        self._last_valid_time = None
        self.previous_center_uv = None
        self.previous_depth_m = None
        self.previous_palm_radius_px = 0.
        self.lock_misses = 0
        self._landmark_depth_offsets_m = [None, None, None]
        self._pending_anchor = None
        self._depth_glitch_frames = 0
        self._anchor_uv = None
        self._depth_status = ""
        self._raw_depth_last = None
        self._filtered_depth_last = None
        self.reset_pitch_z_offset()
        self._reset_edge_orient_freeze()
        grip_cfg = self.config.get("gripper", {})
        self._pc_radius_open_m = float(grip_cfg.get("rescue_open_radius_m", 0.095))
        self._pc_radius_closed_m = float(grip_cfg.get("rescue_closed_radius_m", 0.052))
        self._rescue_active = False
        self._rescue_sphere_center_uv = None
        self._rescue_sphere_radius_px = None
        self._rescue_center_uv = None
        self._rescue_depth_m = None
        self._active_intr = None

    # Xóa độ lệch bù độ sâu do gập/ngẩng cổ tay (gọi khi bấm Home 'h' hoặc khi mất tay/re-acquire).
    def reset_pitch_z_offset(self) -> None:
        self._pitch_z_hold_active = False
        self._pitch_z_hold_val = None
        self._pitch_z_last_out = None
        self._z_pitch_offset = 0.0
        self._pitch_z_hist.clear()
        self._pitch_z_settle_since = None
        if hasattr(self, "_pose_decoupler"):
            self._pose_decoupler.reset_home(None)

    # Lấy mốc Home mới cho PoseDecoupler 4 lớp (lưu ref_palm_size từ khung xương hiện tại khi bấm 'h').
    def reset_pose_decoupler_home(self) -> None:
        if hasattr(self, "_pose_decoupler"):
            self._pose_decoupler.reset_home(self._last_world_landmarks)

    # Xóa trạng thái đóng băng hướng khi chạm mép ảnh (Edge-Margin Orientation Freeze).
    def _reset_edge_orient_freeze(self) -> None:
        self._clean_orient_buf.clear()
        self._orient_frozen = False
        self._frozen_orient = None
        self._orient_safe_streak = 0
        self._prev_mp_ok = False

    # Kiểm tra 5 khớp cứng lòng bàn tay (LM[0, 5, 9, 13, 17]) có chạm sát mép khung hình không.
    @staticmethod
    def _is_edge_clipped(
        landmarks_uv: np.ndarray | None,
        frame_h: int,
        frame_w: int,
        bottom_ratio: float = 0.985,
        side_ratio: float = 0.025,
    ) -> bool:
        if landmarks_uv is None or landmarks_uv.shape != (21, 2) or frame_h <= 0 or frame_w <= 0:
            return False
        palm = landmarks_uv[[0, 5, 9, 13, 17]]
        u = palm[:, 0]
        v = palm[:, 1]
        return bool(np.any(
            (v > bottom_ratio * frame_h)
            | (v < side_ratio * frame_h)
            | (u < side_ratio * frame_w)
            | (u > (1.0 - side_ratio) * frame_w)
        ))

    # Đóng băng hướng Pitch/Roll tại frame sạch 2–3 frame trước khi chạm mép ảnh hoặc tụt mp_ok.
    def _apply_edge_orientation_freeze(self, out: HandObservation, frame_h: int, frame_w: int) -> None:
        seg_cfg = self.config.get("segmentation", {})
        bottom_ratio = float(seg_cfg.get("edge_hold_bottom_ratio", 0.985))
        side_ratio = float(seg_cfg.get("edge_hold_side_ratio", 0.025))
        edge_clipped = self._is_edge_clipped(
            out.landmarks_uv, frame_h, frame_w, bottom_ratio=bottom_ratio, side_ratio=side_ratio
        )
        out.orientation_edge_clipped = edge_clipped
        mp_dropped = bool(self._prev_mp_ok and not out.mp_ok)
        is_clean = bool(out.mp_ok and not edge_clipped and out.quaternion_xyzw is not None)
        cur_p3d = self._last_wrist_pitch_3d
        cur_r3d = self._last_wrist_roll_3d
        if edge_clipped or mp_dropped or (not out.mp_ok and self._orient_frozen):
            self._orient_safe_streak = 0
            if not self._orient_frozen:
                self._orient_frozen = True
                if len(self._clean_orient_buf) > 0:
                    # Rollback về frame sạch cũ nhất trong ring buffer 3 frame (2–3 frame trước khi chạm mép).
                    self._frozen_orient = self._clean_orient_buf[0]
                elif out.quaternion_xyzw is not None:
                    self._frozen_orient = (
                        out.quaternion_xyzw.copy(), out.jaw_roll_rad, cur_p3d, cur_r3d
                    )
        elif self._orient_frozen:
            if is_clean:
                self._orient_safe_streak += 1
                # Nhả [EDGE-HOLD] ngay sau 1 frame an toàn để góc Pitch bám lại tức thì.
                if self._orient_safe_streak >= 1:
                    self._orient_frozen = False
                    self._frozen_orient = None
                    self._orient_safe_streak = 0
                    self._clean_orient_buf.append(
                        (out.quaternion_xyzw.copy(), out.jaw_roll_rad, cur_p3d, cur_r3d)
                    )
            else:
                self._orient_safe_streak = 0
        elif is_clean:
            self._clean_orient_buf.append(
                (out.quaternion_xyzw.copy(), out.jaw_roll_rad, cur_p3d, cur_r3d)
            )
        if self._orient_frozen and self._frozen_orient is not None:
            fq, f_jaw, f_p3d, f_r3d = self._frozen_orient
            out.quaternion_xyzw = fq.copy()
            self.previous_rotation = fq.copy()
            if f_jaw is not None:
                out.jaw_roll_rad = f_jaw
            out.jaw_span_ok = False
            out.wrist_pitch_3d_rad = f_p3d
            out.wrist_roll_3d_rad = f_r3d
            out.orientation_frozen = True
        else:
            out.orientation_frozen = False

    # Giữ cố định trục Z đầu ra khi đang gập/ngẩng cổ tay (deg/s) và hấp thụ độ trôi vào z_pitch_offset.
    def _apply_pitch_z_hold(
        self, z_sensor_m: float, quaternion_xyzw: np.ndarray | None, now: float
    ) -> tuple[float, bool]:
        seg_cfg = self.config["segmentation"]
        if not bool(seg_cfg.get("pitch_z_hold_enabled", True)):
            self._pitch_z_hold_active = False
            return float(z_sensor_m), False
        # Tính góc pitch thực của bàn tay (độ) trực tiếp từ vector cổ tay->đốt ngón (x_fwd), tránh nhánh _stabilize_wrist_angles bị kẹt.
        cur_pitch_deg: float | None = None
        if quaternion_xyzw is not None and np.all(np.isfinite(quaternion_xyzw)):
            x_fwd = Rotation.from_quat(quaternion_xyzw).as_matrix()[:, 0]
            cur_pitch_deg = math.degrees(math.atan2(-float(x_fwd[1]), -float(x_fwd[2])))
        elif self._last_world_landmarks is not None and self._last_world_landmarks.shape == (21, 3):
            v_fwd = np.mean(self._last_world_landmarks[[5, 9, 13, 17]], axis=0) - self._last_world_landmarks[0]
            if float(np.linalg.norm(v_fwd)) > 1e-6:
                cur_pitch_deg = math.degrees(math.atan2(-float(v_fwd[1]), -float(v_fwd[2])))
        enter_deg_s = float(seg_cfg.get("pitch_z_hold_enter_deg_s", 12.0))
        exit_deg_s = float(seg_cfg.get("pitch_z_hold_exit_deg_s", 8.0))
        settle_s = float(seg_cfg.get("pitch_z_hold_settle_s", 0.15))
        rate_win_s = float(seg_cfg.get("pitch_z_hold_rate_window_s", 0.08))
        pitch_rate_deg_s = 0.0
        if cur_pitch_deg is not None:
            ref: tuple[float, float] | None = None
            for ts_h, ps_h in reversed(self._pitch_z_hist):
                ref = (ts_h, ps_h)
                if now - ts_h >= rate_win_s:
                    break
            if ref is not None and (now - ref[0]) > 1e-3:
                dt_p = float(now - ref[0])
                dp_deg = abs(math.degrees(math.atan2(
                    math.sin(math.radians(cur_pitch_deg - ref[1])),
                    math.cos(math.radians(cur_pitch_deg - ref[1])),
                )))
                pitch_rate_deg_s = dp_deg / dt_p
            self._pitch_z_hist.append((float(now), float(cur_pitch_deg)))
        z_corr = float(z_sensor_m) - self._z_pitch_offset
        if not self._pitch_z_hold_active:
            if pitch_rate_deg_s > enter_deg_s:
                self._pitch_z_hold_active = True
                self._pitch_z_hold_val = (
                    self._pitch_z_last_out if self._pitch_z_last_out is not None else z_corr
                )
                self._z_pitch_offset = float(z_sensor_m) - self._pitch_z_hold_val
                self._pitch_z_settle_since = None
                z_out_m = self._pitch_z_hold_val
            else:
                z_out_m = z_corr
        else:
            if self._pitch_z_hold_val is None:
                self._pitch_z_hold_val = z_corr
            self._z_pitch_offset = float(z_sensor_m) - self._pitch_z_hold_val
            z_out_m = self._pitch_z_hold_val
            if pitch_rate_deg_s < exit_deg_s:
                if self._pitch_z_settle_since is None:
                    self._pitch_z_settle_since = float(now)
                elif float(now) - self._pitch_z_settle_since >= settle_s:
                    self._pitch_z_hold_active = False
                    self._pitch_z_settle_since = None
                    z_out_m = float(z_sensor_m) - self._z_pitch_offset
            else:
                self._pitch_z_settle_since = None
        self._pitch_z_last_out = float(z_out_m)
        return float(z_out_m), bool(self._pitch_z_hold_active)

    # Chuỗi lọc kẹp dùng chung cho TRACK và DEPTH_RESCUE: Median-7 -> EMA -> LOCKED/MOVING -> giới hạn tốc độ.
    def _filter_gripper_open(self, raw_open: float) -> float:
        gripper_cfg = self.config.get("gripper", {})
        ema_alpha = float(np.clip(gripper_cfg.get("ema_alpha", 0.25), 0.05, 1.0))
        self._gripper_open_buf.append(float(np.clip(raw_open, 0.0, 1.0)))
        med_open = float(np.median(np.asarray(self._gripper_open_buf, dtype=np.float32)))
        prev_open = self._last_gripper
        now = time.monotonic()
        if prev_open is None:
            open_val = med_open
            self._gripper_filter_state = "LOCKED"
            self._gripper_settle_since = None
        else:
            candidate = ema_alpha * med_open + (1.0 - ema_alpha) * prev_open
            unlock_delta = float(gripper_cfg.get("lock_unlock_delta", 0.08))
            hold_deadband = float(gripper_cfg.get("lock_deadband", 0.03))
            if self._gripper_filter_state == "LOCKED" and abs(med_open - prev_open) < unlock_delta:
                open_val = prev_open
                self._gripper_settle_since = None
            else:
                self._gripper_filter_state = "MOVING"
                previous_t = self._gripper_last_update_t or now - 1.0 / 30.0
                max_rate = float(gripper_cfg.get("max_gripper_rate_per_s", 1.2))
                max_delta = max_rate * max(now - previous_t, 1.0 / 30.0)
                step = candidate - prev_open
                open_val = prev_open + float(np.clip(step, -max_delta, max_delta))
                if abs(med_open - open_val) < hold_deadband:
                    if self._gripper_settle_since is None:
                        self._gripper_settle_since = now
                    elif now - self._gripper_settle_since >= float(gripper_cfg.get("lock_time_s", 0.25)):
                        self._gripper_filter_state = "LOCKED"
                else:
                    self._gripper_settle_since = None
        self._gripper_last_update_t = now
        open_val = float(np.clip(open_val, 0.0, 1.0))
        if open_val <= 0.03 and med_open <= 0.03:
            open_val = 0.0
        elif open_val >= 0.97 and med_open >= 0.97:
            open_val = 1.0
        return open_val

    # Cập nhật hướng bàn tay, góc cổ tay 3D và tính độ mở/đóng gripper từ frame vừa nhận.
    def _accept_hand_frame(self, frame: tuple[np.ndarray, bool, float] | None,
                           landmarks_uv: np.ndarray | None = None,
                           world_landmarks: np.ndarray | None = None,
                           handedness: str | None = None) -> None:
        self._last_mp_frame = None if frame is None else frame[0]
        self._last_calib_pose = False
        if frame is None:
            self._last_gripper = None
            self._last_gripper_close = None
            self._last_claw_ratio = None
            self._last_sphere_ratio = None
            self._last_wrist_pitch_3d = None
            self._last_wrist_roll_3d = None
            self._last_palm_landmarks = None
            self._last_palm_world_5 = None
            self._last_world_landmarks = None
            self._prev_e_palm = None
            self._grip_closed = False
            self._grip_latched = False
            self._grip_release_count = 0
            self._gripper_filter_state = "LOCKED"
            self._gripper_settle_since = None
            self._gripper_last_update_t = None
            self._prev_thumb_tip_3d = None
            self._prev_four_tips_3d = None
            self._thumb_visibility = 1.0
            self._thumb_occluded = False
            self._prev_open_4f_backup = None
            self._occ_ref_4f = None
            return
        rot = Rotation.from_quat(frame[0]).as_matrix()
        self._prev_e_palm = rot[:, 2].astype(np.float32)
        up_y = float(rot[1, 0])
        calib_pose, d_3d = (frame[1], float(frame[2])) if len(frame) == 3 else (frame[2], float(frame[3]))

        # Tính và lọc chống nhảy góc Pitch/Roll 3D từ khung xương bàn tay.
        if world_landmarks is not None:
            pr = compute_wrist_pitch_roll_3d(world_landmarks, handedness)
            if pr is not None:
                self._last_wrist_pitch_3d, self._last_wrist_roll_3d = self._stabilize_wrist_angles(*pr)

        gripper_cfg = self.config.get("gripper", {})
        gesture = self.config.get("gesture", {})
        grip_mode = str(gripper_cfg.get("mode", gesture.get("mode", "claw_4f"))).lower()

        # Chế độ kẹp càng cua 4 ngón chụm + ngón cái có chống che khuất ngón cái (claw_4f).
        if (grip_mode in ("claw_4f", "claw_4f_occlusion_aware")
                and world_landmarks is not None
                and np.asarray(world_landmarks).shape == (21, 3)):
            lm = np.asarray(world_landmarks, dtype=np.float32)
            p_4tips = (0.4 * lm[8] + 0.3 * lm[12] + 0.2 * lm[16] + 0.1 * lm[20]).astype(np.float32)
            l_palm = float(np.mean(np.linalg.norm(lm[[5, 9, 13, 17]] - lm[0], axis=1)))
            claw_ratio = float(np.linalg.norm(lm[4] - p_4tips) / max(l_palm, 1e-6))
            closed_r = float(gripper_cfg.get("claw_4f_closed_ratio", 0.42))
            open_r = float(gripper_cfg.get("claw_4f_open_ratio", 1.15))
            open_claw = float(np.clip((claw_ratio - closed_r) / max(open_r - closed_r, 1e-3), 0.0, 1.0))

            # Tín hiệu dự phòng từ độ duỗi 4 ngón phía trước (miễn nhiễm khi ngón cái bị che).
            cosines = []
            for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
                a = lm[pip] - lm[mcp]
                b = lm[tip] - lm[pip]
                cosines.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)))
            curl_cos = float(np.mean(cosines))
            curl_lo = float(gripper_cfg.get("curl_closed_cos", 0.10))
            curl_hi = float(gripper_cfg.get("curl_open_cos", 0.85))
            open_4f_backup = float(np.clip((curl_cos - curl_lo) / max(curl_hi - curl_lo, 1e-3), 0.0, 1.0))

            # Phát hiện che khuất ngón cái qua hình học 2D/3D và nhảy đột biến riêng LM[4].
            geom_occluded = False
            if (landmarks_uv is not None and landmarks_uv.shape == (21, 2)
                    and np.all(np.isfinite(landmarks_uv[[0, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 20]]))):
                poly_pts = landmarks_uv[[5, 6, 7, 8, 12, 16, 20, 17]].astype(np.float32)
                hull_4f = cv2.convexHull(poly_pts)
                poly_margin = float(gripper_cfg.get("thumb_occ_poly_margin_px", -4.0))
                dist_2d = float(cv2.pointPolygonTest(
                    hull_4f, (float(landmarks_uv[4, 0]), float(landmarks_uv[4, 1])), True))
                mean_4f_z = float(np.mean(lm[[8, 12, 16, 20], 2]))
                depth_margin = float(gripper_cfg.get("thumb_occ_depth_margin_m", 0.028))
                p_4tips_uv = (0.4 * landmarks_uv[8] + 0.3 * landmarks_uv[12]
                              + 0.2 * landmarks_uv[16] + 0.1 * landmarks_uv[20])
                palm_scale_px = float(np.mean(np.linalg.norm(
                    landmarks_uv[[5, 9, 13, 17]] - landmarks_uv[0], axis=1)))
                thumb_4f_dist_px = float(np.linalg.norm(landmarks_uv[4] - p_4tips_uv))
                # Nếu đầu ngón cái tách rõ khỏi 4 ngón trên ảnh 2D (> 0.55 * palm_scale_px) thì không coi là bị che.
                thumb_clearly_open_2d = (palm_scale_px > 1e-3 and thumb_4f_dist_px > 0.55 * palm_scale_px)
                if (not thumb_clearly_open_2d
                        and dist_2d >= -poly_margin
                        and float(lm[4, 2]) > mean_4f_z + depth_margin):
                    geom_occluded = True

            jump_occluded = False
            if self._prev_thumb_tip_3d is not None and self._prev_four_tips_3d is not None:
                thumb_jump = float(np.linalg.norm(lm[4] - self._prev_thumb_tip_3d))
                four_jump = float(np.linalg.norm(p_4tips - self._prev_four_tips_3d))
                if (thumb_jump > float(gripper_cfg.get("thumb_occ_jump_m", 0.045))
                        and four_jump < float(gripper_cfg.get("thumb_occ_4f_stable_m", 0.015))):
                    jump_occluded = True
            self._prev_thumb_tip_3d = lm[4].copy()
            self._prev_four_tips_3d = p_4tips.copy()

            obs_vis = 0.0 if (geom_occluded or jump_occluded) else 1.0
            vis_alpha = float(np.clip(gripper_cfg.get("thumb_vis_ema_alpha", 0.35), 0.05, 1.0))
            self._thumb_visibility = float(np.clip(
                vis_alpha * obs_vis + (1.0 - vis_alpha) * self._thumb_visibility, 0.0, 1.0))
            occ_thresh = float(gripper_cfg.get("thumb_occ_threshold", 0.35))
            was_occluded = self._thumb_occluded
            self._thumb_occluded = bool(self._thumb_visibility < occ_thresh)

            # Hợp nhất thích nghi: giữ nguyên kẹp nếu vừa vào che khuất mà 4 ngón không thay đổi tư thế.
            hold_4f_delta = float(gripper_cfg.get("thumb_occ_hold_4f_delta", 0.06))
            if self._thumb_occluded:
                if not was_occluded:
                    self._occ_ref_4f = (
                        self._prev_open_4f_backup if self._prev_open_4f_backup is not None else open_4f_backup)
            else:
                self._occ_ref_4f = None

            if (self._thumb_occluded and self._occ_ref_4f is not None
                    and abs(open_4f_backup - self._occ_ref_4f) < hold_4f_delta
                    and self._last_gripper is not None):
                raw_open = float(self._last_gripper)
            else:
                if self._thumb_occluded and self._occ_ref_4f is not None:
                    self._occ_ref_4f = None
                eff_w = 0.0 if (geom_occluded or jump_occluded) else self._thumb_visibility
                alpha_claw = float(np.clip(gripper_cfg.get("claw_max_weight", 0.80), 0.0, 1.0)) * eff_w
                raw_open = float(np.clip(
                    alpha_claw * open_claw + (1.0 - alpha_claw) * open_4f_backup, 0.0, 1.0))

            self._prev_open_4f_backup = open_4f_backup
            open_val = self._filter_gripper_open(raw_open)
            self._last_gripper = open_val
            self._last_gripper_close = float(np.clip(1.0 - open_val, 0.0, 1.0))
            self._grip_closed = self._last_gripper_close > 0.5
            self._last_claw_ratio = claw_ratio
            self._last_sphere_ratio = None
            self._last_calib_pose = bool(calib_pose and not self._grip_closed)
            return

        sphere_info = (
            compute_bounding_sphere_ratio(world_landmarks)
            if (grip_mode == "bounding_sphere" and world_landmarks is not None)
            else None
        )
        self._last_sphere_ratio = sphere_info[0] if sphere_info is not None else None

        # Chế độ kẹp theo hình cầu + độ cong ngón tay, lọc Median/EMA và khóa chống rung.
        if grip_mode == "bounding_sphere" and sphere_info is not None:
            sphere_ratio = sphere_info[0]
            closed_r = float(gripper_cfg.get("sphere_closed_ratio", 0.72))
            open_r = float(gripper_cfg.get("sphere_open_ratio", 1.55))
            ema_alpha = float(np.clip(gripper_cfg.get("ema_alpha", 0.25), 0.05, 1.0))
            deadzone = float(max(0.0, gripper_cfg.get("deadzone", 0.03)))
            sphere_open = float(np.clip((sphere_ratio - closed_r) / max(open_r - closed_r, 1e-3), 0.0, 1.0))
            curl_open = None
            if world_landmarks is not None and np.asarray(world_landmarks).shape == (21, 3):
                lm = np.asarray(world_landmarks, dtype=np.float32)
                cosines = []
                for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
                    a = lm[pip] - lm[mcp]
                    b = lm[tip] - lm[pip]
                    cosines.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)))
                curl_cos = float(np.mean(cosines))
                curl_lo = float(gripper_cfg.get("curl_closed_cos", -0.15))
                curl_hi = float(gripper_cfg.get("curl_open_cos", 0.80))
                curl_open = float(np.clip((curl_cos - curl_lo) / max(curl_hi - curl_lo, 1e-3), 0.0, 1.0))
            sphere_weight = float(np.clip(gripper_cfg.get("sphere_weight", 0.45), 0.0, 1.0))
            raw_open = sphere_open if curl_open is None else float(
                np.clip(sphere_weight * sphere_open + (1.0 - sphere_weight) * curl_open, 0.0, 1.0))
            if sphere_open <= 0.01:
                raw_open = 0.0
            elif sphere_open >= 0.99 and (curl_open is None or curl_open >= 0.99):
                raw_open = 1.0
            open_val = self._filter_gripper_open(raw_open)
            self._last_gripper = open_val
            self._last_gripper_close = float(np.clip(1.0 - open_val, 0.0, 1.0))
            self._grip_closed = self._last_gripper_close > 0.5
            self._last_claw_ratio = sphere_ratio
            self._last_calib_pose = bool(calib_pose and not self._grip_closed)
            return

        # Chế độ kẹp càng cua dự phòng: kết hợp tỉ lệ 3D/2D và chốt giữ kẹp chống nhả nhầm.
        opened = float(gesture.get("claw_open_ratio", 0.80))
        closed = float(gesture.get("claw_close_ratio", 0.36))
        pitch_down_bonus = float(gesture.get("claw_pitch_down_close_bonus", 0.05))
        pitch_down_factor = float(np.clip((up_y - 0.35) / 0.5, 0.0, 1.0))
        effective_close_ratio = closed + pitch_down_bonus * pitch_down_factor
        d_2d: float | None = None
        if (landmarks_uv is not None and landmarks_uv.shape == (21, 2)
                and np.all(np.isfinite(landmarks_uv[[0, 4, 8, 9, 12]]))):
            palm_scale_2d = float(np.linalg.norm(landmarks_uv[9] - landmarks_uv[0]))
            d_2d = min(float(np.linalg.norm(landmarks_uv[4] - landmarks_uv[8])),
                       float(np.linalg.norm(landmarks_uv[4] - landmarks_uv[12]))) / max(palm_scale_2d, 15.0)
        claw_ratio = (0.65 * d_3d + 0.35 * d_2d) if d_2d is not None else d_3d
        self._last_claw_ratio = float(claw_ratio)
        raw_close = float(np.clip(
            (opened - claw_ratio) / max(opened - effective_close_ratio, 1e-3), 0.0, 1.0))
        alpha_close = float(gesture.get("grip_close_alpha", 0.50))
        alpha_open = float(gesture.get("grip_ema_alpha", 0.35))
        deadzone = max(float(gesture.get("grip_deadzone", 0.02)), 0.05)
        release_hysteresis = float(gesture.get("grip_release_hysteresis", 0.06))
        release_frames = max(1, int(gesture.get("grip_release_frames", 2)))
        previous = self._last_gripper_close
        if previous is None:
            close = 0.0 if raw_close <= deadzone else (1.0 if raw_close >= 0.82 else raw_close)
            self._grip_latched = close >= 1.0
            self._grip_release_count = 0
        elif self._grip_latched:
            if claw_ratio > effective_close_ratio + release_hysteresis:
                self._grip_release_count += 1
                if self._grip_release_count >= release_frames:
                    self._grip_latched = False
                    self._grip_release_count = 0
                    close = 0.0 if raw_close <= deadzone else min(raw_close, 0.95)
                else:
                    close = 1.0
            else:
                self._grip_release_count = 0
                close = 1.0
        else:
            if raw_close > previous:
                close = alpha_close * raw_close + (1.0 - alpha_close) * previous
                if close >= 0.82:
                    close = 1.0
                    self._grip_latched = True
                    self._grip_release_count = 0
            else:
                close = alpha_open * raw_close + (1.0 - alpha_open) * previous
                if close <= deadzone:
                    close = 0.0
        self._last_gripper_close = float(np.clip(close, 0.0, 1.0))
        self._grip_closed = self._last_gripper_close > 0.5
        self._last_gripper = 1.0 - self._last_gripper_close
        self._last_calib_pose = bool(calib_pose and not self._grip_closed)

    # Chặn khung hình bị lật góc bất thường, sau đó làm mượt Pitch/Roll bằng Median + EMA.
    def _stabilize_wrist_angles(self, pitch: float, roll: float) -> tuple[float, float]:
        """Reject one-frame palm flips, then median and EMA smooth wrist angles."""
        values = [float(pitch), float(roll)]
        previous = [self._last_pitch_angle, self._last_roll_angle]
        limits = (math.radians(18.0), math.radians(22.0))
        buffers = (self._pitch_angle_buf, self._roll_angle_buf)
        filtered: list[float] = []
        for index, (value, prev, limit, buf) in enumerate(zip(values, previous, limits, buffers)):
            if prev is not None and abs(math.atan2(math.sin(value - prev), math.cos(value - prev))) > limit:
                count = self._pitch_glitch_frames if index == 0 else self._roll_glitch_frames
                if count < 3:
                    value = prev
                    count += 1
                else:
                    count = 0
                if index == 0:
                    self._pitch_glitch_frames = count
                else:
                    self._roll_glitch_frames = count
            else:
                if index == 0:
                    self._pitch_glitch_frames = 0
                else:
                    self._roll_glitch_frames = 0
            buf.append(value)
            median_value = float(np.median(np.asarray(buf, dtype=np.float32)))
            old = self._pitch_filtered if index == 0 else self._roll_filtered
            alpha = float(np.clip(self.config.get("orientation", {}).get("wrist_filter_alpha", 0.18), 0.05, 1.0))
            result = median_value if old is None else old + alpha * math.atan2(
                math.sin(median_value - old), math.cos(median_value - old))
            filtered.append(result)
            if index == 0:
                self._pitch_filtered = result
                self._last_pitch_angle = result
            else:
                self._roll_filtered = result
                self._last_roll_angle = result
        return filtered[0], filtered[1]

    # Ổn định nhãn tay trái/phải bằng bỏ phiếu nhiều frame để tránh nhảy nhãn.
    def _handedness(self, result, hand_index: int = 0) -> str | None:
        """Ignore isolated handedness changes while following one hand."""
        fixed = self.config["orientation"].get("target_hand")
        if fixed in ("Left", "Right"):
            return fixed
        if not getattr(result, "multi_handedness", None):
            return self._stable_handedness
        if hand_index >= len(result.multi_handedness):
            return self._stable_handedness
        classification = result.multi_handedness[hand_index].classification[0]
        label = classification.label
        confidence = float(getattr(classification, "score", 1.0))
        if label not in ("Left", "Right") or confidence < float(
                self.config["orientation"].get("handedness_min_confidence", 0.70)):
            return self._stable_handedness
        if self._stable_handedness is None:
            self._stable_handedness = label
        elif label == self._stable_handedness:
            self._handedness_candidate = None
            self._handedness_votes = 0
        else:
            self._handedness_votes = (self._handedness_votes + 1
                                      if label == self._handedness_candidate else 1)
            self._handedness_candidate = label
            if self._handedness_votes >= int(self.config["orientation"].get(
                    "handedness_vote_frames", 3)):
                self._stable_handedness = label
                self._handedness_candidate = None
                self._handedness_votes = 0
        return self._stable_handedness

    # Xử lý khi mất tay tạm thời: đếm số frame hụt và xóa khóa ROI nếu mất quá lâu.
    def _miss_mediapipe(self, shape: tuple[int, int]) -> tuple[np.ndarray, None, None, None]:
        """Expand the next track crop before falling back to full-frame search."""
        self.lost_frames += 1
        self._had_track_loss = True
        self._pending_core = None
        self._last_landmarks_uv = None
        self.lock_misses = self.lost_frames
        if self.lost_frames > int(self.config["segmentation"].get("lock_reacquire_frames", 3)):
            self.previous_center_uv = None
            self.previous_depth_m = None
            self.previous_palm_radius_px = 0.0
            self._roi_bbox = None
            self._roi_velocity_uv[:] = 0
            self._roi_velocity_z = 0.0
            self._velocity_center_uv = None
            self._velocity_depth_m = None
            self._detection_gap_frames = 1
            self._last_jaw_roll_rad = None
            self._jaw_roll_glitch_frames = 0
            self._jaw_roll_glitch_candidate = None
            self.reset_pitch_z_offset()
            self._position_median_buf.clear()
        return np.zeros(shape, np.uint8), None, None, None

    # Tăng tương phản khi thiếu sáng (CLAHE nếu bật) rồi chuyển ảnh BGR sang RGB cho MediaPipe.
    def _mp_rgb(self, image: np.ndarray) -> np.ndarray:
        """Apply optional low-light contrast correction only when needed."""
        cfg = self.config["segmentation"]
        if cfg.get("low_light_clahe", False) and float(np.mean(image[::4, ::4])) < float(
                cfg.get("low_light_threshold", 65)):
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[:, :, 0])
            image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Chọn bàn tay phù hợp nhất theo tay cấu hình, độ gần vị trí cũ và khoảng cách gần camera.
    def _choose_hand(self, result, box: tuple[int, int, int, int],
                     depth: np.ndarray | None) -> int | None:
        """Prefer the configured hand, then continuity, then nearest valid depth."""
        desired = self.config["orientation"].get("target_hand")
        scored = []
        for i, detected in enumerate(result.multi_hand_landmarks):
            label = None
            if getattr(result, "multi_handedness", None) and i < len(result.multi_handedness):
                label = result.multi_handedness[i].classification[0].label
            mid = detected.landmark[9]
            u = int(np.clip(box[0] + mid.x * (box[2] - box[0]), 0, box[2] - 1))
            v = int(np.clip(box[1] + mid.y * (box[3] - box[1]), 0, box[3] - 1))
            patch = (depth[max(0, v - 5):v + 6, max(0, u - 5):u + 6]
                     if depth is not None else np.empty(0, np.float32))
            valid = patch[np.isfinite(patch) & (patch > 0)]
            z = float(np.median(valid)) if valid.size else float("inf")
            if self.previous_center_uv is None:
                score = z
            else:
                score = float(np.hypot(u - self.previous_center_uv[0],
                                       v - self.previous_center_uv[1]))
                if self.previous_depth_m is not None and np.isfinite(z):
                    score += 200.0 * abs(z - self.previous_depth_m)
            scored.append((0 if desired is None or label == desired else 1, score, i))
        best = min(scored)
        return None if desired in ("Left", "Right") and best[0] != 0 else best[2]

    # Thu nhỏ ảnh giữ nguyên tỉ lệ kèm viền đen (letterbox) trước khi đưa vào MediaPipe.
    @staticmethod
    def _letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
        h, w = image.shape[:2]
        scale = min(size / w, size / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        ox, oy = (size - nw) // 2, (size - nh) // 2
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[oy:oy + nh, ox:ox + nw] = small
        return canvas, scale, ox, oy

    # Đo bán kính hình cầu 3D (90th percentile) từ đám mây điểm tiền cảnh quanh tâm tay.
    def _measure_point_cloud_radius_m(self, depth: np.ndarray, intr: CameraIntrinsics,
                                      center_uv: tuple[float, float], z_ref: float) -> float | None:
        if intr.fx <= 0 or intr.fy <= 0 or not math.isfinite(z_ref) or z_ref <= 0:
            return None
        dc, cfg = self.config["depth"], self.config["segmentation"]
        low, high = float(dc["z_min"]), float(dc["z_max"])
        h, w = depth.shape
        pu, pv = int(round(center_uv[0])), int(round(center_uv[1]))
        win_r = int(np.clip(cfg.get("rescue_window_radius_px", 125), 80, 180))
        x0, x1 = max(0, pu - win_r), min(w, pu + win_r + 1)
        y0, y1 = max(0, pv - win_r), min(h, pv + win_r + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        z_lo, z_hi = max(low, z_ref - 0.15), min(high, z_ref + 0.08)
        crop_d = depth[y0:y1, x0:x1]
        fg = (np.isfinite(crop_d) & (crop_d >= z_lo) & (crop_d <= z_hi)).astype(np.uint8)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, 8)
        min_area = int(cfg.get("min_rescue_area_px", 600))
        max_jump = float(cfg.get("max_jump_px", 110))
        best_idx, best_area = -1, -1
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area or area > float(cfg.get("max_component_area_ratio", 0.30)) * depth.size:
                continue
            cx_full = float(centroids[idx][0]) + x0
            cy_full = float(centroids[idx][1]) + y0
            if math.hypot(cx_full - pu, cy_full - pv) > max_jump:
                continue
            if area > best_area:
                best_area = area
                best_idx = idx
        if best_idx < 0:
            return None
        ys, xs = np.nonzero(labels == best_idx)
        zs = crop_d[ys, xs].astype(np.float32)
        if zs.size < 20:
            return None
        xs_full = xs.astype(np.float32) + x0
        ys_full = ys.astype(np.float32) + y0
        if zs.size > 200:
            pick = np.linspace(0, zs.size - 1, 200, dtype=np.int32)
            xs_full, ys_full, zs = xs_full[pick], ys_full[pick], zs[pick]
        pts_3d = np.column_stack(((xs_full - intr.ppx) * zs / intr.fx,
                                  (ys_full - intr.ppy) * zs / intr.fy, zs)).astype(np.float32)
        center_3d = np.median(pts_3d, axis=0)
        return float(np.percentile(np.linalg.norm(pts_3d - center_3d, axis=1), 90.0))

    # Cứu hộ 3D trực tiếp từ chiều sâu RealSense (DEPTH_RESCUE) khi MediaPipe mù ở góc tay ngang/cạnh.
    def _depth_rescue_hand(self, depth: np.ndarray, intr: CameraIntrinsics | None,
                           box: tuple[int, int, int, int]
                           ) -> tuple[np.ndarray, tuple[float, float] | None, None, None] | None:
        dc, cfg = self.config["depth"], self.config["segmentation"]
        if (not cfg.get("rescue_enabled", True) or intr is None or intr.fx <= 0 or intr.fy <= 0
                or self.previous_center_uv is None or self.previous_depth_m is None):
            return None
        if self.lost_frames > int(cfg.get("lock_reacquire_frames", 3)):
            return None
        low, high = float(dc["z_min"]), float(dc["z_max"])
        h, w = depth.shape
        pu, pv = int(round(self.previous_center_uv[0])), int(round(self.previous_center_uv[1]))
        win_r = int(np.clip(cfg.get("rescue_window_radius_px", 125), 80, 180))
        x0, x1 = max(0, pu - win_r), min(w, pu + win_r + 1)
        y0, y1 = max(0, pv - win_r), min(h, pv + win_r + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        z_lo = max(low, float(self.previous_depth_m) - 0.08)
        z_hi = min(high, float(self.previous_depth_m) + 0.08)
        crop_d = depth[y0:y1, x0:x1]
        fg = (np.isfinite(crop_d) & (crop_d >= z_lo) & (crop_d <= z_hi)).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, 8)
        min_area = int(cfg.get("min_rescue_area_px", 600))
        max_jump = float(cfg.get("max_jump_px", 110))
        max_area = float(cfg.get("max_component_area_ratio", 0.30)) * depth.size
        candidates: list[tuple[int, float, int]] = []
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            cx_full = float(centroids[idx][0]) + x0
            cy_full = float(centroids[idx][1]) + y0
            dist = math.hypot(cx_full - pu, cy_full - pv)
            if dist > max_jump:
                continue
            candidates.append((-area, dist, idx))
        if not candidates:
            return None
        _, _, best_idx = min(candidates)
        comp_mask = labels == best_idx
        ys, xs = np.nonzero(comp_mask)
        zs = crop_d[ys, xs].astype(np.float32)
        if zs.size < max(15, min_area // 20):
            return None
        xs_full = xs.astype(np.float32) + x0
        ys_full = ys.astype(np.float32) + y0
        u_c = float(np.mean(xs_full))
        v_c = float(np.mean(ys_full))
        raw_z = float(np.median(zs))
        self._raw_depth_last = raw_z
        prev_z = float(self.previous_depth_m)
        gate = float(cfg.get("depth_gate_m", 0.035))
        gated = zs[np.abs(zs - prev_z) <= gate]
        if len(gated) >= int(cfg.get("depth_gate_min_pixels", 8)):
            z_c = float(np.median(gated))
            self._depth_glitch_frames = 0
        elif abs(raw_z - prev_z) > float(cfg.get("max_depth_jump_m", 0.06)):
            self._depth_glitch_frames += 1
            if self._depth_glitch_frames <= int(cfg.get("depth_glitch_hold_frames", 4)):
                z_c = prev_z
            else:
                return None
        else:
            z_c = raw_z
            self._depth_glitch_frames = 0
        z_c = float(prev_z + np.clip(z_c - prev_z, -0.025, 0.025))
        if not (low <= z_c <= high):
            return None
        self._filtered_depth_last = float(z_c)
        self._depth_status = "RESCUE"
        self._anchor_uv = (u_c, v_c)

        # Lấy mẫu đều tối đa 200 điểm 3D tính bán kính cầu ôm và đẩy qua chuỗi lọc kẹp dùng chung.
        if zs.size > 200:
            pick = np.linspace(0, zs.size - 1, 200, dtype=np.int32)
            sx, sy, sz = xs_full[pick], ys_full[pick], zs[pick]
        else:
            sx, sy, sz = xs_full, ys_full, zs
        pts_3d = np.column_stack(((sx - intr.ppx) * sz / intr.fx,
                                  (sy - intr.ppy) * sz / intr.fy, sz)).astype(np.float32)
        center_3d = np.median(pts_3d, axis=0)
        r_pc_m = float(np.percentile(np.linalg.norm(pts_3d - center_3d, axis=1), 90.0))
        r_closed = float(self._pc_radius_closed_m)
        r_open = float(self._pc_radius_open_m)
        rescue_open = float(np.clip((r_pc_m - r_closed) / max(r_open - r_closed, 0.015), 0.0, 1.0))
        open_val = self._filter_gripper_open(rescue_open)
        self._last_gripper = open_val
        self._last_gripper_close = float(np.clip(1.0 - open_val, 0.0, 1.0))
        self._grip_closed = self._last_gripper_close > 0.5
        self._last_sphere_ratio = float(r_pc_m)
        self._last_claw_ratio = float(r_pc_m)
        self._last_calib_pose = False

        radius_px = float(max(8, int(round(r_pc_m * intr.fx / max(z_c, 0.15)))))
        self._rescue_active = True
        self._current_tracking_mode = "DEPTH_RESCUE"
        self._rescue_sphere_center_uv = (u_c, v_c)
        self._rescue_sphere_radius_px = radius_px
        self._rescue_center_uv = (u_c, v_c)
        self._rescue_depth_m = float(z_c)
        self._last_landmarks_uv = None
        c_left = int(stats[best_idx, cv2.CC_STAT_LEFT])
        c_top = int(stats[best_idx, cv2.CC_STAT_TOP])
        c_w = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        c_h = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        self._roi_bbox = (x0 + c_left, y0 + c_top, x0 + c_left + c_w, y0 + c_top + c_h)
        final_mask = np.zeros((h, w), np.uint8)
        final_mask[y0:y1, x0:x1][comp_mask] = 255
        self._pending_core = None
        self._detection_gap_frames = self.lost_frames + 1
        self.lost_frames = 0
        self.lock_misses = 0
        self._had_track_loss = False
        return final_mask, (z_lo, z_hi), None, None

    # Lọc median 3x3 cục bộ trên lát cắt depth nhỏ (ROI-only), bảo toàn biên vật thể <= 0.03 m.
    def _roi_median_filter_depth(self, depth: np.ndarray, rx0: int, ry0: int, rx1: int, ry1: int) -> np.ndarray:
        h, w = depth.shape
        px0, px1 = max(0, rx0 - 2), min(w, rx1 + 2)
        py0, py1 = max(0, ry0 - 2), min(h, ry1 + 2)
        patch = np.asarray(depth[py0:py1, px0:px1], dtype=np.float32)
        if (not bool(self.config["segmentation"].get("roi_depth_median_filter", True))
                or patch.shape[0] < 3 or patch.shape[1] < 3):
            return patch[(ry0 - py0):(ry1 - py0), (rx0 - px0):(rx1 - px0)]
        dc = self.config["depth"]
        z_min = float(dc.get("z_min", 0.0))
        z_max = float(dc.get("z_max", np.inf))
        valid = np.isfinite(patch) & (patch > 0) & (patch >= z_min) & (patch <= z_max)
        work = np.where(valid, patch, 0.0).astype(np.float32)
        near_valid = cv2.dilate(work, np.ones((3, 3), np.uint8))
        temporary = np.where(valid, work, near_valid)
        candidate = cv2.medianBlur(temporary, 3)
        max_delta = float(dc.get("max_filter_delta_m", 0.03))
        filtered = np.where(valid & (np.abs(candidate - work) <= max_delta), candidate, work)
        filtered[~valid] = 0.0
        return filtered[(ry0 - py0):(ry1 - py0), (rx0 - px0):(rx1 - px0)]

    # Phân đoạn bàn tay bằng MediaPipe + Depth: tìm 21 landmark, lọc lõi độ sâu và xuất mask.
    def _segment_mediapipe_depth(self, color: np.ndarray, depth: np.ndarray,
                                 intr: CameraIntrinsics | None = None
                                 ) -> tuple[np.ndarray, tuple[float, float] | None, np.ndarray, np.ndarray]:
        dc, cfg = self.config["depth"], self.config["segmentation"]
        self._pending_core = None
        self._rescue_active = False
        self._rescue_sphere_center_uv = None
        self._rescue_sphere_radius_px = None
        self._rescue_center_uv = None
        self._rescue_depth_m = None
        if intr is None:
            intr = self._active_intr
        low, high = float(dc["z_min"]), float(dc["z_max"])
        if self._hands is None:
            return self._miss_mediapipe(depth.shape)
        h, w = depth.shape
        tracking = self.previous_center_uv is not None and self._roi_bbox is not None
        tracking &= self.lost_frames <= int(cfg.get("lock_reacquire_frames", 3))
        # Cắt vùng ROI dự đoán theo vận tốc (TRACK) hoặc quét toàn khung hình (SEARCH).
        if tracking:
            bx0, by0, bx1, by1 = self._roi_bbox
            side = int(round(max(bx1 - bx0, by1 - by0) * float(cfg.get("roi_scale", 2.0))))
            side = int(np.clip(side, int(cfg.get("roi_min_px", 192)),
                               int(cfg.get("roi_max_px", 360))))
            side = min(int(round(side * float(cfg.get("roi_miss_expand", 1.25)) **
                                 self.lost_frames)), w, h)
            lead = float(cfg.get("roi_velocity_damping", 0.65)) ** self.lost_frames
            predicted = np.asarray(self.previous_center_uv, dtype=np.float32) + self._roi_velocity_uv * lead * (self.lost_frames + 1)
            cx, cy = np.rint(predicted).astype(np.int32)
            x0 = int(np.clip(cx - side // 2, 0, w - side))
            y0 = int(np.clip(cy - side // 2, 0, h - side))
            box = (x0, y0, x0 + side, y0 + side)
            size = int(cfg.get("track_input_size", 256))
            mp_image = cv2.resize(color[y0:y0 + side, x0:x0 + side],
                                  (size, size), interpolation=cv2.INTER_AREA)
            self._current_tracking_mode = "TRACK"
        else:
            if self._current_tracking_mode != "SEARCH":
                self._last_landmarks_uv = None
                self._last_world_landmarks = None
                self._position_median_buf.clear()
            box = (0, 0, w, h)
            mp_image = cv2.resize(color, (int(cfg.get("search_width", 320)),
                                          int(cfg.get("search_height", 240))),
                                  interpolation=cv2.INTER_AREA)
            self._current_tracking_mode = "SEARCH"
        self._current_roi_box = box
        result = self._hands.process(self._mp_rgb(mp_image))
        if not result.multi_hand_landmarks:
            rescued = self._depth_rescue_hand(depth, intr, box)
            if rescued is not None:
                return rescued
            return self._miss_mediapipe(depth.shape)
        hand_index = self._choose_hand(result, box, depth)
        if hand_index is None:
            rescued = self._depth_rescue_hand(depth, intr, box)
            if rescued is not None:
                return rescued
            return self._miss_mediapipe(depth.shape)
        # Quy đổi 21 landmark về tọa độ ảnh gốc và làm mượt 2D EMA (nối mềm khi bắt lại tay).
        hand = result.multi_hand_landmarks[hand_index].landmark
        landmarks_uv = np.array([[(box[0] + point.x * (box[2] - box[0])),
                                  (box[1] + point.y * (box[3] - box[1]))]
                                 for point in hand], dtype=np.float32)
        landmarks_uv[:, 0] = np.clip(landmarks_uv[:, 0], 0, w - 1)
        landmarks_uv[:, 1] = np.clip(landmarks_uv[:, 1], 0, h - 1)
        ema_alpha = float(np.clip(cfg.get("landmark_2d_ema_alpha", 0.30), 0.0, 1.0))
        blend_frames = max(0, int(cfg.get("reacquire_blend_frames", 4)))
        blend_alpha = float(np.clip(cfg.get("reacquire_blend_alpha", 0.20), 0.05, 1.0))
        reacquiring = (self.lost_frames > 0 or self._had_track_loss)
        if reacquiring and self._blend_landmarks_uv is not None and blend_frames > 0 and ema_alpha < 1.0:
            self._reacquire_blend_remaining = max(self._reacquire_blend_remaining, blend_frames)
            self._reacquire_pos_blend_remaining = max(self._reacquire_pos_blend_remaining, blend_frames)
        previous_uv = self._blend_landmarks_uv if self._reacquire_blend_remaining > 0 else self._last_landmarks_uv
        if previous_uv is not None and previous_uv.shape == landmarks_uv.shape:
            if self._reacquire_blend_remaining > 0:
                alpha = blend_alpha
                self._reacquire_blend_remaining -= 1
            elif self.lost_frames == 0:
                alpha = ema_alpha
            else:
                alpha = blend_alpha if ema_alpha < 1.0 else 1.0
            landmarks_uv = (alpha * landmarks_uv + (1.0 - alpha) * previous_uv).astype(np.float32)
        # Rigid 5-point palm polygon [0, 5, 9, 13, 17] excluding thumb CMC (1) so pinching never drifts TCP.
        palm_points = np.rint(landmarks_uv[[0, 5, 9, 13, 17]]).astype(np.int32)
        x0 = int(np.clip(np.min(palm_points[:, 0]), 0, w - 1))
        x1 = int(np.clip(np.max(palm_points[:, 0]) + 1, x0 + 1, w))
        y0 = int(np.clip(np.min(palm_points[:, 1]), 0, h - 1))
        y1 = int(np.clip(np.max(palm_points[:, 1]) + 1, y0 + 1, h))
        # Dời điểm neo về gần khớp cổ tay hơn (0.55*LM[0] + 0.45*mean(MCP)) để giảm đòn bẩy Z khi gập cổ tay.
        palm_center_uv = np.mean(landmarks_uv[[5, 9, 13, 17]], axis=0)
        anchor = 0.55 * landmarks_uv[0] + 0.45 * palm_center_uv
        if self.previous_center_uv is not None and self.lost_frames == 0:
            jump_px = float(math.hypot(float(anchor[0]) - self.previous_center_uv[0],
                                       float(anchor[1]) - self.previous_center_uv[1]))
            if jump_px > float(cfg.get("max_anchor_jump_px", 85.0)):
                return self._miss_mediapipe(depth.shape)
        self._anchor_uv = (float(anchor[0]), float(anchor[1]))
        anchor_radius = float(np.clip(cfg.get("depth_anchor_radius_px", 12.0), 8.0, 18.0))
        ax, ay = int(round(anchor[0])), int(round(anchor[1]))
        ax0, ax1 = max(0, ax - int(anchor_radius) - 1), min(w, ax + int(anchor_radius) + 2)
        ay0, ay1 = max(0, ay - int(anchor_radius) - 1), min(h, ay + int(anchor_radius) + 2)
        ux0, uy0 = min(x0, ax0), min(y0, ay0)
        ux1, uy1 = max(x1, ax1), max(y1, ay1)
        roi_depth_union = self._roi_median_filter_depth(depth, ux0, uy0, ux1, uy1)
        palm_depth_roi = roi_depth_union[(y0 - uy0):(y1 - uy0), (x0 - ux0):(x1 - ux0)]
        anchor_depth_roi = roi_depth_union[(ay0 - uy0):(ay1 - uy0), (ax0 - ux0):(ax1 - ux0)]
        palm_crop = np.zeros((y1 - y0, x1 - x0), np.uint8)
        offset = np.array([x0, y0], dtype=np.int32)
        cv2.fillConvexPoly(palm_crop, cv2.convexHull(palm_points - offset), 255)
        core = _core_depth_samples(palm_crop, palm_depth_roi, self._core_config)
        min_valid = int(cfg.get("palm_min_valid_pixels", 15))
        if core is None:
            # Fist fallback: when hand curls into a tight fist and the 5-point palm polygon shrinks,
            # include the rigid PIP knuckles [6, 10, 14, 18] so depth stays locked without HOLD drops.
            fist_points = np.rint(landmarks_uv[[0, 5, 9, 13, 17, 6, 10, 14, 18]]).astype(np.int32)
            x0 = int(np.clip(np.min(fist_points[:, 0]), 0, w - 1))
            x1 = int(np.clip(np.max(fist_points[:, 0]) + 1, x0 + 1, w))
            y0 = int(np.clip(np.min(fist_points[:, 1]), 0, h - 1))
            y1 = int(np.clip(np.max(fist_points[:, 1]) + 1, y0 + 1, h))
            palm_crop = np.zeros((y1 - y0, x1 - x0), np.uint8)
            offset = np.array([x0, y0], dtype=np.int32)
            cv2.fillConvexPoly(palm_crop, cv2.convexHull(fist_points - offset), 255)
            palm_depth_roi = self._roi_median_filter_depth(depth, x0, y0, x1, y1)
            core = _core_depth_samples(palm_crop, palm_depth_roi, self._core_config)
        if core is None:
            return self._miss_mediapipe(depth.shape)
        # Lấy độ sâu ổn định quanh điểm neo cổ tay–lòng bàn tay (đã lọc median 3x3 cục bộ) và chặn gai nhảy.
        anchor_mask = np.zeros((ay1 - ay0, ax1 - ax0), np.uint8)
        cv2.circle(anchor_mask, (ax - ax0, ay - ay0), int(round(anchor_radius)), 255, -1)
        # Giao vòng tròn điểm neo với đa giác lòng bàn tay để không bao giờ liếm sang độ sâu nền.
        ix0, iy0 = max(ax0, x0), max(ay0, y0)
        ix1, iy1 = min(ax1, x1), min(ay1, y1)
        anchor_in_palm = np.zeros_like(anchor_mask)
        if ix1 > ix0 and iy1 > iy0:
            anchor_in_palm[(iy0 - ay0):(iy1 - ay0), (ix0 - ax0):(ix1 - ax0)] = cv2.bitwise_and(
                anchor_mask[(iy0 - ay0):(iy1 - ay0), (ix0 - ax0):(ix1 - ax0)],
                palm_crop[(iy0 - y0):(iy1 - y0), (ix0 - x0):(ix1 - x0)],
            )
        anchor_mask = anchor_in_palm
        anchor_config = {**self._core_config,
                         "palm_min_valid_pixels": int(cfg.get("depth_anchor_min_valid_pixels", 8)),
                         "palm_core_fraction": 0.25}
        anchor_core = _core_depth_samples(anchor_mask, anchor_depth_roi, anchor_config)
        depth_pct = float(np.clip(cfg.get("depth_percentile", 50.0), 0.0, 100.0))
        if anchor_core is not None and len(anchor_core[2]) >= int(cfg.get("depth_anchor_min_valid_pixels", 8)):
            anchor_depth = float(np.percentile(anchor_core[2], depth_pct))
            self._depth_status = "TRACK"
        else:
            anchor_depth = None
        core_depth = float(np.percentile(core[2], depth_pct))
        if anchor_depth is not None:
            core_depth = anchor_depth
        previous_depth = self.previous_depth_m
        raw_core_depth = core_depth
        self._raw_depth_last = float(raw_core_depth)
        if previous_depth is not None:
            gate = float(cfg.get("depth_gate_m", 0.035))
            min_gate_px = int(cfg.get("depth_gate_min_pixels", 8))
            anchor_gated = (
                anchor_core[2][np.abs(anchor_core[2] - previous_depth) <= gate]
                if anchor_core is not None else np.empty(0, dtype=np.float32)
            )
            gated = anchor_gated if len(anchor_gated) >= min_gate_px else core[2][np.abs(core[2] - previous_depth) <= gate]
            glitch_m = float(cfg.get("depth_glitch_m", 0.060))
            if len(gated) >= min_gate_px:
                core_depth = float(np.median(gated))
                self._depth_status = "GATE"
                self._depth_glitch_frames = 0
            elif abs(core_depth - previous_depth) > glitch_m:
                self._depth_glitch_frames += 1
                if self._depth_glitch_frames <= int(cfg.get("depth_glitch_hold_frames", 2)):
                    core_depth = float(previous_depth)
                    self._depth_status = "GLITCH"
                else:
                    step_blend = float(np.clip(0.35 * (core_depth - previous_depth), -0.04, 0.04))
                    core_depth = float(previous_depth + step_blend)
                    self._depth_status = "BLEND"
            else:
                self._depth_glitch_frames = 0
            if self._depth_status != "GLITCH":
                z_alpha = float(np.clip(cfg.get("depth_ema_alpha", 0.55), 0.05, 1.0))
                core_depth = float(z_alpha * core_depth + (1.0 - z_alpha) * previous_depth)
        else:
            self._depth_glitch_frames = 0
            self._depth_status = "TRACK"
        self._filtered_depth_last = float(core_depth)
        if abs(core_depth - float(np.median(core[2]))) > 1e-6:
            core = (core[0], core[1], np.full_like(core[2], core_depth), core[3], core[4])
        depth_jump = float(cfg.get("max_depth_jump_m", 0.10)) * min(
            1.0 + float(cfg.get("depth_jump_miss_gain", 0.35)) * self.lost_frames,
            float(cfg.get("depth_jump_max_scale", 2.0)))
        predicted_depth = (self.previous_depth_m + self._roi_velocity_z *
                           float(cfg.get("roi_velocity_damping", 0.65)) ** self.lost_frames *
                           (self.lost_frames + 1)) if self.previous_depth_m is not None else None
        if (predicted_depth is not None and
                abs(core_depth - predicted_depth) > depth_jump and
                self._depth_status not in ("GLITCH", "BLEND")):
            return self._miss_mediapipe(depth.shape)
        tol = float(cfg.get("palm_depth_tol_m", 0.045))
        cut_low, cut_high = max(low, core_depth - tol), min(high, core_depth + tol)
        depth_crop = depth[y0:y1, x0:x1]
        final_crop = ((palm_crop > 0) & np.isfinite(depth_crop) &
                      (depth_crop >= cut_low) & (depth_crop <= cut_high)).astype(np.uint8) * 255
        if np.count_nonzero(final_crop) < min_valid:
            if previous_depth is None or self._depth_status not in ("GLITCH", "BLEND"):
                return self._miss_mediapipe(depth.shape)
            final_crop = ((palm_crop > 0) & np.isfinite(depth_crop) &
                          (depth_crop >= low) & (depth_crop <= high)).astype(np.uint8) * 255
            if np.count_nonzero(final_crop) < min_valid:
                return self._miss_mediapipe(depth.shape)
        # Làm mượt landmark 3D, dựng hệ trục bàn tay và cập nhật trạng thái kẹp + khung ROI.
        world_landmarks = (result.multi_hand_world_landmarks[hand_index].landmark
                           if result.multi_hand_world_landmarks and
                           hand_index < len(result.multi_hand_world_landmarks) else hand)
        lm = np.array([[float(point.x), float(point.y), float(point.z)]
                       for point in world_landmarks], dtype=np.float32)
        prev_lm = self._blend_world_landmarks if reacquiring else self._last_world_landmarks
        if prev_lm is not None and prev_lm.shape == lm.shape:
            if reacquiring and ema_alpha < 1.0:
                w_alpha = blend_alpha
            elif self.lost_frames == 0:
                w_alpha = float(np.clip(
                    cfg.get("world_landmark_ema_alpha",
                            self.config.get("orientation", {}).get("world_landmark_ema_alpha", 0.65)),
                    0.0, 1.0))
            else:
                w_alpha = 1.0
            lm = (w_alpha * lm + (1.0 - w_alpha) * prev_lm).astype(np.float32)
        self._last_world_landmarks = lm.copy()
        self._blend_world_landmarks = lm.copy()
        handedness = self._handedness(result, hand_index)
        frame = hand_frame(lm, handedness, self._prev_e_palm)
        if frame is None:
            return self._miss_mediapipe(depth.shape)
        self._last_palm_landmarks = lm[[0, 5, 9, 17]].copy()
        self._last_palm_world_5 = lm[[0, 5, 9, 13, 17]].copy()
        self._accept_hand_frame(frame, landmarks_uv, lm, handedness)
        self._last_landmarks_uv = landmarks_uv
        self._blend_landmarks_uv = landmarks_uv.copy()
        self._roi_bbox = (int(np.min(landmarks_uv[:, 0])), int(np.min(landmarks_uv[:, 1])),
                          int(np.max(landmarks_uv[:, 0])) + 1,
                          int(np.max(landmarks_uv[:, 1])) + 1)
        final_mask = np.zeros((h, w), np.uint8)
        final_mask[y0:y1, x0:x1] = final_crop
        self._pending_core = (x0, y0, core)
        self._detection_gap_frames = self.lost_frames + 1
        self.lost_frames = 0
        self.lock_misses = 0
        self._had_track_loss = False
        return final_mask, (cut_low, cut_high), None, None

    # Điều hướng phân đoạn bàn tay (MediaPipe+Depth hoặc phân đoạn cổ điển bằng histogram/kmeans).
    def _segment(self, color: np.ndarray, depth: np.ndarray,
                 intr: CameraIntrinsics | None = None
                 ) -> tuple[np.ndarray, tuple[float, float] | None, np.ndarray, np.ndarray]:
        if self.config["segmentation"]["mode"] == "mediapipe_depth":
            return self._segment_mediapipe_depth(color, depth, intr)
        cfg, dc = self.config["segmentation"], self.config["depth"]
        low, high = float(dc["z_min"]), float(dc["z_max"])
        valid = np.isfinite(depth) & (depth >= low) & (depth <= high)
        values = depth[valid]
        bins = int(cfg.get("histogram_bins", 40))
        hist, edges = np.histogram(values, bins=bins, range=(low, high))
        if values.size < int(cfg["min_hand_area_px"]):
            return np.zeros(depth.shape, np.uint8), None, hist, edges
        if cfg["mode"] == "depth_histogram":
            # First substantial peak near camera; isolated noisy bins are ignored.
            smooth = np.convolve(hist.astype(float), [0.25, 0.5, 0.25], "same")
            support = np.flatnonzero(hist >= max(10, int(cfg["min_hand_area_px"]) // 2))
            peak = int(support[0]) if support.size else int(np.argmax(smooth))
            cut_low = float(edges[max(0, peak - 1)])
            cut_high = min(high, float(edges[peak + 1]) + float(cfg["depth_window_m"]))
            candidate = valid & (depth >= cut_low) & (depth <= cut_high)
        elif cfg["mode"] == "kmeans":
            k = int(cfg.get("kmeans_clusters", 3))
            k = min(max(2, k), 3)
            # Fit on a deterministic stride sample, classify all valid pixels.
            sample = values[::max(1, values.size // 10000)].astype(np.float32).reshape(-1, 1)
            _, _, centers = cv2.kmeans(sample, k, None,
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001),
                2, cv2.KMEANS_PP_CENTERS)
            nearest = float(np.min(centers))
            labels = np.argmin(np.abs(values[:, None] - centers.reshape(1, -1)), axis=1)
            candidate = np.zeros(depth.shape, bool)
            candidate[valid] = labels == int(np.argmin(centers))
            cut_low, cut_high = max(low, nearest - float(cfg["depth_window_m"])), min(high, nearest + float(cfg["depth_window_m"]))
        else:
            raise ValueError("Unknown segmentation mode")
        if cfg.get("use_ycrcb_skin_fusion", False):
            ycrcb = cv2.cvtColor(color, cv2.COLOR_BGR2YCrCb)
            cr, cb = cfg["skin_cr"], cfg["skin_cb"]
            candidate &= ((ycrcb[:, :, 1] >= cr[0]) & (ycrcb[:, :, 1] <= cr[1]) &
                          (ycrcb[:, :, 2] >= cb[0]) & (ycrcb[:, :, 2] <= cb[1]))
        if self.previous_center_uv is not None and self.previous_depth_m is not None:
            depth_jump = float(cfg.get("max_depth_jump_m", 0.12))
            cut_low = max(low, self.previous_depth_m - depth_jump)
            cut_high = min(high, self.previous_depth_m +
                           min(depth_jump, float(cfg["depth_window_m"])))
            candidate = valid & (depth >= cut_low) & (depth <= cut_high)
            roi_radius = float(cfg.get("max_jump_px", 90)) + max(40., 2. * self.previous_palm_radius_px)
            yy, xx = np.ogrid[:depth.shape[0], :depth.shape[1]]
            candidate &= (xx - self.previous_center_uv[0]) ** 2 + (yy - self.previous_center_uv[1]) ** 2 <= roi_radius ** 2
            if cfg.get("use_ycrcb_skin_fusion", False):
                candidate &= ((ycrcb[:, :, 1] >= cr[0]) & (ycrcb[:, :, 1] <= cr[1]) &
                              (ycrcb[:, :, 2] >= cb[0]) & (ycrcb[:, :, 2] <= cb[1]))
        # Lọc nhiễu hình thái học và chấm điểm chọn vùng liên thông khớp với bàn tay nhất.
        opening = int(cfg.get("opening_kernel_px", 5)) | 1
        closing = int(cfg.get("closing_kernel_px", 5)) | 1
        mask = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (opening, opening)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing, closing)))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        ranked: list[tuple[float, int]] = []
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            x0 = int(stats[index, cv2.CC_STAT_LEFT])
            y0 = int(stats[index, cv2.CC_STAT_TOP])
            width = int(stats[index, cv2.CC_STAT_WIDTH])
            height = int(stats[index, cv2.CC_STAT_HEIGHT])
            if (area < cfg["min_hand_area_px"] or
                    area > cfg.get("max_component_area_ratio", 0.25) * depth.size or
                    area / (width * height) < cfg.get("min_component_extent", 0.18) or
                    max(width / height, height / width) > cfg.get("max_component_aspect", 3.5)):
                continue
            region_labels = labels[y0:y0 + height, x0:x0 + width]
            region_depth = depth[y0:y0 + height, x0:x0 + width]
            component_values = region_depth[(region_labels == index) & np.isfinite(region_depth) & (region_depth > 0)]
            if component_values.size < cfg["min_hand_area_px"] // 2:
                continue
            component_depth = float(np.median(component_values))
            if not math.isfinite(component_depth) or component_depth <= 0:
                continue
            if self.previous_center_uv is None:
                score = component_depth + 0.001 / area
            else:
                pixel_jump = float(np.linalg.norm(centroids[index] - self.previous_center_uv))
                depth_jump = abs(component_depth - self.previous_depth_m)
                max_px, max_z = float(cfg["max_jump_px"]), float(cfg["max_depth_jump_m"])
                if pixel_jump > max_px or depth_jump > max_z:
                    continue
                score = pixel_jump / max_px + depth_jump / max_z + 0.1 * (component_depth - low) / (high - low)
            ranked.append((score, index))
        if not ranked:
            if self.previous_center_uv is not None:
                self.lock_misses += 1
                if self.lock_misses >= int(cfg.get("lock_reacquire_frames", 8)):
                    self.previous_center_uv = None
                    self.previous_depth_m = None
                    self.previous_palm_radius_px = 0.
                    self.lock_misses = 0
                    self._landmark_depth_offsets_m = [None, None, None]
                    self._landmarks = None
                    self._last_mp_points = None
                    self._mp_cache_age = 0
                    self._last_jaw_roll_rad = None
                    self._jaw_roll_glitch_frames = 0
                    self._jaw_roll_glitch_candidate = None
            return np.zeros(depth.shape, np.uint8), (cut_low, cut_high), hist, edges
        self.lock_misses = 0
        index = min(ranked)[1]
        return (labels == index).astype(np.uint8) * 255, (cut_low, cut_high), hist, edges

    # Chạy MediaPipe trên vùng cắt quanh mask (hoặc toàn ảnh nếu hụt) để lấy hướng bàn tay.
    def _detect_landmarks(self, color: np.ndarray, box: tuple[int, int, int, int]):
        """Detect in a padded mask ROI; retry the full image sparingly."""
        x0, y0, x1, y1 = box
        size = int(self.config["orientation"].get("landmark_input_width", 224))
        crop, scale, pad_x, pad_y = self._letterbox(color[y0:y1, x0:x1], size)
        result = self._hands.process(self._mp_rgb(crop))
        self._mp_calls += 1
        use_full = not result.multi_hand_landmarks and self._mp_calls % 2 == 0
        if use_full:
            crop, scale, pad_x, pad_y = self._letterbox(color, size)
            result = self._hands.process(self._mp_rgb(crop))
        if not result.multi_hand_landmarks:
            return None
        active_box = (0, 0, color.shape[1], color.shape[0]) if use_full else box
        hand_index = self._choose_hand(result, active_box, None)
        if hand_index is None:
            return None
        hand = result.multi_hand_landmarks[hand_index].landmark
        frame_landmarks = (result.multi_hand_world_landmarks[hand_index].landmark
                           if result.multi_hand_world_landmarks and
                           hand_index < len(result.multi_hand_world_landmarks) else hand)
        lm = np.array([[point.x, point.y, point.z] for point in frame_landmarks], dtype=np.float32)
        handedness = (result.multi_handedness[hand_index].classification[0].label
                      if getattr(result, "multi_handedness", None) and
                      hand_index < len(result.multi_handedness) else None)
        frame = hand_frame(lm, handedness, self._prev_e_palm)
        ids = (0, 5, 17)
        ox, oy = (0, 0) if use_full else (x0, y0)
        pixels = tuple((ox + (float(hand[i].x) * size - pad_x) / scale,
                        oy + (float(hand[i].y) * size - pad_y) / scale) for i in ids)
        return frame, pixels

    # Quản lý lấy hướng bàn tay từ MediaPipe (hỗ trợ chạy nền bất đồng bộ và cache).
    def _landmark_orientation(self, color: np.ndarray, depth: np.ndarray, mask: np.ndarray,
                              palm_depth_m: float, intr: CameraIntrinsics) -> np.ndarray | None:
        if self.config["segmentation"]["mode"] == "mediapipe_depth":
            return self._last_mp_frame
        if self._hands is None:
            return None
        max_cache_age = int(self.config["orientation"].get("landmark_cache_frames", 2))
        landmarks = None
        got_result = False
        if self._executor is not None:
            if self._future is not None and self._future.done():
                try:
                    landmarks = self._future.result()
                except Exception:
                    landmarks = None
                self._future = None
                got_result = True
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return None
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        side = min(max(color.shape[:2]), int(np.ceil(1.8 * max(x1 - x0, y1 - y0))))
        side = min(side, color.shape[0], color.shape[1])
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        x0 = int(np.clip(cx - side // 2, 0, color.shape[1] - side))
        y0 = int(np.clip(cy - side // 2, 0, color.shape[0] - side))
        box = (x0, y0, x0 + side, y0 + side)
        if self._executor is None or self._future is None:
            if self._executor is None:
                landmarks = self._detect_landmarks(color, box)
                got_result = True
            else:
                self._future = self._executor.submit(self._detect_landmarks, color.copy(), box)
        if got_result:
            if landmarks is not None:
                frame, self._landmarks = landmarks
                self._accept_hand_frame(frame)
                self._last_mp_points = self._last_mp_frame
                self._mp_cache_age = 0
            else:
                self._last_mp_points = None
                self._accept_hand_frame(None)
                self._mp_cache_age = max_cache_age + 1
        else:
            self._mp_cache_age += 1
        if self._last_mp_points is not None and self._mp_cache_age <= max_cache_age:
            return self._last_mp_points
        return None

    # Ước lượng hướng bàn tay chỉ từ đám mây điểm độ sâu bằng PCA/SVD (không cần MediaPipe).
    def _pca_orientation(self, mask: np.ndarray, depth: np.ndarray, intr: CameraIntrinsics) -> np.ndarray | None:
        stride = max(1, int(self.config["orientation"].get("pca_stride", 4)))
        yy, xx = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        zz = depth[::stride, ::stride]
        good = (mask[::stride, ::stride] > 0) & np.isfinite(zz) & (zz > 0)
        if np.count_nonzero(good) < 12:
            return None
        z, u, v = zz[good], xx[good], yy[good]
        cloud = np.column_stack(((u - intr.ppx) * z / intr.fx,
                                 (v - intr.ppy) * z / intr.fy, z))
        _, singular, vh = np.linalg.svd(cloud - np.mean(cloud, axis=0), full_matrices=False)
        if singular[1] < 1e-6:
            return None
        x, y = vh[0], vh[1]
        if self.previous_rotation is not None:
            prev = Rotation.from_quat(self.previous_rotation).as_matrix()
            if np.dot(x, prev[:, 0]) < 0:
                x = -x
            if np.dot(y, prev[:, 1]) < 0:
                y = -y
        else:
            if np.dot(y, np.array([0., -1., 0.])) < 0:
                y = -y
            if np.dot(x, np.array([1., 0., 0.])) < 0:
                x = -x
        normal = np.cross(x, y)
        if np.linalg.norm(normal) < 1e-7:
            return None
        normal /= np.linalg.norm(normal)
        y = np.cross(normal, x)
        return Rotation.from_matrix(np.column_stack((x, y, normal))).as_quat()

    # Hàm xử lý chính mỗi frame RGB-D: phân đoạn tay, tính vị trí 3D, hướng 6-DOF, kẹp và giữ HOLD.
    def process(self, color_bgr: np.ndarray, depth_m: np.ndarray, intr: CameraIntrinsics) -> HandObservation:
        """Estimate a hand from aligned arrays; valid for hardware-free tests."""
        if color_bgr.shape[:2] != depth_m.shape:
            raise ValueError("Color and depth sizes differ")
        self._active_intr = intr
        start = time.perf_counter()
        mask, cut, hist, edges = self._segment(color_bgr, depth_m, intr)
        t_seg = time.perf_counter()
        out = HandObservation(mask=mask, depth_cut_m=cut, histogram=hist,
                              histogram_edges=edges, orientation_mode=self.orientation_mode)
        if self.config["segmentation"]["mode"] == "mediapipe_depth":
            out.tracking_mode = self._current_tracking_mode
            out.roi_box = self._current_roi_box
            if self._last_landmarks_uv is not None:
                out.landmarks_uv = self._last_landmarks_uv.copy()
        # Tính 2 điểm ảo càng cua (T–4F), góc xoay 2D và thông số hình cầu để vẽ HUD.
        if out.landmarks_uv is not None and out.landmarks_uv.shape == (21, 2):
            uv = out.landmarks_uv
            p_thumb = 0.5 * (uv[2] + uv[4])
            p_fingers = 0.5 * (np.mean(uv[[6, 10, 14, 18]], axis=0) +
                               np.mean(uv[[8, 12, 16, 20]], axis=0))
            # Tính góc xoay cổ tay 2D từ trục càng cua dài (p_fingers - p_thumb), chỉ cập nhật khi đủ dài >= 18 px.
            v_jaw = p_fingers - p_thumb
            span_jaw = float(np.linalg.norm(v_jaw))
            min_jaw_span = float(
                self.config.get("orientation", {}).get(
                    "jaw_roll_min_span_px",
                    self.config.get("mapper", {}).get("jaw_roll_min_span_px", 18.0),
                )
            )
            out.jaw_span_px = span_jaw
            out.jaw_span_ok = bool(span_jaw >= min_jaw_span)
            if out.jaw_span_ok:
                raw_roll_2d = float(np.arctan2(v_jaw[1], v_jaw[0]))
                prev_roll = self._last_jaw_roll_rad
                if prev_roll is not None:
                    delta_roll = math.atan2(math.sin(raw_roll_2d - prev_roll), math.cos(raw_roll_2d - prev_roll))
                    if abs(delta_roll) > math.radians(35.0):
                        if (self._jaw_roll_glitch_candidate is not None
                                and abs(math.atan2(math.sin(raw_roll_2d - self._jaw_roll_glitch_candidate),
                                                   math.cos(raw_roll_2d - self._jaw_roll_glitch_candidate))) <= math.radians(20.0)):
                            self._jaw_roll_glitch_frames += 1
                        else:
                            self._jaw_roll_glitch_frames = 1
                        self._jaw_roll_glitch_candidate = raw_roll_2d
                        if self._jaw_roll_glitch_frames >= 4:
                            self._last_jaw_roll_rad = raw_roll_2d
                            self._jaw_roll_glitch_frames = 0
                            self._jaw_roll_glitch_candidate = None
                    else:
                        self._last_jaw_roll_rad = raw_roll_2d
                        self._jaw_roll_glitch_frames = 0
                        self._jaw_roll_glitch_candidate = None
                else:
                    self._last_jaw_roll_rad = raw_roll_2d
                    self._jaw_roll_glitch_frames = 0
                    self._jaw_roll_glitch_candidate = None
            out.jaw_roll_rad = self._last_jaw_roll_rad
            out.jaw_thumb_uv = (float(p_thumb[0]), float(p_thumb[1]))
            out.jaw_fingers_uv = (float(p_fingers[0]), float(p_fingers[1]))
            grip_mode = str(self.config.get("gripper", {}).get("mode", "claw_4f")).lower()
            if grip_mode in ("claw_4f", "claw_4f_occlusion_aware"):
                p_4tips_uv = 0.4 * uv[8] + 0.3 * uv[12] + 0.2 * uv[16] + 0.1 * uv[20]
                out.claw_thumb_tip_uv = (float(uv[4, 0]), float(uv[4, 1]))
                out.claw_four_tips_uv = (float(p_4tips_uv[0]), float(p_4tips_uv[1]))
            palm_uv = np.mean(uv[[0, 5, 9, 13, 17]], axis=0)
            tip_dists_px = np.linalg.norm(uv[[4, 8, 12, 16, 20]] - palm_uv, axis=1)
            out.sphere_center_uv = (float(palm_uv[0]), float(palm_uv[1]))
            out.sphere_radius_px = float(0.6 * np.mean(tip_dists_px) + 0.4 * np.max(tip_dists_px))
            palm_center_uv = np.mean(uv[[5, 9, 13, 17]], axis=0)
            anchor = 0.55 * uv[0] + 0.45 * palm_center_uv
            out.anchor_uv = (float(anchor[0]), float(anchor[1]))
        elif self._rescue_active:
            out.sphere_center_uv = self._rescue_sphere_center_uv
            out.sphere_radius_px = self._rescue_sphere_radius_px
            out.anchor_uv = self._rescue_center_uv
        if self._last_palm_landmarks is not None:
            out.palm_landmarks = self._last_palm_landmarks.copy()
        out.area_px = int(np.count_nonzero(mask))
        core_debug = {"capture_mask": self.debug_overlay}
        if self.config["segmentation"]["mode"] == "mediapipe_depth" and self._pending_core is not None:
            core_debug["precomputed"] = self._pending_core
        center = palm_center(mask, depth_m, intr, self.previous_center_uv,
                             self._core_config, core_debug)
        if center is None and self._rescue_active and self._rescue_center_uv is not None and self._rescue_depth_m is not None:
            ru, rv = self._rescue_center_uv
            rz = float(self._rescue_depth_m)
            rpos = np.array([(ru - intr.ppx) * rz / intr.fx,
                             (rv - intr.ppy) * rz / intr.fy, rz], dtype=np.float32)
            center = ((int(round(ru)), int(round(rv))), float(self._rescue_sphere_radius_px or 20.0), rpos)
            core_debug["valid_pixels"] = int(out.area_px)
        out.valid_depth_pixels = core_debug.get("valid_pixels", 0)
        out.palm_core_roi = core_debug.get("core_roi")
        # Tính vị trí 3D tâm tay, lọc gai Median-5, nối mềm khi bắt lại và cập nhật vận tốc ROI.
        if center is not None:
            out.center_uv, out.palm_radius_px, raw_pos = center
            raw_pos = np.asarray(raw_pos, dtype=np.float32)
            if self._filtered_depth_last is not None:
                raw_pos[2] = self._filtered_depth_last
            if self._anchor_uv is not None and self._depth_status:
                au, av = self._anchor_uv
                z_anchor = float(raw_pos[2])
                raw_pos = np.array([(au - intr.ppx) * z_anchor / intr.fx,
                                    (av - intr.ppy) * z_anchor / intr.fy,
                                    z_anchor], dtype=np.float32)
                out.center_uv = (int(round(au)), int(round(av)))
                out.anchor_uv = self._anchor_uv
            out.raw_position_m = raw_pos.copy()
            seg_cfg = self.config["segmentation"]
            med_win = max(1, int(seg_cfg.get("position_median_window", 5)))
            if self._position_median_buf.maxlen != med_win:
                self._position_median_buf = deque(self._position_median_buf, maxlen=med_win)
            self._position_median_buf.append(raw_pos.copy())
            if len(self._position_median_buf) > 1:
                filtered_pos = np.median(
                    np.stack(self._position_median_buf, axis=0), axis=0
                ).astype(np.float32)
            else:
                filtered_pos = raw_pos.copy()
            if self._reacquire_pos_blend_remaining > 0 and self._blend_position_m is not None:
                p_alpha = float(np.clip(seg_cfg.get("reacquire_blend_alpha", 0.20), 0.05, 1.0))
                filtered_pos = (p_alpha * filtered_pos + (1.0 - p_alpha) * self._blend_position_m).astype(np.float32)
                self._reacquire_pos_blend_remaining -= 1
            z_sensor_m = float(filtered_pos[2])
            out.position_m = filtered_pos
            self._blend_position_m = np.array([filtered_pos[0], filtered_pos[1], z_sensor_m], dtype=np.float32)
            self.previous_center_uv = out.center_uv
            self.previous_depth_m = z_sensor_m
            self.previous_palm_radius_px = out.palm_radius_px
            if self.config["segmentation"]["mode"] == "mediapipe_depth":
                if self._velocity_center_uv is not None and self.lost_frames == 0:
                    delta_uv = (np.asarray(out.center_uv, dtype=np.float32) - np.asarray(
                        self._velocity_center_uv, dtype=np.float32)) / self._detection_gap_frames
                    self._roi_velocity_uv = (0.6 * self._roi_velocity_uv +
                                            0.4 * np.clip(delta_uv, -80., 80.)).astype(np.float32)
                if self._velocity_depth_m is not None and self.lost_frames == 0:
                    delta_z = (z_sensor_m - self._velocity_depth_m) / self._detection_gap_frames
                    self._roi_velocity_z = 0.6 * self._roi_velocity_z + 0.4 * float(
                        np.clip(delta_z, -0.10, 0.10))
                self._velocity_center_uv = out.center_uv
                self._velocity_depth_m = z_sensor_m
        t_geometry = time.perf_counter()
        # Ước lượng và làm mượt quaternion hướng bàn tay (có bù độ sâu thực nếu bật).
        if out.position_m is not None:
            if self._rescue_active:
                # Trong DEPTH_RESCUE, giữ nguyên quaternion cuối cùng để J4/J6 đứng yên ổn định.
                if self.previous_rotation is not None:
                    out.quaternion_xyzw = self.previous_rotation.copy()
                elif self._last_mp_frame is not None:
                    out.quaternion_xyzw = self._last_mp_frame.copy()
                else:
                    out.quaternion_xyzw = np.array([0., 0., 0., 1.], dtype=float)
                out.mp_ok = False
            elif self.orientation_mode == "none":
                out.quaternion_xyzw = np.array([0., 0., 0., 1.], dtype=float)
                out.mp_ok = True
            elif self.orientation_mode == "hybrid_palm_plane":
                candidate = self._landmark_orientation(color_bgr, depth_m, mask,
                                                        float(out.position_m[2]), intr)
                self._last_plane_planarity = 0.0
                self._last_plane_weight = 0.0
                if candidate is not None and self.config["segmentation"]["mode"] == "mediapipe_depth":
                    ori_cfg = self.config["orientation"]
                    plane_w = 0.0
                    if bool(ori_cfg.get("plane_fusion_enabled", True)):
                        candidate, pl, plane_w = fuse_palm_plane_svd(
                            depth_m, mask, float(out.position_m[2]), intr, candidate, ori_cfg
                        )
                        self._last_plane_planarity = pl
                        self._last_plane_weight = plane_w
                    if (plane_w <= 1e-4
                            and float(ori_cfg.get("fusion_alpha", 0.20)) > 0.0
                            and self._last_palm_world_5 is not None and out.landmarks_uv is not None):
                        candidate = fuse_palm_orientation(
                            self._last_palm_world_5, out.landmarks_uv[[0, 5, 9, 13, 17]],
                            depth_m, mask, float(out.position_m[2]), intr, candidate,
                            ori_cfg)
                out.quaternion_xyzw = self.rotation_filter.update(candidate)
                out.mp_ok = (candidate is not None and self.lost_frames == 0
                             and not self.rotation_filter.last_rejected)
            else:
                candidate = self._pca_orientation(mask, depth_m, intr)
                out.quaternion_xyzw = self.rotation_filter.update(candidate)
            if out.quaternion_xyzw is not None:
                self.previous_rotation = out.quaternion_xyzw.copy()
            if (out.quaternion_xyzw is not None
                    and self.orientation_mode == "hybrid_palm_plane"
                    and np.all(np.isfinite(out.quaternion_xyzw))):
                x_fused = Rotation.from_quat(out.quaternion_xyzw).as_matrix()[:, 0]
                fused_pitch_rad = math.asin(float(np.clip(-float(x_fused[1]), -1.0, 1.0)))
                self._last_wrist_pitch_3d = fused_pitch_rad
                out.wrist_pitch_3d_rad = fused_pitch_rad
            # Chống gãy góc khi tay chạm mép khung hình hoặc tụt mp_ok (rollback về 2–3 frame sạch gần nhất).
            self._apply_edge_orientation_freeze(out, color_bgr.shape[0], color_bgr.shape[1])
            # Tách vị trí 3D khỏi xoay/cụp cổ tay bằng PoseDecoupler 4 lớp (tắt Pitch-Z-Hold 1 trục khi bật để tránh trùng).
            if self._pose_decoupler.enabled:
                cur_pitch_deg: float | None = None
                cur_roll_deg: float | None = None
                if out.quaternion_xyzw is not None and np.all(np.isfinite(out.quaternion_xyzw)):
                    r_mat = Rotation.from_quat(out.quaternion_xyzw).as_matrix()
                    x_fwd = r_mat[:, 0]
                    cur_pitch_deg = math.degrees(math.atan2(-float(x_fwd[1]), -float(x_fwd[2])))
                    if out.jaw_roll_rad is not None and math.isfinite(out.jaw_roll_rad):
                        cur_roll_deg = math.degrees(float(out.jaw_roll_rad))
                    else:
                        cur_roll_deg = math.degrees(math.atan2(float(r_mat[1, 1]), float(r_mat[0, 1])))
                elif self._last_world_landmarks is not None and self._last_world_landmarks.shape == (21, 3):
                    v_fwd = np.mean(self._last_world_landmarks[[5, 9, 13, 17]], axis=0) - self._last_world_landmarks[0]
                    if float(np.linalg.norm(v_fwd)) > 1e-6:
                        cur_pitch_deg = math.degrees(math.atan2(-float(v_fwd[1]), -float(v_fwd[2])))
                    if out.jaw_roll_rad is not None and math.isfinite(out.jaw_roll_rad):
                        cur_roll_deg = math.degrees(float(out.jaw_roll_rad))
                dec = self._pose_decoupler.update(
                    p_palm_cam=out.position_m,
                    world_landmarks=self._last_world_landmarks,
                    pitch_deg=cur_pitch_deg,
                    roll_deg=cur_roll_deg,
                    timestamp=start,
                    mp_ok=out.mp_ok,
                    orientation_edge_clipped=out.orientation_edge_clipped,
                )
                out.position_m = dec.position_m.astype(np.float32)
                out.pos_untrusted = dec.pos_untrusted
                out.rot_lock_active = dec.rot_lock_active
                out.sphere_holding = dec.sphere_holding
                out.pitch_z_hold_active = False
            else:
                # Áp dụng Pitch-Z-Hold SAU bước orientation (đã có quaternion hiện tại) và SAU lọc EMA/Median của Z.
                z_out_m, z_hold_active = self._apply_pitch_z_hold(
                    float(out.position_m[2]), out.quaternion_xyzw, start
                )
                out.position_m = out.position_m.copy()
                out.position_m[2] = np.float32(z_out_m)
                out.pitch_z_hold_active = z_hold_active
                out.pos_untrusted = False
                out.rot_lock_active = False
                out.sphere_holding = False
        else:
            self._landmarks = None
            self._last_mp_points = None
            self._mp_cache_age = 0
        if out.position_m is not None and self._last_gripper_close is not None:
            out.gripper_close = self._last_gripper_close
            out.gripper = self._last_gripper
            out.claw_ratio = self._last_claw_ratio
            out.thumb_visibility = self._thumb_visibility
            out.thumb_occluded = self._thumb_occluded
            out.sphere_ratio = self._last_sphere_ratio
            if not out.orientation_frozen:
                out.wrist_pitch_3d_rad = self._last_wrist_pitch_3d
                out.wrist_roll_3d_rad = self._last_wrist_roll_3d
            out.gesture_raw = "CLOSE" if self._last_gripper_close > 0.5 else "OPEN"
            out.is_calib_pose = bool(self._last_calib_pose and out.mp_ok and
                                     self.orientation_mode == "hybrid_palm_plane")
            # Tự hiệu chuẩn bán kính hình cầu 3D (mở/đóng) thưa nhịp (mỗi 15 frame) để giữ tốc độ 30 FPS.
            if (not self._rescue_active and out.tracking_mode == "TRACK" and out.mp_ok
                    and out.center_uv is not None and out.gripper is not None
                    and (out.gripper >= 0.85 or out.gripper <= 0.15)):
                self._pc_cal_counter = (self._pc_cal_counter + 1) % 15
                if self._pc_cal_counter == 0:
                    r_pc_cal = self._measure_point_cloud_radius_m(
                        depth_m, intr, (float(out.center_uv[0]), float(out.center_uv[1])), float(out.position_m[2]))
                    if r_pc_cal is not None:
                        if out.gripper >= 0.85 and 0.065 <= r_pc_cal <= 0.150:
                            self._pc_radius_open_m = 0.92 * self._pc_radius_open_m + 0.08 * r_pc_cal
                        elif out.gripper <= 0.15 and 0.030 <= r_pc_cal <= 0.085:
                            self._pc_radius_closed_m = 0.92 * self._pc_radius_closed_m + 0.08 * r_pc_cal
                        if self._pc_radius_open_m < self._pc_radius_closed_m + 0.020:
                            self._pc_radius_open_m = self._pc_radius_closed_m + 0.020
        # Lưu tư thế hợp lệ cuối hoặc giữ nguyên trạng thái (HOLD) khi bị khuất tay ngắn hạn.
        if self.config["segmentation"]["mode"] == "mediapipe_depth":
            if (out.position_m is not None and out.quaternion_xyzw is not None and
                    out.gripper is not None and
                    (out.mp_ok or (self.orientation_mode != "hybrid_palm_plane" and
                                   self._last_mp_frame is not None))):
                self._last_valid_pose = (out.position_m.copy(), out.quaternion_xyzw.copy(),
                                         out.gripper, out.gesture_raw, out.center_uv, out.palm_radius_px,
                                         None if out.palm_landmarks is None else out.palm_landmarks.copy(),
                                         out.jaw_thumb_uv, out.jaw_fingers_uv, out.jaw_roll_rad,
                                         out.claw_ratio, out.sphere_ratio, out.sphere_center_uv,
                                         out.sphere_radius_px, out.wrist_pitch_3d_rad, out.wrist_roll_3d_rad,
                                         out.claw_thumb_tip_uv, out.claw_four_tips_uv,
                                         out.thumb_visibility, out.thumb_occluded)
                self._last_valid_time = start
            elif out.position_m is None:
                hold_s = float(self.config["segmentation"].get("blind_spot_hold_s", 0.35))
                hold_frames = (0 < self.lost_frames <= int(
                    self.config["segmentation"].get("lock_reacquire_frames", 3)))
                hold_time = (self._last_valid_time is not None and
                             start - self._last_valid_time <= hold_s)
                if (self._last_valid_pose is not None and self._last_valid_time is not None and
                        (hold_frames or hold_time)):
                    (pos, quat, grip, gesture, center_uv, radius, palm_landmarks,
                     jaw_thumb_uv, jaw_fingers_uv, jaw_roll_rad, claw_ratio,
                     sphere_ratio, sphere_center_uv, sphere_radius_px,
                     wrist_pitch_3d, wrist_roll_3d,
                     claw_thumb_tip_uv, claw_four_tips_uv,
                     thumb_visibility, thumb_occluded) = self._last_valid_pose
                    out.position_m, out.quaternion_xyzw = pos.copy(), quat.copy()
                    out.gripper, out.gesture_raw = grip, gesture
                    out.gripper_close = 1.0 - grip
                    out.claw_ratio = claw_ratio
                    out.claw_thumb_tip_uv = claw_thumb_tip_uv
                    out.claw_four_tips_uv = claw_four_tips_uv
                    out.thumb_visibility = thumb_visibility
                    out.thumb_occluded = thumb_occluded
                    out.sphere_ratio = sphere_ratio
                    out.sphere_center_uv = sphere_center_uv
                    out.sphere_radius_px = sphere_radius_px
                    out.wrist_pitch_3d_rad = wrist_pitch_3d
                    out.wrist_roll_3d_rad = wrist_roll_3d
                    out.palm_landmarks = None if palm_landmarks is None else palm_landmarks.copy()
                    out.center_uv, out.palm_radius_px = center_uv, radius
                    out.jaw_thumb_uv, out.jaw_fingers_uv, out.jaw_roll_rad = (
                        jaw_thumb_uv, jaw_fingers_uv, jaw_roll_rad)
                    out.is_holding = True
                    out.tracking_mode = "HOLD"
                    out.mp_ok = False
                    # Khi chuyển sang HOLD (mp_ok tụt 1->0), đóng băng hướng ở frame sạch 2–3 frame trước.
                    if self._prev_mp_ok and not self._orient_frozen and len(self._clean_orient_buf) > 0:
                        self._orient_frozen = True
                        self._frozen_orient = self._clean_orient_buf[0]
                        self._orient_safe_streak = 0
                    if self._orient_frozen and self._frozen_orient is not None:
                        fq, f_jaw, f_p3d, f_r3d = self._frozen_orient
                        out.quaternion_xyzw = fq.copy()
                        if f_jaw is not None:
                            out.jaw_roll_rad = f_jaw
                        out.jaw_span_ok = False
                        out.wrist_pitch_3d_rad = f_p3d
                        out.wrist_roll_3d_rad = f_r3d
                        out.orientation_frozen = True
                else:
                    self._last_valid_pose = None
                    self._last_valid_time = None
                    self._accept_hand_frame(None)
                    self._last_landmarks_uv = None
                    self._last_jaw_roll_rad = None
                    self._jaw_roll_glitch_frames = 0
                    self._jaw_roll_glitch_candidate = None
                    self.reset_pitch_z_offset()
                    self._reset_edge_orient_freeze()
                    self._roi_bbox = None
                    self._position_median_buf.clear()
                    self.rotation_filter.reset()
                    self.previous_rotation = None
        elif out.position_m is None:
            self._accept_hand_frame(None)
            self._last_jaw_roll_rad = None
            self._jaw_roll_glitch_frames = 0
            self._jaw_roll_glitch_candidate = None
            self.reset_pitch_z_offset()
            self._reset_edge_orient_freeze()
            self._position_median_buf.clear()
        self._prev_mp_ok = bool(out.mp_ok)
        out.timings_ms = {"segmentation": (t_seg - start) * 1000,
                          "geometry": (t_geometry - t_seg) * 1000,
                          "orientation": (time.perf_counter() - t_geometry) * 1000}
        out.depth_status = self._depth_status
        out.raw_depth_m = self._raw_depth_last
        out.gripper_filter_state = self._gripper_filter_state
        return out
