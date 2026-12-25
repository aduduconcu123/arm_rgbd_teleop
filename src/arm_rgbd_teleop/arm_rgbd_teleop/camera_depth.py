"""Aligned RealSense RGB-D capture with switchable depth post-processing."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

import cv2
import numpy as np


# Lưu thông số nội tại (tiêu cự fx/fy và tâm ảnh ppx/ppy) của camera màu đã căn chỉnh.
@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics for the aligned color image."""

    fx: float
    fy: float
    ppx: float
    ppy: float


# Lọc nhiễu ảnh độ sâu (đơn vị mét) bằng OpenCV mà không làm lệch biên vật thể.
def preprocess_depth(depth_m: np.ndarray, config: dict) -> np.ndarray:
    """Denoise valid metric depth without moving foreground boundaries."""
    depth = np.asarray(depth_m, dtype=np.float32)
    z_min = float(config.get("z_min", 0.0))
    z_max = float(config.get("z_max", np.inf))
    valid = np.isfinite(depth) & (depth > 0) & (depth >= z_min) & (depth <= z_max)
    work = np.where(valid, depth, 0).astype(np.float32)
    method = config.get("opencv_filter", "none")
    kernel = int(config.get("opencv_kernel", 5)) | 1
    # Lọc làm mượt bằng median hoặc bilateral và chỉ giữ điểm sai lệch trong ngưỡng an toàn.
    if method == "median":
        # Replace isolated invalid samples only in the filter input; preserve the output mask.
        near_valid = cv2.dilate(work, np.ones((3, 3), np.uint8))
        temporary = np.where(valid, work, near_valid)
        candidate = cv2.medianBlur(temporary, min(max(kernel, 3), 5))
    elif method == "bilateral":
        candidate = cv2.bilateralFilter(work, kernel, 0.03, 4.)
    elif method != "none":
        raise ValueError(f"Unsupported depth filter: {method}")
    if method != "none":
        max_delta = float(config.get("max_filter_delta_m", 0.03))
        work = np.where(valid & (np.abs(candidate - work) <= max_delta), candidate, work)
    # Vá các lỗ khuyết nhỏ trên vùng độ sâu bằng phép đóng hình thái học và inpaint.
    if config.get("morphological_closing", True) and not config.get("sdk_hole_filling", False):
        closed = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((3, 3), np.uint8)).astype(bool)
        holes = closed & ~valid
        if np.any(holes):
            work = cv2.inpaint(work, holes.astype(np.uint8), 2, cv2.INPAINT_NS)
        work[~closed] = 0
    else:
        work[~valid] = 0
    return np.maximum(work, 0).astype(np.float32)


# Quản lý thu ảnh RGB-D từ Intel RealSense, căn chỉnh Depth-Color và chạy bộ lọc hậu xử lý.
class RealSenseDepthCamera:
    """Capture 640x480 color and depth at 30 FPS and align depth to color."""

    # Khởi tạo pipeline RealSense, cấu hình luồng ảnh, bộ lọc SDK và luồng đọc nền.
    def __init__(self, camera_config: dict | None = None, depth_config: dict | None = None):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("Install pyrealsense2 to use the RealSense camera") from exc
        self.rs = rs
        camera_config = camera_config or {}
        self.depth_config = depth_config or {}
        self.enable_filter = True
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        width = int(camera_config.get("width", 640))
        height = int(camera_config.get("height", 480))
        fps = int(camera_config.get("fps", 30))
        self.timeout_ms = int(camera_config.get("wait_timeout_ms", 2000))
        self._color_is_rgb = False
        # Mở luồng màu + độ sâu ở định dạng BGR8 (tự chuyển sang RGB8 nếu camera như D405 yêu cầu).
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        try:
            self.profile = self.pipeline.start(self.config)
        except RuntimeError:
            self.config = rs.config()
            self.config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
            self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            self.profile = self.pipeline.start(self.config)
            self._color_is_rgb = True
        try:
            self.device_name = self.profile.get_device().get_info(rs.camera_info.name)
        except (RuntimeError, TypeError):
            self.device_name = "RealSense"
        self._stopped = False
        # Khởi tạo bộ căn chỉnh Depth sang Color và các bộ lọc Spatial/Temporal/Hole Filling của SDK.
        self.align = rs.align(rs.stream.color)
        self.depth_to_disparity = rs.disparity_transform(True)
        self.disparity_to_depth = rs.disparity_transform(False)
        self.spatial = rs.spatial_filter()
        self.temporal = rs.temporal_filter()
        self.hole_filling = rs.hole_filling_filter()
        try:
            self.spatial.set_option(rs.option.filter_magnitude, 1)
            if "sdk_spatial_magnitude" in self.depth_config:
                self.spatial.set_option(
                    rs.option.filter_magnitude,
                    float(self.depth_config["sdk_spatial_magnitude"]),
                )
            if "sdk_spatial_alpha" in self.depth_config:
                self.spatial.set_option(
                    rs.option.filter_smooth_alpha,
                    float(self.depth_config["sdk_spatial_alpha"]),
                )
            if "sdk_spatial_delta" in self.depth_config:
                self.spatial.set_option(
                    rs.option.filter_smooth_delta,
                    float(self.depth_config["sdk_spatial_delta"]),
                )
        except (RuntimeError, TypeError):
            pass
        # Tối ưu cảm biến giảm độ trễ (tắt ưu tiên auto-exposure và đặt hàng đợi 1 frame).
        for sensor in self.profile.get_device().query_sensors():
            for opt, val in (
                (rs.option.auto_exposure_priority, 0),
                (rs.option.frames_queue_size, 1),
            ):
                try:
                    if sensor.supports(opt):
                        sensor.set_option(opt, val)
                except (RuntimeError, TypeError):
                    pass
        try:
            self.temporal.set_option(rs.option.filter_smooth_alpha,
                                     float(self.depth_config.get("sdk_temporal_alpha", 0.75)))
            if "sdk_temporal_delta" in self.depth_config:
                self.temporal.set_option(
                    rs.option.filter_smooth_delta,
                    float(self.depth_config["sdk_temporal_delta"]),
                )
        except (RuntimeError, TypeError):
            pass
        try:
            self.temporal.set_option(
                rs.option.holes_fill,
                float(self.depth_config.get("sdk_temporal_holes_fill", 0)),
            )
        except (AttributeError, RuntimeError, TypeError):
            pass
        self.depth_scale = self.profile.get_device().first_depth_sensor().get_depth_scale()
        self.intrinsics: CameraIntrinsics | None = None
        self._threaded = bool(camera_config.get("threaded_capture", True))
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._latest = None
        self._thread_error: Exception | None = None
        self._thread: threading.Thread | None = None
        self.last_frame_id: int | None = None
        self.last_capture_monotonic: float | None = None
        self.last_depth_processing_ms = 0.0
        # The first frame after pipeline start can take ~1 s (USB/auto-exposure warm-up).
        self._first_frame_timeout_ms = max(self.timeout_ms, 5000)
        self._got_first_frame = False
        # Khởi chạy luồng nền liên tục lấy frame mới nhất để không làm nghẽn vòng xử lý chính.
        if self._threaded:
            self._thread = threading.Thread(target=self._capture_loop, name="realsense_capture", daemon=True)
            self._thread.start()

    # Đọc 1 bộ frame, căn chỉnh Depth theo Color, áp dụng các bộ lọc đang bật và đổi sang mét.
    def _grab_once(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, CameraIntrinsics]:
        """Capture aligned arrays and run only enabled filters."""
        frames = self.pipeline.wait_for_frames(
            self.timeout_ms if self._got_first_frame else self._first_frame_timeout_ms)
        self._got_first_frame = True
        capture_time = time.monotonic()
        depth_started = time.perf_counter()
        use_sdk = any(self.depth_config.get(k, False) for k in
                      ("sdk_spatial", "sdk_temporal", "sdk_hole_filling"))
        use_cv = (self.depth_config.get("opencv_filter", "none") != "none" or
                  bool(self.depth_config.get("morphological_closing", False)))
        # Chỉ gọi align.process() đúng 1 lần mỗi frame (lọc SDK trước nếu bật, rồi align duy nhất 1 lần).
        if self.enable_filter and use_sdk:
            aligned_frames = self.align.process(self._filter_frameset(frames))
        else:
            aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Missing aligned RealSense frames")
        rs_intr = color_frame.profile.as_video_stream_profile().intrinsics
        self.intrinsics = CameraIntrinsics(rs_intr.fx, rs_intr.fy, rs_intr.ppx, rs_intr.ppy)
        depth_m = np.asanyarray(depth_frame.get_data(), dtype=np.float32) * self.depth_scale
        raw = depth_m
        # Áp dụng lọc OpenCV bổ sung (nếu bật) hoặc chỉ cắt ngưỡng hợp lệ [z_min, z_max] (không lọc toàn khung).
        if self.enable_filter and use_cv:
            depth = preprocess_depth(depth_m, self.depth_config)
        else:
            low = float(self.depth_config.get("z_min", 0.0))
            high = float(self.depth_config.get("z_max", np.inf))
            depth = np.where(np.isfinite(depth_m) & (depth_m > 0) &
                             (depth_m >= low) & (depth_m <= high), depth_m, 0).astype(np.float32)
            if self.enable_filter and use_sdk:
                raw = depth
        color = np.asanyarray(color_frame.get_data()).copy()
        if self._color_is_rgb:
            color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
        self.last_frame_id = int(color_frame.get_frame_number())
        self.last_capture_monotonic = capture_time
        self.last_depth_processing_ms = (time.perf_counter() - depth_started) * 1000.0
        return color, raw, depth, self.intrinsics

    # Chạy chuỗi bộ lọc độ sâu của RealSense SDK (Disparity -> Spatial -> Temporal -> Hole Filling).
    def _filter_frameset(self, frames):
        """Run SDK depth filters on the frameset; built-in filters pass color through."""
        filtered = self.depth_to_disparity.process(frames)
        if self.depth_config.get("sdk_spatial", False):
            filtered = self.spatial.process(filtered)
        if self.depth_config.get("sdk_temporal", False):
            filtered = self.temporal.process(filtered)
        filtered = self.disparity_to_depth.process(filtered)
        if self.depth_config.get("sdk_hole_filling", False):
            mode = str(self.depth_config.get("sdk_hole_filling_mode", "nearest")).lower()
            mode_value = {"fill_from_left": 0, "nearest": 2, "farthest": 1}.get(mode, 2)
            try:
                self.hole_filling.set_option(self.rs.option.holes_fill, mode_value)
            except (RuntimeError, TypeError):
                pass
            filtered = self.hole_filling.process(filtered)
        return filtered.as_frameset()

    # Vòng lặp chạy nền liên tục lấy frame mới nhất và lưu lỗi nếu camera gặp sự cố.
    def _capture_loop(self) -> None:
        while not self._stopped:
            try:
                result = self._grab_once()
            except Exception as exc:
                if not self._stopped:
                    with self._lock:
                        self._thread_error = exc
                        self._event.set()
                break
            with self._lock:
                self._latest = result
                self._event.set()

    # Trả về bộ ảnh (color, raw_depth, filtered_depth, intrinsics) mới nhất cho luồng chính.
    def get_frames(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, CameraIntrinsics]:
        """Return the newest aligned frame without building a processing queue."""
        if self._stopped:
            raise RuntimeError("Camera has been stopped")
        if not self._threaded:
            return self._grab_once()
        # Wait longer than the capture thread so its own error surfaces first.
        wait_ms = (2 * self.timeout_ms if self._got_first_frame
                   else self._first_frame_timeout_ms + self.timeout_ms)
        if not self._event.wait(timeout=wait_ms / 1000.0):
            raise RuntimeError("Timed out waiting for RealSense frames")
        with self._lock:
            self._event.clear()
            if self._thread_error is not None:
                raise self._thread_error
            return self._latest

    # Dừng luồng nền và đóng kết nối pipeline RealSense an toàn đúng một lần.
    def stop(self) -> None:
        """Release the device exactly once."""
        if not self._stopped:
            self._stopped = True
            if self._thread is not None:
                self._thread.join(timeout=1.5)
            self.pipeline.stop()
