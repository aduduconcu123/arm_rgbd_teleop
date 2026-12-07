"""Aligned RealSense RGB-D capture with switchable depth post-processing."""

from __future__ import annotations

from dataclasses import dataclass
import threading

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics for the aligned color image."""

    fx: float
    fy: float
    ppx: float
    ppy: float


def preprocess_depth(depth_m: np.ndarray, config: dict) -> np.ndarray:
    """Denoise valid metric depth without moving foreground boundaries."""
    depth = np.asarray(depth_m, dtype=np.float32)
    z_min = float(config.get("z_min", 0.0))
    z_max = float(config.get("z_max", np.inf))
    valid = np.isfinite(depth) & (depth > 0) & (depth >= z_min) & (depth <= z_max)
    work = np.where(valid, depth, 0).astype(np.float32)
    method = config.get("opencv_filter", "none")
    kernel = int(config.get("opencv_kernel", 5)) | 1
    if method == "median":
        candidate = cv2.medianBlur(work, min(max(kernel, 3), 5))
    elif method == "bilateral":
        candidate = cv2.bilateralFilter(work, kernel, 0.03, 4.)
    elif method != "none":
        raise ValueError(f"Unsupported depth filter: {method}")
    if method != "none":
        max_delta = float(config.get("max_filter_delta_m", 0.03))
        work = np.where(valid & (np.abs(candidate - work) <= max_delta), candidate, work)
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


class RealSenseDepthCamera:
    """Capture 640x480 color and depth at 30 FPS and align depth to color."""

    def __init__(self, camera_config: dict | None = None, depth_config: dict | None = None):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("Install pyrealsense2 to use the D435") from exc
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
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.profile = self.pipeline.start(self.config)
        self._stopped = False
        self.align = rs.align(rs.stream.color)
        self.spatial = rs.spatial_filter()
        self.temporal = rs.temporal_filter()
        self.hole_filling = rs.hole_filling_filter()
        try:
            self.spatial.set_option(rs.option.filter_magnitude, 1)
        except (RuntimeError, TypeError):
            pass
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
        except (RuntimeError, TypeError):
            pass
        try:
            self.temporal.set_option(rs.option.holes_fill, 0)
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
        if self._threaded:
            self._thread = threading.Thread(target=self._capture_loop, name="realsense_capture", daemon=True)
            self._thread.start()

    def _grab_once(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, CameraIntrinsics]:
        """Capture aligned arrays and run only enabled filters."""
        frames = self.align.process(self.pipeline.wait_for_frames(self.timeout_ms))
        color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Missing aligned RealSense frames")
        rs_intr = color_frame.profile.as_video_stream_profile().intrinsics
        self.intrinsics = CameraIntrinsics(rs_intr.fx, rs_intr.fy, rs_intr.ppx, rs_intr.ppy)
        raw = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self.depth_scale
        filtered = depth_frame
        use_sdk = any(self.depth_config.get(k, True) for k in
                      ("sdk_spatial", "sdk_temporal", "sdk_hole_filling"))
        use_cv = (self.depth_config.get("opencv_filter", "none") != "none" or
                  bool(self.depth_config.get("morphological_closing", False)))
        if self.enable_filter and use_sdk:
            if self.depth_config.get("sdk_spatial", True):
                filtered = self.spatial.process(filtered)
            if self.depth_config.get("sdk_temporal", True):
                filtered = self.temporal.process(filtered)
            if self.depth_config.get("sdk_hole_filling", True):
                filtered = self.hole_filling.process(filtered)
        if self.enable_filter and (use_sdk or use_cv):
            depth = np.asanyarray(filtered.get_data(), dtype=np.float32) * self.depth_scale
        else:
            depth = raw
        if self.enable_filter and use_cv:
            preprocess_config = self.depth_config
            if self.depth_config.get("sdk_hole_filling", True):
                preprocess_config = {**self.depth_config, "sdk_hole_filling": True}
            depth = preprocess_depth(depth, preprocess_config)
        else:
            low = float(self.depth_config.get("z_min", 0.0))
            high = float(self.depth_config.get("z_max", np.inf))
            depth = np.where(np.isfinite(depth) & (depth > 0) &
                             (depth >= low) & (depth <= high), depth, 0).astype(np.float32)
        color = np.asanyarray(color_frame.get_data()).copy()
        return color, raw, depth, self.intrinsics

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

    def get_frames(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, CameraIntrinsics]:
        """Return the newest aligned frame without building a processing queue."""
        if self._stopped:
            raise RuntimeError("Camera has been stopped")
        if not self._threaded:
            return self._grab_once()
        if not self._event.wait(timeout=self.timeout_ms / 1000.0):
            raise RuntimeError("Timed out waiting for RealSense frames")
        with self._lock:
            self._event.clear()
            if self._thread_error is not None:
                raise self._thread_error
            return self._latest

    def stop(self) -> None:
        """Release the device exactly once."""
        if not self._stopped:
            self._stopped = True
            if self._thread is not None:
                self._thread.join(timeout=1.5)
            self.pipeline.stop()
