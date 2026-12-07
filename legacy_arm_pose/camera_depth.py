"""Aligned RealSense color and foreground depth acquisition."""

import cv2
import numpy as np
import pyrealsense2 as rs


class RealSenseDepthCamera:
    """Acquire aligned D435i color and metric depth frames."""

    MIN_DEPTH_M = 0.4
    MAX_DEPTH_M = 1.5

    def __init__(self, enable_filter: bool = True,
                 color_width: int = 424, color_height: int = 240,
                 depth_width: int = 480, depth_height: int = 270,
                 fps: int = 6):
        self.enable_filter = enable_filter
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        # USB 3.0 preset: 640x480 @ 30fps for both color and depth streams.
        self.config.enable_stream(rs.stream.color, color_width, color_height,
                                  rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, depth_width, depth_height,
                                  rs.format.z16, fps)
        self.profile = self.pipeline.start(self.config)
        self.align = rs.align(rs.stream.color)
        self.spatial_filter = rs.spatial_filter()
        self.temporal_filter = rs.temporal_filter()
        self.depth_scale = self.profile.get_device().first_depth_sensor().get_depth_scale()
        self.intrinsics = None
        self._stopped = False

    @staticmethod
    def _foreground_histogram_mask(depth_m: np.ndarray) -> np.ndarray:
        """Remove a farther depth mode when a clear histogram valley separates it."""
        valid = (depth_m >= 0.4) & (depth_m <= 1.5) & np.isfinite(depth_m)
        values = depth_m[valid]
        if values.size < 100:
            return valid

        hist, edges = np.histogram(values, bins=55, range=(0.4, 1.5))
        smooth = np.convolve(hist.astype(np.float32), [0.25, 0.5, 0.25], mode="same")
        peak = int(np.argmax(smooth))
        # A separate, substantial far mode suggests background behind the person.
        candidates = [i for i in range(peak + 5, len(smooth) - 1)
                      if smooth[i] >= smooth[i - 1]
                      and smooth[i] >= smooth[i + 1]
                      and smooth[i] >= 0.25 * smooth[peak]]
        for far_peak in candidates:
            valley = peak + int(np.argmin(smooth[peak:far_peak + 1]))
            if smooth[valley] < 0.5 * min(smooth[peak], smooth[far_peak]):
                return valid & (depth_m < edges[valley + 1])
        return valid

    @classmethod
    def preprocess_depth(cls, depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Create foreground mask and fill small holes with nearby metric depths."""
        mask = cls._foreground_histogram_mask(depth_m).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        valid = cls._foreground_histogram_mask(depth_m)
        clean = np.where(valid, depth_m, 0).astype(np.float32)
        holes = (mask != 0) & (~valid)
        if np.any(holes):
            clean = cv2.inpaint(clean, holes.astype(np.uint8), 3, cv2.INPAINT_NS)
        clean[mask == 0] = 0
        return clean, mask

    def get_frames(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return color, raw metric depth, cleaned metric depth, and foreground mask."""
        try:
            frames = self.pipeline.wait_for_frames()
        except RuntimeError as error:
            if "Frame didn't arrive" not in str(error):
                raise
            self.pipeline.stop()
            self.profile = self.pipeline.start(self.config)
            self.depth_scale = self.profile.get_device().first_depth_sensor().get_depth_scale()
            try:
                frames = self.pipeline.wait_for_frames()
            except RuntimeError as retry_error:
                raise RuntimeError(
                    "RealSense still did not deliver frames after restarting at "
                    "the configured rate. Check the USB cable/port and close "
                    "other camera applications."
                ) from retry_error
        frames = self.align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("RealSense did not provide aligned color and depth frames")
        self.intrinsics = color_frame.profile.as_video_stream_profile().intrinsics

        raw_depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self.depth_scale
        if self.enable_filter:
            filtered = self.spatial_filter.process(depth_frame)
            filtered = self.temporal_filter.process(filtered)
            depth_m = np.asanyarray(filtered.get_data()).astype(np.float32) * self.depth_scale
            clean_depth_m, fg_mask = self.preprocess_depth(depth_m)
        else:
            depth_m = raw_depth_m
            fg_mask = ((depth_m >= self.MIN_DEPTH_M) &
                       (depth_m <= self.MAX_DEPTH_M) & np.isfinite(depth_m)).astype(np.uint8)
            clean_depth_m = np.where(fg_mask, depth_m, 0).astype(np.float32)
        return np.asanyarray(color_frame.get_data()).copy(), raw_depth_m, clean_depth_m, fg_mask

    def stop(self) -> None:
        """Release the camera once."""
        if not self._stopped:
            self.pipeline.stop()
            self._stopped = True
