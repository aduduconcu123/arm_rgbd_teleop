"""Final command smoothing and debounced gripper decisions."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import math

import numpy as np


def unit_quaternion(q: np.ndarray) -> np.ndarray:
    """Return a normalized XYZW quaternion or identity for invalid input."""
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q) if q.shape == (4,) else 0.0
    return q / norm if np.isfinite(norm) and norm > 1e-12 else np.array([0., 0., 0., 1.])


def quaternion_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Shortest angular distance in radians between two rotations."""
    return 2.0 * math.acos(float(np.clip(abs(np.dot(unit_quaternion(a), unit_quaternion(b))), 0., 1.)))


def quaternion_slerp(a: np.ndarray, b: np.ndarray, fraction: float) -> np.ndarray:
    """Interpolate on the shortest quaternion arc, including antipodal inputs."""
    a, b = unit_quaternion(a), unit_quaternion(b)
    fraction = float(np.clip(fraction, 0., 1.))
    dot = float(np.dot(a, b))
    if dot < 0.:
        b, dot = -b, -dot
    if dot > 0.9995:
        return unit_quaternion(a + fraction * (b - a))
    theta = math.acos(float(np.clip(dot, -1., 1.)))
    return unit_quaternion((math.sin((1. - fraction) * theta) * a +
                            math.sin(fraction * theta) * b) / math.sin(theta))


def deadzone_position(candidate: np.ndarray, previous: np.ndarray, threshold_m: float) -> np.ndarray:
    """Apply a continuous radial deadzone without a threshold-sized jump."""
    candidate, previous = np.asarray(candidate, dtype=float), np.asarray(previous, dtype=float)
    delta = candidate - previous
    distance = float(np.linalg.norm(delta))
    if distance <= threshold_m:
        return previous.copy()
    return previous + delta * (1.0 - threshold_m / distance)


def deadzone_rotation(candidate: np.ndarray, previous: np.ndarray, threshold_deg: float) -> np.ndarray:
    """Hold an orientation within the angular deadzone."""
    return unit_quaternion(previous if math.degrees(quaternion_angle(candidate, previous)) < threshold_deg else candidate)


class QuaternionStabilizer:
    """Reject one-frame jumps and adapt SLERP speed to deliberate hand rotation."""

    def __init__(self, config: dict):
        self.deadzone_deg = float(config.get("rot_deadzone_deg", config.get("rotation_deadzone_deg", 1.5)))
        self.outlier_deg = float(config["rotation_outlier_deg"])
        self.alpha = float(config["slerp_alpha"])
        self.fast_alpha = float(config.get("slerp_fast_alpha", self.alpha))
        self.fast_angle_deg = float(config.get("slerp_fast_angle_deg", 20.))
        self.max_step_deg = float(config.get("max_rot_step_deg", 60.))
        self.reacquire_frames = int(config.get("rotation_outlier_reacquire_frames", 3))
        self.consistency_deg = float(config.get("rotation_outlier_consistency_deg", 12.))
        self.reacquire_max_deg = float(config.get("rotation_reacquire_max_deg", 100.))
        if (not 0. < self.alpha <= self.fast_alpha <= 1. or self.deadzone_deg < 0. or
                self.outlier_deg <= 0. or self.fast_angle_deg <= self.deadzone_deg or
                self.max_step_deg <= 0. or self.reacquire_frames < 1):
            raise ValueError("Invalid quaternion filter settings")
        self.previous: np.ndarray | None = None
        self.last_accepted_input: np.ndarray | None = None
        self.last_rejected = False
        self._pending_outlier: np.ndarray | None = None
        self._outlier_count = 0

    def reset(self) -> None:
        """Forget orientation history after an explicit mode change or reset."""
        self.previous = None
        self.last_accepted_input = None
        self.last_rejected = False
        self._pending_outlier = None
        self._outlier_count = 0

    def update(self, candidate: np.ndarray | None) -> np.ndarray | None:
        """Hold isolated jumps; accept consistent large motion without latching."""
        self.last_rejected = False
        if candidate is None:
            self._pending_outlier = None
            self._outlier_count = 0
            return None if self.previous is None else self.previous.copy()
        q = unit_quaternion(candidate)
        if self.last_accepted_input is not None:
            if np.dot(q, self.last_accepted_input) < 0.:
                q = -q
            input_delta = math.degrees(quaternion_angle(q, self.last_accepted_input))
            if input_delta > self.outlier_deg:
                if (self._pending_outlier is not None and
                        math.degrees(quaternion_angle(q, self._pending_outlier)) <= self.consistency_deg):
                    self._outlier_count += 1
                else:
                    self._outlier_count = 1
                self._pending_outlier = q.copy()
                if self._outlier_count < self.reacquire_frames or input_delta > self.reacquire_max_deg:
                    self.last_rejected = True
                    return None if self.previous is None else self.previous.copy()
        self._pending_outlier = None
        self._outlier_count = 0
        self.last_accepted_input = q.copy()
        if self.previous is None:
            self.previous = q.copy()
        else:
            error_deg = math.degrees(quaternion_angle(q, self.previous))
            if error_deg >= self.deadzone_deg:
                speed = np.clip((error_deg - self.deadzone_deg) /
                                (self.fast_angle_deg - self.deadzone_deg), 0., 1.)
                alpha = self.alpha + (self.fast_alpha - self.alpha) * speed
                alpha = min(alpha, self.max_step_deg / error_deg)
                self.previous = quaternion_slerp(self.previous, q, alpha)
        return self.previous.copy()


class OneEuroFilter:
    """Adaptive low-pass filter for a scalar sampled at real timestamps."""

    def __init__(self, min_cutoff: float = 1., beta: float = 0., d_cutoff: float = 1.):
        if min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            raise ValueError("Invalid One-Euro parameters")
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.value: float | None = None
        self.derivative = 0.
        self.timestamp: float | None = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        return 1. / (1. + 1. / (2. * math.pi * cutoff * dt))

    def reset(self) -> None:
        """Forget previous samples."""
        self.value, self.derivative, self.timestamp = None, 0., None

    def update(self, value: float, timestamp: float) -> float:
        """Filter a finite sample, tolerating repeated timestamps."""
        value = float(value)
        if not math.isfinite(value):
            return self.value if self.value is not None else 0.
        if self.value is None:
            self.value, self.timestamp = value, timestamp
            return value
        dt = max(1e-4, float(timestamp - self.timestamp))
        raw_derivative = (value - self.value) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        self.derivative += a_d * (raw_derivative - self.derivative)
        cutoff = self.min_cutoff + self.beta * abs(self.derivative)
        self.value += self._alpha(dt, cutoff) * (value - self.value)
        self.timestamp = timestamp
        return self.value


class GripperHysteresis:
    """Require consecutive CLOSE or OPEN observations before switching."""

    def __init__(self, frames: int = 4, initial: str = "OPEN"):
        if frames < 1 or initial not in ("OPEN", "CLOSE"):
            raise ValueError("Invalid gripper settings")
        self.frames, self.state = frames, initial
        self.pending: str | None = None
        self.count = 0

    def update(self, observation: str | None) -> str:
        """Ignore ambiguous observations and reset a broken streak."""
        if observation not in ("OPEN", "CLOSE") or observation == self.state:
            self.pending, self.count = None, 0
        else:
            self.count = self.count + 1 if observation == self.pending else 1
            self.pending = observation
            if self.count >= self.frames:
                self.state, self.pending, self.count = observation, None, 0
        return self.state


@dataclass(frozen=True)
class VerticalMotion:
    """Camera-frame palm translation; positive displacement means upward."""

    label: str
    displacement_up_m: float | None
    speed_up_m_s: float | None


class VerticalMotionDetector:
    """Classify measured palm movement separately from scripted test prompts."""

    def __init__(self, config: dict):
        self.displacement_threshold_m = float(config["displacement_threshold_m"])
        self.velocity_window_s = float(config["velocity_window_s"])
        self.velocity_threshold_m_s = float(config["velocity_threshold_m_s"])
        self.min_velocity_travel_m = float(config["min_velocity_travel_m"])
        self.debounce_frames = int(config["debounce_frames"])
        if min(self.displacement_threshold_m, self.velocity_window_s,
               self.velocity_threshold_m_s, self.min_velocity_travel_m,
               self.debounce_frames) <= 0:
            raise ValueError("Vertical-motion thresholds must be positive")
        self.baseline_y_m: float | None = None
        self.samples: deque[tuple[float, float]] = deque()
        self.label = "STILL"
        self._pending: str | None = None
        self._count = 0

    def reset(self) -> None:
        """Forget the neutral pose and recent trajectory."""
        self.baseline_y_m = None
        self.samples.clear()
        self.label, self._pending, self._count = "STILL", None, 0

    def set_baseline(self, position_m: np.ndarray) -> None:
        """Use a measured neutral palm position for the next movement."""
        position = np.asarray(position_m, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("Baseline must be a finite 3D position")
        self.baseline_y_m = float(position[1])
        self.samples.clear()
        self.label, self._pending, self._count = "STILL", None, 0

    def update(self, position_m: np.ndarray | None, timestamp: float) -> VerticalMotion:
        """Report UP/DOWN from recent velocity or displacement from neutral."""
        if position_m is None:
            self.samples.clear()
            self.label, self._pending, self._count = "LOST", None, 0
            return VerticalMotion("LOST", None, None)
        position = np.asarray(position_m, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("Palm position must be a finite 3D vector")
        y = float(position[1])  # Camera +Y points down in the aligned color image.
        if self.baseline_y_m is None:
            self.baseline_y_m = y
        timestamp = float(timestamp)
        if self.samples and timestamp <= self.samples[-1][0]:
            self.samples.clear()
        self.samples.append((timestamp, y))
        while len(self.samples) > 2 and timestamp - self.samples[1][0] >= self.velocity_window_s:
            self.samples.popleft()
        displacement_up = self.baseline_y_m - y
        speed_up = None
        candidate = "STILL"
        if len(self.samples) >= 2:
            old_time, old_y = self.samples[0]
            interval = timestamp - old_time
            if interval > 1e-4:
                recent_up = old_y - y
                speed_up = recent_up / interval
                if (interval >= 0.5 * self.velocity_window_s and
                        abs(recent_up) >= self.min_velocity_travel_m and
                        abs(speed_up) >= self.velocity_threshold_m_s):
                    candidate = "UP" if speed_up > 0 else "DOWN"
        if candidate == "STILL" and abs(displacement_up) >= self.displacement_threshold_m:
            candidate = "UP" if displacement_up > 0 else "DOWN"
        if candidate == self.label:
            self._pending, self._count = None, 0
        else:
            self._count = self._count + 1 if self._pending == candidate else 1
            self._pending = candidate
            if self._count >= self.debounce_frames:
                self.label = candidate
                self._pending, self._count = None, 0
        return VerticalMotion(self.label, displacement_up, speed_up)


@dataclass(frozen=True)
class FilteredPose:
    """Metric position and XYZW orientation ready for the robot sink."""

    position_m: np.ndarray
    quaternion_xyzw: np.ndarray


class PoseFilter:
    """Apply deadzones, One-Euro/SLERP smoothing, then per-frame rate limits."""

    def __init__(self, config: dict, enable_rotation_stabilizer: bool = True):
        self.config = config
        self.axes = [OneEuroFilter(config["min_cutoff"], config["beta"], config["d_cutoff"]) for _ in range(3)]
        self.rotation = QuaternionStabilizer(config)
        self.enable_rotation_stabilizer = bool(enable_rotation_stabilizer)
        self.previous: FilteredPose | None = None

    def reset(self) -> None:
        """Clear filter state after a new home or reset."""
        for axis in self.axes:
            axis.reset()
        self.rotation.reset()
        self.previous = None

    def update(self, position_m: np.ndarray, quaternion_xyzw: np.ndarray, timestamp: float) -> FilteredPose:
        """Return a finite pose with bounded movement per update."""
        position_m = np.asarray(position_m, dtype=float)
        if position_m.shape != (3,) or not np.all(np.isfinite(position_m)):
            raise ValueError("Position must be a finite 3-vector")
        quaternion_xyzw = unit_quaternion(quaternion_xyzw)
        smooth_rotation = (self.rotation.update(quaternion_xyzw) if self.enable_rotation_stabilizer
                           else quaternion_xyzw)
        previous = self.previous
        if previous is not None:
            position_m = deadzone_position(position_m, previous.position_m, self.config["position_deadzone_m"])
        smooth_pos = np.array([axis.update(value, timestamp) for axis, value in zip(self.axes, position_m)])
        if previous is None:
            result = FilteredPose(smooth_pos, smooth_rotation)
        else:
            delta = smooth_pos - previous.position_m
            length = np.linalg.norm(delta)
            max_step = self.config["max_step_m"]
            if length > max_step:
                smooth_pos = previous.position_m + delta * max_step / length
            smooth_rot = smooth_rotation
            angle = math.degrees(quaternion_angle(previous.quaternion_xyzw, smooth_rot))
            if angle > self.config["max_rot_step_deg"]:
                smooth_rot = quaternion_slerp(previous.quaternion_xyzw, smooth_rot, self.config["max_rot_step_deg"] / angle)
            result = FilteredPose(smooth_pos, smooth_rot)
        self.previous = result
        return result
