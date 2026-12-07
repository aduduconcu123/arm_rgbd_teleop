"""Robust arm-length calibration from measured 3D points."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml


DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "configs" / "calib.yaml"


class ArmCalibrator:
    """Collect 60 valid arm frames and summarize metric segment lengths."""

    def __init__(self, target_frames: int = 60):
        if target_frames < 1:
            raise ValueError("target_frames must be positive")
        self.target_frames = target_frames
        self.samples = []
        self.calibration = None

    @property
    def count(self) -> int:
        """Number of accepted frames in the current collection."""
        return len(self.samples)

    @property
    def complete(self) -> bool:
        """Whether enough valid frames were collected."""
        return self.count >= self.target_frames

    def reset(self) -> None:
        """Begin a new collection."""
        self.samples.clear()
        self.calibration = None

    def add_frame(self, joints: dict) -> bool:
        """Accept a frame if shoulder, elbow, and wrist have valid 3D points."""
        if self.complete:
            return False
        required = ("shoulder", "elbow", "wrist")
        if any(not joints.get(name, {}).get("valid") for name in required):
            return False
        points = [np.asarray(joints[name]["point_3d"], dtype=float) for name in required]
        if any(point.shape != (3,) or not np.all(np.isfinite(point)) for point in points):
            return False
        shoulder, elbow, wrist = points
        sample = {"L1": float(np.linalg.norm(elbow - shoulder)),
                  "L2": float(np.linalg.norm(wrist - elbow))}
        other = joints.get("opp_shoulder", {})
        if other.get("valid"):
            opposite = np.asarray(other["point_3d"], dtype=float)
            if opposite.shape == (3,) and np.all(np.isfinite(opposite)):
                sample["shoulder_width"] = float(np.linalg.norm(opposite - shoulder))
        self.samples.append(sample)
        return True

    def finalize(self) -> dict:
        """Compute medians and standard deviations after collecting all frames."""
        if not self.complete:
            raise ValueError(f"Need {self.target_frames} valid frames; have {self.count}")
        result = {"sample_count": self.count,
                  "timestamp": datetime.now(timezone.utc).isoformat()}
        for key in ("L1", "L2", "shoulder_width"):
            values = np.array([sample[key] for sample in self.samples if key in sample])
            if values.size:
                result[key + "_m"] = float(np.median(values))
                result[key + "_std_m"] = float(np.std(values))
                result[key + "_samples"] = int(values.size)
        self.calibration = result
        return result

    def save_calibration(self, path: str | Path = DEFAULT_CALIBRATION_PATH) -> Path:
        """Write the completed calibration as YAML."""
        if self.calibration is None:
            raise ValueError("Finalize calibration before saving")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(self.calibration, file, sort_keys=False)
        return path

    def load_calibration(self, path: str | Path = DEFAULT_CALIBRATION_PATH) -> dict:
        """Read saved calibration data into this calibrator."""
        with Path(path).open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
        if not isinstance(data, dict) or not {"L1_m", "L2_m", "timestamp"} <= data.keys():
            raise ValueError("Invalid arm calibration YAML")
        self.calibration = data
        return data
