"""Hardware-free checks for measured depth and arm calibration."""

import numpy as np

from legacy_arm_pose.calibration import ArmCalibrator
from legacy_arm_pose.pose_3d import extract_robust_depth


def test_depth_prefers_nearer_cluster():
    """K-means should reject a farther surface inside a joint ROI."""
    depth = np.full((9, 9), 1.2, dtype=np.float32)
    depth[2:7, 2:7] = 0.7
    assert np.isclose(extract_robust_depth(depth, 4, 4), 0.7)


def test_calibration_yaml_roundtrip(tmp_path):
    """Sixty valid frames should yield robust lengths and readable YAML."""
    calibrator = ArmCalibrator()
    for i in range(60):
        outlier = 0.5 if i == 0 else 0.0
        joints = {
            "shoulder": {"valid": True, "point_3d": (0, 0, 1)},
            "elbow": {"valid": True, "point_3d": (0.3 + outlier, 0, 1)},
            "wrist": {"valid": True, "point_3d": (0.6 + outlier, 0, 1)},
            "opp_shoulder": {"valid": True, "point_3d": (0, 0.4, 1)},
        }
        assert calibrator.add_frame(joints)
    result = calibrator.finalize()
    assert np.isclose(result["L1_m"], 0.3)
    assert np.isclose(result["L2_m"], 0.3)
    assert np.isclose(result["shoulder_width_m"], 0.4)
    path = tmp_path / "configs" / "calib.yaml"
    calibrator.save_calibration(path)
    assert ArmCalibrator().load_calibration(path) == result
