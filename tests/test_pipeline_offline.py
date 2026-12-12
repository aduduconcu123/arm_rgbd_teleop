"""Hardware-free checks of depth, geometry, filters and mapper states."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "arm_rgbd_teleop"))

from arm_rgbd_teleop.camera_depth import CameraIntrinsics, preprocess_depth
from arm_rgbd_teleop.filters import (GripperHysteresis, OneEuroFilter, PoseFilter,
                                      QuaternionStabilizer,
                                      deadzone_position, deadzone_rotation,
                                      quaternion_angle, quaternion_slerp)
from arm_rgbd_teleop.hand_rgbd_tracker import (HandObservation, HandRGBDTracker,
                                                fuse_palm_orientation, gesture_features,
                                                landmark_depth, palm_center,
                                                palm_plane_orientation)
from arm_rgbd_teleop.teleop_mapper import TeleopMapper, TeleopState
from arm_rgbd_teleop.teleop_mapper import RobotTarget

sys.path.insert(0, str(ROOT / "scripts"))
from run_hand_tracker_demo import draw_rgb, transform_aligned_frames


def test_b601_mujoco_headless_ik_and_gripper():
    """Load the actual scene and execute ten bounded IK and gripper steps."""
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    sink = MujocoB601Sink(config()["mujoco"]["model_path"], headless=True)
    try:
        assert len(sink.arm_joint_names) == 6
        assert sink.end_effector_name == "tcp"
        assert sink.gripper_actuator_ids
        home_pos, home_quat = sink.robot_home_pose()
        for i in range(10):
            target = RobotTarget(home_pos + [0., 0., 0.005], home_quat,
                                 "OPEN" if i % 2 == 0 else "CLOSE", i / 20)
            before = sink.data.qpos[sink.arm_qpos].copy()
            sink.send(target)
            assert np.all(np.isfinite(sink.data.qpos))
            assert np.max(np.abs(sink.data.qpos[sink.arm_qpos] - before)) < 0.08 + 1e-6
            assert np.sign(sink.data.ctrl[sink.gripper_actuator_ids[0]]) == (1 if i % 2 == 0 else -1)
    finally:
        sink.close()


def config() -> dict:
    """Load the same defaults used by the live demo without hardware."""
    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as file:
        result = yaml.safe_load(file)
    result["orientation"]["mode"] = "pca_3d"
    result["segmentation"]["mode"] = "depth_histogram"
    return result


def test_depth_filter_ignores_holes_and_keeps_step_edges():
    depth = np.full((11, 11), 0.5, np.float32)
    depth[:, 8:] = 0.8
    depth[5, 5] = 0.0
    result = preprocess_depth(depth, {"z_min": 0.2, "z_max": 1.0,
                                      "opencv_filter": "median", "opencv_kernel": 5,
                                      "max_filter_delta_m": 0.03,
                                      "morphological_closing": False})
    assert result[5, 5] == 0.0
    assert np.allclose(result[4:7, 4:7][depth[4:7, 4:7] > 0], 0.5)
    assert np.isclose(result[5, 7], 0.5) and np.isclose(result[5, 8], 0.8)


def test_palm_core_falls_back_around_central_depth_hole():
    mask = np.zeros((100, 100), np.uint8)
    cv2.circle(mask, (50, 50), 28, 255, -1)
    depth = np.zeros(mask.shape, np.float32)
    depth[mask > 0] = 0.5
    cv2.circle(depth, (50, 50), 17, 0.0, -1)
    intr = CameraIntrinsics(300., 300., 50., 50.)
    cfg = {"palm_core_fraction": 0.65, "palm_min_valid_pixels": 15,
           "z_min": 0.2, "z_max": 0.8}
    result = palm_center(mask, depth, intr, core_config=cfg)
    assert result is not None
    assert np.linalg.norm(np.asarray(result[0]) - [50, 50]) <= 2
    assert abs(result[2][2] - 0.5) < 1e-4


def test_roi_velocity_prediction_and_letterbox_mapping(monkeypatch):
    cfg = config()
    cfg["segmentation"]["mode"] = "mediapipe_depth"
    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)
    tracker.previous_center_uv = (100, 100)
    tracker.previous_depth_m = 0.5
    tracker._roi_bbox = (70, 70, 130, 130)
    tracker._roi_velocity_uv[:] = (20., 0.)
    tracker.lost_frames = 1
    tracker._hands = SimpleNamespace(process=lambda _: SimpleNamespace(multi_hand_landmarks=None))
    image = np.zeros((240, 320, 3), np.uint8)
    tracker._segment_mediapipe_depth(image, np.full(image.shape[:2], 0.5, np.float32))
    box = tracker._current_roi_box
    assert box is not None and (box[0] + box[2]) / 2 > 110

    landmarks = [SimpleNamespace(x=0.75, y=0.5, z=0.) for _ in range(21)]
    result = SimpleNamespace(multi_hand_landmarks=[SimpleNamespace(landmark=landmarks)],
                             multi_hand_world_landmarks=None, multi_handedness=None)
    tracker._hands = SimpleNamespace(process=lambda _: result)
    _, pixels = tracker._detect_landmarks(image, (30, 20, 190, 100))
    assert np.allclose(pixels[0], (150., 60.), atol=1.)


def test_metric_palm_fusion_is_finite_and_bounded():
    world = np.array([[0., 0.04, 0.], [0.03, 0., 0.002],
                      [0.01, 0.005, -0.002], [-0.01, 0., 0.003],
                      [-0.03, 0., 0.]], dtype=np.float32)
    rotated = Rotation.from_euler("z", 10., degrees=True).apply(world)
    camera = rotated + [0., 0., 0.5]
    intr = CameraIntrinsics(500., 500., 160., 120.)
    uv = np.column_stack((camera[:, 0] * intr.fx / camera[:, 2] + intr.ppx,
                          camera[:, 1] * intr.fy / camera[:, 2] + intr.ppy))
    depth = np.zeros((240, 320), np.float32)
    mask = np.full(depth.shape, 255, np.uint8)
    for (u, v), z in zip(uv, camera[:, 2]):
        cv2.circle(depth, tuple(np.rint([u, v]).astype(int)), 3, float(z), -1)
    base = np.array([0., 0., 0., 1.])
    fused = fuse_palm_orientation(world, uv, depth, mask, 0.5, intr, base,
                                  config()["orientation"])
    angle = math.degrees(quaternion_angle(base, fused))
    assert np.all(np.isfinite(fused)) and 0.1 < angle < 25.
    cv2.circle(depth, tuple(np.rint(uv[2]).astype(int)), 5, 0.0, -1)
    occluded = fuse_palm_orientation(world, uv, depth, mask, 0.5, intr, base,
                                     config()["orientation"])
    assert np.all(np.isfinite(occluded)) and quaternion_angle(base, occluded) < np.deg2rad(25.)


def test_multi_hand_selection_respects_target_hand(monkeypatch):
    cfg = config()
    cfg["orientation"]["target_hand"] = "Left"
    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)
    tracker.previous_center_uv = (80, 120)
    hands = [SimpleNamespace(landmark=[SimpleNamespace(x=x, y=0.5) for _ in range(21)])
             for x in (0.25, 0.75)]
    labels = [SimpleNamespace(classification=[SimpleNamespace(label=label)])
              for label in ("Right", "Left")]
    result = SimpleNamespace(multi_hand_landmarks=hands, multi_handedness=labels)
    index = tracker._choose_hand(result, (0, 0, 320, 240), None)
    assert index == 1


def test_position_deadzones_match_and_cross_threshold_continuously():
    cfg = config()["filters"]
    assert cfg["position_deadzone_m"] == cfg["pos_deadzone_m"]
    assert cfg["position_deadzone_m"] <= 0.006
    threshold = cfg["position_deadzone_m"]
    below = deadzone_position([threshold - 1e-5, 0, 0], [0, 0, 0], threshold)
    above = deadzone_position([threshold + 1e-5, 0, 0], [0, 0, 0], threshold)
    assert np.linalg.norm(above - below) < 2e-5


def synthetic_hand() -> tuple[np.ndarray, np.ndarray, CameraIntrinsics]:
    """A large hand-shaped near surface in front of a far background."""
    color = np.zeros((240, 320, 3), np.uint8)
    depth = np.full((240, 320), 0.74, np.float32)
    cv2.circle(depth, (160, 120), 35, 0.5, -1)
    return color, depth, CameraIntrinsics(300., 300., 160., 120.)


def test_empty_depth_and_no_hand_are_finite():
    """Zero depth must produce no pose, including with both segmenters."""
    cfg = config()
    color = np.zeros((240, 320, 3), np.uint8)
    depth = np.zeros((240, 320), np.float32)
    intr = CameraIntrinsics(300., 300., 160., 120.)
    assert not np.any(preprocess_depth(depth, cfg["depth"]))
    for mode in ("depth_histogram", "kmeans"):
        cfg["segmentation"]["mode"] = mode
        tracker = HandRGBDTracker(cfg)
        obs = tracker.process(color, depth, intr)
        assert obs.position_m is None and not np.any(obs.mask)
    uniform_background = np.full_like(depth, 0.74)
    assert HandRGBDTracker(cfg).process(color, uniform_background, intr).position_m is None


def test_segmentation_palm_and_projection():
    """Both modes find the nearest component and metric palm center."""
    color, depth, intr = synthetic_hand()
    cfg = config()
    for mode in ("depth_histogram", "kmeans"):
        cfg["segmentation"]["mode"] = mode
        tracker = HandRGBDTracker(cfg)
        obs = tracker.process(color, depth, intr)
        assert obs.area_px > 2500
        assert np.linalg.norm(np.asarray(obs.center_uv) - [160, 120]) <= 3
        assert np.allclose(obs.position_m, [0, 0, 0.5], atol=0.01)
        assert obs.palm_radius_px > 25
        assert obs.quaternion_xyzw is not None
    assert palm_center(np.zeros_like(depth, np.uint8), depth, intr) is None


def test_proximity_lock_prefers_hand_over_larger_nearer_distractor():
    """Keep the nearby hand even when a distant component becomes nearer/larger."""
    cfg = config()
    tracker = HandRGBDTracker(cfg)
    intr = CameraIntrinsics(300., 300., 160., 120.)
    color = np.zeros((240, 320, 3), np.uint8)
    first = np.full((240, 320), 0.74, np.float32)
    cv2.circle(first, (90, 120), 35, 0.5, -1)
    cv2.circle(first, (225, 120), 43, 0.53, -1)
    initial = tracker.process(color, first, intr)
    assert np.linalg.norm(np.asarray(initial.center_uv) - [90, 120]) < 5
    second = np.full_like(first, 0.74)
    cv2.circle(second, (100, 120), 35, 0.51, -1)
    cv2.circle(second, (225, 120), 43, 0.46, -1)
    locked = tracker.process(color, second, intr)
    assert np.linalg.norm(np.asarray(locked.center_uv) - [100, 120]) < 10
    lost = tracker.process(color, np.where(second == 0.51, 0.74, second), intr)
    assert lost.position_m is None and tracker.previous_center_uv is not None


def test_thin_bridge_is_removed_before_component_selection():
    """A narrow streak to another region must not merge it with the hand."""
    cfg = config()
    tracker = HandRGBDTracker(cfg)
    intr = CameraIntrinsics(300., 300., 160., 120.)
    color = np.zeros((240, 320, 3), np.uint8)
    depth = np.full((240, 320), 0.74, np.float32)
    cv2.circle(depth, (90, 120), 35, 0.5, -1)
    cv2.circle(depth, (230, 120), 35, 0.5, -1)
    cv2.line(depth, (125, 120), (195, 120), 0.5, 2)
    obs = tracker.process(color, depth, intr)
    assert obs.area_px < 5000
    assert obs.center_uv is not None


def test_fist_and_open_hand_geometry():
    """A circle closes; a five-point star has deep defects and opens."""
    cfg = config()["gesture"]
    fist = np.zeros((240, 320), np.uint8)
    cv2.circle(fist, (160, 120), 45, 255, -1)
    solidity, _, defects, _, _, _, gesture = gesture_features(fist, 45., cfg)
    assert solidity > 0.84 and defects <= 1 and gesture == "CLOSE"
    star = np.zeros_like(fist)
    points = []
    for i in range(10):
        angle = -math.pi / 2 + i * math.pi / 5
        radius = 70 if i % 2 == 0 else 8
        points.append((int(160 + radius * math.cos(angle)), int(120 + radius * math.sin(angle))))
    cv2.fillPoly(star, [np.asarray(points, np.int32)], 255)
    solidity, _, defects, _, _, _, gesture = gesture_features(star, 8., cfg)
    assert solidity < 0.72 and defects >= 2 and gesture == "OPEN"


def test_palm_plane_and_quaternion_slerp():
    """Palm axes are orthogonal, and antipodal quaternions take the short arc."""
    q = palm_plane_orientation((np.array([0., 0., 0.5]),
                                np.array([0.05, -0.05, 0.5]),
                                np.array([-0.05, -0.05, 0.5])))
    assert q is not None and np.isclose(np.linalg.norm(q), 1.)
    identity = np.array([0., 0., 0., 1.])
    assert np.allclose(quaternion_slerp(identity, -identity, 0.5), identity)
    half = quaternion_slerp(identity, np.array([0., 0., 1., 0.]), 0.5)
    assert np.isclose(math.degrees(quaternion_angle(identity, half)), 90.)


def test_masked_landmark_depth_and_palm_normal_lock():
    """Background depth is excluded, and swapped MCP points cannot flip Z."""
    mask = np.zeros((31, 31), np.uint8)
    cv2.circle(mask, (15, 15), 6, 255, -1)
    depth = np.full(mask.shape, 0.72, np.float32)
    depth[mask > 0] = 0.5
    assert np.isclose(landmark_depth(mask, depth, 15, 15, 0.5), 0.5)
    depth[mask > 0] = 0.7
    assert np.isclose(landmark_depth(mask, depth, 15, 15, 0.5), 0.5)
    assert landmark_depth(np.zeros_like(mask), depth, 15, 15, 0.5) is None
    p0 = np.array([0., 0., 0.5])
    p5 = np.array([0.05, -0.05, 0.5])
    p17 = np.array([-0.05, -0.05, 0.5])
    first = palm_plane_orientation((p0, p5, p17))
    swapped = palm_plane_orientation((p0, p17, p5), first)
    assert np.allclose(Rotation.from_quat(first).as_matrix(), Rotation.from_quat(swapped).as_matrix())
    assert np.isclose(np.linalg.det(Rotation.from_quat(swapped).as_matrix()), 1.)
    assert palm_plane_orientation((p0, p0 + [0.001, 0., 0.], p17)) is None


def test_palm_frame_can_tilt_through_ninety_degrees():
    """Normal continuity must not confine real motion to one hemisphere."""
    base = (np.array([0., 0., 0.5]), np.array([0.05, -0.05, 0.5]),
            np.array([-0.05, -0.05, 0.5]))
    previous = None
    first_normal = None
    for degrees in (0, 40, 80, 120):
        rotation = Rotation.from_euler("x", degrees, degrees=True)
        points = tuple(rotation.apply(p - base[0]) + base[0] for p in base)
        q = palm_plane_orientation(points, previous)
        assert q is not None
        if previous is not None:
            assert math.degrees(quaternion_angle(previous, q)) < 60.
        normal = Rotation.from_quat(q).as_matrix()[:, 2]
        if first_normal is None:
            first_normal = normal
        previous = q
    assert np.dot(first_normal, normal) < 0.


def test_world_landmark_orientation_ignores_edge_depth(monkeypatch):
    """Palm orientation uses world landmarks even when edge depth has holes."""
    cfg = config()
    cfg["orientation"]["mode"] = "hybrid_palm_plane"
    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)
    tracker._hands = object()
    points = np.array([[0., 0.04, 0.], [0.03, -0.02, 0.], [-0.03, -0.02, 0.]])
    pixels = ((160., 148.), (180., 105.), (140., 105.))
    frame = (palm_plane_orientation(tuple(points)), 0.9, False)
    monkeypatch.setattr(tracker, "_detect_landmarks", lambda image, box: (frame, pixels))
    color = np.zeros((240, 320, 3), np.uint8)
    depth = np.zeros((240, 320), np.float32)
    mask = np.zeros((240, 320), np.uint8)
    cv2.circle(mask, (160, 120), 45, 255, -1)
    depth[mask > 0] = 0.5
    cv2.circle(depth, (160, 148), 9, 0., -1)
    intr = CameraIntrinsics(300., 300., 160., 120.)
    q = tracker._landmark_orientation(color, depth, mask, 0.5, intr)
    assert q is not None and np.isclose(np.linalg.det(Rotation.from_quat(q).as_matrix()), 1.)


def test_camera_flip_keeps_rgb_depth_landmarks_aligned():
    """A configured mirror must flip all images and the projection center."""
    color = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    depth = np.arange(24, dtype=np.float32).reshape(4, 6)
    intr = CameraIntrinsics(100., 100., 2., 1.)
    out_color, out_raw, out_filtered, out_intr = transform_aligned_frames(
        color, depth, depth, intr, {"flip_horizontal": True, "flip_vertical": True})
    assert np.array_equal(out_color, color[::-1, ::-1])
    assert np.array_equal(out_raw, depth[::-1, ::-1])
    assert np.array_equal(out_filtered, depth[::-1, ::-1])
    assert out_intr.ppx == 3. and out_intr.ppy == 2.


def test_rgb_overlay_marks_all_three_axes_even_when_z_is_foreshortened():
    """An axis aimed at the camera remains visible as a colored ring."""
    image = np.zeros((240, 320, 3), np.uint8)
    obs = HandObservation(mask=np.zeros((240, 320), np.uint8),
                          position_m=np.array([0., 0., 0.5]),
                          quaternion_xyzw=np.array([0., 0., 0., 1.]),
                          center_uv=(160, 120), palm_radius_px=25.)
    panel = draw_rgb(image, obs, CameraIntrinsics(300., 300., 160., 120.))
    assert np.any(np.all(panel == (0, 0, 255), axis=2))
    assert np.any(np.all(panel == (0, 255, 0), axis=2))
    assert np.any(np.all(panel == (255, 0, 0), axis=2))


def test_hybrid_holds_rotation_without_pca(monkeypatch):
    """Lost MediaPipe and angular outliers hold the last displayed orientation."""
    cfg = config()
    cfg["orientation"]["mode"] = "hybrid_palm_plane"
    cfg["filters"].update(rotation_outlier_deg=55., rotation_outlier_reacquire_frames=3)
    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)
    monkeypatch.setattr(tracker, "_pca_orientation", lambda *args: (_ for _ in ()).throw(AssertionError("PCA fallback")))
    color, depth, intr = synthetic_hand()
    identity = np.array([0., 0., 0., 1.])
    candidates = iter([identity, None, Rotation.from_euler("z", 90, degrees=True).as_quat()])
    monkeypatch.setattr(tracker, "_landmark_orientation", lambda *args: next(candidates))
    first = tracker.process(color, depth, intr)
    lost = tracker.process(color, depth, intr)
    outlier = tracker.process(color, depth, intr)
    assert first.mp_ok and first.orientation_mode == "hybrid_palm_plane"
    assert not lost.mp_ok and not outlier.mp_ok
    assert np.allclose(lost.quaternion_xyzw, first.quaternion_xyzw)
    assert np.allclose(outlier.quaternion_xyzw, first.quaternion_xyzw)


def test_quaternion_stabilizer_deadzone_slerp_and_outlier():
    """Small motion holds, clear tilt responds, and an isolated jump is rejected."""
    cfg = config()["filters"]
    cfg.update(rot_deadzone_deg=1.5, rotation_deadzone_deg=1.5, slerp_alpha=0.20,
               slerp_fast_alpha=0.75, slerp_fast_angle_deg=15.,
               rotation_outlier_deg=55., rotation_outlier_reacquire_frames=3,
               rotation_reacquire_max_deg=100., max_rot_step_deg=55.)

    smooth = QuaternionStabilizer(cfg)
    identity = np.array([0., 0., 0., 1.])
    assert np.allclose(smooth.update(identity), identity)
    assert np.allclose(smooth.update(Rotation.from_euler("z", 1, degrees=True).as_quat()), identity)
    q20 = Rotation.from_euler("z", 20, degrees=True).as_quat()
    result = smooth.update(-q20)
    assert np.isclose(math.degrees(quaternion_angle(identity, result)), 15., atol=0.1)
    rejected = smooth.update(Rotation.from_euler("z", 100, degrees=True).as_quat())
    assert smooth.last_rejected and np.allclose(rejected, result)
    follow = smooth.update(Rotation.from_euler("z", 30, degrees=True).as_quat())
    assert math.degrees(quaternion_angle(identity, follow)) > 20.
    smooth.reset()
    smooth.update(identity)
    for angle in range(2, 22, 2):
        slow = smooth.update(Rotation.from_euler("x", angle, degrees=True).as_quat())
    assert math.degrees(quaternion_angle(identity, slow)) > 10.
    smooth.reset()
    smooth.update(identity)
    large = Rotation.from_euler("x", 80, degrees=True).as_quat()
    assert smooth.last_rejected is False
    for _ in range(2):
        assert np.allclose(smooth.update(large), identity)
        assert smooth.last_rejected
    reacquired = smooth.update(large)
    assert not smooth.last_rejected
    assert 0 < math.degrees(quaternion_angle(identity, reacquired)) <= 60.


def test_one_euro_deadzone_rate_and_gripper():
    """Stationary samples stay stable and each output step respects limits."""
    cfg = config()["filters"]
    cfg.update(max_step_m=0.008, max_rot_step_deg=5.)
    f = OneEuroFilter(1., 0.2, 1.)
    assert f.update(0., 0.) == 0.
    assert all(abs(f.update(0., i / 30)) < 1e-8 for i in range(1, 10))
    assert 0 < f.update(1., 10 / 30) < 1.
    assert np.allclose(deadzone_position([0.001, 0, 0], [0, 0, 0], 0.0035), 0)
    identity = np.array([0., 0., 0., 1.])
    assert np.allclose(deadzone_rotation(identity, identity, 2.), identity)
    filt = PoseFilter(cfg)
    first = filt.update(np.zeros(3), identity, 0.)
    moved = filt.update(np.ones(3), np.array([0., 0., 1., 0.]), 1 / 30)
    assert np.linalg.norm(moved.position_m - first.position_m) <= 0.0080001
    assert math.degrees(quaternion_angle(first.quaternion_xyzw, moved.quaternion_xyzw)) <= 5.0001
    grip = GripperHysteresis(4)
    assert [grip.update("CLOSE") for _ in range(3)] == ["OPEN"] * 3
    assert grip.update("CLOSE") == "CLOSE"
    assert grip.update(None) == "CLOSE"
    assert [grip.update("OPEN") for _ in range(4)][-1] == "OPEN"


def make_observation(x: float = 0., gesture: str | None = "OPEN") -> HandObservation:
    """Make a finite hand estimate for state machine checks."""
    return HandObservation(np.zeros((1, 1), np.uint8),
                           position_m=np.array([x, 0., 0.5]),
                           quaternion_xyzw=np.array([0., 0., 0., 1.]),
                           gesture_raw=gesture)


def test_state_machine_clutch_bounds_and_hand_loss():
    """Home, clutch, reset and lost-hand behavior keep finite safe targets."""
    cfg = config()
    mapper = TeleopMapper(cfg)
    mapper.start_homing()
    for i in range(10):
        mapper.update(make_observation(), i / 30)
    assert mapper.state == TeleopState.TRACKING
    neutral = mapper.update(make_observation(0.002), 0.9)
    assert np.allclose(mapper.last_raw_target_position_m, mapper.home_robot_pos)
    raised = make_observation()
    raised.position_m[1] = -0.02
    mapper.update(raised, 0.95)
    assert mapper.last_raw_target_position_m[2] > mapper.home_robot_pos[2]
    target = mapper.update(make_observation(0.02), 1.)
    assert target is not None and np.all(np.isfinite(target.position_m))
    mapper.toggle_clutch()
    assert mapper.state == TeleopState.PAUSED
    held = mapper.update(make_observation(0.1), 1.1)
    assert held is target
    mapper.toggle_clutch(make_observation(0.1))
    assert mapper.state == TeleopState.TRACKING
    resumed = mapper.update(make_observation(0.1), 1.2)
    assert np.allclose(resumed.position_m, target.position_m)
    lost = mapper.update(HandObservation(np.zeros((1, 1), np.uint8)), 1.3)
    assert lost.hand_lost and np.allclose(lost.position_m, resumed.position_m)
    mapper.reset()
    assert mapper.state == TeleopState.IDLE and mapper.last_target is None
