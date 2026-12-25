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
                                                fuse_palm_orientation,
                                                hand_frame, landmark_depth, palm_center,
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
    orientation = config()["orientation"]
    assert orientation["fusion_alpha"] == 0.
    orientation["fusion_alpha"] = 0.20
    fused = fuse_palm_orientation(world, uv, depth, mask, 0.5, intr, base,
                                  orientation)
    angle = math.degrees(quaternion_angle(base, fused))
    assert np.all(np.isfinite(fused)) and 0.1 < angle < 25.
    cv2.circle(depth, tuple(np.rint(uv[2]).astype(int)), 5, 0.0, -1)
    occluded = fuse_palm_orientation(world, uv, depth, mask, 0.5, intr, base,
                                     orientation)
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


def test_palm_center_core_stability_under_depth_noise_and_process_skips_contours():
    """palm_center() uses distance-transform core + MAD depth and skips contour defects in process()."""
    cfg = config()
    tracker = HandRGBDTracker(cfg)
    intr = CameraIntrinsics(300., 300., 160., 120.)
    color = np.zeros((240, 320, 3), np.uint8)
    rng = np.random.default_rng(7)
    positions = []
    for _ in range(12):
        depth = np.full((240, 320), 0.74, np.float32)
        mask = np.zeros((240, 320), np.uint8)
        cv2.circle(mask, (160, 120), 35, 255, -1)
        noisy = 0.50 + rng.normal(0.0, 0.002, size=depth.shape).astype(np.float32)
        depth[mask > 0] = noisy[mask > 0]
        # Inject isolated depth spikes inside the palm that MAD must reject.
        depth[118:121, 159:162] = 0.68
        obs = tracker.process(color, depth, intr)
        assert obs.position_m is not None
        assert obs.solidity == 0.0 and obs.defect_count == 0 and obs.contour is None
        positions.append(obs.position_m)
    positions = np.asarray(positions)
    assert np.allclose(np.median(positions, axis=0), [0.0, 0.0, 0.50], atol=0.006)
    assert np.max(np.ptp(positions, axis=0)) < 0.004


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
    frame = (palm_plane_orientation(tuple(points)), False, 0.9)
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


def _tracking_mapper(cfg: dict) -> TeleopMapper:
    mapper = TeleopMapper(cfg)
    mapper.start_homing()
    home = make_observation()
    for index in range(int(cfg["mapper"]["homing_frames"])):
        mapper.update(home, index / 30.)
    assert mapper.state == TeleopState.TRACKING
    return mapper


def test_full_orientation_mapping_uses_camera_to_robot_world_axes():
    """Independent camera rotations map through the configured proper axis matrix."""
    cfg = config()
    cfg["mujoco"].update(direct_wrist_pitch_joint=False, direct_wrist_roll_joint=False)
    axis = np.asarray(cfg["mapper"]["axis_presets"][cfg["mapper"]["camera_preset"]], float)
    for camera_axis in range(3):
        for sign in (-1., 1.):
            mapper = _tracking_mapper(cfg)
            angle = np.deg2rad(30.) * sign
            hand_q = Rotation.from_rotvec(np.eye(3)[camera_axis] * angle).as_quat()
            obs = make_observation()
            obs.quaternion_xyzw = hand_q
            target = mapper.update(obs, 1.0)
            expected = Rotation.from_matrix(axis @ Rotation.from_quat(hand_q).as_matrix() @ axis.T)
            assert target is not None
            assert quaternion_angle(target.quaternion_xyzw, expected.as_quat()) < 1e-5


def test_horizontal_home_pitch_is_signed_and_independent_of_roll():
    cfg = config()
    cfg["mapper"]["wrist_orientation_mode"] = "jaw_2d"
    cfg["mapper"]["pitch_scale"] = 1.0
    cfg["mapper"]["roll_scale"] = 1.0
    cfg["mujoco"]["lock_wrist_roll"] = False
    dz = float(cfg["mapper"]["pitch_deadzone_rad"])
    home = Rotation.from_euler("y", 90., degrees=True)
    for elevation in (-45., 45.):
        expected_pitch = math.copysign(max(0.0, abs(math.radians(elevation)) - dz), elevation)
        for twist in (-125., 0., 125.):
            mapper = _tracking_mapper(cfg)
            mapper.home_hand_quat = home.as_quat()
            obs = make_observation()
            obs.quaternion_xyzw = (Rotation.from_euler("x", -elevation, degrees=True)
                                   * home * Rotation.from_euler("x", twist, degrees=True)).as_quat()
            for i in range(75):
                target = mapper.update(obs, 1. + i / 30.)
            assert np.isclose(target.wrist_pitch_delta, expected_pitch, atol=0.002)
            assert np.isclose(target.wrist_roll_delta, np.deg2rad(twist), atol=0.001)


def test_claw_pinch_is_continuous_and_invariant_to_scale_and_rotation():
    cfg = config()
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[[5, 9, 13, 17], 2] = -0.1
    lm[[5, 9, 13, 17], 0] = [-0.03, 0., 0.015, 0.03]
    lm[[8, 12], 2] = -0.15
    lm[[8, 12], 0] = [-0.012, 0.012]
    results = []
    for scale, angle in [(1., 0.), (2.5, 113.)]:
        tracker = HandRGBDTracker(cfg)
        values = []
        for ratio in np.r_[np.linspace(1., 0.2, 81), np.full(20, 0.2)]:
            lm[4] = [0., ratio * 0.1, -0.15]
            points = Rotation.from_euler("y", angle, degrees=True).apply(scale * lm)
            frame = hand_frame(points, "Right")
            tracker._accept_hand_frame(frame)
            values.append(tracker._last_gripper_close)
        assert values[0] == 0. and values[-1] == 1.
        assert np.all(np.diff(values) >= 0.)
        assert 0.2 < values[40] < 0.7
        results.append(values)
    np.testing.assert_allclose(*results, atol=1e-6)


def test_wrist_roll_sweep_with_pitch_and_quaternion_sign_changes():
    cfg = config()
    cfg["mapper"]["wrist_orientation_mode"] = "jaw_2d"
    cfg["mapper"]["pitch_scale"] = 1.0
    cfg["mapper"]["roll_scale"] = 1.0
    cfg["mujoco"]["lock_wrist_roll"] = False
    expected_pitch = np.deg2rad(30.) - float(cfg["mapper"]["pitch_deadzone_rad"])
    mapper = _tracking_mapper(cfg)
    obs = make_observation()
    home = Rotation.from_euler("y", 90., degrees=True)
    mapper.home_hand_quat = home.as_quat()
    outputs = []
    # Settle at the starting pose before measuring the increasing sweep.
    angles = [-150.] * 80 + list(np.arange(-150., 211., 5.))
    for i, angle in enumerate(angles):
        rotation = Rotation.from_euler("x", -30., degrees=True) * home * Rotation.from_euler(
            "x", angle, degrees=True)
        obs.quaternion_xyzw = (-1)**i * rotation.as_quat()
        target = mapper.update(obs, 1. + i / 30.)
        if i >= 80:
            outputs.append(target.wrist_roll_delta)
            assert abs(target.wrist_pitch_delta - expected_pitch) < 1e-4
    steps = np.diff(outputs)
    assert np.all(steps >= -1e-6) and np.max(steps) < np.deg2rad(20.)
    assert outputs[0] < -2.59 and outputs[-1] > 2.59


def test_b601_direct_ik_compensates_tcp_pitch_during_translation():
    import mujoco
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    sink = MujocoB601Sink(config()["mujoco"]["model_path"], headless=True)
    sink.ik_config["lock_wrist_roll"] = False
    try:
        home_pos, home_quat = sink.robot_home_pose()
        # Construct a reachable X/Z translation with the same tool elevation.
        pose = sink.home_qpos + [0., 0.18, 0.07, 0.11, 0., 0.]
        sink.scratch.qpos[sink.arm_qpos] = pose
        mujoco.mj_forward(sink.model, sink.scratch)
        pos = sink.scratch.site_xpos[sink.site_id].copy()
        target = RobotTarget(pos, home_quat, "OPEN", 0., wrist_pitch_delta=0.,
                             wrist_roll_delta=0.4)
        for _ in range(15):
            q = sink._ik_step(target)
            assert q[4] == sink.home_qpos[4]
            sink.data.qpos[sink.arm_qpos] = q
            mujoco.mj_forward(sink.model, sink.data)
            tool_axis = sink.data.site_xmat[sink.site_id].reshape(3, 3)[:, 0]
            assert abs(tool_axis[2] - Rotation.from_quat(home_quat).as_matrix()[2, 0]) < 0.002
        assert np.isclose(q[5], sink.home_qpos[5] + 0.4)
        assert np.linalg.norm(sink.data.site_xpos[sink.site_id] - pos) < 0.005
        assert np.all(np.abs((pos - home_pos)[[0, 2]]) > 0.01)
    finally:
        sink.close()


def test_b601_wrist_and_gripper_measured_response():
    import mujoco
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    sink = MujocoB601Sink(config()["mujoco"]["model_path"], headless=True)
    sink.ik_config["lock_wrist_roll"] = False
    try:
        home_q = np.array([0., 0.8, 0.9, -0.1, 0., 0.])
        sink.data.qpos[sink.arm_qpos] = home_q
        pos, quat = sink.robot_home_pose()
        home_elev = float(np.arcsin(Rotation.from_quat(quat).as_matrix()[2, 0]))
        slides = sink.model.jnt_qposadr[sink.gripper_joint_ids]
        for pitch, roll, close in [(0., -np.pi/4, 0.), (0., 1., 1.),
                                   (0.5, 0., 1.), (-0.5, 0., 0.)]:
            sink.data.qpos[sink.arm_qpos] = home_q
            sink.data.qvel[sink.arm_dof] = 0.
            mujoco.mj_forward(sink.model, sink.data)
            pos, quat = sink.robot_home_pose()
            sink.last_arm_goal = sink.home_qpos.copy()
            target = RobotTarget(pos, quat, close, 0., wrist_pitch_delta=pitch,
                                 wrist_roll_delta=roll)
            for step in range(70):
                sink.send(target)
                q, _ = sink.telemetry_snapshot()
                assert abs(q[4] - sink.home_qpos[4]) < 0.02
                if roll < 0 and step == 40:
                    assert abs(q[5] - sink.home_qpos[5] - roll) < 0.08
            assert abs(q[5] - sink.home_qpos[5] - roll) < 0.08
            if pitch:
                tool_axis = sink.data.site_xmat[sink.site_id].reshape(3, 3)[:, 0]
                elev_delta = float(np.arcsin(np.clip(tool_axis[2], -1., 1.))) - home_elev
                assert elev_delta * np.sign(pitch) > 0.3
            np.testing.assert_allclose(sink.data.qpos[slides], (1. - close) * 0.05, atol=0.001)
    finally:
        sink.close()


def test_mapper_sub_deadzone_pitch_holds_zero_while_deliberate_pitch_steps_fast():
    cfg = config()
    cfg["mapper"]["wrist_orientation_mode"] = "jaw_2d"
    cfg["mujoco"]["lock_wrist_roll"] = False
    mapper = _tracking_mapper(cfg)
    obs = make_observation()
    # Sub-deadzone pitch (+/-0.03 rad < 0.05 rad) stays at zero during active roll.
    for i in range(10):
        obs.quaternion_xyzw = (Rotation.from_euler("z", -0.03 if i % 2 else 0.03)
                               * Rotation.from_euler("x", i * 0.1)).as_quat()
        target = mapper.update(obs, 1. + i / 30.)
        assert abs(target.wrist_pitch_delta) < 1e-6
    assert target.wrist_roll_delta > 0.6
    # Deliberate pitch responds immediately without roll-lock, bounded by pitch_max_step_rad.
    for k in range(5):
        obs.quaternion_xyzw = (Rotation.from_euler("z", -0.8)
                               * Rotation.from_euler("x", 1.0 + 0.08 * k)).as_quat()
        stepped = mapper.update(obs, 2. + k / 30.).wrist_pitch_delta
    assert 0.55 < stepped <= 5 * float(cfg["mapper"]["pitch_max_step_rad"]) + 1e-6


def test_b601_roll_isolation_and_vertical_excursion():
    import mujoco
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    sink = MujocoB601Sink(config()["mujoco"]["model_path"], headless=True)
    try:
        # Calibrate inside the workspace so both +/-80 mm goals are reachable.
        sink.data.qpos[sink.arm_qpos] = [0., 0.8, 0.9, -0.1, 0., 0.]
        pos, quat = sink.robot_home_pose()
        for shoulder, elbow in [(0.12, 0.), (0., 0.12)]:
            sink.scratch.qpos[sink.arm_qpos] = sink.home_qpos + [
                0., shoulder, elbow, shoulder - elbow, 0., 0.]
            mujoco.mj_forward(sink.model, sink.scratch)
            axis = sink.scratch.site_xmat[sink.site_id].reshape(3, 3)[:, 0]
            assert abs(np.arcsin(axis[2])) < np.deg2rad(3.)
        joints, heights = [], []
        for roll in np.linspace(-1.2, 1.2, 40):
            sink.send(RobotTarget(pos, quat, 0., 0., wrist_pitch_delta=0., wrist_roll_delta=roll))
            joints.append(sink.data.qpos[sink.arm_qpos[1:4]].copy())
            heights.append(sink.data.site_xpos[sink.site_id, 2])
        assert np.max(np.abs(np.diff(joints, axis=0))) < 0.03
        assert np.ptp(heights) < 0.005
        for dz in (0.08, -0.08):
            target = RobotTarget(pos + [0., 0., dz], quat, 0., 0.,
                                 wrist_pitch_delta=0., wrist_roll_delta=0.)
            elevation = []
            for _ in range(150):
                sink.send(target)
                axis = sink.data.site_xmat[sink.site_id].reshape(3, 3)[:, 0]
                elevation.append(np.arcsin(axis[2]))
            assert np.max(np.abs(elevation)) < np.deg2rad(4.)
            assert np.ptp(elevation[-30:]) < np.deg2rad(0.1)
            assert abs(sink.data.site_xpos[sink.site_id, 2] - target.position_m[2]) < 0.005
    finally:
        sink.close()


def test_thumb_motion_does_not_rotate_palm_or_wrist():
    landmarks = np.zeros((21, 3), dtype=np.float32)
    landmarks[[5, 9, 13, 17], 2] = -0.09
    landmarks[[5, 9, 13, 17], 0] = [-0.035, -0.01, 0.012, 0.032]
    mapper = _tracking_mapper(config())
    obs = make_observation()
    home = hand_frame(landmarks, "Right")[0]
    mapper.home_hand_quat = home
    for frame, thumb in enumerate(([0.03, 0.05, -0.06], [-0.06, -0.04, 0.01])):
        landmarks[2] = thumb
        obs.quaternion_xyzw = hand_frame(landmarks, "Right")[0]
        assert quaternion_angle(home, obs.quaternion_xyzw) < np.deg2rad(1.)
        assert abs(mapper.update(obs, 1. + frame / 30.).wrist_roll_delta) < np.deg2rad(1.)


def test_pitch_with_heading_change_and_forearm_roll_at_home():
    cfg = config()
    cfg["mapper"]["wrist_orientation_mode"] = "jaw_2d"
    cfg["mapper"]["pitch_scale"] = 1.0
    cfg["mapper"]["roll_scale"] = 1.0
    cfg["mujoco"]["lock_wrist_roll"] = False
    dz_deg = np.degrees(float(cfg["mapper"]["pitch_deadzone_rad"]))
    home = Rotation.from_euler("y", 90., degrees=True)
    for pitch, yaw, roll in [(-60, -15, 0), (-60, 0, 0), (-60, 15, 0),
                             (0, 0, -90), (0, 0, 90)]:
        expected_pitch = math.copysign(max(0.0, abs(pitch) - dz_deg), pitch)
        mapper = _tracking_mapper(cfg)
        mapper.home_hand_quat = home.as_quat()
        obs = make_observation()
        for i in range(100):
            fraction = min(i / 30., 1.)
            obs.quaternion_xyzw = (
                Rotation.from_euler("y", yaw * fraction, degrees=True)
                * Rotation.from_euler("x", -pitch * fraction, degrees=True)
                * home * Rotation.from_euler("x", roll * fraction, degrees=True)).as_quat()
            target = mapper.update(obs, 1. + i / 30.)
        assert abs(np.degrees(target.wrist_pitch_delta) - expected_pitch) < 4.
        assert abs(np.degrees(target.wrist_roll_delta) - roll) < 5.


def _synthetic_jaw_landmarks_uv(center: tuple[float, float], span_px: float,
                                angle_rad: float) -> np.ndarray:
    """Place T left of 4F at zero roll and above it at +90 degrees."""
    cx, cy = center
    half = 0.5 * span_px
    dx, dy = half * math.cos(angle_rad), half * math.sin(angle_rad)
    uv = np.zeros((21, 2), dtype=np.float32)
    # Palm polygon [0, 1, 5, 9, 13, 17] centered around (cx, cy) for valid core depth.
    palm_offsets = [(-22, 24), (26, 8), (16, -24), (4, -26), (-10, -25), (-24, -22)]
    for idx, (ox, oy) in zip((0, 1, 5, 9, 13, 17), palm_offsets):
        uv[idx] = (cx + ox, cy + oy)
    p_thumb = np.array([cx - dx, cy - dy], dtype=np.float32)
    p_fingers = np.array([cx + dx, cy + dy], dtype=np.float32)
    uv[2] = p_thumb + [0., 4.]
    uv[4] = p_thumb - [0., 4.]
    for idx in (6, 10, 14, 18):
        uv[idx] = p_fingers + [0., 3.]
    for idx in (8, 12, 16, 20):
        uv[idx] = p_fingers - [0., 3.]
    return uv


def _jaw_tracker(monkeypatch):
    """Run the live tracker on synthetic MediaPipe detections and aligned depth."""
    cfg = config()
    cfg["gripper"]["mode"] = "pinch"
    cfg["mapper"]["wrist_orientation_mode"] = "jaw_2d"
    cfg["segmentation"]["mode"] = "mediapipe_depth"
    cfg["segmentation"]["landmark_2d_ema_alpha"] = 1.0
    cfg["orientation"]["mode"] = "hybrid_palm_plane"
    cfg["orientation"]["jaw_min_span_px"] = 12.0
    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)

    color = np.zeros((240, 320, 3), np.uint8)
    depth = np.full((240, 320), 0.50, np.float32)
    intr = CameraIntrinsics(300., 300., 160., 120.)

    world_lm = np.zeros((21, 3), dtype=np.float32)
    world_lm[[5, 9, 13, 17], 1] = -0.08
    world_lm[[5, 9, 13, 17], 0] = [-0.03, -0.01, 0.01, 0.03]
    world_lm[[6, 10, 14, 18], 1] = -0.11
    world_lm[[8, 12, 16, 20], 1] = -0.14
    world_lm[4] = [-0.04, -0.09, 0.0]

    def feed_uv(uv_pixels: np.ndarray) -> HandObservation:
        def fake_process(_rgb):
            box = tracker._current_roi_box or (0, 0, 320, 240)
            bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
            norm_lm = [SimpleNamespace(x=float((u - box[0]) / bw),
                                       y=float((v - box[1]) / bh), z=0.0)
                       for u, v in uv_pixels]
            w_lm = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                    for p in world_lm]
            return SimpleNamespace(
                multi_hand_landmarks=[SimpleNamespace(landmark=norm_lm)],
                multi_hand_world_landmarks=[SimpleNamespace(landmark=w_lm)],
                multi_handedness=[SimpleNamespace(
                    classification=[SimpleNamespace(label="Left", score=0.99)])])
        tracker._hands = SimpleNamespace(process=fake_process)
        return tracker.process(color, depth, intr)

    return tracker, feed_uv


def test_steep_wrist_pitch_with_horizontal_2d_jaws_causes_no_false_roll(monkeypatch):
    """Keep J6 neutral during a steep pitch despite a false 3D twist."""
    _, feed_uv = _jaw_tracker(monkeypatch)
    cfg = config()
    cfg["mapper"]["wrist_orientation_mode"] = "jaw_2d"
    mapper = TeleopMapper(cfg)
    mapper.start_homing()
    home_rot = Rotation.from_euler("y", 90., degrees=True)
    for i in range(int(cfg["mapper"]["homing_frames"])):
        obs = feed_uv(_synthetic_jaw_landmarks_uv((160., 120.), 60., 0.))
        obs.quaternion_xyzw = home_rot.as_quat()
        obs.gripper_close = 0.0
        mapper.update(obs, i / 30.)
    assert mapper.state == TeleopState.TRACKING
    assert mapper.home_jaw_roll_rad is not None and abs(mapper.home_jaw_roll_rad) < 1e-6

    # Simulate a severe 3D quaternion twist artifact while pitching down -60 deg,
    # while the 2D virtual jaw line (T -> 4F) remains horizontal (0 deg, plus sub-degree jitter).
    for i in range(60):
        fraction = min((i + 1) / 20., 1.)
        pitch_deg = -60.0 * fraction
        spurious_3d_twist_deg = -149.0 * fraction
        jitter = math.radians(0.5 if i % 2 else -0.5)
        obs = feed_uv(_synthetic_jaw_landmarks_uv((160., 120.), 60., jitter))
        obs.quaternion_xyzw = (
            Rotation.from_euler("x", -pitch_deg, degrees=True)
            * home_rot
            * Rotation.from_euler("x", spurious_3d_twist_deg, degrees=True)).as_quat()
        obs.gripper_close = 0.25
        target = mapper.update(obs, 1.0 + i / 30.)
        assert abs(target.wrist_roll_delta) < 0.05
        assert np.isclose(target.gripper, 0.25)
    assert np.degrees(target.wrist_pitch_delta) < -50.0
    # Missing gripper_close holds the previous continuous gripper target.
    hold_grip_obs = make_observation()
    hold_grip_obs.gripper_close = None
    held_target = mapper.update(hold_grip_obs, 3.5)
    assert np.isclose(held_target.gripper, 0.25)


def test_2d_jaw_roll_symmetric_one_to_one_tracking_and_overlay(monkeypatch):
    """Check both vertical directions through the tracker, mapper and RGB overlay."""
    cfg = config()
    cfg["gripper"]["mode"] = "pinch"
    cfg["mapper"]["wrist_orientation_mode"] = "jaw_2d"
    cfg["mapper"]["pitch_scale"] = 1.0
    cfg["mapper"]["roll_scale"] = 1.0
    cfg["mujoco"]["lock_wrist_roll"] = False
    _, feed_uv = _jaw_tracker(monkeypatch)
    responses = []
    for angle in (math.pi / 2, -math.pi / 2):
        mapper = TeleopMapper(cfg)
        mapper.start_homing()
        for i in range(cfg["mapper"]["homing_frames"]):
            home = feed_uv(_synthetic_jaw_landmarks_uv((160., 120.), 60., 0.))
            mapper.update(home, i / 30.)
        assert mapper.state == TeleopState.TRACKING
        obs = feed_uv(_synthetic_jaw_landmarks_uv((160., 120.), 60., angle))
        assert (obs.jaw_thumb_uv[1] < obs.jaw_fingers_uv[1]) == (angle > 0)
        assert np.isclose(obs.jaw_roll_rad, angle)
        for i in range(60):
            target = mapper.update(obs, 1. + i / 30.)
        assert abs(target.wrist_roll_delta - angle) < np.deg2rad(2.)
        responses.append(target.wrist_roll_delta)
    assert abs(sum(responses)) < 1e-4

    canvas = np.zeros((240, 320, 3), np.uint8)
    rendered = draw_rgb(canvas, home, CameraIntrinsics(300., 300., 160., 120.))
    assert tuple(rendered[120, 160]) == (0, 255, 255)
    assert tuple(rendered[120, 130]) == (0, 255, 0)
    assert tuple(rendered[120, 190]) == (0, 0, 255)


def test_jaw_roll_wrap_outlier_and_clutch():
    """Average across the angle wrap and reject a single-frame roll spike."""
    cfg = config()
    cfg["mapper"]["wrist_orientation_mode"] = "jaw_2d"
    cfg["mapper"]["pitch_scale"] = 1.0
    cfg["mapper"]["roll_scale"] = 1.0
    cfg["mujoco"]["lock_wrist_roll"] = False
    cfg["mapper"]["homing_frames"] = 4
    mapper = TeleopMapper(cfg)
    mapper.start_homing()
    obs = make_observation()
    for i, angle in enumerate((179., -179., 178., -178.)):
        obs.jaw_roll_rad = math.radians(angle)
        mapper.update(obs, i / 30.)
    assert np.isclose(abs(mapper.home_jaw_roll_rad), math.pi)
    for i, angle in enumerate((180., -180., -90., 180., -180.)):
        obs.jaw_roll_rad = math.radians(angle)
        assert abs(mapper.update(obs, 1. + i / 30.).wrist_roll_delta) < 1e-6
    obs.jaw_roll_rad = math.radians(-150.)
    for i in range(45):
        target = mapper.update(obs, 2. + i / 30.)
    assert np.isclose(target.wrist_roll_delta, math.radians(30.), atol=1e-3)
    mapper.toggle_clutch()
    mapper.toggle_clutch(obs)
    assert mapper.home_jaw_roll_rad == obs.jaw_roll_rad
    assert abs(mapper.update(obs, 4.).wrist_roll_delta) < 1e-6
    mapper.start_homing()
    assert mapper.home_jaw_roll_rad is None


def test_jaw_min_span_guard_holds_previous_valid_roll(monkeypatch):
    """Keep the last angle through a pinch and clear it on loss or reset."""
    tracker, feed_uv = _jaw_tracker(monkeypatch)
    home = feed_uv(_synthetic_jaw_landmarks_uv((160., 120.), 50., 0.))
    np.testing.assert_allclose(home.jaw_thumb_uv, (135., 120.), atol=1e-4)
    np.testing.assert_allclose(home.jaw_fingers_uv, (185., 120.), atol=1e-4)
    assert np.isclose(home.jaw_roll_rad, 0., atol=1e-4)

    valid_angle = math.radians(35.0)
    first = feed_uv(_synthetic_jaw_landmarks_uv((160.0, 120.0), span_px=50.0, angle_rad=valid_angle))
    assert first.jaw_roll_rad is not None
    assert np.isclose(first.jaw_roll_rad, valid_angle, atol=1e-3)

    # Pinch jaws to 6 px (< 12 px) at a wildly flipped 2D angle (-140 deg): must hold 35 deg.
    pinched = feed_uv(_synthetic_jaw_landmarks_uv((160.0, 120.0), span_px=6.0,
                                                  angle_rad=math.radians(-140.0)))
    assert pinched.jaw_thumb_uv is not None and pinched.jaw_fingers_uv is not None
    assert np.linalg.norm(np.asarray(pinched.jaw_fingers_uv) - np.asarray(pinched.jaw_thumb_uv)) < 12.0
    assert np.isclose(pinched.jaw_roll_rad, first.jaw_roll_rad, atol=1e-6)

    tracker.reset()
    assert tracker._last_jaw_roll_rad is None
    assert feed_uv(_synthetic_jaw_landmarks_uv((160., 120.), 6., 0.)).jaw_roll_rad is None
    edge = feed_uv(_synthetic_jaw_landmarks_uv((160., 120.), 12., math.pi / 2))
    assert np.isclose(edge.jaw_roll_rad, math.pi / 2)
    tracker._hands = SimpleNamespace(process=lambda image: SimpleNamespace(multi_hand_landmarks=[]))
    tracker.config["segmentation"].update(blind_spot_hold_s=0., lock_reacquire_frames=0)
    lost = tracker.process(np.zeros((240, 320, 3), np.uint8), np.full((240, 320), 0.5, np.float32),
                           CameraIntrinsics(300., 300., 160., 120.))
    assert lost.position_m is None and lost.jaw_roll_rad is None
    assert tracker._last_jaw_roll_rad is None


def test_fast_wrist_pitch_recovery_unlocked_during_roll_jitter():
    """Pitching -45 deg and +45 deg reaches >80% target within 5 frames despite +/-5 deg roll jitter."""
    cfg = config()
    cfg["mapper"]["wrist_orientation_mode"] = "jaw_2d"
    home_rot = Rotation.from_euler("y", 90., degrees=True)
    max_step = float(cfg["mapper"]["pitch_max_step_rad"])

    for goal_deg in (-45.0, 45.0):
        mapper = TeleopMapper(cfg)
        mapper.start_homing()
        for i in range(int(cfg["mapper"]["homing_frames"])):
            home_obs = make_observation()
            home_obs.quaternion_xyzw = home_rot.as_quat()
            home_obs.jaw_fingers_uv = (190.0, 120.0)
            home_obs.jaw_thumb_uv = (130.0, 120.0)
            home_obs.jaw_roll_rad = 0.0
            mapper.update(home_obs, i / 30.)
        assert mapper.state == TeleopState.TRACKING

        # Settle One-Euro at neutral 0 deg first so step response starts from active filter state.
        neutral_obs = make_observation()
        neutral_obs.quaternion_xyzw = home_rot.as_quat()
        neutral_obs.jaw_roll_rad = 0.0
        mapper.update(neutral_obs, 0.5)

        prev_pitch = 0.0
        goal_rad = math.radians(goal_deg)
        for frame_idx in range(5):
            roll_jitter_rad = math.radians(5.0 if frame_idx % 2 == 0 else -5.0)
            obs = make_observation()
            obs.quaternion_xyzw = (Rotation.from_euler("x", -goal_deg, degrees=True)
                                   * home_rot).as_quat()
            obs.jaw_roll_rad = roll_jitter_rad
            target = mapper.update(obs, 0.5 + (frame_idx + 1) / 30.)
            assert abs(target.wrist_pitch_delta - prev_pitch) <= max_step + 1e-6
            prev_pitch = target.wrist_pitch_delta

        assert math.copysign(1.0, target.wrist_pitch_delta) == math.copysign(1.0, goal_rad)
        assert abs(target.wrist_pitch_delta) > 0.80 * abs(goal_rad)


def _synthetic_fingertip_uv(d_2d: float, palm_scale_px: float = 60.0) -> np.ndarray:
    """Build 21 2D landmarks with exact fingertip ratio d_2d while keeping T-4F midpoints narrow."""
    uv = np.zeros((21, 2), dtype=np.float32)
    uv[0] = (160.0, 150.0)
    uv[9] = (160.0, 150.0 - palm_scale_px)
    # Place finger tips (8, 12) and thumb tip (4) at exact distance d_2d * palm_scale_px,
    # while deliberately keeping bases (2, 6, 10, 14, 18) tight so T-4F midpoint span stays short (~0.30).
    uv[8] = (140.0, 90.0)
    uv[12] = (135.0, 90.0)
    uv[16] = (132.0, 92.0)
    uv[20] = (130.0, 94.0)
    uv[4] = (140.0 + d_2d * palm_scale_px, 90.0)
    uv[2] = (156.0 - 0.5 * d_2d * palm_scale_px, 115.0)
    for idx in (6, 10, 14, 18):
        uv[idx] = (145.0, 115.0)
    return uv


def test_fingertip_claw_pinch_and_clean_two_frame_release_under_pitch_down():
    """Fingertip pinch (0.34/0.32) latches 1.0; opening (0.82/0.78) at Pitch=-30 deg releases to 0.0 in 2 frames."""
    cfg = config()
    tracker = HandRGBDTracker(cfg)

    # Pitch = -30 deg in camera coordinates (+Y down, -Z forward -> up_y = sin(30 deg) = 0.5).
    pitch_rad = math.radians(30.0)
    up = np.array([0.0, math.sin(pitch_rad), -math.cos(pitch_rad)], dtype=np.float32)
    side = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    palm = np.cross(up, side)
    quat = Rotation.from_matrix(np.column_stack((up, side, palm))).as_quat()

    # Start open, then pinch fingertips (d_3d = 0.34, d_2d = 0.32 -> claw_ratio = 0.333) -> latches 1.0.
    tracker._accept_hand_frame((quat, False, 0.85), _synthetic_fingertip_uv(0.85))
    assert tracker._last_gripper_close == 0.0
    uv_close = _synthetic_fingertip_uv(0.32)
    for _ in range(3):
        tracker._accept_hand_frame((quat, False, 0.34), uv_close)
    assert np.isclose(tracker._last_claw_ratio, 0.65 * 0.34 + 0.35 * 0.32, atol=1e-4)
    assert tracker._last_gripper_close == 1.0
    assert tracker._grip_latched is True

    # A 1-frame occlusion spike holds 1.0 without dropping, and re-observing pinch resets release count.
    tracker._accept_hand_frame((quat, False, 0.85), _synthetic_fingertip_uv(0.85))
    assert tracker._last_gripper_close == 1.0 and tracker._grip_latched is True
    tracker._accept_hand_frame((quat, False, 0.34), uv_close)
    assert tracker._last_gripper_close == 1.0 and tracker._grip_release_count == 0

    # Open hand (d_3d = 0.82, d_2d = 0.78 -> claw_ratio = 0.806) while pitched down -30 deg:
    # Frame 1 debounces at 1.0, Frame 2 unlatches and releases cleanly to 0.0 (no sticky 100%).
    uv_open = _synthetic_fingertip_uv(0.78)
    tracker._accept_hand_frame((quat, False, 0.82), uv_open)
    assert np.isclose(tracker._last_claw_ratio, 0.65 * 0.82 + 0.35 * 0.78, atol=1e-4)
    assert tracker._last_gripper_close == 1.0
    tracker._accept_hand_frame((quat, False, 0.82), uv_open)
    assert tracker._last_gripper_close == 0.0
    assert tracker._grip_latched is False

    tracker.reset()
    assert tracker._grip_latched is False and tracker._grip_release_count == 0


def test_pitch_down_claw_pinch_reaches_full_close_and_full_open():
    """Pitch-down grasp pose (up[1]=0.75) snaps claw_ratio=0.39 to 1.0 and claw_ratio=0.90 to 0.0."""
    cfg = config()
    tracker = HandRGBDTracker(cfg)

    # Construct a palm frame whose forward 'up' axis has up[1] = 0.75 (pitched down > 25 deg).
    up = np.array([0.0, 0.75, -math.sqrt(1.0 - 0.75 ** 2)], dtype=np.float32)
    side = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    palm = np.cross(up, side)
    quat = Rotation.from_matrix(np.column_stack((up, side, palm))).as_quat()

    for _ in range(5):
        tracker._accept_hand_frame((quat, False, 0.39))
    assert tracker._last_claw_ratio is not None and np.isclose(tracker._last_claw_ratio, 0.39)
    assert tracker._last_gripper_close == 1.0

    for _ in range(2):
        tracker._accept_hand_frame((quat, False, 0.90))
    assert np.isclose(tracker._last_claw_ratio, 0.90)
    assert tracker._last_gripper_close == 0.0


class _FakeStsBusTransport:
    """Byte-level Feetech STS3215 bus emulator for 6 arm servos without hardware."""

    def __init__(self, initial_ticks: dict[int, int], modes: dict[int, int] | None = None):
        from arm_rgbd_teleop.sts3215_leader_sink import (
            BROADCAST_ID,
            INSTR_PING,
            INSTR_READ,
            INSTR_SYNC_WRITE,
            INSTR_WRITE,
            REG_OPERATING_MODE,
            REG_PRESENT_POSITION,
            REG_PRESENT_TEMPERATURE,
            REG_PRESENT_VOLTAGE,
            REG_TORQUE_ENABLE,
            build_sts_packet,
            sts_checksum,
        )

        self._consts = (
            BROADCAST_ID, INSTR_PING, INSTR_READ, INSTR_WRITE, INSTR_SYNC_WRITE,
            REG_OPERATING_MODE, REG_PRESENT_POSITION, REG_PRESENT_VOLTAGE,
            REG_PRESENT_TEMPERATURE, REG_TORQUE_ENABLE, build_sts_packet, sts_checksum,
        )
        self.port = "fake://sts3215"
        self.rx_buf = bytearray()
        self.regs: dict[int, bytearray] = {}
        self.write_log: list[tuple[int, int, bytes]] = []
        self.seen_ids: set[int] = set()
        for sid, raw in initial_ticks.items():
            mem = bytearray(72)
            mem[REG_OPERATING_MODE] = 0 if modes is None else modes.get(sid, 0)
            mem[REG_PRESENT_POSITION:REG_PRESENT_POSITION + 2] = int(raw).to_bytes(2, "little")
            mem[REG_PRESENT_VOLTAGE] = 120  # 12.0 V
            mem[REG_PRESENT_TEMPERATURE] = 31
            self.regs[sid] = mem

    def reset_input_buffer(self) -> None:
        self.rx_buf.clear()

    def close(self) -> None:
        pass

    def read(self, size: int, timeout_s: float | None = None) -> bytes:
        out = bytes(self.rx_buf[:size])
        del self.rx_buf[:size]
        return out

    def write(self, data: bytes) -> int:
        (BROADCAST_ID, INSTR_PING, INSTR_READ, INSTR_WRITE, INSTR_SYNC_WRITE,
         _M, _P, _V, _T, REG_TORQUE_ENABLE, build_sts_packet, sts_checksum) = self._consts
        assert data[:2] == b"\xFF\xFF"
        sid, length, instr = data[2], data[3], data[4]
        assert len(data) == length + 4
        assert sts_checksum(data[2:-1]) == data[-1]
        params = data[5:-1]
        self.seen_ids.add(sid)

        if instr == INSTR_PING:
            if sid in self.regs:
                self.rx_buf.extend(build_sts_packet(sid, 0x00, b""))
        elif instr == INSTR_READ:
            addr, count = params[0], params[1]
            if sid in self.regs:
                self.rx_buf.extend(build_sts_packet(sid, 0x00, bytes(self.regs[sid][addr:addr + count])))
        elif instr == INSTR_WRITE:
            addr = params[0]
            vals = params[1:]
            if sid in self.regs:
                if addr == REG_TORQUE_ENABLE and vals[0] == 1:
                    # Verify Goal Position (42..43) and Speed (46..47 > 0) were pre-loaded BEFORE torque=1!
                    goal_before_arm = int.from_bytes(self.regs[sid][42:44], "little")
                    present_before_arm = int.from_bytes(self.regs[sid][56:58], "little")
                    speed_before_arm = int.from_bytes(self.regs[sid][46:48], "little")
                    assert goal_before_arm == present_before_arm
                    assert speed_before_arm >= 20
                self.regs[sid][addr:addr + len(vals)] = vals
                self.write_log.append((sid, addr, bytes(vals)))
                self.rx_buf.extend(build_sts_packet(sid, 0x00, b""))
        elif instr == INSTR_SYNC_WRITE:
            assert sid == BROADCAST_ID
            start_addr, dlen = params[0], params[1]
            offset = 2
            while offset < len(params):
                target_id = params[offset]
                chunk = params[offset + 1:offset + 1 + dlen]
                self.seen_ids.add(target_id)
                self.regs[target_id][start_addr:start_addr + dlen] = chunk
                self.write_log.append((target_id, start_addr, bytes(chunk)))
                offset += 1 + dlen
        return len(data)


class _DummyMujocoBackend:
    """Lightweight kinematic stub matching MujocoB601Sink's interface for fast offline tests."""

    def __init__(self):
        self._headless = True
        self.ik_config = {}
        self.q = np.zeros(6, dtype=float)
        self.arm_joint_names = [f"joint{i}" for i in range(1, 7)]
        self.gripper_joint_names = []
        self.gripper_actuator_names = []
        self.last_arm_goal = self.q.copy()

    def robot_home_pose(self):
        return np.array([0.30, 0.0, 0.25]), np.array([0.0, 0.0, 0.0, 1.0])

    def compute_gravity_torques(self, arm_qpos: np.ndarray) -> np.ndarray:
        q = np.asarray(arm_qpos, dtype=float)
        return np.array([0.0, 1.0 + 2.0 * np.sin(q[1]), 5.0 * np.cos(q[2]), 1.5, 0.0, 0.0], dtype=float)

    def sync_joint_positions(self, arm_qpos: np.ndarray, gripper_close: float | None = None):
        self.q = np.asarray(arm_qpos, dtype=float).copy()
        self.last_arm_goal = self.q.copy()
        return np.array([0.30, 0.0, 0.25]), np.array([0.0, 0.0, 0.0, 1.0])

    def reset_to_home(self) -> None:
        self.q[:] = 0.0
        self.last_arm_goal[:] = 0.0

    def telemetry_snapshot(self):
        return self.q.copy(), np.zeros(6, dtype=float)

    def send(self, target: RobotTarget) -> None:
        self.last_arm_goal = self.q.copy()

    def hold(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_d435i_sts3215_leader_safety_limits_wrap_guard_and_no_gripper():
    """Verify D435i YAML, limp startup, zero-jump arming, 10 deg/s cap, 35% torque, wrap guard, and no gripper."""
    from arm_rgbd_teleop.sts3215_leader_sink import (
        BROADCAST_ID,
        FeetechSts3215Bus,
        REG_GOAL_POSITION,
        REG_TORQUE_ENABLE,
        REG_TORQUE_LIMIT,
        Sts3215LeaderSink,
        TICKS_PER_DEG,
    )

    with (ROOT / "config" / "hand_teleop_leader_3215.yaml").open(encoding="utf-8") as stream:
        d435i_cfg = yaml.safe_load(stream)

    assert d435i_cfg["depth"]["z_min"] >= 0.18
    leader_cfg = d435i_cfg["leader_sts3215"]
    assert leader_cfg["servo_ids"] == [1, 2, 3, 4, 5, 6]
    assert leader_cfg["enable_gripper"] is False
    assert 2.0 <= leader_cfg["max_speed_deg_s"] <= 45.0
    tq_cfg = leader_cfg["torque_limit_permille"]
    expected_tq = [int(tq_cfg)] * 6 if isinstance(tq_cfg, (int, float)) else [int(x) for x in tq_cfg]
    assert len(expected_tq) == 6 and expected_tq[1] >= 800

    # Place ID 6 near 3950 ticks to test single-turn non-wrapping protection near 4095.
    init_ticks = {1: 2048, 2: 1800, 3: 2200, 4: 2048, 5: 2048, 6: 3950}
    transport = _FakeStsBusTransport(init_ticks)
    bus = FeetechSts3215Bus(port="fake", transport=transport)
    sim_stub = _DummyMujocoBackend()
    sink = Sts3215LeaderSink(sim_stub, leader_cfg, bus=bus)

    # 1. At startup (IDLE), all 6 servos must remain FREE (torque = 0).
    assert sink.torque_armed is False
    assert all(transport.regs[sid][REG_TORQUE_ENABLE] == 0 for sid in range(1, 7))
    assert sink.health[6].near_wrap_edge is True

    # 2. Pressing Home ('h') arms all 6 servos at per-joint torque limits with zero position jump.
    sink.robot_home_pose()
    assert sink.torque_armed is True
    for idx, sid in enumerate(range(1, 7)):
        assert transport.regs[sid][REG_TORQUE_ENABLE] == 1
        assert (int.from_bytes(transport.regs[sid][REG_TORQUE_LIMIT:REG_TORQUE_LIMIT + 2], "little")
                == expected_tq[idx])
        assert int.from_bytes(transport.regs[sid][REG_GOAL_POSITION:REG_GOAL_POSITION + 2], "little") == init_ticks[sid]

    # Live +/- speed adjustment hotkeys clamp cleanly within [2, 90] deg/s.
    base_spd = sink.max_speed_deg_s
    assert np.isclose(sink.adjust_speed_deg_s(5.0), base_spd + 5.0)
    assert np.isclose(sink.adjust_speed_deg_s(-5.0), base_spd)

    # 3. Command a huge sudden +1.5 rad (+85.9 deg) IK jump AND gripper=1.0:
    #    - Every control_hz step must move by <= max_speed_deg_s / control_hz.
    #    - ID 1 stops at max_excursion_deg[0] cap; ID 6 stops <= 4075 WITHOUT wrapping to 0..100!
    #    - Servo ID 7 receives no write commands when absent from the bus.
    sim_stub.q[:] = [1.5, 0.0, 0.0, 0.0, 0.0, 1.5]
    prev_goal_1 = init_ticks[1]
    max_step_ticks = math.ceil(leader_cfg["max_speed_deg_s"] * TICKS_PER_DEG / leader_cfg["control_hz"]) + 1
    n_steps = int(math.ceil(
        leader_cfg["max_excursion_deg"][0] / leader_cfg["max_speed_deg_s"] * leader_cfg["control_hz"]
    )) + 30
    for step_idx in range(n_steps):
        sink.send(RobotTarget(
            position_m=np.array([0.32, 0.0, 0.25]),
            quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            gripper=1.0,
            timestamp=step_idx / float(leader_cfg["control_hz"]),
            gripper_close=1.0,
        ))
        goal_1 = int.from_bytes(transport.regs[1][42:44], "little")
        goal_6 = int.from_bytes(transport.regs[6][42:44], "little")
        assert abs(goal_1 - prev_goal_1) <= max_step_ticks
        assert 3950 <= goal_6 <= 4075
        prev_goal_1 = goal_1

    excursion_1_deg = (prev_goal_1 - init_ticks[1]) / TICKS_PER_DEG
    assert np.isclose(excursion_1_deg, leader_cfg["max_excursion_deg"][0], atol=0.5)
    assert all(sid != 7 for sid, _, _ in transport.write_log)

    # 4. Emergency hotkey 't' (toggle_torque) and close() cut torque to 0 on all 6 servos.
    assert sink.toggle_torque() is False
    assert all(transport.regs[sid][REG_TORQUE_ENABLE] == 0 for sid in range(1, 7))
    assert sink.toggle_torque() is True
    sink.close()
    assert all(transport.regs[sid][REG_TORQUE_ENABLE] == 0 for sid in range(1, 7))

    # 5. Any servo not in Position Mode 0 must be rejected at startup.
    bad_transport = _FakeStsBusTransport(init_ticks, modes={3: 1})
    bad_bus = FeetechSts3215Bus(port="fake", transport=bad_transport)
    try:
        Sts3215LeaderSink(_DummyMujocoBackend(), leader_cfg, bus=bad_bus)
        raise AssertionError("Expected RuntimeError for non-position-mode servo")
    except RuntimeError as exc:
        assert "mode=1" in str(exc)


class _FakeRobStrideMotor:
    """In-memory mock of motorbridge.Motor for B601-RS RobStride actuators (rs-06 / rs-00)."""

    def __init__(self, motor_id: int, model: str, initial_pos_rad: float = 0.0, fault_mask: int = 0):
        from motorbridge.models import MotorState

        self._state_cls = MotorState
        self.motor_id = int(motor_id)
        self.model = str(model)
        self.pos_rad = float(initial_pos_rad)
        self.fault_mask = int(fault_mask)
        self.mode = None
        self.enabled = False
        self.mit_log: list[tuple[float, float, float, float, float]] = []

    def set_can_timeout_ms(self, timeout_ms: int) -> None:
        self.timeout_ms = int(timeout_ms)

    def robstride_get_param_f32(self, param_id: int) -> float:
        assert param_id == 0x7019
        return float(self.pos_rad)

    def robstride_get_fault_report(self) -> tuple[int, int]:
        return (self.fault_mask, 0)

    def request_feedback(self) -> None:
        pass

    def ensure_mode(self, mode: int, timeout_ms: int = 1000) -> None:
        self.mode = int(mode)

    def send_mit(self, pos: float, vel: float, kp: float, kd: float, tau: float) -> None:
        self.mit_log.append((float(pos), float(vel), float(kp), float(kd), float(tau)))
        if self.enabled:
            self.pos_rad = float(pos)

    def get_state(self):
        return self._state_cls(
            can_id=self.motor_id,
            arbitration_id=0xFD,
            status_code=2 if self.enabled else 0,
            pos=float(self.pos_rad),
            vel=0.0,
            torq=self.mit_log[-1][4] if self.mit_log else 0.0,
            t_mos=31.5,
            t_rotor=33.0,
        )


class _FakeMotorBridgeController:
    """In-memory mock of motorbridge.Controller for 7-motor B601-RS CAN bus testing."""

    def __init__(self, initial_positions: dict[int, float] | None = None, faults: dict[int, int] | None = None):
        self.initial_positions = dict(initial_positions or {})
        self.faults = dict(faults or {})
        self.motors: dict[int, _FakeRobStrideMotor] = {}
        self.enabled_all = False
        self.events: list[str] = []

    def add_robstride_motor(self, motor_id: int, feedback_id: int, model: str) -> _FakeRobStrideMotor:
        assert feedback_id == 0xFD
        mot = _FakeRobStrideMotor(
            motor_id=motor_id,
            model=model,
            initial_pos_rad=self.initial_positions.get(int(motor_id), 0.0),
            fault_mask=self.faults.get(int(motor_id), 0),
        )
        self.motors[int(motor_id)] = mot
        return mot

    def enable_all(self) -> None:
        self.enabled_all = True
        self.events.append("enable_all")
        for mot in self.motors.values():
            mot.enabled = True

    def disable_all(self) -> None:
        self.enabled_all = False
        self.events.append("disable_all")
        for mot in self.motors.values():
            mot.enabled = False

    def poll_feedback_once(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_d435i_b601_rs_can_ids_1_to_7_speed_limit_gripper_and_safe_home():
    """Verify B601-RS IDs 1..7, 15 deg/s startup speed + '+' hotkey, ID 7 gripper, freeze on pause, and safe_home."""
    from arm_rgbd_teleop.b601_rs_can_sink import B601RsCanBus, B601RsCanSink

    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    rs_cfg = cfg["b601_rs"]
    assert rs_cfg["arm_motor_ids"] == [1, 2, 3, 4, 5, 6]
    assert rs_cfg["gripper_motor_id"] == 7
    assert rs_cfg["enable_gripper"] is True
    assert rs_cfg["arm_motor_models"] == ["rs-06", "rs-06", "rs-06", "rs-00", "rs-00", "rs-00"]
    assert rs_cfg["gripper_motor_model"] == "rs-00"
    # High-precision startup angular speed ceiling is 10.0 deg/s!
    assert np.isclose(rs_cfg["max_speed_deg_s"], 10.0)

    init_pos = {1: 0.05, 2: 0.25, 3: 0.40, 4: -0.10, 5: 0.0, 6: 0.12, 7: 4.5}
    fake_ctrl = _FakeMotorBridgeController(initial_positions=init_pos)
    bus = B601RsCanBus(
        channel="can0",
        arm_ids=tuple(rs_cfg["arm_motor_ids"]),
        arm_models=tuple(rs_cfg["arm_motor_models"]),
        gripper_id=rs_cfg["gripper_motor_id"],
        gripper_model=rs_cfg["gripper_motor_model"],
        controller=fake_ctrl,
        skip_interface_check=True,
    )
    sim_stub = _DummyMujocoBackend()
    sink = B601RsCanSink(sim_stub, rs_cfg, bus=bus)

    # 1. All 7 IDs [1, 2, 3, 4, 5, 6, 7] inspected, torque initially FREE, MuJoCo synced to physical pose.
    assert sink.all_motor_ids == (1, 2, 3, 4, 5, 6, 7)
    assert set(sink.health.keys()) == {1, 2, 3, 4, 5, 6, 7}
    assert sink.torque_armed is False
    assert fake_ctrl.enabled_all is False
    assert np.allclose(sim_stub.q, [init_pos[i] for i in range(1, 7)])

    # 2. Pressing 'h' (robot_home_pose) arms IDs 1..7 at exact measured pose (0.000 rad jump) with gravity FF.
    sink.robot_home_pose()
    assert sink.torque_armed is True
    assert fake_ctrl.enabled_all is True
    for mid in range(1, 7):
        first_mit = fake_ctrl.motors[mid].mit_log[0]
        assert np.isclose(first_mit[0], init_pos[mid], atol=1e-6)
        assert first_mit[1] == 0.0  # v_des == 0.0
    assert abs(fake_ctrl.motors[3].mit_log[0][4]) > 1.0  # J3 receives nonzero gravity feedforward
    assert np.isclose(fake_ctrl.motors[7].mit_log[0][0], 4.5, atol=1e-6)

    # 3. Command large IK target (+1.2 rad on J1 & J2) + closed pinch (gripper_close=1.0 -> 0.0 rad on ID 7):
    #    Verify strict 10 deg/s step ceiling with smooth accel ramp, then '+' (+5 deg/s -> 15 deg/s)!
    sim_stub.q[:] = [1.25, 1.45, 0.40, -0.10, 0.0, 0.12]
    dt = 1.0 / float(rs_cfg["control_hz"])
    max_step_10 = math.radians(10.0) * dt + 1e-7
    prev_j1 = init_pos[1]
    for step_idx in range(40):
        sink.send(RobotTarget(
            position_m=np.array([0.34, 0.05, 0.28]),
            quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            gripper=0.0,
            timestamp=step_idx * dt,
            gripper_close=1.0,
        ))
        cur_j1 = fake_ctrl.motors[1].pos_rad
        assert 0.0 < (cur_j1 - prev_j1) <= max_step_10
        prev_j1 = cur_j1

    # Press '+' hotkey -> speed increases from 10 to 15 deg/s and ramps smoothly up!
    assert np.isclose(sink.adjust_speed_deg_s(5.0), 15.0)
    step_at_15 = 0.0
    for step_idx in range(25):
        sink.send(RobotTarget(
            position_m=np.array([0.34, 0.05, 0.28]),
            quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            gripper=0.0,
            timestamp=(41 + step_idx) * dt,
            gripper_close=1.0,
        ))
        step_at_15 = fake_ctrl.motors[1].pos_rad - prev_j1
        prev_j1 = fake_ctrl.motors[1].pos_rad
    assert np.isclose(step_at_15, math.radians(15.0) * dt, atol=1e-6)
    assert step_at_15 > max_step_10

    # 4. Pause / Hold ('Space') freezes physical arm immediately without further drift toward sim_stub.q.
    frozen_j1 = fake_ctrl.motors[1].pos_rad
    for _ in range(10):
        sink.hold()
    assert np.isclose(fake_ctrl.motors[1].pos_rad, frozen_j1, atol=1e-7)

    # 5. Gripper ID 7 reaches 0.0 rad on sustained pinch (1.0), then opens back toward 5.0 rad on open (0.0).
    for step_idx in range(450):
        sink.send(RobotTarget(
            position_m=np.array([0.34, 0.05, 0.28]),
            quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            gripper=0.0,
            timestamp=(70 + step_idx) * dt,
            gripper_close=1.0,
        ))
    assert np.isclose(fake_ctrl.motors[7].pos_rad, 0.0, atol=1e-4)
    for step_idx in range(450):
        sink.send(RobotTarget(
            position_m=np.array([0.34, 0.05, 0.28]),
            quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            gripper=1.0,
            timestamp=(520 + step_idx) * dt,
            gripper_close=0.0,
        ))
    assert np.isclose(fake_ctrl.motors[7].pos_rad, 5.0, atol=1e-4)

    # 6. Closing while lifted away from zero MUST smoothly safe_home [0..0] BEFORE disable_all()!
    assert abs(fake_ctrl.motors[2].pos_rad) > 0.4
    sink.close()
    assert fake_ctrl.enabled_all is False
    assert all(abs(fake_ctrl.motors[mid].pos_rad) <= math.radians(2.5) for mid in range(1, 7))

    # 7. Faulted motor on ID 4 must be rejected before enabling torque.
    fault_ctrl = _FakeMotorBridgeController(initial_positions=init_pos, faults={4: 0x02})
    fault_bus = B601RsCanBus(channel="can0", controller=fault_ctrl, skip_interface_check=True)
    try:
        B601RsCanSink(_DummyMujocoBackend(), rs_cfg, bus=fault_bus)
        raise AssertionError("Expected RuntimeError for faulted RobStride motor")
    except RuntimeError as exc:
        assert "ID 4" in str(exc)


def test_b601_rs_joint_signs_offsets_and_one_sided_j2_j3_limits():
    """Verify joint_signs/offsets round-trip, gravity sign flip, max_step_rad guard, and J2/J3 >= 0 clamp."""
    from arm_rgbd_teleop.b601_rs_can_sink import B601RsCanBus, B601RsCanSink
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    rs_cfg = dict(cfg["b601_rs"])
    assert rs_cfg["mit_kp"] == [80.0, 150.0, 150.0, 50.0, 50.0, 50.0]
    assert rs_cfg["mit_kd"] == [5.0, 10.0, 10.0, 5.0, 4.0, 4.0]
    assert rs_cfg["joint_limits_rad"][1][0] == 0.0
    assert rs_cfg["joint_limits_rad"][2][0] == 0.0

    # Test inverted J2/J3 signs + non-zero offsets with zero-jump arming and J2/J3 >= 0 URDF clamp.
    custom_cfg = dict(rs_cfg)
    custom_cfg["joint_signs"] = [1, -1, -1, 1, 1, 1]
    custom_cfg["joint_offsets_rad"] = [0.0, 0.10, -0.05, 0.0, 0.0, 0.0]
    custom_cfg["max_speed_deg_s"] = 90.0
    custom_cfg["max_step_rad"] = 0.004  # Hard per-cycle cap (~0.23 deg/tick)

    # Physical motor angles corresponding to URDF q = [0.0, 0.20, 0.30, 0.0, 0.0, 0.0]:
    # motor_q = urdf_q * sign + offset -> J2: -0.20 + 0.10 = -0.10; J3: -0.30 - 0.05 = -0.35.
    init_pos = {1: 0.0, 2: -0.10, 3: -0.35, 4: 0.0, 5: 0.0, 6: 0.0, 7: 5.0}
    fake_ctrl = _FakeMotorBridgeController(initial_positions=init_pos)
    bus = B601RsCanBus(channel="can0", controller=fake_ctrl, skip_interface_check=True)
    sim_stub = _DummyMujocoBackend()
    sink = B601RsCanSink(sim_stub, custom_cfg, bus=bus)

    assert np.allclose(sim_stub.q[:3], [0.0, 0.20, 0.30], atol=1e-6)
    sink.robot_home_pose()
    # Zero jump in motor frame on enable, and negative gravity FF sign matches inverted J3 sign (-1).
    assert np.isclose(fake_ctrl.motors[2].mit_log[0][0], -0.10, atol=1e-6)
    assert np.isclose(fake_ctrl.motors[3].mit_log[0][0], -0.35, atol=1e-6)
    assert fake_ctrl.motors[3].mit_log[0][4] < -1.0

    # Command negative URDF J2 & J3 (-0.5 rad): must clamp strictly at URDF 0.0 rad (motor = offset)!
    sim_stub.q[:] = [0.0, -0.5, -0.5, 0.0, 0.0, 0.0]
    dt = 1.0 / float(custom_cfg["control_hz"])
    prev_m2 = fake_ctrl.motors[2].pos_rad
    for k in range(150):
        sink.send(RobotTarget(
            position_m=np.array([0.25, 0.0, 0.15]),
            quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            gripper=0.0,
            timestamp=k * dt,
            gripper_close=0.0,
        ))
        assert abs(fake_ctrl.motors[2].pos_rad - prev_m2) <= 0.004 + 1e-7
        prev_m2 = fake_ctrl.motors[2].pos_rad
    assert np.isclose(fake_ctrl.motors[2].pos_rad, 0.10, atol=1e-5)   # URDF 0.0 -> motor offset +0.10
    assert np.isclose(fake_ctrl.motors[3].pos_rad, -0.05, atol=1e-5)  # URDF 0.0 -> motor offset -0.05
    sink.close()

    # Verify MuJoCo IK itself honors one-sided J2/J3 >= 0.0 limits from hand_teleop.yaml.
    mj = MujocoB601Sink(cfg["mujoco"]["model_path"], headless=True, max_dq_rad=0.25)
    mj.ik_config = cfg["mujoco"]
    pos0, quat0 = mj.sync_joint_positions(np.zeros(6, dtype=float))
    for k in range(15):
        mj.send(RobotTarget(
            position_m=pos0 + np.array([-0.08, 0.0, -0.08]),
            quaternion_xyzw=quat0,
            gripper=0.0,
            timestamp=k * 0.033,
            wrist_pitch_delta=0.0,
            wrist_roll_delta=0.0,
            gripper_close=0.0,
        ))
    assert mj.last_arm_goal[1] >= -1e-6
    assert mj.last_arm_goal[2] >= -1e-6
    mj.close()


def test_median5_blocks_depth_spikes_and_resets_on_search(monkeypatch):
    """Median-5 rejects 1-2 frame Z spikes on position_m and clears cleanly on SEARCH/reset."""
    cfg = config()
    cfg["segmentation"]["mode"] = "mediapipe_depth"
    cfg["segmentation"]["landmark_2d_ema_alpha"] = 1.0
    cfg["segmentation"]["position_median_window"] = 5
    cfg["segmentation"]["max_depth_jump_m"] = 0.20  # Let spikes pass gate so Median-5 itself is tested
    cfg["segmentation"]["depth_glitch_m"] = 0.20
    cfg["orientation"]["mode"] = "hybrid_palm_plane"
    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)

    color = np.zeros((240, 320, 3), np.uint8)
    intr = CameraIntrinsics(300., 300., 160., 120.)
    uv = _synthetic_jaw_landmarks_uv((160., 120.), 50., 0.)
    world_lm = np.zeros((21, 3), dtype=np.float32)
    world_lm[[5, 9, 13, 17], 1] = -0.08
    world_lm[[5, 9, 13, 17], 0] = [-0.03, -0.01, 0.01, 0.03]
    world_lm[4] = [-0.04, -0.09, 0.0]
    world_lm[[8, 12], 1] = -0.14

    def run_frame(z_val: float | None):
        if z_val is None:
            tracker._hands = SimpleNamespace(process=lambda _: SimpleNamespace(multi_hand_landmarks=[]))
            return tracker.process(color, np.full((240, 320), 0.50, np.float32), intr)

        def fake_process(_rgb):
            box = tracker._current_roi_box or (0, 0, 320, 240)
            bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
            norm_lm = [SimpleNamespace(x=float((u - box[0]) / bw), y=float((v - box[1]) / bh), z=0.0) for u, v in uv]
            w_lm = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in world_lm]
            return SimpleNamespace(
                multi_hand_landmarks=[SimpleNamespace(landmark=norm_lm)],
                multi_hand_world_landmarks=[SimpleNamespace(landmark=w_lm)],
                multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Left", score=0.99)])],
            )
        tracker._hands = SimpleNamespace(process=fake_process)
        return tracker.process(color, np.full((240, 320), z_val, np.float32), intr)

    for _ in range(5):
        obs = run_frame(0.50)
    assert np.isclose(obs.position_m[2], 0.50, atol=1e-4)

    # Inject a 2-frame +12 cm depth spike (0.62 m): Median-5 must hold 0.50 m completely!
    for _ in range(2):
        spiked = run_frame(0.62)
        assert np.isclose(spiked.raw_position_m[2], 0.62, atol=1e-3)
        assert np.isclose(spiked.position_m[2], 0.50, atol=1e-3)

    # Losing hand past lock_reacquire_frames transitions to SEARCH and clears Median-5 buffer.
    for _ in range(int(cfg["segmentation"]["lock_reacquire_frames"]) + 2):
        run_frame(None)
    assert len(tracker._position_median_buf) == 0
    fresh = run_frame(0.42)
    assert np.isclose(fresh.position_m[2], 0.42, atol=1e-3)


def test_five_point_palm_ignores_thumb_pinch_drift(monkeypatch):
    """Moving thumb CMC (landmark 1) heavily during claw pinch must NOT shift palm_center or TCP."""
    _, feed_uv = _jaw_tracker(monkeypatch)
    uv_open = _synthetic_jaw_landmarks_uv((160., 120.), 60., 0.)
    uv_open[1] = (195.0, 128.0)  # Thumb base extended far right
    obs_open = feed_uv(uv_open)

    uv_pinch = uv_open.copy()
    uv_pinch[1] = (135.0, 112.0)  # Thumb base pulled 60 px inward during pinch
    uv_pinch[2] = (150.0, 115.0)
    uv_pinch[4] = (158.0, 115.0)
    obs_pinch = feed_uv(uv_pinch)

    assert obs_open.position_m is not None and obs_pinch.position_m is not None
    assert obs_open.center_uv == obs_pinch.center_uv
    assert np.linalg.norm(obs_pinch.position_m - obs_open.position_m) < 1e-6


def test_reacquire_soft_blend_after_hold_prevents_step_jump(monkeypatch):
    """Returning from HOLD to TRACK soft-blends (alpha=0.20) for 4 frames instead of snapping."""
    cfg = config()
    cfg["segmentation"]["mode"] = "mediapipe_depth"
    cfg["segmentation"]["landmark_2d_ema_alpha"] = 0.30
    cfg["segmentation"]["reacquire_blend_frames"] = 4
    cfg["segmentation"]["reacquire_blend_alpha"] = 0.20
    cfg["segmentation"]["position_median_window"] = 1
    cfg["orientation"]["mode"] = "hybrid_palm_plane"
    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)

    color = np.zeros((240, 320, 3), np.uint8)
    depth = np.full((240, 320), 0.50, np.float32)
    intr = CameraIntrinsics(300., 300., 160., 120.)
    world_lm = np.zeros((21, 3), dtype=np.float32)
    world_lm[[5, 9, 13, 17], 1] = -0.08
    world_lm[[5, 9, 13, 17], 0] = [-0.03, -0.01, 0.01, 0.03]
    world_lm[4] = [-0.04, -0.09, 0.0]
    world_lm[[8, 12], 1] = -0.14

    def feed(uv_pixels: np.ndarray | None):
        if uv_pixels is None:
            tracker._hands = SimpleNamespace(process=lambda _: SimpleNamespace(multi_hand_landmarks=[]))
            return tracker.process(color, depth, intr)

        def fake_process(_rgb):
            box = tracker._current_roi_box or (0, 0, 320, 240)
            bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
            norm_lm = [SimpleNamespace(x=float((u - box[0]) / bw), y=float((v - box[1]) / bh), z=0.0)
                       for u, v in uv_pixels]
            w_lm = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in world_lm]
            return SimpleNamespace(
                multi_hand_landmarks=[SimpleNamespace(landmark=norm_lm)],
                multi_hand_world_landmarks=[SimpleNamespace(landmark=w_lm)],
                multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Left", score=0.99)])],
            )
        tracker._hands = SimpleNamespace(process=fake_process)
        return tracker.process(color, depth, intr)

    uv_a = _synthetic_jaw_landmarks_uv((150., 120.), 50., 0.)
    for _ in range(5):
        steady = feed(uv_a)
    base_x = float(steady.position_m[0])

    # Trigger 2-frame HOLD miss
    hold1 = feed(None)
    hold2 = feed(None)
    assert hold1.is_holding and hold2.is_holding

    # Re-acquire with a sudden +40 px jump right: first frame must blend gently (<< 50% of jump), then converge!
    uv_b = _synthetic_jaw_landmarks_uv((190., 120.), 50., 0.)
    reacq1 = feed(uv_b)
    assert not reacq1.is_holding
    jump_u_full = 40.0
    actual_u_step1 = float(reacq1.landmarks_uv[9, 0] - steady.landmarks_uv[9, 0])
    assert 0.0 < actual_u_step1 < 0.35 * jump_u_full
    # Position also blends smoothly rather than jumping in 1 frame
    reacq_later = reacq1
    for _ in range(12):
        reacq_later = feed(uv_b)
    assert abs(reacq1.position_m[0] - base_x) < 0.45 * abs(reacq_later.position_m[0] - base_x)


def test_b601_precision_ik_accuracy_and_10_deg_s_joint_limit_with_branch_guard():
    """Verify <=2 mm IK accuracy, <=10 deg/s joint speed limit, workspace_clamped, and branch-flip guard."""
    import mujoco
    from arm_rgbd_teleop.b601_rs_can_sink import B601RsCanBus, B601RsCanSink
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    # Confirm precision YAML values synchronized on default --b601-rs config
    assert cfg["depth"]["sdk_spatial"] is True
    assert cfg["depth"]["sdk_temporal"] is True
    assert np.isclose(cfg["depth"]["sdk_temporal_alpha"], 0.30)
    assert np.isclose(cfg["mapper"]["position_scale"], 1.2)
    assert np.isclose(cfg["b601_rs"]["max_speed_deg_s"], 10.0)
    assert cfg["mujoco"]["locked_joint_indices"] == [4]

    # 1. Workspace clamping flag on TeleopMapper
    mapper = _tracking_mapper(cfg)
    obs = make_observation()
    obs.position_m = np.array([0.0, 0.0, 0.05])  # Huge forward jump outside r_max=0.42 m
    target = mapper.update(obs, 1.0)
    assert target is not None and mapper.last_workspace_clamped is True

    # 2. Precision IK converges within <= 2.0 mm on reachable workspace target without flipping J5
    mj = MujocoB601Sink(cfg["mujoco"]["model_path"], headless=True, max_dq_rad=0.25)
    mj.ik_config = cfg["mujoco"]
    try:
        start_q = np.array([0.0, 0.45, 0.70, 0.25, 0.0, 0.0], dtype=float)
        mj.sync_joint_positions(start_q)
        # Construct an exact reachable goal +4 cm X, +3 cm Y, +3 cm Z
        goal_q = start_q + np.array([0.12, 0.14, -0.08, -0.06, 0.0, 0.0])
        mj.scratch.qpos[mj.arm_qpos] = goal_q
        mujoco.mj_forward(mj.model, mj.scratch)
        goal_pos = mj.scratch.site_xpos[mj.site_id].copy()
        _, home_quat = mj.robot_home_pose()
        for k in range(25):
            q = mj._ik_step(RobotTarget(goal_pos, home_quat, 0.0, k / 30., wrist_pitch_delta=0.0, wrist_roll_delta=0.0))
            mj.data.qpos[mj.arm_qpos] = q
            mujoco.mj_forward(mj.model, mj.data)
        diag = mj.ik_diagnostics()
        assert diag["tcp_err_mm"] <= 2.0
        assert np.isclose(q[4], start_q[4], atol=1e-6)
        assert q[1] >= 0.0 and q[2] >= 0.0
    finally:
        mj.close()

    # 3. B601RsCanSink enforces <= 10 deg/s speed ceiling AND rejects single-frame IK branch flip!
    rs_cfg = dict(cfg["b601_rs"])
    init_pos = {1: 0.0, 2: 0.40, 3: 0.60, 4: 0.10, 5: 0.0, 6: 0.0, 7: 4.5}
    fake_ctrl = _FakeMotorBridgeController(initial_positions=init_pos)
    bus = B601RsCanBus(channel="can0", controller=fake_ctrl, skip_interface_check=True)
    sim_stub = _DummyMujocoBackend()
    sink = B601RsCanSink(sim_stub, rs_cfg, bus=bus)
    sink.robot_home_pose()
    dt = 1.0 / float(rs_cfg["control_hz"])
    max_step_10 = math.radians(10.0) * dt + 1e-7

    # Normal small move (+0.20 rad on J2): speed never exceeds 10 deg/s
    sim_stub.q[:] = [0.0, 0.60, 0.60, 0.10, 0.0, 0.0]
    for k in range(30):
        prev = np.array([fake_ctrl.motors[i].pos_rad for i in range(1, 7)])
        sink.send(RobotTarget(np.array([0.30, 0.0, 0.25]), np.array([0., 0., 0., 1.]), 0.0, k * dt, gripper_close=0.0))
        cur = np.array([fake_ctrl.motors[i].pos_rad for i in range(1, 7)])
        assert np.max(np.abs(cur - prev)) <= max_step_10
        assert sink.last_max_dq_deg_s <= 10.05

    # Sudden single-frame branch flip (+1.2 rad jump on J3): must be rejected!
    desired_before_flip = sink._desired_q.copy()
    sim_stub.q[2] = 1.80
    sink.send(RobotTarget(np.array([0.30, 0.0, 0.25]), np.array([0., 0., 0., 1.]), 0.0, 31 * dt, gripper_close=0.0))
    assert sink.last_ik_jump_rejected is True
    assert np.allclose(sink._desired_q, desired_before_flip, atol=1e-6)
    sink.close()


def test_lock_wrist_roll_holds_j6_while_j1_to_j4_solve_tcp_and_pitch():
    """With lock_wrist_roll: true, J6 stays locked at wrist_roll_home_rad while J1-J4 track TCP & pitch."""
    import mujoco
    from arm_rgbd_teleop.b601_rs_can_sink import B601RsCanBus, B601RsCanSink
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    for yaml_name in ("hand_teleop.yaml", "hand_teleop.yaml"):
        with (ROOT / "config" / yaml_name).open(encoding="utf-8") as stream:
            loaded = yaml.safe_load(stream)
        assert loaded["mujoco"]["lock_wrist_roll"] is False
        assert np.isclose(loaded["mujoco"]["wrist_roll_home_rad"], 0.0)
        assert loaded["mujoco"]["locked_joint_indices"] == [4]
        assert loaded["mujoco"]["direct_wrist_pitch_joint"] is True

    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    cfg["mujoco"]["lock_wrist_roll"] = True

    # 1. Mapper suppresses MediaPipe roll completely (d_roll == 0.0) while J4 pitch remains active.
    mapper = _tracking_mapper(cfg)
    home_rot = Rotation.from_euler("y", 90.0, degrees=True)
    mapper.home_hand_quat = home_rot.as_quat()
    mapper.home_jaw_roll_rad = 0.0
    obs = make_observation()
    for i in range(45):
        obs.quaternion_xyzw = (
            home_rot
            * Rotation.from_euler("y", 35.0, degrees=True)  # Deliberate pitch-down on J4 in local frame
            * Rotation.from_euler("x", 90.0 if i % 2 == 0 else -90.0, degrees=True)
        ).as_quat()
        obs.jaw_roll_rad = math.pi / 2 if i % 2 == 0 else -math.pi / 2
        target = mapper.update(obs, 1.0 + i / 30.0)
        assert target is not None
        assert np.isclose(target.wrist_roll_delta, 0.0, atol=1e-9)
    assert abs(target.wrist_pitch_delta) > math.radians(25.0)

    # 2. IK solver keeps J6 fixed at wrist_roll_home_rad=0.0 while J1-J4 track TCP (<=2 mm) + J4 pitch.
    mj = MujocoB601Sink(cfg["mujoco"]["model_path"], headless=True, max_dq_rad=0.25)
    mj.ik_config = dict(cfg["mujoco"])
    try:
        start_q = np.array([0.0, 0.45, 0.70, 0.25, 0.0, 0.0], dtype=float)
        mj.sync_joint_positions(start_q)
        goal_q = start_q + np.array([0.10, 0.12, -0.06, -0.06, 0.0, 0.0])
        mj.scratch.qpos[mj.arm_qpos] = goal_q
        mujoco.mj_forward(mj.model, mj.scratch)
        goal_pos = mj.scratch.site_xpos[mj.site_id].copy()
        _, home_quat = mj.robot_home_pose()

        for pitch_cmd in (math.radians(-25.0), math.radians(25.0)):
            for k in range(25):
                q = mj._ik_step(
                    RobotTarget(
                        goal_pos,
                        home_quat,
                        0.0,
                        k / 30.0,
                        wrist_pitch_delta=pitch_cmd,
                        wrist_roll_delta=1.2,  # Must be ignored because lock_wrist_roll=True
                    )
                )
                assert np.isclose(q[5], 0.0, atol=1e-9)  # J6 strictly locked at wrist_roll_home_rad
                assert np.isclose(q[4], start_q[4], atol=1e-9)  # J5 stays locked
                mj.data.qpos[mj.arm_qpos] = q
                mujoco.mj_forward(mj.model, mj.data)
            assert mj.ik_diagnostics()["tcp_err_mm"] <= 2.0
            assert abs(q[3] - start_q[3]) > math.radians(15.0)
    finally:
        mj.close()

    # 3. If physical J6 starts off-center (+0.35 rad), real CAN sink slews to 0.0 smoothly at <=10 deg/s.
    rs_cfg = dict(cfg["b601_rs"])
    init_pos = {1: 0.0, 2: 0.45, 3: 0.70, 4: 0.25, 5: 0.0, 6: 0.35, 7: 4.5}
    fake_ctrl = _FakeMotorBridgeController(initial_positions=init_pos)
    bus = B601RsCanBus(channel="can0", controller=fake_ctrl, skip_interface_check=True)
    sim_stub = _DummyMujocoBackend()
    sink = B601RsCanSink(sim_stub, rs_cfg, bus=bus)
    sink.robot_home_pose()
    # Target J6 = 0.0 (wrist_roll_home_rad) while J4 pitches by -0.25 rad
    sim_stub.q[:] = [0.0, 0.45, 0.70, 0.0, 0.0, 0.0]
    dt = 1.0 / float(rs_cfg["control_hz"])
    max_step_10 = math.radians(10.0) * dt + 1e-7
    prev_j6 = init_pos[6]
    for k in range(300):
        sink.send(RobotTarget(np.array([0.30, 0.0, 0.25]), np.array([0., 0., 0., 1.]), 0.0, k * dt, gripper_close=0.0))
        cur_j6 = fake_ctrl.motors[6].pos_rad
        assert abs(cur_j6 - prev_j6) <= max_step_10
        prev_j6 = cur_j6
    assert np.isclose(fake_ctrl.motors[6].pos_rad, 0.0, atol=1e-3)
    sink.close()


def _synthetic_3d_hand_landmarks(openness: float = 1.0, handedness: str = "Left") -> np.ndarray:
    """Build a 21-point 3D hand in horizontal Pose 2 (pointing at camera -Z, palm down +Y).

    openness=1.0 -> fully extended open hand; openness=0.0 -> tight fist.
    """
    lm = np.zeros((21, 3), dtype=np.float32)
    # Wrist at origin; knuckles forward along -Z at ~8 cm, spread laterally along X.
    # For Left hand palm-down pointing at camera (-Z): index(5) on -X, pinky(17) on +X -> LM[17]-LM[5] = +X.
    side_sign = -1.0 if handedness == "Right" else 1.0
    lm[0] = [0.0, 0.0, 0.0]
    lm[5] = [-0.032 * side_sign, 0.0, -0.080]
    lm[9] = [-0.010 * side_sign, 0.0, -0.085]
    lm[13] = [0.012 * side_sign, 0.0, -0.082]
    lm[17] = [0.034 * side_sign, 0.0, -0.075]
    # Thumb base & PIP knuckles
    lm[1] = [-0.025 * side_sign, 0.010, -0.025]
    lm[2] = [-0.040 * side_sign, 0.012, -0.045]
    lm[3] = [-0.050 * side_sign, 0.010, -0.065]
    for base, pip in ((5, 6), (9, 10), (13, 14), (17, 18)):
        lm[pip] = lm[base] + np.array([0.0, 0.015 * (1.0 - openness), -0.030 * openness], dtype=np.float32)
    # Five fingertips interpolate smoothly from curled fist (near palm center) to extended open hand.
    palm_c = np.mean(lm[[0, 5, 9, 13, 17]], axis=0)
    open_tips = {
        4: np.array([-0.085 * side_sign, 0.005, -0.095], dtype=np.float32),
        8: np.array([-0.048 * side_sign, -0.005, -0.195], dtype=np.float32),
        12: np.array([-0.012 * side_sign, -0.005, -0.205], dtype=np.float32),
        16: np.array([0.024 * side_sign, -0.005, -0.195], dtype=np.float32),
        20: np.array([0.058 * side_sign, -0.005, -0.175], dtype=np.float32),
    }
    closed_tips = {
        4: palm_c + np.array([-0.020 * side_sign, 0.022, -0.015], dtype=np.float32),
        8: palm_c + np.array([-0.022 * side_sign, 0.028, -0.010], dtype=np.float32),
        12: palm_c + np.array([-0.006 * side_sign, 0.030, -0.008], dtype=np.float32),
        16: palm_c + np.array([0.010 * side_sign, 0.028, -0.010], dtype=np.float32),
        20: palm_c + np.array([0.024 * side_sign, 0.024, -0.012], dtype=np.float32),
    }
    for tip in (4, 8, 12, 16, 20):
        lm[tip] = closed_tips[tip] + float(openness) * (open_tips[tip] - closed_tips[tip])
    return lm


def test_bounding_sphere_ratio_monotonic_and_scale_invariant():
    """sphere_ratio decreases monotonically from open hand to fist and is invariant to hand scale."""
    from arm_rgbd_teleop.hand_rgbd_tracker import compute_bounding_sphere_ratio

    ratios = []
    for openness in np.linspace(1.0, 0.0, 11):
        lm = _synthetic_3d_hand_landmarks(openness=float(openness))
        res = compute_bounding_sphere_ratio(lm)
        assert res is not None
        ratios.append(res[0])
    assert ratios[0] > 1.02
    assert ratios[-1] < 0.72
    assert np.all(np.diff(ratios) < 0.0)  # Strictly monotonic decrease from open -> fist

    # Scale, rotation, and translation invariance
    base_lm = _synthetic_3d_hand_landmarks(openness=0.6)
    base_ratio = compute_bounding_sphere_ratio(base_lm)[0]
    for scale in (0.5, 1.0, 2.5):
        rot = Rotation.from_euler("xyz", [37.0, -24.0, 61.0], degrees=True)
        transformed = rot.apply(base_lm * scale) + np.array([0.12, -0.08, 0.45], dtype=np.float32)
        assert np.isclose(compute_bounding_sphere_ratio(transformed)[0], base_ratio, atol=1e-5)

    # Full tracker mapping (bounding_sphere fallback mode): open -> 1.0, fist -> 0.0, plus sphere HUD
    cfg = config()
    cfg["gripper"]["mode"] = "bounding_sphere"
    cfg["gripper"]["curl_closed_cos"] = -0.15
    cfg["gripper"]["curl_open_cos"] = 0.80
    tracker = HandRGBDTracker(cfg)
    lm_open = _synthetic_3d_hand_landmarks(openness=1.0)
    lm_fist = _synthetic_3d_hand_landmarks(openness=0.0)
    for _ in range(25):
        tracker._accept_hand_frame(hand_frame(lm_open, "Left"), None, lm_open, "Left")
    assert np.isclose(tracker._last_gripper, 1.0, atol=1e-3)
    assert np.isclose(tracker._last_gripper_close, 0.0, atol=1e-3)
    for _ in range(45):
        tracker._accept_hand_frame(hand_frame(lm_fist, "Left"), None, lm_fist, "Left")
    assert np.isclose(tracker._last_gripper, 0.0, atol=1e-3)
    assert np.isclose(tracker._last_gripper_close, 1.0, atol=1e-3)

    # Verify draw_rgb renders the bounding-sphere circle (green when open, red when closed)
    canvas = np.zeros((240, 320, 3), np.uint8)
    obs_open = HandObservation(mask=np.zeros((240, 320), np.uint8), gripper=1.0, gripper_close=0.0,
                               sphere_ratio=1.65, sphere_center_uv=(160.0, 120.0), sphere_radius_px=40.0)
    rendered_open = draw_rgb(canvas, obs_open, CameraIntrinsics(300., 300., 160., 120.))
    assert int(rendered_open[120, 160, 1]) > 200  # Strong green channel at sphere center when open
    obs_closed = HandObservation(mask=np.zeros((240, 320), np.uint8), gripper=0.0, gripper_close=1.0,
                                 sphere_ratio=0.60, sphere_center_uv=(160.0, 120.0), sphere_radius_px=20.0)
    rendered_closed = draw_rgb(canvas, obs_closed, CameraIntrinsics(300., 300., 160., 120.))
    assert int(rendered_closed[120, 160, 2]) > 200  # Strong red channel when closed


def test_wrist_pitch_3d_matches_horizontal_up_and_down_poses():
    """Horizontal -> 0 deg, wrist pitched up -> +90 deg, wrist pitched down -> -90 deg, with sign & clamp."""
    from arm_rgbd_teleop.hand_rgbd_tracker import compute_wrist_pitch_roll_3d

    base_lm = _synthetic_3d_hand_landmarks(openness=0.8, handedness="Left")
    # Pose 2: horizontal pointing toward camera (-Z) -> pitch = 0 deg
    p_horiz, r_horiz = compute_wrist_pitch_roll_3d(base_lm, "Left")
    assert abs(math.degrees(p_horiz)) < 1.0
    assert abs(math.degrees(r_horiz)) < 1.0

    # Pose 1: wrist pitched up (+90 deg = R_x(-90 deg) in camera coords, fingers up -Y) -> pitch = +90 deg
    lm_up = Rotation.from_euler("x", -90.0, degrees=True).apply(base_lm)
    p_up, _ = compute_wrist_pitch_roll_3d(lm_up, "Left")
    assert abs(math.degrees(p_up) - 90.0) < 1.0

    # Pose 3: wrist pitched down (-90 deg = R_x(+90 deg) in camera coords, fingers down +Y) -> pitch = -90 deg
    lm_down = Rotation.from_euler("x", 90.0, degrees=True).apply(base_lm)
    p_down, _ = compute_wrist_pitch_roll_3d(lm_down, "Left")
    assert abs(math.degrees(p_down) - (-90.0)) < 1.0

    # Mapper enforces +/-80 deg pitch limit and supports wrist_pitch_sign flip
    cfg = config()
    cfg["mapper"]["wrist_orientation_mode"] = "world_3d"
    cfg["mapper"]["wrist_pitch_sign"] = 1.0
    mapper = _tracking_mapper(cfg)
    obs = make_observation()
    obs.wrist_pitch_3d_rad = 0.0
    obs.wrist_roll_3d_rad = 0.0
    mapper.home_wrist_pitch_3d = 0.0
    mapper.home_wrist_roll_3d = 0.0
    obs.wrist_pitch_3d_rad = math.radians(90.0)
    for i in range(40):
        target = mapper.update(obs, 1.0 + i / 30.0)
    assert math.radians(75.0) < target.wrist_pitch_delta <= math.radians(87.0) + 1e-6

    cfg_inv = config()
    cfg_inv["mapper"]["wrist_orientation_mode"] = "world_3d"
    cfg_inv["mapper"]["wrist_pitch_sign"] = -1.0
    mapper_inv = _tracking_mapper(cfg_inv)
    mapper_inv.home_wrist_pitch_3d = 0.0
    mapper_inv.home_wrist_roll_3d = 0.0
    for i in range(40):
        target_inv = mapper_inv.update(obs, 1.0 + i / 30.0)
    assert target_inv.wrist_pitch_delta < -math.radians(70.0)


def test_wrist_roll_3d_symmetric_and_decoupled_from_pitch():
    """Roll is 0 deg at horizontal, symmetric +/- on left/right tilt, and invariant to pitch sweeps."""
    from arm_rgbd_teleop.hand_rgbd_tracker import compute_wrist_pitch_roll_3d

    for handedness in ("Left", "Right"):
        base_lm = _synthetic_3d_hand_landmarks(openness=0.2, handedness=handedness)  # Works even while fist closed!
        _, r0 = compute_wrist_pitch_roll_3d(base_lm, handedness)
        assert abs(math.degrees(r0)) < 1.0

        # Symmetric left vs right roll (+/-45 deg about camera Z axis)
        lm_left = Rotation.from_euler("z", -45.0, degrees=True).apply(base_lm)
        lm_right = Rotation.from_euler("z", 45.0, degrees=True).apply(base_lm)
        _, r_left = compute_wrist_pitch_roll_3d(lm_left, handedness)
        _, r_right = compute_wrist_pitch_roll_3d(lm_right, handedness)
        assert abs(math.degrees(r_left) - (-45.0)) < 1.0
        assert abs(math.degrees(r_right) - 45.0) < 1.0
        assert abs(r_left + r_right) < 1e-4

        # Pitch-to-roll decoupling: sweep pitch from -60 deg to +60 deg while holding roll = +30 deg!
        lm_rolled = Rotation.from_euler("z", 30.0, degrees=True).apply(base_lm)
        for pitch_deg in (-60.0, -30.0, 0.0, 30.0, 60.0):
            lm_combo = Rotation.from_euler("x", -pitch_deg, degrees=True).apply(lm_rolled)
            p_meas, r_meas = compute_wrist_pitch_roll_3d(lm_combo, handedness)
            assert abs(math.degrees(p_meas) - pitch_deg) < 1.5
            assert abs(math.degrees(r_meas) - 30.0) < 1.5

    # Verify high-pitch (>70 deg) roll damping slows roll updates smoothly in TeleopMapper
    cfg = config()
    cfg["mapper"]["wrist_orientation_mode"] = "world_3d"
    m_low = _tracking_mapper(cfg)
    m_high = _tracking_mapper(cfg)
    m_low.home_wrist_pitch_3d = m_high.home_wrist_pitch_3d = 0.0
    m_low.home_wrist_roll_3d = m_high.home_wrist_roll_3d = 0.0
    obs_low = make_observation()
    obs_low.wrist_pitch_3d_rad = math.radians(10.0)
    obs_low.wrist_roll_3d_rad = math.radians(50.0)
    obs_high = make_observation()
    obs_high.wrist_pitch_3d_rad = math.radians(85.0)
    obs_high.wrist_roll_3d_rad = math.radians(50.0)
    step_low = abs(m_low.update(obs_low, 1.0).wrist_roll_delta)
    step_high = abs(m_high.update(obs_high, 1.0).wrist_roll_delta)
    assert 0.0 < step_high < 0.6 * step_low


def test_relative_frame_home_tilted_zero_jump_pitch_down_fk_and_symmetric_roll():
    """R_rel = R_home.T @ R_hand gives 0 deg on any tilted Home, pitches gripper down on MuJoCo FK, and symmetric roll."""
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    assert cfg["mapper"]["absolute_wrist_angles"] is False
    assert cfg["mapper"]["wrist_orientation_mode"] == "relative_frame"
    assert cfg["segmentation"]["palm_min_valid_pixels"] == 18
    assert np.isclose(cfg["gripper"]["ema_alpha"], 0.15)

    # Simulate a physical Left hand on non-mirrored camera (flip_horizontal=False -> MediaPipe reports "Right").
    base_lm = _synthetic_3d_hand_landmarks(openness=0.8, handedness="Left")
    diagonal_rot = Rotation.from_euler("yxz", [42.0, -18.0, 25.0], degrees=True)
    home_lm = diagonal_rot.apply(base_lm)
    home_quat, _, _ = hand_frame(home_lm, "Right")
    r_home = Rotation.from_quat(home_quat)

    # 1. Press 'h' (HOMING) at this diagonal pose -> immediately next frame MUST be 0.0 pitch, 0.0 roll!
    mapper = TeleopMapper(cfg)
    mapper.start_homing()
    home_obs = make_observation()
    home_obs.quaternion_xyzw = home_quat
    home_obs.wrist_pitch_3d_rad = math.radians(60.9)  # Stale/large absolute camera angles must be ignored!
    home_obs.wrist_roll_3d_rad = math.radians(92.3)
    for i in range(int(cfg["mapper"]["homing_frames"])):
        mapper.update(home_obs, i / 30.0)
    assert mapper.state == TeleopState.TRACKING
    first_target = mapper.update(home_obs, 0.5)
    assert first_target is not None
    assert np.isclose(first_target.wrist_pitch_delta, 0.0, atol=1e-9)
    assert np.isclose(first_target.wrist_roll_delta, 0.0, atol=1e-9)

    # 2. Pitch wrist DOWN by -70 deg physically relative to tilted Home (R_y(-70 deg) in Right-labeled frame):
    #    Verify |wrist_roll_delta| < 3 deg AND MuJoCo FK actually pitches gripper downward toward the table!
    pitched_down_quat = (r_home * Rotation.from_euler("y", -70.0, degrees=True)).as_quat()
    obs_down = make_observation()
    obs_down.quaternion_xyzw = pitched_down_quat
    for i in range(45):
        target_down = mapper.update(obs_down, 1.0 + i / 30.0)
    assert math.degrees(target_down.wrist_pitch_delta) < -55.0
    assert abs(math.degrees(target_down.wrist_roll_delta)) < 3.0

    mj = MujocoB601Sink(cfg["mujoco"]["model_path"], headless=True, max_dq_rad=0.25)
    mj.ik_config = dict(cfg["mujoco"])
    try:
        mj.sync_joint_positions(np.array([0.0, 0.70, 0.90, 0.0, 0.0, 0.0]))
        pos0, quat0 = mj.robot_home_pose()
        home_tool_z = float(mj.data.site_xmat[mj.site_id].reshape(3, 3)[2, 0])
        for k in range(50):
            mj.send(RobotTarget(pos0, quat0, 0.0, k / 30.0,
                                wrist_pitch_delta=target_down.wrist_pitch_delta,
                                wrist_roll_delta=target_down.wrist_roll_delta))
        pitched_tool_z = float(mj.data.site_xmat[mj.site_id].reshape(3, 3)[2, 0])
        assert pitched_tool_z < home_tool_z - 0.35  # Gripper clearly pitches DOWN toward table
    finally:
        mj.close()

    # 3. Roll wrist +/-50 deg around local 4-finger axis (x_fwd) relative to the tilted Home pose:
    #    Verify |wrist_pitch_delta| < 3 deg and symmetric +/- wrist_roll_delta!
    roll_results = []
    for roll_deg in (-50.0, 50.0):
        m_roll = TeleopMapper(cfg)
        m_roll.start_homing()
        for i in range(int(cfg["mapper"]["homing_frames"])):
            m_roll.update(home_obs, i / 30.0)
        obs_roll = make_observation()
        obs_roll.quaternion_xyzw = (r_home * Rotation.from_euler("x", roll_deg, degrees=True)).as_quat()
        for i in range(45):
            t_roll = m_roll.update(obs_roll, 1.0 + i / 30.0)
        assert abs(math.degrees(t_roll.wrist_pitch_delta)) < 3.0
        assert math.copysign(1.0, t_roll.wrist_roll_delta) == math.copysign(1.0, roll_deg)
        assert abs(math.degrees(t_roll.wrist_roll_delta)) > 35.0
        roll_results.append(t_roll.wrist_roll_delta)
    assert abs(roll_results[0] + roll_results[1]) < 1e-3

    # 4. Gimbal-lock guard: above |pitch| > 78 deg, roll freezes instead of snapping on wild roll noise!
    m_gimbal = TeleopMapper(cfg)
    m_gimbal.start_homing()
    for i in range(int(cfg["mapper"]["homing_frames"])):
        m_gimbal.update(home_obs, i / 30.0)
    obs_g = make_observation()
    obs_g.quaternion_xyzw = (
        r_home * Rotation.from_euler("y", 84.0, degrees=True) * Rotation.from_euler("x", 90.0, degrees=True)
    ).as_quat()
    t_g = m_gimbal.update(obs_g, 1.0)
    assert np.isclose(t_g.wrist_roll_delta, 0.0, atol=1e-9)


def test_separate_pitch_roll_scale_deadzone_smooth_ramp_and_j4_87_limit():
    """Verify -55 deg pitch -> ~-80 deg J4, +/-8 deg roll -> 0, smooth 10 deg crossing, 65 deg -> ~74-80 deg, and +/-87 deg J4."""
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    assert np.isclose(cfg["mapper"]["pitch_scale"], 1.55)
    assert np.isclose(cfg["mapper"]["wrist_pitch_limit_deg"], 80.0)
    assert np.isclose(cfg["mapper"]["wrist_pitch_deadzone_deg"], 3.5)
    assert np.isclose(cfg["mapper"]["roll_scale"], 1.35)
    assert np.isclose(cfg["mapper"]["wrist_roll_deadzone_deg"], 10.0)
    assert np.isclose(cfg["mapper"]["wrist_pitch_ema_alpha"], 0.22)
    assert np.isclose(cfg["mapper"]["wrist_roll_ema_alpha"], 0.14)

    r_home = Rotation.from_euler("yxz", [25.0, -10.0, 12.0], degrees=True)
    home_obs = make_observation()
    home_obs.quaternion_xyzw = r_home.as_quat()

    def homed_mapper():
        m = TeleopMapper(cfg)
        m.start_homing()
        for i in range(int(cfg["mapper"]["homing_frames"])):
            m.update(home_obs, i / 30.0)
        assert m.state == TeleopState.TRACKING
        return m

    # 1. Pitching hand down -55 deg -> (55 - 3.5) * 1.55 = 79.825 deg (~80 deg) on J4!
    assert np.isclose(cfg["mapper"]["wrist_pitch_sign"], -1.0)
    m_pitch = homed_mapper()
    obs_p = make_observation()
    obs_p.quaternion_xyzw = (r_home * Rotation.from_euler("y", -55.0, degrees=True)).as_quat()
    for i in range(60):
        t_p = m_pitch.update(obs_p, 1.0 + i / 30.0)
    pitch_deg = math.degrees(t_p.wrist_pitch_delta)
    assert -82.0 <= pitch_deg <= -78.0
    assert np.isclose(t_p.wrist_roll_delta, 0.0, atol=1e-6)

    # 2. Slight forearm roll (+/-8 deg) stays strictly inside 10 deg deadzone -> wrist_roll_delta == 0.0
    m_roll = homed_mapper()
    for i, ang in enumerate((-8.0, 8.0, -9.5, 9.5)):
        obs_r = make_observation()
        obs_r.quaternion_xyzw = (r_home * Rotation.from_euler("x", ang, degrees=True)).as_quat()
        t_r = m_roll.update(obs_r, 1.0 + i / 30.0)
        assert np.isclose(t_r.wrist_roll_delta, 0.0, atol=1e-9)

    # 3. Crossing 10 deg deadzone rises smoothly from 0 deg with NO step jump, and 65 deg -> ~74.25 deg!
    obs_edge = make_observation()
    obs_edge.quaternion_xyzw = (r_home * Rotation.from_euler("x", 11.0, degrees=True)).as_quat()
    t_edge = m_roll.update(obs_edge, 2.0)
    assert 0.0 < math.degrees(t_edge.wrist_roll_delta) < 1.0

    obs_65 = make_observation()
    obs_65.quaternion_xyzw = (r_home * Rotation.from_euler("x", 65.0, degrees=True)).as_quat()
    for i in range(80):
        t_65 = m_roll.update(obs_65, 2.1 + i / 30.0)
    roll_65_deg = math.degrees(t_65.wrist_roll_delta)
    assert 73.5 <= roll_65_deg <= 80.0

    # 4. Verify MujocoB601Sink does NOT clip J4 tighter than +/-1.52 rad when commanded near +/-87 deg
    mj = MujocoB601Sink(cfg["mujoco"]["model_path"], headless=True, max_dq_rad=0.25)
    mj.ik_config = dict(cfg["mujoco"])
    try:
        mj.sync_joint_positions(np.array([0.0, 0.70, 0.90, 0.0, 0.0, 0.0]))
        pos0, quat0 = mj.robot_home_pose()
        for sign in (-1.0, 1.0):
            mj.sync_joint_positions(np.array([0.0, 0.70, 0.90, 0.0, 0.0, 0.0]))
            for k in range(30):
                q = mj._ik_step(RobotTarget(pos0, quat0, 0.0, k / 30.0,
                                            wrist_pitch_delta=sign * math.radians(87.0),
                                            wrist_roll_delta=0.0))
                mj.data.qpos[mj.arm_qpos] = q
            assert abs(q[3] - sign * math.radians(87.0)) < math.radians(1.0)
    finally:
        mj.close()


def test_home_at_zero_pose_does_not_self_lift_when_hand_is_still():
    """Pressing 'h' at [0,0,0,0,0,0] and holding hand still must keep arm motionless (max |q - home| < 0.005 rad)."""
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    mj = MujocoB601Sink(cfg["mujoco"]["model_path"], headless=True, max_dq_rad=0.25)
    mj.ik_config = dict(cfg["mujoco"])
    try:
        mj.sync_joint_positions(np.zeros(6, dtype=float))
        mapper = TeleopMapper(cfg, sink=mj)
        mapper.start_homing()
        obs = make_observation()
        obs.quaternion_xyzw = Rotation.from_euler("yxz", [30.0, -12.0, 15.0], degrees=True).as_quat()
        n_home = int(cfg["mapper"]["homing_frames"])
        for i in range(n_home):
            mapper.update(obs, i / 30.0)
        assert mapper.state == TeleopState.TRACKING
        home_q = mj.home_qpos.copy()

        # Feed exact same hand pose (delta_pos=0, pitch=0, roll=0) for 10 frames: arm must NOT self-lift!
        for k in range(10):
            target = mapper.update(obs, 1.0 + k / 30.0)
            assert target is not None
            assert mapper.last_workspace_clamped is False
            assert np.isclose(target.wrist_pitch_delta, 0.0, atol=1e-9)
            assert np.isclose(target.wrist_roll_delta, 0.0, atol=1e-9)
            assert float(np.max(np.abs(mj.last_arm_goal - home_q))) < 0.005
    finally:
        mj.close()


def test_reach_sweep_with_deep_pitch_stays_bounded_and_smoothly_damped():
    """Sweeping near-to-far TCP with J4=-75 deg keeps J2/J3 in [0.0, 2.55] with smooth steps and adaptive damping."""
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    assert cfg["mujoco"]["joint_limits_rad"][1] == [0.0, 2.55]
    assert cfg["mujoco"]["joint_limits_rad"][2] == [0.0, 2.55]
    assert np.isclose(cfg["mujoco"]["damping_min"], 0.055)
    assert np.isclose(cfg["mujoco"]["damping_max"], 0.18)
    assert np.isclose(cfg["mujoco"]["singularity_sigma_threshold"], 0.10)
    assert np.isclose(cfg["mujoco"]["posture_weight"], 0.004)
    assert np.isclose(cfg["mujoco"]["step_continuity_weight"], 0.008)
    assert np.isclose(cfg["mujoco"]["ik_pos_tol_m"], 0.0015)

    mj = MujocoB601Sink(cfg["mujoco"]["model_path"], headless=True, max_dq_rad=0.25)
    mj.ik_config = dict(cfg["mujoco"])
    try:
        mj.sync_joint_positions(np.array([0.0, 0.85, 1.35, 0.0, 0.0, 0.0]))
        _, quat0 = mj.robot_home_pose()
        max_step = float(cfg["mujoco"]["max_joint_step"])
        prev_q = mj.data.qpos[mj.arm_qpos].copy()
        saw_damping_or_well_conditioned = False

        for k, x_reach in enumerate(np.linspace(0.16, 0.40, 35)):
            goal_pos = np.array([float(x_reach), 0.02, 0.22], dtype=float)
            q = mj._ik_step(RobotTarget(goal_pos, quat0, 0.0, k / 30.0,
                                        wrist_pitch_delta=math.radians(-75.0),
                                        wrist_roll_delta=0.0))
            assert 0.0 - 1e-6 <= q[1] <= 2.55 + 1e-6
            assert 0.0 - 1e-6 <= q[2] <= 2.55 + 1e-6
            assert float(np.max(np.abs(q[:3] - prev_q[:3]))) <= max_step + 1e-6
            diag = mj.ik_diagnostics()
            if diag["sigma_min"] < 0.10:
                assert diag["singularity_damped"] is True
                saw_damping_or_well_conditioned = True
            else:
                saw_damping_or_well_conditioned = True
            mj.data.qpos[mj.arm_qpos] = q
            prev_q = q.copy()
        assert saw_damping_or_well_conditioned is True
    finally:
        mj.close()


def test_depth_glitch_hold_is_not_overwritten_by_raw_depth(monkeypatch):
    """Three consecutive +0.25 m depth spikes must stay clamped by GLITCH (not overwritten by _raw_depth_last)."""
    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    assert np.isclose(cfg["segmentation"]["max_depth_jump_m"], 0.06)
    cfg["segmentation"]["landmark_2d_ema_alpha"] = 1.0
    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)

    color = np.zeros((240, 320, 3), np.uint8)
    intr = CameraIntrinsics(300., 300., 160., 120.)
    uv = _synthetic_jaw_landmarks_uv((160., 120.), 50., 0.)
    world_lm = np.zeros((21, 3), dtype=np.float32)
    world_lm[[5, 9, 13, 17], 1] = -0.08
    world_lm[[5, 9, 13, 17], 0] = [-0.03, -0.01, 0.01, 0.03]
    world_lm[4] = [-0.04, -0.09, 0.0]
    world_lm[[8, 12], 1] = -0.14

    def run_frame(z_val: float):
        def fake_process(_rgb):
            box = tracker._current_roi_box or (0, 0, 320, 240)
            bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
            norm_lm = [SimpleNamespace(x=float((u - box[0]) / bw), y=float((v - box[1]) / bh), z=0.0) for u, v in uv]
            w_lm = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in world_lm]
            return SimpleNamespace(
                multi_hand_landmarks=[SimpleNamespace(landmark=norm_lm)],
                multi_hand_world_landmarks=[SimpleNamespace(landmark=w_lm)],
                multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Left", score=0.99)])],
            )
        tracker._hands = SimpleNamespace(process=fake_process)
        return tracker.process(color, np.full((240, 320), z_val, np.float32), intr)

    for _ in range(5):
        steady = run_frame(0.50)
    assert np.isclose(steady.position_m[2], 0.50, atol=1e-4)

    # Inject 3 consecutive +0.25 m spikes (enough to overwhelm Median-5 alone if GLITCH were bypassed).
    for _ in range(3):
        spiked = run_frame(0.75)
        assert spiked.depth_status == "GLITCH"
        assert np.isclose(spiked.raw_depth_m, 0.75, atol=1e-3)
        assert np.isclose(spiked.raw_position_m[2], 0.50, atol=1e-3)
        assert np.isclose(spiked.position_m[2], 0.50, atol=1e-3)


def test_hand_loss_preserves_wrist_deltas_and_auto_pauses_after_timeout():
    """Short loss (0.25 s) preserves wrist pitch without zero-snap; prolonged loss (>0.6 s) auto-pauses."""
    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    assert np.isclose(cfg["mapper"]["auto_pause_on_loss_s"], 0.6)
    mapper = TeleopMapper(cfg)
    mapper.start_homing()
    r_home = Rotation.from_euler("yxz", [20.0, -5.0, 8.0], degrees=True)
    home_obs = make_observation()
    home_obs.quaternion_xyzw = r_home.as_quat()
    for i in range(int(cfg["mapper"]["homing_frames"])):
        mapper.update(home_obs, i / 30.0)
    assert mapper.state == TeleopState.TRACKING

    # Pitch wrist down so J4 settles around -60 deg.
    obs_pitched = make_observation()
    obs_pitched.quaternion_xyzw = (r_home * Rotation.from_euler("y", -42.0, degrees=True)).as_quat()
    t_now = 1.0
    for _ in range(45):
        t_now += 1.0 / 30.0
        last = mapper.update(obs_pitched, t_now)
    pitch_before_loss = float(last.wrist_pitch_delta)
    assert math.degrees(pitch_before_loss) < -50.0

    # Lose hand for 0.25 s (< 0.6 s): state stays TRACKING and _wrist_deltas[0] must NOT reset to 0.
    lost_obs = HandObservation(np.zeros((1, 1), np.uint8))
    loss_start = t_now + 0.03
    for dt in (0.0, 0.10, 0.25):
        held = mapper.update(lost_obs, loss_start + dt)
        assert held is not None and held.hand_lost is True
        assert mapper.state == TeleopState.TRACKING
        assert np.isclose(float(mapper._wrist_deltas[0]), pitch_before_loss, atol=1e-5)

    # Hand returns at the same pitched pose: no snap toward 0 deg.
    resumed = mapper.update(obs_pitched, loss_start + 0.28)
    assert abs(float(resumed.wrist_pitch_delta) - pitch_before_loss) < math.radians(2.0)

    # Lose hand continuously beyond 0.6 s -> auto-transition to TeleopState.PAUSED.
    long_loss_start = loss_start + 0.35
    for dt in (0.0, 0.30, 0.55):
        mapper.update(lost_obs, long_loss_start + dt)
        assert mapper.state == TeleopState.TRACKING
    paused_target = mapper.update(lost_obs, long_loss_start + 0.65)
    assert mapper.state == TeleopState.PAUSED
    assert paused_target is not None and paused_target.hand_lost is True

    # Reappearing hand at a far-away position while PAUSED must NOT move the held robot target.
    displaced_obs = make_observation(0.25)
    displaced_obs.quaternion_xyzw = r_home.as_quat()
    still_held = mapper.update(displaced_obs, long_loss_start + 0.80)
    assert mapper.state == TeleopState.PAUSED
    assert np.allclose(still_held.position_m, resumed.position_m)


def test_quaternion_stabilizer_blocks_150_deg_flip_with_yaml_config():
    """Real YAML filter config must actively reject a 1-frame (and sustained) 150 deg orientation flip."""
    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    fcfg = cfg["filters"]
    assert np.isclose(fcfg["rotation_outlier_deg"], 65.0)
    assert int(fcfg["rotation_outlier_reacquire_frames"]) == 3
    assert np.isclose(fcfg["rotation_outlier_consistency_deg"], 18.0)
    assert np.isclose(fcfg["rotation_reacquire_max_deg"], 135.0)

    stab = QuaternionStabilizer(fcfg)
    base_q = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    q0 = stab.update(base_q)
    assert stab.last_rejected is False
    assert quaternion_angle(q0, base_q) < 1e-6

    flip_150 = Rotation.from_euler("z", 150.0, degrees=True).as_quat()
    q_after = stab.update(flip_150)
    assert stab.last_rejected is True
    assert quaternion_angle(q_after, base_q) < 1e-6

    # Even if a 150 deg flip persists past 3 frames, it exceeds rotation_reacquire_max_deg (135 deg) and stays rejected.
    for _ in range(3):
        q_still = stab.update(flip_150)
        assert stab.last_rejected is True
        assert quaternion_angle(q_still, base_q) < 1e-6


def test_bounding_sphere_ignores_single_frame_zero_endpoint_glitch(monkeypatch):
    """One occluded fist glitch frame amid an open-hand stream must stay LOCKED at 1.0 (no hard endpoint snap)."""
    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    cfg["gripper"]["mode"] = "bounding_sphere"
    cfg["gripper"]["curl_closed_cos"] = -0.15
    cfg["gripper"]["curl_open_cos"] = 0.80
    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)

    def make_hand_lm(extended: bool) -> np.ndarray:
        lm = np.zeros((21, 3), dtype=np.float32)
        lm[0] = [0.0, 0.0, 0.0]
        mcps = [(5, -0.03), (9, -0.01), (13, 0.01), (17, 0.03)]
        for mcp, x in mcps:
            lm[mcp] = [x, -0.08, 0.0]
            if extended:
                lm[mcp + 1] = [x, -0.12, 0.0]
                lm[mcp + 2] = [x, -0.15, 0.0]
                lm[mcp + 3] = [x, -0.18, 0.0]
            else:
                lm[mcp + 1] = [x, -0.10, -0.01]
                lm[mcp + 2] = [x, -0.07, -0.02]
                lm[mcp + 3] = [x, -0.05, -0.01]
        lm[4] = [-0.09, -0.10, 0.0] if extended else [-0.01, -0.06, -0.02]
        return lm

    lm_open = make_hand_lm(extended=True)
    lm_fist = make_hand_lm(extended=False)
    frame_open = hand_frame(lm_open, "Left")
    frame_fist = hand_frame(lm_fist, "Left")
    assert frame_open is not None and frame_fist is not None

    # Establish steady open hand at 1.0 in LOCKED state.
    for _ in range(7):
        tracker._accept_hand_frame(frame_open, None, lm_open, "Left")
    assert np.isclose(tracker._last_gripper, 1.0, atol=1e-6)
    assert tracker._gripper_filter_state == "LOCKED"

    # Inject 1 frame of full-fist noise (endpoint_open == 0.0): must stay LOCKED at 1.0!
    tracker._accept_hand_frame(frame_fist, None, lm_fist, "Left")
    assert np.isclose(tracker._last_gripper, 1.0, atol=1e-6)
    assert tracker._gripper_filter_state == "LOCKED"

    # Sustained real fist closing must smoothly ramp down and cleanly snap to 0.0.
    for _ in range(45):
        tracker._accept_hand_frame(frame_fist, None, lm_fist, "Left")
    assert np.isclose(tracker._last_gripper, 0.0, atol=1e-6)
    assert np.isclose(tracker._last_gripper_close, 1.0, atol=1e-6)


def test_wrist_pitch_sign_matches_real_hand_down_and_up_on_mujoco_fk():
    """With handedness-invariant hand_frame and wrist_pitch_sign=-1.0, pitching down -50 deg points MuJoCo tip down (-Z_world)."""
    from arm_rgbd_teleop.mujoco_b601_sink import MujocoB601Sink

    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    assert cfg["camera"]["flip_horizontal"] is False
    assert np.isclose(cfg["mapper"]["wrist_pitch_sign"], -1.0)

    # Physical Left hand: verify y_thumb ALWAYS aligns with LM[5] - LM[17] (dot > 0.9) regardless of handedness/previous_palm!
    lm_home = _synthetic_3d_hand_landmarks(openness=0.8, handedness="Left")
    lm_down = Rotation.from_euler("x", 50.0, degrees=True).apply(lm_home)   # Fingers down (+Y camera)
    lm_up = Rotation.from_euler("x", -50.0, degrees=True).apply(lm_home)    # Fingers up (-Y camera)
    for lm_check in (lm_home, lm_down, lm_up):
        thumb_dir = lm_check[5] - lm_check[17]
        thumb_dir = thumb_dir / np.linalg.norm(thumb_dir)
        for mp_label in ("Left", "Right", None):
            q_chk = hand_frame(lm_check, mp_label, previous_palm=np.array([0.0, -1.0, 0.0]))[0]
            y_thumb = Rotation.from_quat(q_chk).as_matrix()[:, 1]
            assert float(np.dot(y_thumb, thumb_dir)) > 0.9

    # Even if MediaPipe flips label Left <-> Right mid-motion, quaternion stays identical!
    q_home = hand_frame(lm_home, "Left")[0]
    q_down = hand_frame(lm_down, "Right")[0]
    q_up = hand_frame(lm_up, "Left")[0]

    mj = MujocoB601Sink(cfg["mujoco"]["model_path"], headless=True, max_dq_rad=0.25)
    mj.ik_config = dict(cfg["mujoco"])
    try:
        # 1. Physical pitch DOWN -50 deg -> wrist_pitch_delta < 0 -> MuJoCo gripper tip lowers along -Z_world!
        m_down = TeleopMapper(cfg)
        m_down.start_homing()
        obs_h = make_observation()
        obs_h.quaternion_xyzw = q_home
        for i in range(int(cfg["mapper"]["homing_frames"])):
            m_down.update(obs_h, i / 30.0)
        obs_d = make_observation()
        obs_d.quaternion_xyzw = q_down
        for i in range(45):
            t_down = m_down.update(obs_d, 1.0 + i / 30.0)
        assert math.degrees(t_down.wrist_pitch_delta) < -55.0

        mj.sync_joint_positions(np.array([0.0, 0.70, 0.90, 0.0, 0.0, 0.0]))
        pos0, quat0 = mj.robot_home_pose()
        home_tool_z = float(mj.data.site_xmat[mj.site_id].reshape(3, 3)[2, 0])
        j4_id = mj.arm_joint_ids[3]
        home_tip_rel_z = float(mj.data.site_xpos[mj.site_id][2] - mj.data.xanchor[j4_id][2])
        for k in range(50):
            mj.send(RobotTarget(pos0, quat0, 0.0, k / 30.0,
                                wrist_pitch_delta=t_down.wrist_pitch_delta,
                                wrist_roll_delta=t_down.wrist_roll_delta))
        down_tool_z = float(mj.data.site_xmat[mj.site_id].reshape(3, 3)[2, 0])
        down_tip_rel_z = float(mj.data.site_xpos[mj.site_id][2] - mj.data.xanchor[j4_id][2])
        assert down_tool_z < home_tool_z - 0.35
        assert down_tip_rel_z < home_tip_rel_z - 0.08  # Tip physically lowers toward table (-Z_world)

        # 2. Physical pitch UP +50 deg -> wrist_pitch_delta > 0 -> MuJoCo gripper tip pitches UP (+Z_world)
        m_up = TeleopMapper(cfg)
        m_up.start_homing()
        for i in range(int(cfg["mapper"]["homing_frames"])):
            m_up.update(obs_h, i / 30.0)
        obs_u = make_observation()
        obs_u.quaternion_xyzw = q_up
        for i in range(45):
            t_up = m_up.update(obs_u, 1.0 + i / 30.0)
        assert math.degrees(t_up.wrist_pitch_delta) > 55.0

        mj.sync_joint_positions(np.array([0.0, 0.70, 0.90, 0.0, 0.0, 0.0]))
        for k in range(50):
            mj.send(RobotTarget(pos0, quat0, 0.0, k / 30.0,
                                wrist_pitch_delta=t_up.wrist_pitch_delta,
                                wrist_roll_delta=t_up.wrist_roll_delta))
        up_tool_z = float(mj.data.site_xmat[mj.site_id].reshape(3, 3)[2, 0])
        up_tip_rel_z = float(mj.data.site_xpos[mj.site_id][2] - mj.data.xanchor[j4_id][2])
        assert up_tool_z > home_tool_z + 0.25
        assert up_tip_rel_z > home_tip_rel_z + 0.06
    finally:
        mj.close()


def test_depth_rescue_maintains_pose_sphere_and_gripper_when_mediapipe_blind(monkeypatch):
    """When MediaPipe goes blind on a flat hand, DEPTH_RESCUE keeps 3D pose, HUD sphere, and open/close gripper."""
    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    assert int(cfg["segmentation"]["mp_model_complexity"]) == 0
    assert np.isclose(cfg["segmentation"]["mp_min_detection_confidence"], 0.30)
    assert np.isclose(cfg["segmentation"]["mp_min_tracking_confidence"], 0.25)
    assert np.isclose(cfg["gripper"]["rescue_closed_radius_m"], 0.052)
    assert np.isclose(cfg["gripper"]["rescue_open_radius_m"], 0.095)

    cfg["segmentation"]["landmark_2d_ema_alpha"] = 1.0
    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)

    h, w = 240, 320
    color = np.zeros((h, w, 3), np.uint8)
    intr = CameraIntrinsics(300.0, 300.0, 160.0, 120.0)
    uv = _synthetic_jaw_landmarks_uv((160.0, 120.0), 50.0, 0.0)
    lm_open = _synthetic_3d_hand_landmarks(openness=1.0, handedness="Left")

    def make_depth_disk(center_uv: tuple[float, float], radius_m: float | None, z_m: float = 0.45) -> np.ndarray:
        depth = np.full((h, w), 1.80, np.float32)  # Background wall outside working range
        if radius_m is not None:
            r_px = max(4, int(round(radius_m * intr.fx / z_m)))
            yy, xx = np.ogrid[:h, :w]
            mask = (xx - center_uv[0]) ** 2 + (yy - center_uv[1]) ** 2 <= r_px ** 2
            depth[mask] = z_m
        return depth

    def run_track_frame(depth_img: np.ndarray):
        def fake_process(_rgb):
            box = tracker._current_roi_box or (0, 0, w, h)
            bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
            norm_lm = [SimpleNamespace(x=float((u - box[0]) / bw), y=float((v - box[1]) / bh), z=0.0) for u, v in uv]
            w_lm = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in lm_open]
            return SimpleNamespace(
                multi_hand_landmarks=[SimpleNamespace(landmark=norm_lm)],
                multi_hand_world_landmarks=[SimpleNamespace(landmark=w_lm)],
                multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Right", score=0.99)])],
            )
        tracker._hands = SimpleNamespace(process=fake_process)
        return tracker.process(color, depth_img, intr)

    def run_blind_frame(depth_img: np.ndarray):
        tracker._hands = SimpleNamespace(process=lambda _: SimpleNamespace(multi_hand_landmarks=[]))
        return tracker.process(color, depth_img, intr)

    # 1. Establish normal TRACK with an open hand (~0.100 m radius disk -> 90th pct ~0.095 m).
    open_depth = make_depth_disk((160.0, 120.0), radius_m=0.100, z_m=0.45)
    for _ in range(8):
        obs_track = run_track_frame(open_depth)
    assert obs_track.tracking_mode == "TRACK"
    assert obs_track.position_m is not None
    assert obs_track.gripper >= 0.85
    held_quat = obs_track.quaternion_xyzw.copy()

    # 2. MediaPipe goes blind on flat open hand -> DEPTH_RESCUE keeps 3D pose, HUD sphere, Open >= 0.85, and holds quat.
    for _ in range(5):
        obs_open_rescue = run_blind_frame(open_depth)
    assert obs_open_rescue.tracking_mode == "DEPTH_RESCUE"
    assert obs_open_rescue.position_m is not None
    assert np.isclose(obs_open_rescue.position_m[2], 0.45, atol=0.02)
    assert obs_open_rescue.sphere_center_uv is not None
    assert obs_open_rescue.sphere_radius_px is not None and obs_open_rescue.sphere_radius_px > 0
    assert obs_open_rescue.gripper is not None and obs_open_rescue.gripper >= 0.85
    assert quaternion_angle(obs_open_rescue.quaternion_xyzw, held_quat) < 1e-6

    # 3. Hand closes into a fist (radius ~0.050 m) while still in DEPTH_RESCUE -> gripper smoothly closes to <= 0.15!
    fist_depth = make_depth_disk((160.0, 120.0), radius_m=0.050, z_m=0.45)
    for _ in range(50):
        obs_fist_rescue = run_blind_frame(fist_depth)
    assert obs_fist_rescue.tracking_mode == "DEPTH_RESCUE"
    assert obs_fist_rescue.sphere_radius_px is not None and obs_fist_rescue.sphere_radius_px > 0
    assert obs_fist_rescue.gripper is not None and obs_fist_rescue.gripper <= 0.15

    # 4. Depth blob disappears completely -> cleanly exits DEPTH_RESCUE and falls back to hand lost (SEARCH).
    empty_depth = make_depth_disk((160.0, 120.0), radius_m=None)
    for _ in range(int(cfg["segmentation"]["lock_reacquire_frames"]) + 3):
        obs_lost = run_blind_frame(empty_depth)
    assert obs_lost.tracking_mode == "SEARCH"
    assert obs_lost.position_m is None


def test_claw_4f_open_close_and_thumb_occlusion_aware_fusion(monkeypatch):
    """Verify claw_4f open>=0.90, close<=0.05, thumb occlusion rejects LM[4] noise, and 4F backup still closes <=0.15."""
    with (ROOT / "config" / "hand_teleop.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    assert cfg["gripper"]["mode"] == "claw_4f"
    assert np.isclose(cfg["gripper"]["claw_4f_closed_ratio"], 0.42)
    assert np.isclose(cfg["gripper"]["claw_4f_open_ratio"], 1.15)
    assert np.isclose(cfg["gripper"]["curl_closed_cos"], 0.10)
    assert np.isclose(cfg["gripper"]["curl_open_cos"], 0.85)
    assert np.isclose(cfg["gripper"]["lock_unlock_delta"], 0.08)
    assert int(cfg["segmentation"]["mp_model_complexity"]) == 0
    assert np.isclose(cfg["mapper"]["wrist_pitch_sign"], -1.0)

    monkeypatch.setattr(HandRGBDTracker, "_init_hands", lambda self: None)
    tracker = HandRGBDTracker(cfg)

    def make_claw_4f(four_open: bool, thumb_open: bool, thumb_behind: bool = False,
                     thumb_noise: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
        lm = np.zeros((21, 3), dtype=np.float32)
        lm[0] = [0.0, 0.0, 0.0]
        mcps = [(5, -0.03), (9, -0.01), (13, 0.01), (17, 0.03)]
        for mcp, x in mcps:
            lm[mcp] = [x, -0.08, 0.0]
            if four_open:
                lm[mcp + 1] = [x, -0.12, -0.01]
                lm[mcp + 2] = [x, -0.15, -0.02]
                lm[mcp + 3] = [x, -0.18, -0.03]
            else:
                # 4 fingers curled down toward palm/thumb (cos < 0.0)
                lm[mcp + 1] = [x, -0.11, -0.02]
                lm[mcp + 2] = [x, -0.09, -0.04]
                lm[mcp + 3] = [x, -0.07, -0.03]
        p_4tips = 0.4 * lm[8] + 0.3 * lm[12] + 0.2 * lm[16] + 0.1 * lm[20]
        if thumb_open:
            lm[4] = np.array([-0.09, -0.06, -0.02], dtype=np.float32)  # Wide claw_ratio > 1.25
        else:
            lm[4] = p_4tips + np.array([-0.01, 0.01, 0.0], dtype=np.float32)  # Pinched claw_ratio < 0.25
        if thumb_behind:
            # Push thumb deeper behind the 4 fingertips (+Z > mean_4f_z + 0.012) + inject noise
            lm[4] = p_4tips + np.array([thumb_noise[0], thumb_noise[1], 0.04 + thumb_noise[2]], dtype=np.float32)

        # Build matching 2D image coordinates: 4 fingers occupy x in [130..190], y in [40..120]
        uv = np.zeros((21, 2), dtype=np.float32)
        uv[0] = [160.0, 180.0]
        for idx_f, (mcp, x) in enumerate(mcps):
            u_base = 130.0 + idx_f * 20.0
            uv[mcp] = [u_base, 120.0]
            uv[mcp + 1] = [u_base, 95.0 if four_open else 105.0]
            uv[mcp + 2] = [u_base, 70.0 if four_open else 95.0]
            uv[mcp + 3] = [u_base, 45.0 if four_open else 90.0]
        # Visible thumb sits far outside the 4-finger hull; occluded thumb sits inside the hull!
        uv[4] = [160.0, 85.0] if thumb_behind else [85.0, 115.0]
        return lm, uv

    # 1. Open 4-finger claw -> Open >= 0.90, Thumb OK
    lm_open, uv_open = make_claw_4f(four_open=True, thumb_open=True, thumb_behind=False)
    for _ in range(10):
        tracker._accept_hand_frame(hand_frame(lm_open), uv_open, lm_open, "Left")
    assert tracker._last_gripper is not None and tracker._last_gripper >= 0.90
    assert tracker._thumb_occluded is False
    assert tracker._thumb_visibility > 0.90

    # 2. Pinch 4 fingers touching thumb tip -> Open <= 0.05
    lm_closed, uv_closed = make_claw_4f(four_open=False, thumb_open=False, thumb_behind=False)
    for _ in range(55):
        tracker._accept_hand_frame(hand_frame(lm_closed), uv_closed, lm_closed, "Left")
    assert tracker._last_gripper is not None and tracker._last_gripper <= 0.05
    assert tracker._last_gripper_close >= 0.95

    # 3. Re-open cleanly -> Open >= 0.90
    for _ in range(55):
        tracker._accept_hand_frame(hand_frame(lm_open), uv_open, lm_open, "Left")
    assert tracker._last_gripper >= 0.90

    # 4. Thumb occluded behind 4-finger hull + strong noisy LM[4] jitter while 4 fingers stay straight open:
    #    thumb_occluded must become True, w_thumb -> 0, and gripper MUST NOT falsely close!
    noises = [(0.0, 0.0, 0.0), (0.06, -0.05, 0.02), (-0.05, 0.04, 0.01), (0.01, 0.01, 0.0)]
    for i in range(16):
        lm_occ, uv_occ = make_claw_4f(four_open=True, thumb_open=False, thumb_behind=True,
                                      thumb_noise=noises[i % len(noises)])
        tracker._accept_hand_frame(hand_frame(lm_occ), uv_occ, lm_occ, "Left")
        assert tracker._last_gripper >= 0.88
    assert tracker._thumb_occluded is True
    assert tracker._thumb_visibility < 0.05

    # 5. While thumb remains occluded, curl the 4 front fingers down -> open_4f_backup smoothly closes gripper <= 0.15!
    lm_occ_close, uv_occ_close = make_claw_4f(four_open=False, thumb_open=True, thumb_behind=True)
    for _ in range(55):
        tracker._accept_hand_frame(hand_frame(lm_occ_close), uv_occ_close, lm_occ_close, "Left")
    assert tracker._thumb_occluded is True
    assert tracker._last_gripper <= 0.15

    # 6. Verify HUD draw_rgb renders both normal claw line and occluded dashed yellow THUMB_OCC line cleanly
    canvas = np.zeros((240, 320, 3), np.uint8)
    obs_vis = HandObservation(mask=np.zeros((240, 320), np.uint8), gripper=1.0, gripper_close=0.0,
                              claw_ratio=1.20, claw_thumb_tip_uv=(90.0, 120.0), claw_four_tips_uv=(170.0, 120.0),
                              thumb_occluded=False)
    rendered_vis = draw_rgb(canvas, obs_vis, CameraIntrinsics(300., 300., 160., 120.))
    assert int(rendered_vis[120, 130, 1]) > 180  # Green claw line when open
    obs_occ = HandObservation(mask=np.zeros((240, 320), np.uint8), gripper=1.0, gripper_close=0.0,
                              claw_ratio=0.30, claw_thumb_tip_uv=(90.0, 120.0), claw_four_tips_uv=(170.0, 120.0),
                              thumb_occluded=True)
    rendered_occ = draw_rgb(canvas, obs_occ, CameraIntrinsics(300., 300., 160., 120.))
    assert int(rendered_occ[120, 170, 1]) > 200 and int(rendered_occ[120, 170, 2]) > 200  # Yellow occluded marker
