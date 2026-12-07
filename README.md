# Virtual Vive Tracker (D435 → reBot Arm B601 target pose)

RGB-D hand tracking for a course image processing project. The demo produces a
bounded Cartesian 6-DOF target and a debounced OPEN/CLOSE command. Its default
`DummyRobotSink` only records commands; a future ROS 2 / Pinocchio adapter can
implement `RobotCommandSink.send()` for the B601.

## Run

From the workspace root with the D435 connected over USB 3:

```bash
.venv/bin/python scripts/run_hand_tracker_demo.py --config config/hand_teleop.yaml
```

`h` collects 10 stable hand frames as Home. `Space` pauses/resumes with a new
relative hand origin. `r` resets, `f` toggles depth filtering, `m` switches
hybrid landmark/PCA orientation, `l` toggles CSV recording in `logs/`, and
`q` or `Esc` exits. The initial state is IDLE, so no robot targets are
produced until Home completes.

For a guided six-movement tilt recording, close the live demo first and run:

```bash
.venv/bin/python scripts/record_tilt_test.py
```

The recorder gives an eight-second countdown, then a five-second neutral
baseline, followed by two left, two right and two downward tilts. Keep the palm
near the image center and about 0.40–0.60 m from the camera during neutral
stages. Each session is saved under `logs/tilt_test_YYYYMMDD_HHMMSS/` with
four-panel JPGs in `frames/` (every 0.2 s and at each stage boundary) and
measurements for every processed frame in `frames.csv`. The `frame_file` CSV
column links each saved image to its measurement. Use `--frame-interval-s 0.1`
for denser images. Each image separates the timed `PROMPT` from the measured
`UP`/`DOWN`/`STILL`/`LOST` palm motion. A printed summary reports angle
response and MediaPipe coverage; directional accuracy needs review against
the saved images.

The four panels show RGB geometry and axes, metric depth, the clean binary mask,
and depth histogram plus hand/target angles, state and target metrics. CSV rows include hole ratios,
raw hand and filtered robot positions, gesture geometry, and stage times.

## Configuration and coordinate frames

All tunable values are in [`config/hand_teleop.yaml`](config/hand_teleop.yaml).
The camera runs aligned 640×480 BGR and Z16 at 30 FPS. The camera frame is
`+X` image right, `+Y` image down, `+Z` away from the camera. The configured
front-facing axis preset maps hand motion toward the camera to robot `+X`,
camera left to robot `+Y`, and camera up to robot `+Z`. The table-upward preset
is supplied for a camera pointing upward; verify its mounting orientation
before connecting a real robot. Workspace bounds and rate limits are in YAML.

The default hybrid orientation processes 256-pixel-wide MediaPipe frames in a
worker thread. Position and geometry still update on every camera frame; palm
orientation can be one or more frames old. In hybrid mode, missing landmark
depth is inferred from the palm and prior landmark offsets; the last accepted
orientation is held if landmarks or the resulting geometry are unavailable. The
`pca_3d` mode is the separate AI-free comparison.
The segmentation lock follows the nearest valid component within the configured
pixel and depth jumps. After eight missing frames it searches for a new hand.
The angle filter uses a 1.5-degree deadzone, adaptive SLERP, and a 60-degree
single-frame outlier threshold. Camera flip options transform RGB and depth
together; verify the axis preset if either flip is enabled.
The depth filters can be toggled individually for measurements. The default
enables temporal and median filtering with small-hole closing; spatial and SDK
hole filling are available but disabled to reduce processing time.

Measured on the connected machine: a short camera/tracker sample with the
default asynchronous hybrid mode averaged about **27 FPS**; generating all four
panels without displaying the window averaged **28.9 FPS** in a separate sample.
Actual FPS and tracking quality depend on lighting,
background, USB bandwidth and CPU. A fixed 30 FPS end-to-end rate and zero
jitter cannot be guaranteed by software alone; check the live FPS and CSV
before using a robot. This code does not perform collision checking or solve IK.

## Offline checks

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_pipeline_offline.py
.venv/bin/python -m compileall -q src/arm_rgbd_teleop/arm_rgbd_teleop scripts tests
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids an unrelated ROS launch-testing
plugin that requires `lark`, which is absent from this virtual environment.

The old shoulder/elbow MediaPipe Pose demo, calibration and tests are preserved
under [`legacy_arm_pose/`](legacy_arm_pose/). The old demo can still run with
`.venv/bin/python legacy_arm_pose/run_week1_demo.py`.
