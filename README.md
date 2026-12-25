# Bộ điều khiển Teleop RGB-D cho tay máy Seeed reBot Arm B601-RS

Hệ thống điều khiển tay máy 6-DOF + kẹp (`J1..J7`) bằng bàn tay qua camera chiều sâu **Intel RealSense D435i** và **MediaPipe Hands**, hỗ trợ mô phỏng trực tiếp trong **MuJoCo**, điều khiển robot thật **Seeed reBot Arm B601-RS** qua SocketCAN (`can0`, 1 Mbps) và tay leader **Feetech STS3215**.

## Chạy chương trình

### 1. Điều khiển robot thật B601-RS + mô phỏng MuJoCo

Bật giao diện CAN 1 Mbps và chạy từ thư mục gốc của workspace:

```bash
sudo ip link set can0 up type can bitrate 1000000
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia .venv/bin/python scripts/run_hand_tracker_demo.py --b601-rs
```

### 2. Chỉ chạy mô phỏng MuJoCo (không cần CAN)

```bash
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia .venv/bin/python scripts/run_hand_tracker_demo.py --sim-mujoco
```

### 3. Điều khiển tay leader Feetech STS3215

```bash
.venv/bin/python scripts/run_hand_tracker_demo.py --leader-3215
```

### Phím điều khiển nhanh

| Phím               | Chức năng                                                                                                |
| ------------------- | ---------------------------------------------------------------------------------------------------------- |
| `h`               | Lấy gốc Home bàn tay (`R_rel = R_home.T @ R_hand`, zero-jump) và cấp lực giữ tư thế hiện tại. |
| `Space`           | Tạm dừng / chạy tiếp (Clutch) với gốc bàn tay mới.                                                 |
| `+` / `-`       | Tăng / giảm tốc độ góc tối đa (`±5°/s`, mặc định khởi động êm `10°/s`).              |
| `t`               | Đưa êm về Home `[0..0]` rồi nhả torque (hoặc cấp lực lại tại chỗ).                           |
| `r`               | Đặt lại trạng thái và đưa tay máy về Home `[0..0]`.                                            |
| `v`               | Bật / tắt overlay debug (ROI, khung xương 21 điểm, lõi lòng bàn tay).                             |
| `f`               | Bật / tắt bộ lọc depth.                                                                                |
| `l`               | Bật / tắt ghi CSV telemetry vào `logs/`.                                                              |
| `q` hoặc `Esc` | Tự hạ êm về Home `[0..0]`, nhả torque an toàn và thoát.                                          |

## Công cụ kiểm tra phần cứng B601-RS

```bash
# Quét và kiểm tra trạng thái 7 motor RobStride (IDs 1..7) trên can0
.venv/bin/python scripts/check_b601_rs_can.py

# Đọc góc thực tế ở chế độ tắt lực để kiểm tra dấu +/- các khớp
.venv/bin/python scripts/check_b601_joint_directions.py --read-only

# Nhích thử an toàn từng khớp 5° (yêu cầu Enter xác nhận)
.venv/bin/python scripts/check_b601_joint_directions.py --nudge-joint 2 --deg 5
```

## Cấu trúc dự án

- `config/hand_teleop.yaml`: cấu hình chính cho D435i + MuJoCo + B601-RS (lọc `Median-5` + `One-Euro`, gripper `bounding_sphere`, cổ tay tương đối `relative_frame`, `J5` khóa cứng, giới hạn 1 phía `J2/J3 ≥ 0`, tốc độ `10°/s`).
- `config/hand_teleop_leader_3215.yaml`: cấu hình cho tay leader Feetech STS3215.
- `src/arm_rgbd_teleop/arm_rgbd_teleop/`:
  - `camera_depth.py`: đọc luồng RGB-D RealSense và lọc độ sâu SDK/OpenCV.
  - `hand_rgbd_tracker.py`: theo dõi tay MediaPipe + tâm lõi 5 điểm lòng bàn tay + gripper hình cầu `bounding_sphere`.
  - `filters.py`: `OneEuroFilter`, `QuaternionStabilizer`, `PoseFilter`.
  - `teleop_mapper.py`: máy trạng thái Home/Clutch, ánh xạ Cartesian có giới hạn workspace và góc cổ tay 3D tương đối `R_rel = R_home.T @ R_hand`.
  - `mujoco_b601_sink.py`: IK DLS thích nghi chống kì dị với nullspace elbow-up và mô phỏng MuJoCo.
  - `b601_rs_can_sink.py`: driver SocketCAN 125 Hz MIT + bù trọng lực `g(q)` + giới hạn tốc độ/gia tốc cho B601-RS (`IDs 1..7`).
  - `sts3215_leader_sink.py`: driver nối tiếp an toàn cho tay leader STS3215.
- `scripts/`: điểm vào demo và các script kiểm tra phần cứng.
- `tests/test_pipeline_offline.py`: bộ kiểm thử offline cho toàn bộ pipeline.

## Kiểm tra offline

```bash
.venv/bin/python -m compileall -q src/arm_rgbd_teleop/arm_rgbd_teleop scripts tests
.venv/bin/python -I -m pytest -v tests/test_pipeline_offline.py
```
