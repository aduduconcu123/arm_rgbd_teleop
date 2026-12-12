# Bộ theo dõi Vive ảo (D435 → tư thế đích cho tay máy reBot B601)

Dự án theo dõi bàn tay bằng ảnh RGB-D phục vụ môn xử lý ảnh. Chương trình mẫu tạo tư thế đích Cartesian 6 bậc tự do trong giới hạn cho phép và lệnh điều khiển kẹp. `DummyRobotSink` mặc định chỉ ghi lại lệnh; có thể triển khai `RobotCommandSink.send()` để kết nối B601 qua ROS 2 / Pinocchio.

## Chạy chương trình

Kết nối D435 qua USB 3, sau đó chạy từ thư mục gốc của workspace:

```bash
.venv/bin/python scripts/run_hand_tracker_demo.py --config config/hand_teleop.yaml
```

Các phím điều khiển:

| Phím | Chức năng |
| --- | --- |
| `h` | Thu 10 khung hình bàn tay ổn định để đặt tư thế Home. |
| `Space` | Tạm dừng hoặc tiếp tục với gốc tọa độ tương đối mới của bàn tay. |
| `r` | Đặt lại trạng thái. |
| `f` | Bật hoặc tắt bộ lọc depth. |
| `m` | Chuyển giữa ước lượng hướng bằng landmark và PCA. |
| `l` | Bật hoặc tắt ghi CSV vào `logs/`. |
| `q` hoặc `Esc` | Thoát. |

Trạng thái ban đầu là `IDLE`; chương trình chưa tạo đích cho robot cho đến khi hoàn tất Home.

Để kiểm tra vì sao cổ tay không xoay, chạy một phiên có MuJoCo và tự động ghi log:

```bash
.venv/bin/python scripts/run_hand_tracker_demo.py \
  --config config/hand_teleop.yaml --sim-mujoco --record-telemetry
```

Nhấn `h`, chờ hoàn tất Home, rồi nghiêng/xoay cổ tay vài lần và nhấn `q`. Hai tệp được tạo trong `logs/`:

- `hand_telemetry_*.csv`: thời gian, frame camera, vị trí và quaternion bàn tay, quaternion target, `wrist_pitch_delta_rad`, `wrist_roll_delta_rad`, gripper, trạng thái, `arm_qpos_0..5`, `arm_goal_0..5` và `ctrl_*`.
- `hand_telemetry_*.joints.txt`: tên tương ứng của sáu khớp tay máy, khớp kẹp và actuator.

Khi phân tích, nếu `wrist_*_delta_rad` thay đổi nhưng `arm_goal_*` không đổi thì lỗi nằm ở bước nhận target/IK; nếu `arm_goal_*` đổi mà `arm_qpos_*` không đổi thì xem actuator hoặc giới hạn khớp. Nếu cả delta tay và target đều bằng 0, xem lại landmark/quaternion hoặc cấu hình index trong `mujoco`.

Để ghi bài kiểm tra nghiêng tay theo sáu động tác có hướng dẫn, hãy đóng chương trình mẫu đang chạy rồi thực hiện:

```bash
.venv/bin/python scripts/record_tilt_test.py
```

Chương trình đếm ngược 8 giây, ghi tư thế trung tính trong 5 giây, rồi lần lượt hướng dẫn nghiêng hai lần sang trái, hai lần sang phải và hai lần xuống dưới. Ở các giai đoạn trung tính, giữ lòng bàn tay gần giữa ảnh, cách camera khoảng 0,40–0,60 m. Mỗi lần ghi được lưu tại `logs/tilt_test_YYYYMMDD_HHMMSS/`: ảnh JPG bốn ô nằm trong `frames/` (mỗi 0,2 giây và tại ranh giới giai đoạn), còn `frames.csv` chứa số đo của từng khung hình đã xử lý. Cột `frame_file` liên kết ảnh đã lưu với số đo tương ứng. Dùng `--frame-interval-s 0.1` nếu muốn lưu ảnh dày hơn.

Trên mỗi ảnh, `PROMPT` là động tác được yêu cầu theo thời gian; `UP`/`DOWN`/`STILL`/`LOST` là chuyển động bàn tay đo được. Phần tổng kết in ra phản hồi góc và tỉ lệ MediaPipe nhận diện được tay; cần đối chiếu ảnh đã lưu để đánh giá hướng chuyển động có đúng hay không.

Bốn ô hiển thị hình RGB với hình học và các trục, depth theo mét, mặt nạ nhị phân đã làm sạch, và biểu đồ depth kèm góc bàn tay/đích, trạng thái, số đo đích. Mỗi dòng CSV gồm tỉ lệ lỗ depth, vị trí bàn tay thô, vị trí robot đã lọc, hình học cử chỉ và thời gian xử lý từng giai đoạn.

## Cấu hình và hệ tọa độ

Các tham số có thể điều chỉnh nằm trong [`config/hand_teleop.yaml`](config/hand_teleop.yaml). Camera dùng ảnh BGR và depth Z16 kích thước 640×480, cấu hình 30 FPS, rồi căn depth theo ảnh màu. Trong hệ tọa độ camera, `+X` hướng sang phải ảnh, `+Y` hướng xuống ảnh và `+Z` hướng ra xa camera. Preset trục khi camera nhìn chính diện ánh xạ chuyển động tay tiến về camera thành `+X` của robot, sang trái ảnh thành `+Y` và lên trên ảnh thành `+Z`. Dự án cũng có preset cho camera hướng lên từ mặt bàn; hãy kiểm tra hướng lắp trước khi kết nối robot thật. Giới hạn vùng làm việc và tốc độ nằm trong YAML.

Chế độ `mediapipe_depth` mặc định tìm tay ở độ phân giải 320×240, sau đó theo dõi trong vùng ROI 256 pixel. `landmark_2d_ema_alpha` làm mượt 21 landmark trên ảnh; `roi_velocity_damping` dự đoán chuyển động khi mất tay trong thời gian ngắn. Để chọn một tay cụ thể khi có nhiều tay trong ảnh, đặt `max_num_hands: 2` và `orientation.target_hand`. `low_light_clahe` bật tăng tương phản có điều kiện khi ảnh tối. Hướng lòng bàn tay kết hợp các mẫu depth tại khớp gốc ngón tay khi có ít nhất `fusion_min_landmarks` mẫu nhất quán; nếu không đủ, chương trình dùng landmark 3D của MediaPipe. Các chế độ so sánh `depth_histogram`, `kmeans`, `pca_3d` và `none` vẫn có thể sử dụng.

Bộ lọc depth của RealSense SDK chạy trong miền disparity trước khi căn theo ảnh màu. Depth thô sau khi căn vẫn được giữ để đo tỉ lệ lỗ. Bộ lọc median của OpenCV xử lý lỗ depth trên bản sao tạm và giữ biên depth sắc nét theo `max_filter_delta_m`. Mặc định bật lọc theo thời gian và median; lọc không gian và lấp lỗ được tắt. Hai ngưỡng chết vị trí đều là 5 mm: `pos_deadzone_m` áp dụng cho chuyển động bàn tay, còn `position_deadzone_m` là ngưỡng chết mềm khi lọc đích robot. Nếu bật lật ảnh camera, RGB và depth được lật cùng nhau; hãy kiểm tra lại preset trục.

Các phép đo camera trước đây đạt trung bình khoảng **27 FPS**; phép đo riêng phần dựng các ô ảnh đạt **28,9 FPS**. Những số liệu này có từ trước các thay đổi xử lý depth và landmark ở trên. Hãy đo lại FPS thực và thời gian trong CSV trên D435. FPS và chất lượng theo dõi phụ thuộc ánh sáng, phông nền, băng thông USB và CPU. Phần mềm không thể bảo đảm cố định 30 FPS từ đầu đến cuối hoặc triệt tiêu hoàn toàn rung; cần kiểm tra dữ liệu trực tiếp trước khi dùng với robot. Camera và bộ theo dõi không kiểm tra va chạm.

## Kiểm tra offline

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_pipeline_offline.py
.venv/bin/python -m compileall -q src/arm_rgbd_teleop/arm_rgbd_teleop scripts tests
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` tránh nạp một plugin kiểm thử ROS không liên quan; plugin đó cần `lark`, hiện không có trong môi trường ảo này.

Chương trình mẫu MediaPipe Pose cũ cho vai/khuỷu tay, phần hiệu chuẩn và các bài test của nó vẫn nằm trong [`legacy_arm_pose/`](legacy_arm_pose/). Có thể chạy chương trình mẫu cũ bằng `.venv/bin/python legacy_arm_pose/run_week1_demo.py`.
