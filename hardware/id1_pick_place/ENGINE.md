# AIDROL ARM Hardware Test

这里记录实机抓放引擎的离线测试与现场诊断入口。日常 ID 1 实验使用 [run-id1](README.md)。

Platform 来源提交为 `527c3819f0e8fbd2bbd766d043a9b987a93c420d`。代码沿用其相机帧处理、运动接口、坐标变换和试提深度判定，扩展 ArUco 三维朝向与相对高度放置。

Python 3.11 环境可执行 `python -m pip install -e '.[test]'`。硬件依赖使用 `python -m pip install -e '.[hardware]'`。运行 `python main.py self-test` 执行合成 RGB-D 和模拟机械臂自检，`python -m pytest` 运行离线测试。

真实配置保存在 `config/local/`。任务、硬件和标定文件可以通过 `--task`、`--hardware`、`--calibration` 指定。默认配置禁用机械臂及夹爪运动，并将现场安全参数留空。每次运行在 `logs/` 创建独立记录。

实机调试顺序与待测项目见 [commissioning.md](docs/commissioning.md)。坐标约定见 [coordinate_frames.md](docs/coordinate_frames.md)，标定文件见 [calibration_import.md](docs/calibration_import.md)。

G2 状态诊断、非接触下降与抓取试提见 [g2_pick_test.md](docs/g2_pick_test.md)。

## 离线预演与视觉调试

在项目根目录运行 `python main.py self-test` 执行固定合成自检。运行 `python main.py dry-run` 会读取当前目录的 `config/task.yaml`、`config/hardware.yaml` 与硬件配置引用的标定文件。可通过 `--task`、`--hardware`、`--calibration` 指向现场配置。所选参数会保存在运行目录的 config.json，缺失必要配置会返回失败。

预演的设备、图像和关节反馈均为合成数据。模拟相机内参、标记尺寸、标记相对粗定位的初始偏差以及机械臂初始姿态是测试假设。模拟 IK 返回固定关节角。预演检查实际输入参数下的几何和所配置的采样路径，不能确认真实视野、IK 可达性或环境碰撞。

`python main.py camera-test --visualize` 显示 RGB 和深度图，`python main.py vision-test --visualize` 额外显示 ArUco、Base XYZ、Yaw、深度及计算抓取 TCP。按 s 保存当前帧，按 q 或 Esc 退出。加 `--save-frame` 可以保存帧，图像和米制深度 NPY 位于对应日志目录。实时窗口需要支持窗口的 OpenCV 构建及桌面会话，现场应安装 `opencv-contrib-python`，不要同时安装 headless 版本。

预留的 `placement.candidate_xy_tolerance_mm` 和 `candidate_yaw_tolerance_deg` 仅供未来全局相机验收接口使用，当前不会产生放置验收结论。`grasp.closing_direction` 和 `vision.refine_yaw` 限定唯一支持的运行方式，分别为 left_right 和 true。
