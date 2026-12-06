# 手眼标定导入

使用独立程序生成手眼标定矩阵，在现场配置中填写 calibration_id、calibration_status、calibration_source、标定时的 controller_tcp_offset_mm_deg，及 hand_eye 的 parent_frame、child_frame、translation_unit 和矩阵。默认方向为 tcp 接收 color_optical_frame，键为 T_tcp_from_camera。

反方向使用 parent_frame: color_optical_frame、child_frame: tcp 和 T_camera_from_tcp，程序显式求逆。可用 m 或 mm 标记矩阵平移单位。验证形状、有限性、旋转正交性、行列式和齐次矩阵最后一行。实机视觉引导需经验证的 measured 标定，且标定 TCP 定义与现场控制器一致。

## 当前现场候选（未验证）

现场配置 `config/local/hardware-tcp172.yaml` 指向 `calibration-tcp172.yaml`。矩阵来自 `../hand_eye_calibration/eye_hand_data/xarm_20261203_141934_consistent25/calibration_candidate.yaml`：40 组方形棋盘数据依旧候选矩阵筛去 15 组 90°跳转后求解；位置残差 RMS 3.12 mm。另 8 组新姿态经方形对称方向对齐后，一致性 RMS 1.97 mm；该检查不能证明绝对精度。原候选标定的 `measured`、`unverified` 状态不变。

离线检查：`python main.py inspect-calibration --hardware config/local/hardware-tcp172.yaml`。此命令不连接硬件，报告候选矩阵、状态及 TCP。`tcp_to_pinch_mm: 0` 表示直接采用控制器 TCP 作为抓取参考点，实际夹持点偏差尚未实测，`tcp_to_pinch_verified: false` 禁止所有真实机械臂运动；未验证候选仍禁止真实视觉引导。实测、独立验证标定与现场安全路径后才能分别更新验证状态。不要因离线检查通过而将其标记为 verified。
