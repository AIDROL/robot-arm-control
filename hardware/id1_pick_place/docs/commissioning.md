# 实验室调试

所有参数先用本地配置填写，再执行对应独立测试。推荐顺序为只读检查，急停和独立 watchdog 检查，夹爪及相机独测，手眼标定及低速路径核对，视觉对准和预抓取，夹持和试提，受控验证释放接触，独立放置，再进行完整抓放。工作空间和采样路径检查仅覆盖已配置包络，现场仍需检查夹指、相机支架、器件与线缆干涉。

| 待确认项目 | 用途与单位 | 测量方法与配置 |
|---|---|---|
| 控制器地址、D435 序列号 | 指定设备 | 网络和 SDK 核对，robot.ip、camera.serial |
| TCP 偏移、负载及重心 | 控制器几何和动力学，mm、deg、kg | SDK 或 Studio 核对、实测，robot |
| 手眼矩阵及 ID | Color Optical Frame 到 TCP，m 或 mm | 外部标定与实测验证，calibration.yaml |
| 台面、观察、搬运、最低及参考高度 | 规划和安全边界，mm | 现场测量和验证，motion |
| 工作空间、路径走廊和关节限位 | 运动范围，mm、deg | 核对机械结构与路径，motion |
| 工具包络 | 近似工具占用空间，mm | 测量夹爪及相机支架，motion |
| 最大速度、加速度和下降速度 | 控制运动，mm/s、mm/s² | 现场验证，motion |
| 标记字典、允许倾角和深度阈值 | 视觉识别，deg、m | 检查实物及相机深度，vision |
| 夹持轴和角度微调 | 标记左右方向夹持，单位向量、deg | 实物对准，grasp |
| TCP 抓取参考和 20 mm 深度 | 额外 TCP 补偿为 0 mm，标记到夹持点偏移为待验证 20 mm | 现场核验，gripper、grasp |
| G2 张合、速度、夹持力及有效范围 | 夹持控制，mm、mm/s、SDK 力值 | 空载及实物夹持、独立测力，gripper |
| D435 深度范围、平面拟合与粗定位限值 | 定位与异常检测，m、mm | 相机观测测试，vision 和 trial_lift |
| 试提高度和判别阈值 | 抓取验证，mm | 可控试提并测量深度变化，trial_lift |
| -2 mm 接触释放补偿 | 相对释放高度，mm | 受控接触验证，placement 和 safety |
| 急停、独立 watchdog 和通信中断 | 停机行为 | 现场验证，safety |

## 负载、携带包络与滑移参数

`robot.unloaded` 表示夹爪和相机组件的总质量与重心，`robot.loaded` 表示这些工具加上被夹持器件后的总质量与组合重心。质量单位 kg，重心为控制器工具末端参考坐标中的 mm。由现场测量并复核后分别设置 verified。程序在闭爪后静止设置 loaded 并核对控制器读回，释放后静止设置 unloaded 并核对。原有 tool_load_kg 与 tool_center_of_gravity_mm 仅作为独立空载运动的兼容读取，抓取流程要求新的两种已核验配置。

`motion.tool_envelope_radius_mm` 和 `tool_envelope_offset_mm` 描述工具球形包络。`motion.carried_envelope_radius_mm` 和 `carried_envelope_offset_mm` 是 TCP 坐标系中的器件球形包络，必须完整覆盖所携带器件。夹持后两个球均纳入工作空间、走廊、台面和采样路径检查。球形包络不是环境、机械臂自身或线缆的完整碰撞模型。

`trial_lift.slip_translation_mm` 与 `slip_rotation_deg` 是允许的试提前后 TCP 相对标记位姿变化上限。需用现场 RGB-D 数据和夹持实验确定，留空时抓取流程拒绝执行。深度不足、标记遮挡或位姿估计失败会使试提无法验证。

`vision.observation_distance_mm` 是初始参考面上光轴交点的期望相机光轴距离。程序用粗定位允许误差作为该距离与观察 TCP 高度组合的一致性容差，配置冲突时停止。目标器件高度未知时，该参考面的距离仅为规划近似。
