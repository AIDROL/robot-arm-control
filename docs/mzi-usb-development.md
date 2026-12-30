# 六件 MZI 控制程序开发说明

两套六件布局都使用 [WDIT2012 工作台与海康相机架](wdit2012.md) 的几何约束。基座和相机架坐标目前来自照片估计。请保持现场注册为未确认，待实测后再复核净空和光轴。

这条开发分支包含 xArm7、G2、海康顶视相机与 D435 腕部相机的 USB 控制代码。主入口为 [run-mzi-autoarm](../run-mzi-autoarm)。当前装配读取 [mzi-left-screen.json](../configs/probe/mzi-left-screen.json)，ID01 激光器在 Base 负 X，ID02 光屏在正 X 的 Near 位。另一份 [mzi.json](../configs/probe/mzi.json) 保留早期布局供对照。两份配置默认均未确认现场基准，网络地址只用作占位。

## 在新克隆上开发

在仓库根目录使用 Python 3.11 或更高版本。离线测试无需机械臂、相机、厂商 SDK 或任何现场文件。

```bash
python3.11 -m venv .venv-mzi
.venv-mzi/bin/python -m pip install -e 'hardware/id1_pick_place[test]'
export ROBOT_ARM_PYTHON="$PWD/.venv-mzi/bin/python"
./run-mzi-autoarm --help
./scripts/test_mzi_offline.sh
```

[离线测试脚本](../scripts/test_mzi_offline.sh) 明确列出可移植的用例。两套布局都使用模拟相机配置检查六件顺序、目标占用、连续逆解和回位。其余用例覆盖新鲜帧、七轴运动学、间距、夹持状态、试算拒绝和错误处理。部分测试使用名义 MuJoCo 模型和模拟控制器。它们无法验证真实制动距离、动态碰撞、线缆净空、抓力或落点精度。

完整测试目录还保留了依赖私有标定和历史记录的现场回归测试。直接对整个目录运行 pytest 或使用历史场景 replay 需要对应的现场资料。新克隆可直接运行上方列出的离线套件。

## 并行开发入口

| 方向 | 程序 | 建议先验证 |
| --- | --- | --- |
| 整批顺序与姿态 | [mzi_autoarm.py](../hardware/id1_pick_place/mzi_autoarm.py)、[sim_batch.py](../hardware/id1_pick_place/arm/sim_batch.py)、[sim_sequence.py](../hardware/id1_pick_place/arm/sim_sequence.py) | 首拍后选定顺序、观察位与夹法。分开比较持件横移和空爪转场的耗时、关节变化与扫掠范围 |
| 七轴预测与发令 | [autoarm.py](../hardware/id1_pick_place/arm/autoarm.py)、[native_linear.py](../hardware/id1_pick_place/arm/native_linear.py)、[xarm.py](../hardware/id1_pick_place/arm/xarm.py) | 核对关节种子、MoveJ 和 MoveL 分支、速度曲线与实际关节反馈 |
| 视觉与抓放 | [mzi_six.py](../hardware/id1_pick_place/mzi_six.py)、[pick_place.py](../hardware/id1_pick_place/arm/pick_place.py)、[camera.py](../hardware/id1_pick_place/arm/camera.py) | 批次首末拍、逐件 D435 对中测深、试提验抓和释放状态 |
| 时序与回放 | [joint_trace.py](../hardware/id1_pick_place/arm/joint_trace.py)、[mzi_compare.py](../hardware/id1_pick_place/mzi_compare.py) | 分别计时试算、实际运动、停稳、夹持确认和跨件初始化。未完成的段不能算到位 |

控制器执行每段前仍要根据实时起点复核。静态 TCP 点查询、整段无运动试算和真实运动故障分开记录。若首次试算返回 24，只在状态和参数复核通过时对原指令做一次同参试算。真实动作不重发。[模拟控制器回归测试](../hardware/id1_pick_place/tests/test_mzi_preview_offline.py) 同时覆盖复核通过和再次拒绝。

## 现场资料边界

- 相机内外参、手眼标定、设备配置、七轴连杆拟合文件、现场图像和原始日志均留在部署环境。请勿将这些文件加入提交。控制程序使用的模型校验保持开启，实机缺少匹配的标定时应停止。
- 现场历史回放需要 `config/local/`、`config/site/`、`arm/mzi_fk.json`、场景记录及棋盘和双相机验证记录。具体文件约定见 `mzi_six.evidence` 和 `mzi_sim_replay.inputs`。现场运行还需独立的受监督硬件配置和现场验收。
- `run` 子命令会进入实机流程。开发时使用上方离线用例。保留现场确认、静止检查、夹持验证和停机处理。机械动作完成、顶标达到容差、光路调通分别验收。

源码从 robot-arm-control 的 `5466ee4` 主线整合，现场交接记录的 MZI 来源为 `mzi-network-assembly` 的 `f2806f5`。Platform 迁移依据见 [ENGINE.md](../hardware/id1_pick_place/ENGINE.md)。关节转场和局部笛卡尔定位参考 [AUTO-Arm](https://github.com/AutoArm/AUTO-Arm/blob/main/interferometer.py)。
