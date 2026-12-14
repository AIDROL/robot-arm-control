# Michelson sim2real 交接

## 环境与现场文件

仿真使用 Python 3.11 和 Isaac Sim 5.1。复用现有项目环境，新机器可在仓库根目录运行：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-optics.txt
```

Isaac 使用自己的 `python.sh`。默认查找 `~/Documents/isaacsim/isaac-sim-standalone-5.1.0-linux-x86_64/python.sh`，路径不同则设 `ISAAC_SIM_PYTHON`。如果使用已有的仿真环境，设置 `ROBOT_ARM_SIM_PYTHON` 指向其 Python。测试和编译配置时可清掉 ROS 的 `PYTHONPATH`。

实机 Python 需要 [设备依赖](../hardware/id1_pick_place/pyproject.toml)中的 `hardware` 可选组。用实机环境的 Python 运行 `python -m pip install -e 'hardware/id1_pick_place[hardware]'`，再把该解释器路径写到 `hardware/id1_pick_place/config/local/python`，或通过 `ROBOT_ARM_PYTHON` 指定。海康安装 MVS Linux SDK 和随 SDK 提供的 Python 绑定，默认目录 `/opt/MVS`，可用 `MVCAM_SDK_PATH` 指定。D435 由 `pyrealsense2` 取图。

| 在 `hardware/id1_pick_place/config/` 下恢复 | 内容 |
| --- | --- |
| `local/hardware-tcp172.yaml` | 控制器地址、D435 序列号、172 mm TCP、实测负载、夹爪和已验收的运动配置 |
| `local/task-tcp172.yaml` | 控制器状态命令使用的现场任务配置 |
| `local/calibration-tcp172.yaml` | D435 手眼外参及与控制器匹配的 TCP |
| `site/hik_intrinsics.npz` | 海康内参，含 `K`、`D`、`image_size` |
| `site/hik_camera_to_base.json` | 海康到基座的外参、桌面参考 Z 和匹配内参文件的 SHA-256 |

这些标定、设备信息和相机采集记录按现场交接，保存在 Git 忽略目录。换相机、挪动相机或更改 TCP 后，先核对[标定导入](../hardware/id1_pick_place/docs/calibration_import.md)和[坐标约定](../hardware/id1_pick_place/docs/coordinate_frames.md)。

## 一轮怎么执行

1. 顶部海康一次扫描全部 ID，保存同一批次的基座系 XY 与偏航。工件初始位置由每轮采集提供。
2. Isaac 从位姿重建实测布局，用虚拟腕部 RGB-D 完成精定位、抓取、试提、搬运、落台和撤离。全部摆放通过且无意外接触才输出交接路点。
3. 启用 `--execute` 时，海康会复拍确认工件仍在对应位置。xArm 从实际关节位姿预检整轮，采用仿真的观察位和搬运几何，并按 D435 实测修正抓取。每件在下降前确认一次 `GRASP`，通过 30 mm 试提后才水平搬运。
4. 仿真失败、标签缺失、复拍差异过大或控制器拒绝路径时停止。交接的是基座系路点，执行时间按实机的控制器和速度配置确定。

## 日常只改一份任务文件

Probe 文件位于 `configs/probe/`，每件器件的状态和设置保存在同一个 JSON 的 `markers` 内。命令行的 `--problem` 参数仍用于显式指定任意一份 Probe JSON，已有运行记录可按原格式回放。

| [michelson.json](../configs/probe/michelson.json) 字段 | 修改内容 |
| --- | --- |
| `assembly_order` | 依次摆放的 ID，目前为 22、21、04 |
| `markers.<ID>.target` | 标签最终的基座 XY，单位 mm，偏航角单位 ° |
| `height_above_table_mm`、`overhead.base_mounting_height_mm` | 标签印刷面、机械臂基座安装面分别距桌面的高度。目前约 207 mm 和 8 mm |
| `grasp.marker_to_pinch_mm`、`grasp_yaw_adjustment_deg` | 顶标到夹持中心的偏移、夹爪闭合轴相对标签侧向的调整。当前夹持点在标签下约 40 mm |
| `simulation_marker_yaw_in_body_deg`、`splitter_plane_in_marker_deg` | 分光器标签在模型上的贴装方向、分光面相对标签的方向 |
| `workflow.speed_scale` | 实机速度倍率，默认 1，范围 1 到 3，控制器仍会检查 |
| `workflow.scene_match_xy_mm`、`workflow.scene_match_yaw_deg` | 初扫和实机前复拍的允许差值，默认 4 mm 和 3° |
| `workflow.simulation_air_speed_scale` | 可选的仿真阶段倍率，支持 `lift`、`transfer` 和 `retreat`，范围 1 到 1.25 |

`simulation_tool` 保存仿真采用的 TCP、手眼和净空参数，程序会核对现场配置。布局与模型使用 `configs/optical_setups/michelson_fixed_fat.json`。实机标定改动要重新确认仿真与硬件一致。

## 验收、回放与故障定位

每轮先看 `runs/<本轮>/workflow.json`。初扫位姿在 `capture/overhead.json`，照片可用时同目录保存。仿真结果在 `isaac/result.json`，轨迹在 `isaac/physx-trajectory.npz`，交接路点在 `handoff.json`。实机分段结果和控制器拒绝原因记录在 `hardware/id1_pick_place/logs/`。

```bash
RUN_DIR=runs/你的运行目录
bash simulation/isaac/run_isaac_michelson_replay.sh --folder "$RUN_DIR/isaac"
.venv/bin/python scripts/benchmark_michelson_motion.py "$RUN_DIR/isaac"
env -u PYTHONPATH .venv/bin/python -m unittest discover -s tests
```

控制器不是 Ready 时先用 `hardware/id1_pick_place/run-id1 status` 复核。`PICKUP_OUTSIDE_VERTICAL_REACH` 表示海康初扫的取料点超出了当前净空高度下竖直夹爪的模型可达上界。把报出的器件向基座移近，再启动新一轮初扫和仿真。查看 `isaac.log` 可区分显存不足、抓取失败和落台支撑不稳定。仿真使用 11 N 的磁吸力代理，并在稳定落台后把底座固定在实测达到的仿真位姿。实机工作空间和摆位泛化需要现场验证。

样例初扫的撤离提速验证中，三件均摆放成功、无意外接触，三次空爪撤离合计由 8.41 秒变为 6.95 秒，最大 XY 误差 2.60 mm。实机默认倍率为 1。带载段的联合提速试验曾未通过放爪前的稳定支撑条件。

## 后续光学闭环

`./run-michelson` 针对现有三件实机工件。完整五件装配和固定 FAT 光学闭环保留在 Isaac 仿真中，使用实际仿真落位和探测面图像：

```bash
bash simulation/isaac/run_isaac_michelson.sh \
  --config configs/optical_setups/michelson_fixed_fat.json \
  --stage full --output runs/michelson-fixed-fat
```
