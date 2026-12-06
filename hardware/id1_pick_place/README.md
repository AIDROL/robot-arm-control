# ID 1 实机抓放

这是 xArm 7、G2 夹爪、顶部海康和腕部 D435 的现场抓放目录。入口是 `run-id1`，编辑 `task-id1.yaml` 即可修改本轮任务。项目沿用已跑通的 **172 mm TCP** 和原手眼标定。

## 运行

从本目录打开终端：

```bash
./run-id1 check
./run-id1 status
./run-id1 locate
./run-id1 run
```

- `check` 离线解析任务、检验配置和标定文件。它不连接相机或控制器。
- `status` 只读检查控制器能否返回停稳位姿，并打印状态、模式、故障码和命令队列。
- `ready` 只恢复就绪。已就绪时直接返回，状态 `5` 按就绪恢复条件处理，状态 `4` 须有上一轮软件停止记录，并在现场终端确认。
- `locate` 只用顶部海康读标签，输出基座 XY、朝向及相对放置目标的偏差。它不连接控制器。
- `run` 先只读核对控制器状态，默认再用海康取本轮粗定位，到观察位后用 D435 精定位。确认 xArm Studio 显示 Ready、整轮路径净空后运行。启动时先检查 D435 的 RGB-D 帧，首次取帧超时会在使能机械臂前重启相机流并再试一次。

默认自动移到观察位、对准并转腕，到工件上方暂停。确认夹指对正且下降及搬运路线有净空后，在终端输入一次大写 `GRASP`。程序随后下降闭爪，检查 G2 夹持 3 秒并试提 **30 mm**。试提到位且夹持反馈和开度通过检查后，自动搬运、放置、撤离。试提结论依据机械臂到位和 G2 反馈。

需要逐段确认时，运行 `./run-id1 run --step-by-step`，按提示输入 `MOVE`，试提后目视确认工件离台且夹稳，再输入 `CONFIRM LIFTED`。

## 运动衔接

到观察位时先取得净空高度，再用一条笛卡尔指令同时完成平移和姿态调整。到位停稳后开始 D435 精定位。下探时，抓取和放置都会先快速垂直走到目标上方的净空高度，再以接近速度执行最后一段。这套台架的净空距离为 40 mm，抓取末段使用 30 mm/s，放置末段使用 5 mm/s。

合并路径和快速下探已经过离线验证，首次实机复核可使用 `--step-by-step`。`combine_observation_motion: false` 恢复分开的转腕和平移，省略 `clearance_transit_mm_s` 使用原接近速度。

## 运动时看相机

在抓放终端运行 `./run-id1 run --preview`。在 Ubuntu 桌面另开两个终端，分别执行下面的命令打开本地 OpenCV 窗口。

```bash
./run-id1 view-hik
./run-id1 view-d435
```

查看命令可先启动，等本轮出图。海康粗定位完成后开始预览，D435 显示腕部 RGB 画面。窗口读取抓放进程发布的最新图像，在窗口里按 `Q` 或 Esc 关闭。每轮的 `preview/hik.json` 和 `preview/d435.json` 记录出图帧数。运动日志中 `motion_speed_feedback` 记录各段控制器回报的采样峰值。

## 控制器就绪

状态反馈为 `5` 时，控制器处于 `MODE_CHANGED`。可以在 Studio 恢复 Ready，再用 `./run-id1 status` 只读复核。确认现场净空后，也可以显式运行 `./run-id1 run --recover-ready`。

带这个选项时，程序会核对模式 0、七轴已使能、故障码和命令队列均为零，检查停稳、TCP 和负载读回，然后仅针对状态 `5` 发送一次 `set_state(0)`。控制器确认 Ready 后，按本次选择的确认方式进入抓放。遇到暂停、停止、告警、状态不一致或恢复失败时，本轮结束并写入就绪检查日志。普通 `run` 和 `status` 使用只读就绪检查。

## 再跑一轮

先看 `./run-id1 status`。状态 `2` 且 `ready: true` 时，直接运行 `./run-id1 run`。如果只想先恢复就绪，运行 `./run-id1 ready`。

对于任务取消、未收到运动确认，或者抓取下降前 D435 深度测量超时产生的软件 Stop，`ready` 会查找最近一轮实机记录。若日志确认了这类停止且当时没有夹持工件，并且现场已经核对无急停或保护停止，可以按提示输入 `READY`。脚本复核控制器模式、使能、故障、队列、TCP 和负载后，单独发送一次就绪请求。恢复完成后再单独运行抓放。来源不明的停止、夹着工件或现场仍有安全停止时，请在 Studio 核对和处理。

## 自定义任务

| 参数 | 作用 |
|---|---|
| `source.mode: hik` | 每轮使用顶部海康实时取得标签粗定位。 |
| `source.mode: manual` 和 `source.manual_xy` | 用手填基座 X、Y 作为取料粗定位，单位 mm。到观察位仍用 D435 精定位。 |
| `target.x_mm`、`target.y_mm`、`target.yaw_deg` | 工件标签放下后的基座 X、Y 和朝向。当前放置高度沿用抓取时的相对高度，适用于同高支撑面。 |
| `profile.*_mm_s`、`profile.*_mm_s2` | 分别设置观察、对准、平移、下降、试提和提升的速度与加速度。 |
| `motion_speed_limit_mm_s` | 本任务的 TCP 平移速度上限。省略时使用现场硬件配置中的平移速度上限。 |
| `combine_observation_motion`、`clearance_transit_mm_s` | 观察位的平移和姿态合并开关，以及净空高度以上的下探速度。 |
| `wrist_speed_deg_s`、`release_speed_mm_s` | J7 转速和最后一段放置下降速度。 |
| `wrist_acceleration_deg_s2` | J7 转腕加速度。省略时使用现场硬件配置中的关节加速度。 |
| `grasp_yaw_adjustment_deg` | 夹爪闭合轴相对标签 Y 轴的角度。ID 1 当前使用 0°。 |
| `overhead.marker_plane_z_mm` | 固定相机从像素换算基座 XY 时采用的标签印刷面高度。当前使用手量估计 **99.5 mm**。 |

如需几套任务，可复制一份 YAML 后用 `./run-id1 check --task 路径/任务.yaml` 和 `./run-id1 run --task 路径/任务.yaml`。每次运行会把实际采用的粗定位、硬件配置和事件记录到独立的 `logs/` 子目录。

## 环境与记录

`run-id1` 依次使用环境变量 `ROBOT_ARM_PYTHON`、保存在 `config/local/python` 的 Python 可执行文件路径、终端里的 `python3`。海康 SDK 默认位于 `/opt/MVS`，也可以用 `MVCAM_SDK_PATH` 指定。使用已有的 Python 环境即可。

- `config/local/` 保存本台实机的 `hardware-tcp172.yaml`、`task-tcp172.yaml` 和 `calibration-tcp172.yaml`。
- `config/site/` 保存配套的 `hik_intrinsics.npz` 和 `hik_camera_to_base.json`。现场标定、运行日志与原始记录保存在本机。
- `ENGINE.md` 记录诊断命令、近端测试和坐标约定。新克隆可用合成配置运行 `python main.py self-test`，用 `python -m pytest` 验证离线测试。实机命令要求本机标定文件。
