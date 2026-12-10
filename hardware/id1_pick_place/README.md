# Michelson 实机诊断

日常摆放从仓库根目录运行 `./run-michelson --execute`。设备环境、标定和任务参数见 [sim2real 交接](../../docs/handoff.md)。本目录提供下层的诊断、控制器预检和单件验收。

## 相机和控制器

在本目录运行：

| 命令 | 用途 |
| --- | --- |
| `./run-id1 check` | 离线检查任务与标定 |
| `./run-id1 locate` | 海康一次定位全部器件 |
| `./run-id1 layout` | 在海康图像标注放置目标和标签 +X，可用 `--image` 读取保存的图 |
| `./run-id1 crosscheck` | 机械臂停稳时用两台相机读同一标签，记录基座系差值 |
| `./run-id1 status` | 只读检查控制器的状态、模式、故障码和队列 |
| `./run-id1 plan --smooth` | 使用现场初扫和控制器只检查模式，预检整批名义路线 |

顶部海康提供粗定位。到观察位后，D435 用深度和标签角点修正基座系抓取位姿。`ready: true` 对应就绪反馈状态 2。遇到状态 5 时先在 Studio 核对并恢复 Ready，再用 `status` 复核。状态 4 要查清停止来源和夹持状态。只有日志可确认是程序发起且没有夹持的停止，`./run-id1 ready` 才会在终端确认和控制器复核后尝试恢复。

## 单件验证和预览

现场单件验证可运行：

```bash
./run-id1 check --part 22 --smooth
./run-id1 run --part 22 --smooth --step-by-step --preview
```

逐段验证需要按提示输入 `MOVE`，试提 30 mm 后，目视确认工件已离台且夹稳，再输入 `CONFIRM LIFTED`。历史 ID 1 夹具可用 `--task task-id1.yaml` 显式选用。改独立任务时，目标和速度写在该任务 YAML 中。

抓放使用 `--preview` 时，另开终端用 `./run-id1 view-hik` 和 `./run-id1 view-d435` 打开本地 OpenCV 画面。窗口读取抓放进程发布的最新帧。

每轮保存到本目录的 `logs/`。整批预检看 `*-batch-plan/plan.json`。控制器拒绝时检查阶段、目标 TCP 和速度。速度检查返回 24 时，程序会尝试降低相关阶段的速度，其他拒绝原因会终止任务。抓放的 `events.jsonl` 记录确认、实测速度、夹持和试提结果。

- [控制引擎和离线自检](ENGINE.md)
- [现场验收](docs/commissioning.md)
- [标定与坐标系](docs/calibration_import.md)
