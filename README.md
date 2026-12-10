# Michelson sim2real

这个仓库用 xArm 7、G2 夹爪、海康顶部相机和腕部 D435 搭建 Michelson 实验。当前实机任务摆放 ID 22、21 两只镜架和 ID 03 分光器，预留激光源与探测器。Isaac 中保留完整光学布局与固定 FAT 调节，用于后续对齐实验。

## 项目演示

[![点击观看五件装配与固定 FAT 调节的 Isaac 回放](docs/media/fixed-fat-michelson-replay.jpg)](docs/media/fixed-fat-michelson-replay.mp4?raw=true)

视频展示 Isaac 中完成五件光学器件的抓取和装配，以及固定 FAT 根据探测器图像自动调整两只镜架的过程。装配以 5 倍速回放，光学调节以原速回放。

| 仿真验证 | 结果 |
| --- | --- |
| 五件装配 | 5/5 成功，最大 XY 放置误差 0.83 mm，无意外接触 |
| 条纹可见度 | 装配后 0.00016%，首次反馈修正后 98.22%，最终两种仿真分辨率均达到模型显示上限 100% |
| 三件 sim2real 离线验收 | 使用海康初扫重建场景，3/3 仿真摆放成功，最大 XY 误差 1.26 mm，无意外接触 |

![五件装配后及固定 FAT 调节后的仿真探测面扫描](docs/media/fixed-fat-phase-scan.png)

## 每轮运行

从仓库根目录运行：

```bash
./run-michelson --offline configs/examples/overhead.json  # 用样例位姿离线验证
./run-michelson                                         # 海康初扫并仿真
./run-michelson --execute                               # 仿真通过后预检并摆放
```

实机装机和标定验收完成后，每轮连接海康、D435 和 xArm，确认 Studio 显示 Ready、夹爪为空且三个标签都在海康画面内。用交互终端运行 `./run-michelson --execute`。仿真、复拍和控制器预检通过后开始实机流程，每件在下降前需输入一次 `GRASP`。取料位置由海康每轮重新测量。

| 路径 | 用途 |
| --- | --- |
| [configs/probe/michelson.json](configs/probe/michelson.json) | Probe 任务配置，统一管理每件镜架的状态、摆放顺序、点位、标签、夹持和速度 |
| [simulation/isaac/](simulation/isaac/) | PhysX 完整摆放、视觉和回放 |
| [simulation/mujoco/](simulation/mujoco/) 和 [assets/](assets/) | xArm、G2 与光学器件的场景、运动学和物理模型 |
| [hardware/id1_pick_place/](hardware/id1_pick_place/) | 两台相机、xArm SDK、设备诊断和受监督执行 |
| `runs/` | 每轮的初扫、冻结配置、仿真验收及路点交接文件 |

[交接手册](docs/handoff.md)包含安装、任务字段、回放和故障定位。[实机诊断](hardware/id1_pick_place/README.md)包含相机交叉验证和控制器恢复。
