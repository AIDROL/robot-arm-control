# Michelson sim2real

这个仓库用 xArm 7、G2 夹爪、海康顶部相机和腕部 D435 搭建 Michelson 实验。当前实机任务摆放 ID 22、21 两只镜架和 ID 03 分光器，预留激光源与探测器。Isaac 中保留完整光学布局与固定 FAT 调节，用于后续对齐实验。

从仓库根目录运行：

```bash
./run-michelson --offline configs/examples/overhead.json  # 用样例位姿离线验证
./run-michelson                                         # 海康初扫并仿真
./run-michelson --execute                               # 仿真通过后预检并摆放
```

第三条命令需要现场设备、已验收的标定、xArm Studio Ready 和交互终端。每件在下降前输入一次 `GRASP`。同一条命令适用于不同的摆位，每轮根据海康新测的位姿启动规划。

| 路径 | 用途 |
| --- | --- |
| [configs/problems/michelson.json](configs/problems/michelson.json) | 任务入口，统一修改摆放顺序、点位、标签、夹持和速度 |
| [simulation/isaac/](simulation/isaac/) | PhysX 完整摆放、视觉和回放 |
| [simulation/mujoco/](simulation/mujoco/) 和 [assets/](assets/) | xArm、G2 与光学器件的场景、运动学和物理模型 |
| [hardware/id1_pick_place/](hardware/id1_pick_place/) | 两台相机、xArm SDK、设备诊断和受监督执行 |
| `runs/` | 每轮的初扫、冻结配置、仿真验收及路点交接文件 |

[交接手册](docs/handoff.md)包含安装、任务字段、回放和故障定位。[实机诊断](hardware/id1_pick_place/README.md)包含相机交叉验证和控制器恢复。
