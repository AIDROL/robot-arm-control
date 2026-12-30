# 六件 MZI 的光心、装配和抓放范围

本页记录离线设计。实机配置仍保留原始测高和工作区，未发出控制器指令。仿真分别判断底座能否放下、夹爪能否搬运、光线能否在屏上同向重合。通过前两项仍可能需要调光。

## 查看与复现

macOS 交互查看用第一条命令。其余命令使用本项目已有 Python 环境，渲染需要 OpenGL。场景导出请使用新目录。

```sh
.venv/bin/python .venv/bin/mjpython -m simulation.mujoco.bench_scene --mode mzi --view
.venv/bin/python -m simulation.mujoco.bench_scene --mode mzi --output runs/mzi-near --render
.venv/bin/python -m simulation.mujoco.bench_scene --mode mzi --screen far --output runs/mzi-far --render
.venv/bin/python -m simulation.mujoco.bench_scene --mode mzi --usb --output runs/mzi-usb --render
.venv/bin/python -m simulation.mujoco.bench_grasp_test --sequence --output runs/near-sequence.json
.venv/bin/python -m simulation.mujoco.bench_grasp_test --sequence --screen far --output runs/far-sequence.json
```

名义摆放见导出目录的 `mzi_plan.json`。其中 `target` 是顶标投影，`optical_center_mm` 是通光交点，`support_delta_mm` 是按各顶标原高反推的支承变化量。红线在初始布局中连接经验证的主光线交点，线宽仅供观察。动态仿真中的这些线不随器件运动，放手后请看连续装配报告的 `optics.before`。

## Isaac Sim 对齐基准

以下 JSON 来自本版 MuJoCo 名义场景，可在另一台机器上直接读取。它们记录了初始设计，连续抓放之后的偏差见下文。重新导出时请用同一次运行的两个文件。

| 场景 | 工作台、机架、内参和顶标 | 光心、法向、底座、通光检查 |
| --- | --- | --- |
| 近屏 | [survey.json](reference/mzi/near/survey.json) | [mzi_plan.json](reference/mzi/near/mzi_plan.json) |
| 远屏 | [survey.json](reference/mzi/far/survey.json) | [mzi_plan.json](reference/mzi/far/mzi_plan.json) |

- 对齐到 MuJoCo 的右手世界坐标时，长度单位为米，Z 向上。Base 原点在世界坐标 (0, 0, 0.808)，台面为 Z = 0.800。若 Isaac 使用不同的世界原点，需再应用两世界之间的刚体变换。
- 对 `survey.json` 中的 Base 点，例如 `marker_xyz_mm` 和 `fixtures` 的角点，转换式为 `(-y/1000, x/1000, 0.808 + z/1000)`。轴对齐包围盒转换后应重排各轴的最小与最大值。
- 对 `mzi_plan.json` 中的 `optical_center_mm`，转换式为 `(-y/1000, x/1000, 0.800 + z/1000)`。分光器的 `axis` 是结合面法向。所有方向向量只旋转为 `(-ny, nx, nz)`。近屏 ID04 的光心应为 (0.220, −0.220, 0.935) m，法向约为 (−0.707107, 0.707107, 0)。
- 本次记录仅在 MuJoCo 验证。Isaac 端应先核对世界坐标与光心，再比较图像和动力学。

## 采用的约定

- [ROE 1.7](../configs/optical_setups/roe/roe_bench_v1.7.json) 和 [CROB 1.3](../configs/optical_setups/roe/crob_0_init.json) 来自提供的两个 JSON。报告保留 SHA-256。也可用 `--crob` 指向同版本文件和同目录的 ROE。未使用占位停放点。CROB 的 1000 × 1200 mm 是约束区，实际网格仍是 AFT2012。CROB 的 XY 暂与 Base 同向，桌面 Z 为 0，对应 Base Z = −8 mm。
- 旧 [左屏任务](../configs/probe/mzi-left-screen.json) 给出的矩形作为光线路径的设计节点。CROB 偏航为顶标朝向减 90°。光心等于底座底面中心加旋转后的局部偏移。规划先选光心再反算底座，假设顶标正下方为底座中心。旧任务和下表的角均为从 Base +X 至标签上边中点方向的角。
- ID04、05 采用 ROE 分光立方，ID21、22 暂用可移动无系绳反射镜 O01-MA-02、03 的参数。标签沿用现场编号。若实物接线，需要根据实测线缆锚点和初始位置另加系绳约束。相机架、立柱、底座、线缆和台边按[台面配置](wdit2012.md)检查，ROE 有向矩形按完整尺寸、局部中心和 5 mm 余量检查。CROB 线缆区禁止摆放但允许通光，基座区同时限制两者。
- ID01 是现有可移动短光源代理，出光面局部 Y 为 +4 mm，采用现有 80 × 80 mm 底座。ROE 长激光器的出光点前伸 167.5 mm，直接套用会越过相距 160 mm 的首块分光器。ID02 采用仿真外屏前表面 Y = +37 mm、90 × 90 mm。两项均需实测。激光束直径和发散度暂借用 ROE。没有把固定激光器的真实占位、系绳或磁吸状态视为已标定。
- MBS1455-A CAD 两半的结合面为 x+y=0。按局部 Z 转 90° 后，框架与载具平行，底面落在载具局部 Z = −50 mm，结合面法向为 (−1, 1, 0)/√2。两只立方中心 XY 都为零。镜片后肩 Y = 9.364 mm，按 ROE 将反射面装到 Y = 12 mm，圆片厚度由差值推定，顶丝回退约 0.2 mm。照片模式保留原始顶标高度。另一套五件 Michelson 实验沿用独立安装参数。

## 近屏候选

为让六个标记保留在海康视野内，左屏光学节点相对原布局沿 Base 平移 (+25, +110) mm，两臂的 200 × 150 mm 间距保持不变。全幅畸变图在近屏和远屏均识别 6 个码。下表单位为 mm 和度。

| ID | 底座 XY | 顶标方向 | CROB 偏航 | 光心 XY | 顶标距桌面 | 相对原高 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| 01 | −384, −220 | 0 | 270 | −380, −220 | 203.00 | +2.72 |
| 04 | −220, −220 | 0 | 270 | −220, −220 | 217.80 | +20.47 |
| 21 | −11.515, −211.515 | −135 | 135 | −20, −220 | 213.10 | +12.83 |
| 22 | −228.485, −378.485 | 45 | 315 | −220, −370 | 213.10 | +14.80 |
| 05 | −20, −370 | 0 | 270 | −20, −370 | 217.80 | +19.79 |
| 02 | 177, −370 | 180 | 90 | 140, −370 | 193.00 | −8.32 |

远屏仅将 ID02 的底座和光心 X 各增加 150 mm。所有光心设计高度为 135 mm。上表只描述支承高度应如何变化，现有杆件调节余量和夹爪实际夹持面仍需测量。

ID01、04、21 超出旧 USB 作业带的包络约束。离线排序工具 [six_layout.py](../hardware/id1_pick_place/six_layout.py) 可显式加 `--optical`，它使用与 `bench_scene --mode mzi --usb` 相同的近屏方案，在原工作区内只沿 X 平移 60 mm。该方案在当前相机外参下只看到 01、04、21，不能直接用于全景定位。原脚本默认行为、实机探针和控制权限未变。

## 从装配到光线

[规划器](../hardware/id1_pick_place/arm/mzi_optics.py) 依次求主光线与各平面的交点，按镜面反射公式更新方向，检查正反面、入射角、保守光束半径和通光孔径。MuJoCo 用射线检查实体壳体、安装框和光屏。名义两臂的几何总长近屏各 670 mm，远屏各 820 mm。沿用旧顶标高度，即使已修正分光器朝向，首块分光器与激光仍相差 17.749 mm，超出 10.5 mm 半口径。仅调整高度时，光线会偏离两镜中心 12 mm，计入投影光斑后余量为负。

连续装配从六件均偏离目标 +25 mm 的模拟起点开始，按 X 递增逐个搬回。运动中不重置关节或器件。每次重新读取当前顶标位置和朝向，规划时将静止的底座视为直立贴台，动力学中保留接触压缩和倾角。每轮都检查抓取、试提、离台、落座、放手和退回。此测试覆盖局部移位，未用尚未测得的真实取料场景。

| 量 | 近屏 | 远屏 |
| --- | ---: | ---: |
| 连续完成的放置 | 6 | 6 |
| 最大底座 XY 误差 mm | 0.648 | 0.636 |
| 最小搬运离台量 mm | 38.938 | 38.921 |
| 放手后两主光线在屏上间距 mm | 1.255 | 1.385 |
| 放手后两主光线夹角 mrad | 2.050 | 1.212 |
| 双镜理想微调后的几何路长差 mm | 0.733 | 0.872 |

[微调求解](../simulation/mujoco/mzi_alignment.py) 在两镜面心固定、俯仰和偏航各 ±4° 的假设下同时减小位置和方向差。两轮均在 0.53° 以内找到几何重合解。两轮是独立组装，微调量不能直接互用。求解会再次检查孔径和镜架遮挡，未模拟调整电机、真实转轴偏心、折射、相位、偏振或干涉可见度。调后公共光斑也可能偏离屏中心。实际应根据同一次装配的近远屏观测闭环修正。

## 抓取工作空间

![分光立方的抓放采样与协议约束](media/mzi-workspace.png)

```sh
.venv/bin/python -m simulation.mujoco.bench_workspace --output runs/reach-old
.venv/bin/python -m simulation.mujoco.bench_workspace --height-mm 217.8 --output runs/reach-raised
.venv/bin/python -m simulation.mujoco.bench_workspace --mzi --screen near --output runs/reach-layout
.venv/bin/python -m simulation.mujoco.bench_grasp_test --height-mm 217.8 --xy 125 0 --xy 0 670 --xy 0 675 --both-ways --output runs/reach-contact.json
.venv/bin/python -m simulation.mujoco.bench_grasp_test --mzi-all --both-ways --output runs/all-trials.json
.venv/bin/python -m simulation.mujoco.mzi_alignment runs/all-trials.json --output runs/independent-alignment.json
```

[工作空间扫描](../simulation/mujoco/bench_workspace.py) 固定 ID04 顶标朝向 0°，从 Base 原点沿 16 条射线取半径 100 至 800 mm，步长 25 mm，成功与失败交界处加密至 5 mm，并单独测试 163、533 mm。每个样点分别作为起点和终点测试回程，含接近、下降、双侧接触、试提 40 mm、移动 25 mm、放下、退回。规划阶段夹持后按刚性随动。各高度各取 616 点，其中 228 点同时通过路径、实体净空和协议筛查。下表给出通过的样点范围，角度之间和样点之间不作插值。

| Base 方向 | 原顶标高 197.33 mm | 设计高 217.8 mm | 设计高再加 ROE/CROB 约束 |
| --- | ---: | ---: | ---: |
| +X | 125–470 | 125–470 | 163–460 |
| +Y | 155–680 | 155–670 | 163–533 |
| −Y | 155–560 | 155–560 | 163–533 |
| −X | 无通过点 | 无通过点 | 无通过点 |

[夹爪动力学](../simulation/mujoco/bench_grasp_test.py) 复测部分边界点及六件局部路径。近屏和远屏各 12 次独立抓放通过。ID04 的 +X 125 mm、+Y 680 mm（原高）和 +Y 670 mm（调高）在抓取和放回两向均通过。+X 120 mm 触及底板净空，+Y 再远 5 mm 未找到合格接近路径。−X 受线缆、左立柱和台边限制。运动学失败只说明本次姿态和搜索未通过。

仿真 G2 约在 66 mm 开口接触，ROE 名义值为 65 mm。空载闭合目标 62 mm。ID01 未知磁力按零处理，其余各件按 20 N 在 1 mm 内线性衰减。模拟采用椭圆摩擦锥，接触阻抗比 30。实机抓力、磁座脱离曲线、手眼和样件偏心未标定。保留 CROB 的 163–533 mm 约束并继续逐点查障，不能把孤立成功点拼成实机可达圆环。
