# G2 夹爪与抓取试提

命令从项目目录运行，现场配置及物理空间需要先核验。诊断接口要求固件状态接口可用，记录原始状态、使能状态、开口、故障与固件版本。夹爪状态 `grasping` 不能独立证明物体离开台面。

```bash
cd /home/xinlei/Data/AIDROL/PickPlaceTest/arm-hardware-test
conda activate robot-arm-control
python main.py gripper-status-test --hardware config/local/hardware-tcp172.yaml
python main.py gripper-test --hardware config/local/hardware-tcp172.yaml --supervised --gripper-object --authorize-gripper
python main.py approach-test --hardware config/local/hardware-tcp172.yaml --task config/local/task-tcp172.yaml --profile conservative --supervised --authorize-arm --authorize-gripper
python main.py pick-test --hardware config/local/hardware-tcp172.yaml --task config/local/task-tcp172.yaml --profile conservative --supervised --authorize-arm --authorize-gripper
```

`gripper-test` 在未配置已验收力上限时，要求对本次力命令输入 `FORCE 25` 才能测试；它不会将力设置标记为已验证。监督式下降和抓取按观察、ALIGN、水平转移（含 yaw）、下降和试提阶段授权，首次进入各阶段时确认实际路径及净空并输入 `MOVE`。ALIGN 阶段内的后续 RGB 修正自动执行。`approach-test` 使用 `motion.approach_test_clearance_mm` 作为抓取 TCP 上方的非接触距离。`pick-test` 试提 30 mm 后停住，确认物体离台并安全夹持后输入 `CONFIRM LIFTED`。其他输入、取消或状态异常将终止验证，禁止继续水平搬运。

上述命令显式选择低速 `conservative`。完成现场速度验收后，省略 `--profile conservative`，两个入口使用配置中的常规 `candidate` 档。

现场须核对 G2 固件与 SDK 状态接口、张开及闭合位置、速度、夹持力、真实夹持点、负载与质心、实际路径和停止功能。宽度范围 `held_mm` 可留空；开口读数仍被记录并用于试提前后的变化检查。监督模式保留控制器限位和 IK，实际路径的障碍物和净空由操作员确认。`safety.arm_motion_enabled`、`safety.gripper_motion_enabled` 及命令行授权均须满足原有条件。正式下降和抓取仍须完成手眼、TCP、夹持力、路径及停止功能验证，并如实配置相应标志和力上限。

默认 `trial_lift.verification_mode: manual`，试提期间不采集相机。人工确认结合 G2 状态判断物体离台，但不测量物体滑移。抓取记录中的 `pregrasp_estimate` 位姿来自抓取前锁定结果，不能作为跨进程放置续接的视觉观测。旧版深度验证可通过 `verification_mode: rgbd` 明确选择，且需要配置其滑移阈值。

本功能尚未在实机验证。确认不同固件对原生状态与使能位的实际表现，并在低速、急停可及且有现场操作员监督的条件下逐级检查。
