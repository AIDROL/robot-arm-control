# 坐标约定

齐次矩阵 T_parent_from_child 将 child 点映射到 parent。B 是机械臂 Base，E 是末端法兰，T 是控制器 TCP，C 是 D435 Color Optical Frame，M 是 ArUco 标记，P 是夹持中心。控制器零 TCP 偏移时 E 与 T 重合。

T_base_from_marker = T_base_from_tcp × T_tcp_from_camera × T_camera_from_marker。内部平移用米、角度用弧度，配置使用毫米及角度。M 的正向为中心指向有序角点 0、1 边中点的方向，Z 轴向上。目标 XY 是标记中心在 Base XY 的投影，目标 yaw 是该正向在 Base 平面的角度。

当前现场控制器 TCP 沿法兰 Z 偏移 172 mm，正式作为抓取参考点。TCP 到夹持中心附加补偿为 0 mm；不得再叠加 173.5 mm 或 1.5 mm。实际夹持点偏差及标记表面到夹持点的 20 mm 均尚未验证。工具包络、工作空间与路径必须按此 TCP 实测。
