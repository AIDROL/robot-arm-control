# RealSense D435 visual mesh

Derived from [RealSense ROS d435.dae](https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/meshes/d435.dae), Git blob `0ed32368fc5ba6912be530395a72553de9f21d9e`. See [model.json](model.json) for original SHA-256, bounds and triangle counts. [Apache License 2.0](LICENSE). The [D435 description](https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/urdf/_d435.urdf.xacro) supplies the nominal offsets. Copyright 2023 RealSense, Inc.

[Conversion](../../scripts/convert_d435.py) removes degenerate triangles and duplicate positions, generates indexed arrays in metres and groups existing faces for approximate case, bezel and lens colors. The single-color source does not prescribe these finishes. [Assembly](../../simulation/mujoco/wrist_assembly.py) places the mesh on the AD1100V1 plate, adds a separate collision box and retains the project's candidate hand-eye transform.

The separately available [D400-series SolidWorks files](https://dev.realsenseai.com/docs/stereo-depth-camera-d400/) are not needed to run or regenerate this mesh.
