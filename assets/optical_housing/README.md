# Optical Component Housing

The current housing uses the original `highousing.stl` mesh. Its approximate dimensions are 72 × 64 × 108 mm. MuJoCo imports it at a uniform scale of 0.001 to convert millimetres to metres.

- Source mesh [ShrishChou/CAD_Engraver/highousing.stl](https://github.com/ShrishChou/CAD_Engraver/blob/adad25ca4a27f4480518f8484316d1ef3706c73f/highousing.stl)
- Source commit `adad25ca4a27f4480518f8484316d1ef3706c73f`
- The upstream project does not declare a license for the mesh. This repository's license does not cover it.

Interface coordinates are in millimetres in the original, uncentred STL frame.

| Interface | Coordinates and orientation |
| --- | --- |
| Top ArUco tag | ID 0, 24 mm black square, centre (0, 0, 102.35), normal +Z |
| Flat-face ArUco tag | ID 10, 12 mm black square, centre (0, -32.35, 88.1), normal -Y |
| Left grip recess centre | (-33, 0, 88.1), normal -X |
| Right grip recess centre | (33, 0, 88.1), normal +X |
| Pinch centre | (0, 0, 88.1) |

The ±X grip faces are recessed 3 mm from the outer faces at X = ±36 mm, leaving 66 mm between the contact surfaces. The upper faces at Y = ±32 mm are flat. The side tag is on the -Y face, clear of the grip recesses. The tags use separate, non-colliding geometry.

The `simulation.mujoco.stl_preview` module loads the mesh with tags and interface reference points. Use `--bare` to inspect the original mesh. The preview checks visual and interface geometry with contact disabled.

The grasp and collision geometry comes from `simulation/mujoco/selected_housing.py` and is exercised by the Isaac bench pick-and-place workflow. See the [project handoff guide](../../docs/handoff.md) for run commands.
