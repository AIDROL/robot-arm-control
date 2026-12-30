#!/usr/bin/env bash
# Portable MZI suite. No cameras, controller, bench calibration or archived runs.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../hardware/id1_pick_place"
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
exec "${ROBOT_ARM_PYTHON:-python3}" -B -m pytest -q \
  tests/test_geometry.py \
  tests/test_bench_layout.py \
  tests/test_hardware_problem.py \
  tests/test_mzi.py \
  tests/test_network_camera.py \
  tests/test_mzi22_transfer.py \
  tests/test_mzi_redundancy.py \
  tests/test_w14_diagnostics.py \
  tests/test_sim_clearance.py \
  tests/test_sim_joint.py \
  tests/test_native_speed_200_cli.py::test_six_profile_exclusions \
  tests/test_mzi_measured_heights.py::test_measured_top_planes_leave_original_tolerances_and_permissions \
  tests/test_mzi_measured_heights.py::test_per_tag_skip_remains_conditional_on_geometry \
  tests/test_mzi_entry_g2.py::test_unknown_load_no_trim \
  tests/test_mzi_fast_empty.py::test_empty_eligibility_before_sdk_motion \
  tests/test_mzi_fast_empty.py::test_fast_flag_never_increases_other_stages \
  tests/test_six_layout.py \
  tests/test_mzi_view_geometry.py \
  tests/test_mzi05_empty.py::test_replay_01_to_05 \
  tests/test_mzi05_empty.py::test_disabled_rejects_all_nine_views_without_commands \
  tests/test_usb_after_settle.py \
  tests/test_strokes.py \
  tests/test_incomplete_comparison.py \
  tests/test_mzi_preview_offline.py \
  tests/test_mzi_startup_posture.py::test_startup \
  tests/test_mzi_startup_posture.py::test_latched_startup \
  tests/test_mzi_startup_posture.py::test_opening_unverified \
  tests/test_mzi_startup_posture.py::test_opening_78_residual_after_manual_release \
  tests/test_mzi_speed_study.py::test_ramps \
  tests/test_g2_status.py \
  tests/test_continuous_preview.py
