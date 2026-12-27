"""The existing status barrier must stop before dispatch, even if an SDK query succeeds."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from arm.geometry import ArmError
from test_full_bench_cycle import config_for, connection


@pytest.fixture
def direct():
    arm, _ = connection(config_for(2), [407.413, -418.300, 400.001, -3.14, 0., -2.29])
    arm.initialized = True
    arm.monitor = SimpleNamespace(phase="grasp_clearance")
    arm.sdk.clean_warn = Mock()
    arm.sdk.clean_error = Mock()
    yield arm
    arm.sdk.clean_warn.assert_not_called()
    arm.sdk.clean_error.assert_not_called()
    assert not any(row[0] in ("set_position", "set_servo_angle", "set_state", "set_gripper_g2_position")
                   for row in arm.sdk.commands)


@pytest.mark.parametrize("faults", [[0, 14], (0, 14), [14, 0], [0, 15], [1, 14]])
def test_delayed_warning_after_seeded_ik_stops_before_dispatch(direct, faults):
    arm, sdk = direct, direct.sdk
    goal = arm.read_tcp_pose()
    goal[2, 3] -= .004
    solve = sdk.get_inverse_kinematics
    pending = [0, 0]

    def warn_during_query(*args, **kwargs):
        nonlocal pending
        pending = faults
        return solve(*args, **kwargs)

    sdk.get_inverse_kinematics = Mock(side_effect=warn_during_query)
    sdk.get_forward_kinematics = Mock(wraps=sdk.get_forward_kinematics)
    sdk.get_err_warn_code = Mock(side_effect=lambda: (0, pending))
    with pytest.raises(ArmError) as caught:
        arm.move_pose(goal, .02)
    error = caught.value
    assert error.code == "ROBOT_STATE_UNSAFE" and error.controller_faults == faults
    assert not sdk.commands and not arm.activated and not hasattr(error, "unissued_start")
    assert sdk.get_inverse_kinematics.call_count == sdk.get_forward_kinematics.call_count == 1
    # _ready, first leg, then the pre-dispatch start barrier. No per-query I/O.
    assert sdk.get_err_warn_code.call_count == 3
    if tuple(faults) != (0, 14):
        assert str(error) == f"ROBOT_STATE_UNSAFE: state=2, faults={faults}"
        assert not hasattr(error, "controller_warning_context")
        return
    assert "W14 用户指令和参数无解" in str(error) and "不能证明" in str(error)
    assert error.controller_warning_context == {
        "last_query": dict(method="get_forward_kinematics", phase="grasp_clearance", segment="live",
                           step_index=0, sample=1, live=True, xyz_mm=[407.413, -418.3, 396.001]),
        "write_attempts": 0, "last_write": None,
    }


def test_clean_status_and_chain_exit_discard_old_details(direct):
    arm, sdk = direct, direct.sdk
    start = arm.read_tcp_pose()
    arm._continuous_chain(start, arm.read_joint_angles(), [("obsolete", start, .02, .03)], live=False)
    assert arm.state() == 2
    arm.monitor = None
    # A fresh, standalone joint-limit query has no XYZ. Never treat radians as mm.
    arm._joint_limits(arm.read_joint_angles())
    sdk.get_err_warn_code = lambda: (0, [0, 14])
    with pytest.raises(ArmError) as caught:
        arm.state()
    assert caught.value.controller_warning_context["last_query"] == {"method": "is_joint_limit"}
    assert "obsolete" not in str(caught.value)


def test_only_external_writes_are_counted_and_never_reused(direct):
    arm, sdk = direct, direct.sdk
    sdk.set_position = Mock(return_value=0)
    arm._preview_segment("test", arm.read_tcp_pose(), .02, .03, 1, None, None)
    assert sdk.set_position.call_args.kwargs["only_check_type"] == 1
    arm._write("set_mode", 0)
    sdk.get_err_warn_code = lambda: (0, [0, 14])
    with pytest.raises(ArmError) as first:
        arm.state()
    assert first.value.controller_warning_context == {
        "last_query": None, "write_attempts": 1,
        "last_write": {"method": "set_mode", "acknowledged": True},
    }
    with pytest.raises(ArmError) as second:
        arm.state()
    assert second.value.controller_warning_context == {
        "last_query": None, "write_attempts": 0, "last_write": None,
    }
    assert sdk.commands == [("set_mode", 0)]


@pytest.mark.parametrize('phase', ['initial_status', 'stationary_checks', 'batch_planning'])
def test_batch_w14_distinguishes_when_warning_was_first_read(tmp_path, monkeypatch, phase):
    from contextlib import nullcontext
    import json
    import id1_task as bench
    cfg = config_for(1)
    arm, _ = connection(cfg, [290, -310, 400, 3.14, 0., 0.], planning=True)
    monkeypatch.setattr(bench, 'controller_lock', lambda _: nullcontext())
    monkeypatch.setattr(bench.XArm, 'connect', Mock(return_value=arm))
    monkeypatch.setattr(bench, 'prepare', lambda *a: (cfg, None, None))
    monkeypatch.setattr(bench, 'log_directory', lambda _: tmp_path)
    def warn():
        arm.sdk.get_err_warn_code = lambda: (0, [0, 14])
    def during_batch(*a, **kw):
        arm.emit(dict(event='ik_sample_rejected', segment='ID 01 observation', sample=9,
                      reason='NO_SOLUTION', live=False))
        warn()
        arm._idle(ready=True)
    planning = Mock(side_effect=during_batch)
    monkeypatch.setattr(bench, 'plan_m02_orders', planning)
    if phase == 'initial_status':
        warn()
    elif phase == 'stationary_checks':
        monkeypatch.setattr(arm, '_check_configured_setup', warn)
    with pytest.raises(ArmError, match='ROBOT_STATE_UNSAFE') as caught:
        bench.preplan_batch([Mock(marker_id=1)], {1:dict(xy_mm=[290,-310])},
                            measured=True, m02_scene=({},{}), per_item=True, direct=True)
    data = json.loads((tmp_path/'plan.json').read_text())
    assert data['warning_phase'] == phase and data['controller_faults'] == [0,14]
    assert ('首次读取' in str(caught.value)) == (phase == 'initial_status')
    assert planning.called == (phase == 'batch_planning')
    assert not arm.sdk.commands and not arm.sdk.connected
