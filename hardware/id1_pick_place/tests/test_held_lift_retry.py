"""Replay ID05 030059Z with synthetic SDK replies. No hardware access."""
import numpy as np
import pytest

from arm.geometry import ArmError
from arm.pick_place import PickPlace
from test_full_bench_cycle import SCAN, START, config_for, connection


def _case(monkeypatch, *, failures=1, fault=None, drop_only=False):
    monkeypatch.setitem(SCAN, 5, (235.974, 325.351, 199., 87.436783))
    cfg = config_for(5)
    arm, camera = connection(cfg, START)
    events, checks, sent = [], [], []
    sdk = arm.sdk
    arm.emit = events.append
    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *_: True,
                     auto_once=True, short_legs=True, planned_observation_yaw=np.deg2rad(27.29),
                     planned_observation_style='current/direct/1', planned_grasp_flip=True)
    move = sdk.set_position

    def veto(p, **kw):
        remote = abs(sdk.pose[1] - p[1]) > 220.
        if drop_only:
            return 0, bool(not checks and arm.carrying and remote and p[2] < 231. and abs(p[1]+243.272) < 1.)
        return 0, bool(remote and abs(p[1]+243.272) < .01 and abs(p[2]-400.) < .01)

    def command(*p, **kw):
        mode = kw.get('only_check_type', 0)
        args = (p, kw['speed'], kw['mvacc'], kw['radius'])
        if mode:
            sdk.only_check_result = 0
            if not arm.carrying:
                return 0
            checks.append((mode, args))
            if len(checks) <= failures:
                sdk.only_check_result = 24
                if fault == 'current':
                    sdk.set_rs485_data = lambda *a, **k: (0, [8, 3, 8, 0, 2, 0, 0, 0, 90, 0, 0])
                elif fault == 'opening':
                    sdk.grip += cfg.gripper.tolerance_mm + 1.
                elif fault == 'tcp':
                    sdk.pose[2] += 1.
                elif fault == 'joint':
                    sdk.j7 += .01
                elif fault == 'cancel':
                    arm.chain_canceled = lambda: True
                elif fault == 'collision':
                    sdk.collision_sensitivity = 0
                elif fault == 'load':
                    sdk.tcp_load = [0., [0., 0., 0.]]
                elif fault == 'timeout':
                    sdk.only_check_result = 255
                return 1
            if fault == 'later' and mode == 3:
                sdk.only_check_result = 24
                return 1
            return 0
        if arm.carrying and checks:
            sent.append(args)
            if fault == 'write':
                sdk.only_check_result = 24
                return 1
        return move(*p, **kw)
    sdk.is_tcp_limit = veto
    sdk.set_position = command
    return flow, events, checks, sent


@pytest.mark.parametrize('failures,drop_only', [(1, False), (2, False), (3, False), (2, True)])
def test_030059_lift_requires_full_review_and_exact_rates(monkeypatch, failures, drop_only):
    flow, events, checks, sent = _case(monkeypatch, failures=failures, drop_only=drop_only)
    assert flow.pick_place()['motion_completed']
    assert [mode for mode, args in checks] == [1]*failures + [1] + [3]*8 + [2]
    assert checks[0] == checks[1]
    assert checks[0][1][0][:3] == pytest.approx([235.974, 325.351, 252.881], abs=.01)
    assert checks[0][1][1:] == (30., 30., 0.)
    passed = [args for _, args in checks[failures:]]
    assert passed[:3] == sent[:3]
    assert [step[1] for step in sent[:3]] == [30. if failures == 1 else 20.]*3
    assert [step[1] for step in sent[3:6]] == [40.]*3
    assert [step[3] for step in sent[3:6]] == ([0., 0., -1.] if drop_only else [-1.]*3)
    assert not flow.arm.carrying and not flow.object_gripped
    assert sum(e['event'] == 'lower_review_passed' and e['carrying'] for e in events) == 1


@pytest.mark.parametrize('fault,code', [
    ('opening', 'GRIPPER_OPENING_CHANGED'), ('current', 'GRIPPER_ACTIVE_HOLD_UNCONFIRMED'),
    ('tcp', 'CONTROLLER_PREVIEW_POSITION_CHANGED'), ('joint', 'CONTROLLER_PREVIEW_POSITION_CHANGED'),
    ('cancel', 'JOB_CANCELED'), ('collision', 'SELF_COLLISION_CHECK_UNAVAILABLE'),
    ('load', 'TOOL_LOAD_MISMATCH'), ('timeout', 'SDK_ERROR'),
    ('later', 'CONTROLLER_PREVIEW_REJECTED'), ('write', 'SDK_ERROR'),
])
def test_held_failure_never_retries_motion_or_releases(monkeypatch, fault, code):
    flow, events, checks, sent = _case(monkeypatch, fault=fault)
    with pytest.raises(ArmError, match=code):
        flow.pick_place()
    assert len(checks) == {'later': 3, 'write': 11}.get(fault, 1)
    assert len(sent) == int(fault == 'write')
    assert flow.object_gripped and flow.arm.carrying
    assert not any(e['stage'] in ('transfer', 'release', 'retreat') and e['event'] == 'started' for e in events)
