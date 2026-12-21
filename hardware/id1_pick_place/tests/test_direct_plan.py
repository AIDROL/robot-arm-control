"""Measured-path planning without controller rehearsal. No motion or hardware."""
from unittest.mock import Mock

import numpy as np
import pytest

from arm.config import offline_config
from arm.geometry import ArmError
from arm.offline import replay
from arm.strokes import checked_stages


@pytest.fixture
def batch():
    cfg = offline_config()
    cfg = cfg.model_copy(update={
        'motion': cfg.motion.model_copy(update={'adaptive_observation': True, 'combine_transfer_motion': True}),
        'placement': cfg.placement.model_copy(update={'z_offset_mm': 0.}),
        'trial': cfg.trial.model_copy(update={'verification_mode': 'manual'}),
    })
    arm, _ = replay(cfg)
    arm.chain_canceled = lambda: False
    arm.supervised = arm.supervised_pick_test = arm.continuous_paths = True
    arm.diagnose_remote_tcp = False
    arm.sdk.version_number = (2, 8, 2)
    arm.sdk.self_collision_params = [1, 9, [0.] * 6]
    arm.sdk.collision_sensitivity = 3
    arm.report_time = arm.clock()
    arm.sdk.set_position = Mock(side_effect=AssertionError('unexpected dispatch or preview'))
    start = arm.read_tcp_pose()
    steps = []
    for i in range(1, 4):
        p = start.copy()
        p[0, 3] += .01 * i
        steps.append(('observation_move', p, .04, .03))
    def solve(begin, joints, path, *, live):
        assert not live and np.array_equal(begin, start)
        return [dict(stage=stage, samples=2) for stage, *_ in path]
    arm._continuous_chain = Mock(side_effect=solve)
    yield arm, steps
    arm.sdk.set_position.assert_not_called()
    assert not arm.sdk.commands


def test_direct_freezes_only_measured_observation(batch):
    arm, steps = batch
    arm.enable_direct_planning()
    events = []
    arm.emit = events.append
    rows = arm.plan_direct_chain(steps, coarse_pickup_xy=[.31, .21])
    assert len(arm._continuous_chain.call_args.args[2]) == 4
    stages = checked_stages(steps, rows, before_grip=False)
    assert [point.through for point in stages['observation_move']] == [True, True, False]
    assert len(rows) == 3 and all('only_check_type' not in row for row in rows)
    assert events[-1]['event'] == 'direct_path_planned' and events[-1]['controller_steps'] == 0


@pytest.mark.parametrize('case,reason', [
    ('inactive', 'DIRECT_MODE_REQUIRED'), ('canceled', 'JOB_CANCELED'),
    ('changed', 'CONTROLLER_PREVIEW_POSITION_CHANGED'), ('partial', 'DIRECT_PLAN_INCOMPLETE'),
    ('off', 'SELF_COLLISION_CHECK_UNAVAILABLE'), ('tool', 'SELF_COLLISION_CHECK_UNAVAILABLE'),
    ('sensitivity', 'SELF_COLLISION_CHECK_UNAVAILABLE'), ('stale', 'ROBOT_REPORT_STALE'),
    ('carry', 'INVALID_DIRECT_PLAN'), ('guard_changed', 'SELF_COLLISION_CHECK_UNAVAILABLE'),
])
def test_direct_plan_stops_before_dispatch(batch, case, reason):
    arm, steps = batch
    if case != 'inactive':
        arm.enable_direct_planning()
    if case == 'changed':
        solve = arm._continuous_chain.side_effect
        def drift(*a, **kw):
            arm.sdk.j7 += .01
            return solve(*a, **kw)
        arm._continuous_chain.side_effect = drift
    if case == 'partial':
        arm._continuous_chain.side_effect = lambda *a, **kw: []
    if case == 'canceled':
        arm.chain_canceled = lambda: True
    if case == 'off':
        arm.sdk.self_collision_params[0] = 0
    if case == 'tool':
        arm.sdk.self_collision_params[1] = 0
    if case == 'sensitivity':
        arm.sdk.collision_sensitivity = 0
    if case == 'stale':
        arm.pause(.51)
    if case == 'carry':
        arm.carrying = True
    if case == 'guard_changed':
        arm.sdk.self_collision_params[2][0] = .01
    with pytest.raises(ArmError, match=reason):
        arm.plan_direct_chain(steps)


@pytest.mark.parametrize('index,value,code', [(2, 1., 'SPEED_LIMIT'), (3, np.nan, 'ACCELERATION_LIMIT')])
def test_direct_checks_even_late_rates_before_dispatch(batch, index, value, code):
    arm, steps = batch
    arm.enable_direct_planning()
    last = list(steps[-1])
    last[index] = value
    steps[-1] = tuple(last)
    with pytest.raises(ArmError, match=code):
        arm.plan_direct_chain(steps)


def test_protection_loss_after_plan_also_blocks_write_but_not_stop(batch):
    arm, steps = batch
    arm.enable_direct_planning()
    arm.plan_direct_chain(steps)
    arm.sdk.self_collision_params[0] = 0
    with pytest.raises(ArmError, match='SELF_COLLISION_CHECK_UNAVAILABLE'):
        arm._write('set_position', *arm.sdk.pose)
    assert not arm.activated
    arm.activated = True
    stopped = arm.stop()
    assert stopped and arm.sdk.commands.pop() == ('set_state', 4)
