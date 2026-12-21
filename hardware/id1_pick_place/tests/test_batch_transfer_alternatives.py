"""Exercise nominal transfer fallback on a read-only, offline batch connection."""
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import id1_task
from arm.config import Target, offline_config
from arm.geometry import ArmError
from arm.offline import replay
from arm.pick_place import PickPlace


@pytest.fixture
def batch(monkeypatch):
    base = offline_config()
    cfg = base.model_copy(update={
        'vision': base.vision.model_copy(update={'marker_id': 4}),
        'gripper': base.gripper.model_copy(update={'tcp_to_pinch_mm': 0.}),
        'grasp': base.grasp.model_copy(update={'symmetric_180': True, 'marker_to_pinch_mm': (0., 0., -40.)}),
        'motion': base.motion.model_copy(update={
            'adaptive_observation': True, 'combine_transfer_motion': True, 'transfer_tcp_z_mm': 400.}),
        'task': base.task.model_copy(update={'target': Target(x_mm=319.124, y_mm=-243.272, yaw_deg=83.903)}),
        'placement': base.placement.model_copy(update={'z_offset_mm': 0.})})
    arm, _ = replay(cfg)
    arm.authorize = arm.gripper_authorize = None
    arm.supervised = arm.continuous_paths = True
    arm.diagnose_remote_tcp = False
    arm.chain_canceled = lambda: False
    arm.sdk.version_number = (2, 8, 2)
    arm.sdk.set_position = Mock(return_value=0)
    start = arm.read_tcp_pose()
    view = start.copy()
    view[0, 3] += .02
    monkeypatch.setattr(PickPlace, '_observation_options', lambda *_: [([start, view], 'current/direct/1')])
    obs = {4: dict(xy_mm=[83.54, 297.63], base_z_mm=189., yaw_deg=-103.807)}
    attempts = []

    def plan(*errors, cache=None):
        def solve(origin, seed, steps, *, live):
            assert not live
            np.testing.assert_array_equal(origin, start)
            attempts.append(steps)
            if errors and len(attempts) <= len(errors):
                err = errors[len(attempts) - 1]
                err.step_index = next(i for i, s in enumerate(steps) if s[0] == 'ID 04 transfer')
                raise err
            return [dict(stage=name, peak_joint_step_rad=.01) for name, *_ in steps]
        arm._continuous_chain = solve
        return id1_task.check_batch_routes(arm, start, [cfg], obs, arm.chain_canceled, park=True,
                                           short_legs=True, per_item=True, rejected_prefixes=cache)

    yield plan, attempts
    assert not arm.sdk.commands
    assert all(call.kwargs['only_check_type'] == 1 for call in arm.sdk.set_position.call_args_list)


def rejection(reason):
    error = ArmError('CONTROLLER_PREVIEW_REJECTED')
    cause = ArmError(reason)
    if reason == 'SDK_ERROR':
        cause.vendor_method = 'get_inverse_kinematics'
        cause.vendor_code = 10
    error.__cause__ = cause
    return error


def transfer(steps):
    return [s for s in steps if s[0] == 'ID 04 transfer']


@pytest.mark.parametrize('reject', [False, True])
def test_default_route_or_no_alternative_preserves_existing_grasp_selection(batch, monkeypatch, reject):
    plan, attempts = batch
    options = Mock(side_effect=lambda lift, target, nominal: {'sync': nominal})
    monkeypatch.setattr(PickPlace, '_transfer_options', options)
    report, selections = plan(rejection('JOINT_LIMIT')) if reject else plan()
    assert len(attempts) == 1 + int(reject)
    assert options.call_count == int(reject)
    assert report['parts'][0]['route_choice'] == int(reject)
    assert 'nominal_transfer_style' not in report['parts'][0]
    id1_task.validate_direct_pickup(selections[4])


@pytest.mark.parametrize('reason', ['JOINT_LIMIT', 'IK_BRANCH_CHANGE', 'SDK_ERROR'])
def test_only_replaces_transfer_and_rechecks_whole_batch_even_with_cached_prefix(batch, reason):
    plan, attempts = batch
    cache = {}
    report, selections = plan(rejection(reason), cache=cache)
    assert len(attempts) == 2
    original, alternate = attempts
    style = report['parts'][0]['nominal_transfer_style']
    assert style != 'sync' and report['parts'][0]['route_choice'] == 0
    id1_task.validate_direct_pickup(selections[4])
    before, after = transfer(original), transfer(alternate)
    assert not np.array_equal(before[0][1], after[0][1])
    np.testing.assert_array_equal(before[-1][1], after[-1][1])
    assert {s[2:] for s in after} == {s[2:] for s in before}
    def other(steps):
        return [(s, p.tobytes(), v, a) for s, p, v, a in steps if s != 'ID 04 transfer']
    assert other(original) == other(alternate) and alternate[-1][0] == 'park'
    # Only the rejected prefix can be reused. Recheck the full alternative.
    again, _ = plan(cache=cache)
    assert len(attempts) == 3
    assert again['parts'][0]['nominal_transfer_style'] == style


def test_exhaustion_changes_grasp_and_resets_transfer_style(batch, monkeypatch):
    plan, attempts = batch
    def options(flow, lift, target, nominal):
        first = nominal[0].copy()
        first[:3, :3] = Rotation.from_euler('z', .02).as_matrix() @ first[:3, :3]
        return {'sync': nominal, 'early': [first, *nominal[1:]]}
    monkeypatch.setattr(PickPlace, '_transfer_options', options)
    report, _ = plan(rejection('JOINT_LIMIT'), rejection('JOINT_LIMIT'))
    assert len(attempts) == 3
    assert report['parts'][0]['route_choice'] == 1
    assert 'nominal_transfer_style' not in report['parts'][0]
    assert not np.allclose(transfer(attempts[0])[-1][1], transfer(attempts[-1])[-1][1])


@pytest.mark.parametrize('fault', ['SDK_ERROR', 'IK_FK_MISMATCH', 'JOB_CANCELED', 'ROBOT_REPORT_STALE',
                                  'SELF_COLLISION_CHECK_UNAVAILABLE', 'CONTROLLER_PREVIEW_REJECTED'])
def test_failures_do_not_search_alternatives(batch, fault):
    plan, attempts = batch
    with pytest.raises(ArmError, match=fault):
        plan(ArmError(fault))
    assert len(attempts) == 1
