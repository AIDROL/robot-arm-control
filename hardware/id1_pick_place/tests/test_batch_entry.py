"""Exercise the preflight side of the measured-entry policy without hardware."""
from unittest.mock import Mock

import numpy as np
import pytest

import id1_task
from arm.config import offline_config
from arm.geometry import ArmError
from arm.offline import replay
from arm.pick_place import PickPlace


@pytest.fixture
def batch(monkeypatch):
    base = offline_config()
    profiles = base.motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update={
        'split_long_moves': True, 'observation_mm_s': 40., 'transfer_mm_s': 40.,
        'grasp_clearance_mm_s': 20., 'lift_mm_s': 20.,
        'grasp_entry_mm_s': 40/3, 'lift_entry_mm_s': 40/3, 'empty_entry_mm_s': 80/3})
    cfg = base.model_copy(update={
        'vision': base.vision.model_copy(update={'marker_id': 2}),
        'gripper': base.gripper.model_copy(update={'tcp_to_pinch_mm': 0.}),
        'grasp': base.grasp.model_copy(update={'symmetric_180': True, 'marker_to_pinch_mm': (0., 0., -14.25)}),
        'motion': base.motion.model_copy(update={
            'adaptive_observation': True, 'combine_transfer_motion': True, 'clearance_transit_mm_s': 20.,
            'pregrasp_profile': 'conservative',
            'pregrasp_profiles': profiles.model_copy(update={'conservative': profile})}),
        'placement': base.placement.model_copy(update={'z_offset_mm': 0.})})
    arm, _ = replay(cfg)
    arm.supervised = True
    arm.chain_canceled = lambda: False
    arm.diagnose_remote_tcp = False
    start = arm.read_tcp_pose()
    start[2,3] = .4
    view = start.copy()
    view[0,3] += .01
    monkeypatch.setattr(PickPlace, '_observation_options', lambda *args: [([start, view], 'current/direct/1')])
    arm.check_path = Mock()
    arm.preview_cartesian_chain = Mock(return_value=[])
    obs = {2: dict(xy_mm=[349., 34.], base_z_mm=200., yaw_deg=-96.)}
    yield arm, (arm, start, [cfg], obs, lambda: False)
    assert not arm.sdk.commands


def test_one_leg_only_queries_live_start_then_checks_whole_chain(batch):
    arm, args = batch
    def check(points):
        if not np.array_equal(points[0], args[1]):
            raise ArmError('TCP_LIMIT')
    arm.check_path.side_effect = check
    id1_task.check_batch_routes(*args, speed_scale=2., park=True)
    arm.check_path.assert_called_once()
    labels = [s[0] for s in arm.preview_cartesian_chain.call_args.args[0]]
    assert labels[:2] == ['ID 02 observation', 'ID 02 pregrasp_transfer']


@pytest.mark.parametrize('park_result', [None, 21, 24])
def test_park_rejection_uses_alternate_grasp_or_rate_with_full_recheck(batch, park_result):
    arm, args = batch
    checked = []
    def preview(steps):
        checked.append(steps)
        if park_result and len(checked) == 1:
            error = ArmError('CONTROLLER_PREVIEW_REJECTED')
            error.step_index = next(i for i, step in enumerate(steps) if step[0] == 'park')
            error.check_result = park_result
            raise error
        return []
    arm.preview_cartesian_chain.side_effect = preview
    report, selections = id1_task.check_batch_routes(*args, speed_scale=2., park=True)
    assert len(checked) == (2 if park_result else 1)
    assert report['parts'][0]['route_choice'] == int(park_result == 21)
    factor = selections[2][2]
    assert 0. < factor <= 1. and (factor < 1.) == (park_result == 24)
    for name, cap in [('ID 02 observation',80/3), ('ID 02 pregrasp_transfer',80/3),
                      ('ID 02 grasp_clearance',40/3), ('ID 02 lift',40/3), ('park',80/3)]:
        rates = [speed*1000 for label, _, speed, _ in checked[-1] if label == name]
        assert rates[0] == pytest.approx(cap * factor)
        if name == 'ID 02 lift':
            assert rates[-1] == pytest.approx(20.*factor)


@pytest.mark.parametrize('reject_entry', [False, True])
def test_screen_straight_strokes_follow_wrist_depth_and_retime_without_extra_stops(batch, reject_entry):
    from math import radians
    from arm.config import Target
    arm, args = batch
    base = args[2][0]
    profiles = base.motion.pregrasp_profiles
    direct = profiles.conservative.model_copy(update={'split_long_moves': False})
    cfg = base.model_copy(update={
        'grasp': base.grasp.model_copy(update={'marker_to_pinch_mm': (0., 0., -40.)}),
        'motion': base.motion.model_copy(update={'pregrasp_profiles':
            profiles.model_copy(update={'conservative': direct})}),
        'task': base.task.model_copy(update={'target': Target(x_mm=348.759, y_mm=34.149, yaw_deg=-96.10)})})
    flow = PickPlace(cfg, arm, None, lambda _: None)
    # Wrist measurement from the 2026-12-15 screen pick, in base metres.
    marker = np.array([.414965, .317988, .190323468])
    _, _, cycle = flow.nominal_cycle(args[1], marker, radians(-89.2),
                                     observation_path=[args[1],args[1].copy()])
    def one(name):
        step, = [s for s in cycle if s[0] == name]
        return step[1]
    pick, release = one('grasp_approach'), one('release_height')
    assert pick[2,3] == pytest.approx(.150323468)
    assert release[2,3] == pytest.approx(pick[2,3])
    assert one('grasp_clearance')[2,3] > pick[2,3]
    assert one('trial_lift')[2,3] < one('lift')[2,3] == one('transfer')[2,3]
    np.testing.assert_allclose(one('transfer')[:2,3], [.348759, .034149])
    trial = one('trial_lift')
    start = next(i for i,s in enumerate(cycle) if s[0] == 'lift')
    if reject_entry:
        err = ArmError('CONTROLLER_PREVIEW_REJECTED')
        err.check_result, err.step_index = 24, 0
        arm.preview_cartesian_chain.side_effect = [err, []]
    flow._preview_refined_chain(cycle[start:], origin=trial)
    checked = arm.preview_cartesian_chain.call_args.args[0]
    assert [s[0] for s in checked] == ['lift','transfer','lower','release_height','retreat']
    (point, rate), = flow._vertical_legs('lift', trial, one('lift'), .02)
    np.testing.assert_allclose(point, one('lift'))
    assert rate == checked[0][2] == pytest.approx(.02 * (2/3 if reject_entry else 1.))
    assert checked[1][2] == pytest.approx(.04)
