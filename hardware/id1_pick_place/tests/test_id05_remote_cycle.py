"""Offline ID05 cycle: a remote transfer veto may only be reviewed, never ignored."""

import numpy as np
import pytest

from arm.geometry import ArmError
from arm.pick_place import PickPlace
from test_full_bench_cycle import GOALS, SCAN, START, config_for, connection


@pytest.mark.parametrize('live_veto', [False, True])
@pytest.mark.parametrize('long_crossing,clears_when_held', [(False, False), (True, False), (True, True)])
def test_id05_transfer_endpoint_requires_two_reviews_and_local_checks(monkeypatch, long_crossing,
                                                                     live_veto, clears_when_held):
    # Also cover the longer crossing from 20261216T024819Z-91322a7f91.
    # SCAN uses the overhead top plane. The mock wrist camera refines its Z.
    yaw = -.35849
    if long_crossing:
        monkeypatch.setitem(SCAN, 5, (236.097, 325.416, 199., 87.52342))
        yaw = np.deg2rad(27.2866)
    cfg = config_for(5)
    arm, camera = connection(cfg, START)
    sdk = arm.sdk
    events = []
    arm.emit = events.append
    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *_: True,
                     auto_once=True, short_legs=True, planned_observation_yaw=yaw,
                     planned_observation_style='current/direct/1', planned_grasp_flip=True)
    goal = np.array([*GOALS[5][:2], 400.])
    modes = {False: [], True: []}
    remote = set()
    nearby = []
    sent = []
    move = sdk.set_position

    def endpoint_limit(p, **kwargs):
        if np.linalg.norm(goal - p[:3]) > .01:
            return 0, False
        distance = np.linalg.norm(goal[:2] - sdk.pose[:2])
        if distance > 220.:
            if clears_when_held and arm.carrying:
                return 0, False
            remote.add(arm.carrying)
            return 0, True
        if arm.carrying and distance > .01:
            nearby.append(distance)
            return 0, live_veto
        return 0, False

    def check_or_move(*p, **kwargs):
        mode = kwargs.get('only_check_type', 0)
        if mode:
            modes[arm.carrying].append(mode)
            sdk.only_check_result = 0
            return 0
        distance = np.linalg.norm(np.subtract(p[:2], sdk.pose[:2]))
        if arm.carrying and distance > .01:
            sent.append((distance, p[:3], kwargs['radius']))
        return move(*p, **kwargs)

    sdk.is_tcp_limit = endpoint_limit
    sdk.set_position = check_or_move
    if live_veto:
        with pytest.raises(ArmError, match='TCP_LIMIT'):
            flow.pick_place()
        assert arm.carrying and flow.object_gripped and sdk.tcp_from_marker is not None
        assert sdk.pose[2] == pytest.approx(400.)
        assert .01 < np.linalg.norm(goal[:2] - sdk.pose[:2]) <= 220.
        assert not any(e['event'] == 'started' and e['stage'] in
                       ('lower', 'release_height', 'release', 'retreat') for e in events)
    else:
        assert flow.pick_place()['motion_completed']
        assert not arm.carrying and not flow.object_gripped and sdk.tcp_from_marker is None
        assert sent[-1][1] == pytest.approx(goal, abs=.01)

    assert remote == ({False} if clears_when_held else {False, True})
    assert nearby and max(nearby) <= 220.
    for sequence in modes.values():
        assert len(sequence) >= 8 and sequence == [1] + [3]*(len(sequence)-2) + [2]
    rows = [e for e in events if e['event'] == 'controller_preview_checked']
    expected = ['grasp_clearance', 'grasp_approach', 'trial_lift', 'lift',
                'transfer', 'lower', 'release_height', 'retreat']
    for held, chain in ((False, rows[:len(modes[False])]), (True, rows[len(modes[False]):])):
        assert len(chain) == len(modes[held])
        assert [e['only_check_type'] for e in chain] == modes[held]
        assert list(dict.fromkeys(e['stage'] for e in chain)) == (expected[3:] if held else expected)
        transfer = [e for e in chain if e['stage'] == 'transfer']
        assert len(transfer) >= (3 if long_crossing else 2)
        assert transfer[-1]['target_tcp_mm_rad'][:3] == pytest.approx(goal, abs=.01)
        assert all(e['radius_mm'] == -1. for e in transfer)
    held_transfer = [e for e in rows[len(modes[False]):] if e['stage'] == 'transfer']
    assert len(sent) == len(held_transfer) - int(live_veto)
    for (distance, target, radius), reviewed in zip(sent, held_transfer):
        assert distance <= 220. and radius == -1.
        assert target == pytest.approx(reviewed['target_tcp_mm_rad'][:3], abs=.01)
