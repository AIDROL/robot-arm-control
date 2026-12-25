"""Regression tests for observation and wrist choices, with no controller object."""
import json
from math import radians
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arm.config import offline_config
from arm.geometry import ArmError, transform
from arm.pick_place import PickPlace
from arm.sim_sequence import rank_item, rank_sequences, ranked_flips


def down(yaw, xy=(.32, -.25)):
    return transform(Rotation.from_euler('xyz', [180., 0., yaw], degrees=True).as_matrix(), [*xy, .4])


def test_rerank_changed_view_and_wrist_near_limit():
    # A previous view's preferred grip would now need a 161.58 degree turn.
    assert ranked_flips(down(-14.96), down(-176.54), False,
                        start_j7_rad=radians(-47.62)) == [True, False]
    assert ranked_flips(down(0), down(15), False, start_j7_rad=radians(-355)) == [True, False]
    assert ranked_flips(down(0), down(90), True, start_j7_rad=0.) == [True, False]


def make_flow(marker_id, symmetric=True):
    cfg = offline_config()
    cfg = cfg.model_copy(update={
        'vision': cfg.vision.model_copy(update={'marker_id': marker_id}),
        'motion': cfg.motion.model_copy(update={'adaptive_observation': True,
                                               'combine_observation_motion': True,
                                               'combine_transfer_motion': True}),
        'gripper': cfg.gripper.model_copy(update={'tcp_to_pinch_mm': 0.}),
        'grasp': cfg.grasp.model_copy(update={'symmetric_180': symmetric}),
        'placement': cfg.placement.model_copy(update={'z_offset_mm': 0.})})
    return PickPlace(cfg, SimpleNamespace(supervised=True), None, lambda _: None, short_legs=True)


def observation(yaw):
    return dict(xy_mm=[300., 200.], base_z_mm=190., yaw_deg=yaw)


def test_real_nominal_cycles_keep_order_angles_route_ids_and_park():
    flows = [make_flow(22), make_flow(1, False)]
    obs = {22: observation(179.), 1: observation(-179.)}
    start = down(15.)
    plans = rank_sequences(flows, start, obs, start_j7_rad=0., limit=4)
    assert len(plans) == 4
    assert [p.score for p in plans] == sorted(p.score for p in plans)
    assert len({tuple(c.route_choice for c in p.choices) for p in plans}) == 4
    for plan in plans:
        assert [c.marker_id for c in plan.choices] == [22, 1]
        assert not plan.choices[1].flipped
        origin = start
        for flow, choice in zip(flows, plan.choices):
            assert np.array_equal(origin, choice.path[0])
            index, alt = divmod(choice.route_choice, 2 if flow.config.grasp.symmetric_180 else 1)
            path, style = list(flow._observation_options(origin, [.3, .2]))[index]
            assert choice.style == style
            np.testing.assert_allclose(choice.path, path)
            yaw, flip, cycle = flow.nominal_cycle(origin, [.3, .2, .19],
                radians(obs[choice.marker_id]['yaw_deg']), observation_path=path, alternate_grasp=bool(alt))
            assert choice.yaw_rad == pytest.approx(yaw)
            assert choice.flipped == flip
            np.testing.assert_allclose([s[1] for s in choice.cycle], [s[1] for s in cycle])
            origin = choice.cycle[-1][1]
            json.dumps(choice.diagnostics, allow_nan=False)
        assert [s[0] for s in plan.parking] == ['park'] * len(plan.parking)
        np.testing.assert_allclose(plan.parking[-1][1], flows[-1].park_steps(origin)[-1][1])
        json.dumps(plan.diagnostics, allow_nan=False)


def test_single_refresh_has_no_state_or_cancel_side_effects():
    flow = make_flow(1, False)
    first = rank_item(flow, down(0), observation(0), start_j7_rad=0., limit=2)
    second = rank_item(flow, down(120), observation(0), start_j7_rad=0., limit=2)
    assert len(first) == len(second) == 2
    assert np.array_equal(second[0].path[0], down(120))
    assert not any(c.flipped for c in first + second)
    with pytest.raises(ArmError, match='JOB_CANCELED'):
        rank_item(flow, down(0.), observation(0.), start_j7_rad=0., canceled=lambda: True)


def test_park_can_change_an_earlier_choice_without_wrapping_the_wrist(monkeypatch):
    first, second = make_flow(22), make_flow(1, False)
    obs = {22: observation(0.), 1: observation(-100.)}
    for flow in (first, second):
        monkeypatch.setattr(flow, '_observation_options', lambda start, xy: [([start], 'fixed')])

    def cycle(start, xyz, yaw, *, observation_path, alternate_grasp):
        # First part can keep the current wrist or make a split half turn.
        # Either way, the second part ends on the same absolute TCP yaw.
        turns = (90., 180.) if alternate_grasp else (np.degrees(yaw),)
        return 0., alternate_grasp, [('pregrasp_rotation', down(a), .04, .1) for a in turns]

    monkeypatch.setattr(first, 'nominal_cycle', cycle)
    monkeypatch.setattr(second, 'nominal_cycle', cycle)
    monkeypatch.setattr(second, 'park_steps', lambda pose: [('park', down(-170.), .04, .1)])
    kwargs = dict(start_j7_rad=radians(200.), limit=2)
    prefix = rank_sequences([first, second], down(0.), obs, park=False, **kwargs)
    assert not prefix[0].choices[0].flipped
    assert prefix[0].diagnostics['estimated_end_j7_deg'] == pytest.approx(300.)
    winner, fallback = rank_sequences([first, second], down(0.), obs, **kwargs)
    assert winner.choices[0].flipped
    assert winner.diagnostics['estimated_end_j7_deg'] == pytest.approx(10.)
    assert winner.diagnostics['estimated_peak_pregrasp_turn_deg'] == pytest.approx(180.)
    assert not fallback.choices[0].flipped
    assert fallback.diagnostics['estimated_end_j7_deg'] == pytest.approx(370.)
    assert winner.diagnostics['ik_verified'] is False


def test_existing_reach_and_release_restrictions_still_apply():
    flow = make_flow(1)
    flow.config = flow.config.model_copy(update={
        'motion': flow.config.motion.model_copy(update={'mzi_pickup_margin': True})})
    with pytest.raises(ArmError, match='PICKUP_REACH_MARGIN'):
        rank_item(flow, down(0.), dict(observation(0.), xy_mm=[800., 0.]), start_j7_rad=0.)
    flow.config = flow.config.model_copy(update={
        'placement': flow.config.placement.model_copy(update={'z_offset_mm': -2.})})
    with pytest.raises(ArmError, match='NEGATIVE_RELEASE_UNAUTHORIZED'):
        rank_item(flow, down(0.), observation(0.), start_j7_rad=0.)
