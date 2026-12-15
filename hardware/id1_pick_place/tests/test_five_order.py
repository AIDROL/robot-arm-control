"""Synthetic six-tag scenes. No site profile, camera or controller required."""
import pytest

from arm.m02 import park_pose, pending_pickups, ranked_orders, validate_order


def scene(*, placed=()):
    ids = [21, 1, 22, 4, 2]
    problem = dict(assembly_order=ids, spare_marker=dict(marker_id=5), markers={},
                   workflow=dict(scene_match_xy_mm=4., scene_match_yaw_deg=3.))
    observations = {5: dict(xy_mm=[0, 350], yaw_deg=0.)}
    for i, x in zip(ids, (-360, -180, 0, 180, 360)):
        goal = dict(x_mm=x, y_mm=-150, yaw_deg=-179.)
        problem['markers'][str(i)] = dict(target=goal)
        observations[i] = dict(xy_mm=[x, -150 if i in placed else 150], yaw_deg=-179.)
    return problem, observations


def test_movable_screen_all_orders_and_blocked_goal():
    problem, obs = scene()
    assert pending_pickups(problem, obs) == [21, 1, 22, 4, 2]
    choices = ranked_orders(problem, obs, park_pose())
    assert len(set(order for _, order in choices)) == 120
    assert [cost for cost, _ in choices] == sorted(cost for cost, _ in choices)
    obs[2]['xy_mm'] = [180, -150]  # ID02 must vacate ID04's destination.
    choices = ranked_orders(problem, obs, park_pose())
    assert len(choices) == 60
    for _, order in choices:
        assert order.index(2) < order.index(4)
        validate_order(problem, obs, order)
    with pytest.raises(ValueError, match='ID04.*ID02'):
        validate_order(problem, obs, problem['assembly_order'])
    obs[4]['xy_mm'] = [360, -150]  # Cycle needs a separate staging plan.
    with pytest.raises(ValueError, match='无可用顺序'):
        ranked_orders(problem, obs, park_pose())


def test_only_screen_pending_then_no_motion_inside_both_tolerances():
    problem, obs = scene(placed=[21, 1, 22, 4])
    pending = pending_pickups(problem, obs)
    assert pending == [2]
    assert ranked_orders(problem, obs, park_pose(), pending=pending)[0][1] == (2,)
    assert pending_pickups(problem, obs, pending=[1, 22]) == []
    obs[2].update(xy_mm=[364, -150], yaw_deg=178.)
    pending = pending_pickups(problem, obs)
    assert pending == []
    assert ranked_orders(problem, obs, None, pending=pending) == [(0., ())]
    validate_order(problem, obs, [], pending=pending)
    with pytest.raises(ValueError, match='清单'):
        validate_order(problem, obs, [2], pending=pending)
    obs[2]['yaw_deg'] = 177.9
    assert pending_pickups(problem, obs) == [2]
    obs[2].update(xy_mm=[363, -147], yaw_deg=-179.)
    assert pending_pickups(problem, obs) == [2]  # Euclidean error, not per-axis.


def test_skipped_screen_keeps_measured_footprint():
    problem, obs = scene(placed=[2])
    # Nominal clearance is 137 mm (75 + 57 + 5), measured clearance 133 mm.
    problem['markers']['4']['target']['x_mm'] = 223
    obs[2]['xy_mm'] = [356, -150]
    pending = pending_pickups(problem, obs)
    assert pending == [21, 1, 22, 4]
    with pytest.raises(ValueError, match='ID04.*ID02'):
        ranked_orders(problem, obs, park_pose(), pending=pending)
    with pytest.raises(ValueError, match='ID04.*ID02'):
        validate_order(problem, obs, pending, pending=pending)


def test_laser_already_placed_allows_mirror_if_clear():
    problem, obs = scene(placed=[1])
    problem['workflow']['source_cable_crosses_id22'] = True
    pending = pending_pickups(problem, obs)
    orders = ranked_orders(problem, obs, park_pose(), pending=pending)
    assert len(orders) == 24
    for _, order in orders:
        assert 1 not in order and 22 in order
        validate_order(problem, obs, order, pending=pending)
    problem['markers']['22']['target']['x_mm'] = -100
    with pytest.raises(ValueError, match='ID22.*ID01'):
        ranked_orders(problem, obs, park_pose(), pending=pending)


@pytest.mark.parametrize('fault', ['missing', 'fixed_movable', 'bad_id', 'yaw', 'goal', 'limit'])
def test_invalid_scene_cannot_be_skipped(fault):
    problem, obs = scene(placed=[21, 1, 22, 4, 2])
    if fault == 'missing':
        obs.pop(2)
    elif fault == 'fixed_movable':
        problem['fixed_screen'] = dict(marker_id=2)
    elif fault == 'bad_id':
        problem['assembly_order'][-1] = 5
    elif fault == 'yaw':
        obs[2]['yaw_deg'] = float('nan')
    elif fault == 'goal':
        problem['markers']['2']['target']['yaw_deg'] = float('nan')
    else:
        problem['workflow']['scene_match_xy_mm'] = float('inf')
    with pytest.raises(ValueError):
        pending_pickups(problem, obs)
