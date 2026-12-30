"""Tabletop envelope checks on sparse synthetic paths, no hardware imports."""
import json

import numpy as np
import pytest

from arm import bench_geometry as bench
from arm.sim_clearance import screen_clearance, tool_fixture_gap

# Keep these synthetic tabletop tests clear of the Hikrobot frame at Y=0.
ROW_MM = -250.


def poses(*xz):
    rows = np.tile(np.diag([1., -1., -1., 1.]), (len(xz), 1, 1))
    rows[:, (0, 2), 3] = np.asarray(xz) / 1000.
    rows[:, 1, 3] = ROW_MM / 1000.
    return rows


def scene():
    obs = {1: dict(xy_mm=[100., ROW_MM], base_z_mm=192.),
           4: dict(xy_mm=[300., ROW_MM], base_z_mm=192.)}
    problem = dict(assembly_order=[1, 4], markers={str(k): dict(
        base_size_mm=[60., 80.], target=dict(x_mm=k*500., y_mm=ROW_MM),
        grasp=dict(marker_to_pinch_mm=[0., 0., -40.], open_mm=75.)) for k in obs})
    return obs, problem


def cycle(travel_z=400., release_z=152.):
    return [
        (1, 'observation', poses((0, 400), (100, 400))),
        (1, 'grasp_approach', poses((100, 400), (100, 152))),
        (1, 'trial_lift', poses((100, 152), (100, 182))),
        (1, 'lift', poses((100, 182), (100, travel_z))),
        (1, 'transfer', poses((100, travel_z), (500, travel_z))),
        (1, 'lower', poses((500, travel_z), (500, 192))),
        (1, 'release_height', poses((500, 192), (500, release_z))),
        (1, 'retreat', poses((500, release_z), (500, 400))),
        (1, 'park', poses((500, 400), (0, 400)))]


def test_table_is_below_base_and_part_is_not_held_during_retreat():
    report = screen_clearance(iter(cycle()), *scene())
    assert report['passed'], report['violations']
    assert report['min_table_clearance_mm'] == pytest.approx(0.)
    assert report['min_transfer_table_clearance_mm'] == pytest.approx(248.)
    assert report['min_clearance_mm'] == pytest.approx(48.)
    assert report['segments'][-2]['carrying'] is False
    assert report['segments'][4]['carrying'] is True
    json.dumps(report, allow_nan=False)


def test_swept_load_crosses_stationary_part_between_sparse_endpoints():
    report = screen_clearance(cycle(travel_z=330.), *scene())
    assert not report['passed']
    assert any(v['stage'] == 'transfer' and v['obstacle_id'] == 4 and v['body'] == 'carried'
               for v in report['violations'])


def test_negative_release_and_park_crossing_just_placed_part():
    report = screen_clearance(cycle(release_z=150.), *scene())
    assert not report['passed']
    assert report['min_table_clearance_mm'] == pytest.approx(-2.)
    steps = cycle()
    steps[-1] = (1, 'park', poses((500, 400), (500, 140)))
    report = screen_clearance(steps, *scene())
    assert not report['passed']
    assert any(v['stage'] == 'park' and v['obstacle_id'] == 1 for v in report['violations'])


def test_invalid_sample_and_missing_grasp_are_not_accepted():
    bad = poses((100., 400.))
    bad[0, 2, 3] = np.nan
    with pytest.raises(ValueError, match='trajectory'):
        screen_clearance([(1, 'park', bad)], *scene())
    with pytest.raises(ValueError, match='missing grasp'):
        screen_clearance(cycle()[2:], *scene())
    with pytest.raises(ValueError, match='incomplete'):
        screen_clearance(cycle()[:5], *scene())


def test_never_attach_a_missed_part_or_assume_a_tilted_load_is_upright():
    steps = cycle()
    steps[1][2][-1, 0, 3] += .010
    steps[4][2][-1, :3, :3] = np.eye(3)
    report = screen_clearance(steps, *scene())
    reasons = {item.get('error') for item in report['violations']}
    assert {'pickup mismatch', 'nonvertical loaded trajectory'} <= reasons


def test_mujoco_boxes_enclose_registered_meshes_and_detect_elbow_obstacle():
    mj = pytest.importorskip('mujoco')
    from arm.sim_clearance import _link_boxes
    from arm.sim_joint import CALIBRATION, SimJointPlanner

    planner = SimJointPlanner(calibrated=CALIBRATION.is_file())
    model, data = planner.model, planner.data
    q = np.array([[-.279762, -.403356, -.345293, 1.297163, -.136852, 1.678209, -.62915]])
    tcp = planner._fk_rows(q)
    offset = np.array([.0005, -.0004, .0001])
    tcp[0, :3, 3] += offset
    data.qpos[:] = q[0]
    mj.mj_forward(model, data)
    boxes = list(_link_boxes(planner, q, tcp))
    assert [box[0] for box in boxes] == [f'link{i}' for i in range(3, 8)]
    for name, center, half in boxes:
        g = model.body(name).geomadr[0]
        mesh = model.geom_dataid[g]
        begin = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[begin:begin + model.mesh_vertnum[mesh]]
        xyz = vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] - planner._origin + offset
        assert np.all(np.abs(xyz * 1000. - center) <= half + 1.e-4)
    obs, problem = scene()
    center = boxes[1][1][0]
    obs[4] = dict(xy_mm=center[:2].tolist(), base_z_mm=center[2])
    report = screen_clearance([(1, 'observation', tcp, q)], obs, problem, planner=planner)
    assert not report['passed']
    assert any(x['body'] == 'link4' and x['obstacle_id'] == 4 for x in report['violations'])


def down(x, y, z=400.):
    pose = poses((x, z))[0]
    pose[1, 3] = y / 1000.
    return pose


@pytest.mark.parametrize('side,anchor', tuple(zip(('left', 'right'), bench.POST_XY_MM)))
def test_post_between_sparse_samples_including_segment_seam(side, anchor):
    x, y = anchor
    a, b = down(x, y - 250.), down(x, y + 250.)
    for paths in (([a, b],), ([a], [b])):
        report = screen_clearance([(1, 'observation', path) for path in paths], *scene())
        assert any(v['body'] == 'tool' and v['obstacle_id'] == f'gantry_{side}_post'
                   for v in report['violations'])
    # A diagonal can have a bounding box over the post and still miss it.
    safe = [a, down(0., y + 100.)]
    assert screen_clearance([(1, 'observation', safe)], *scene())['passed']


def test_camera_and_bar_have_height_and_tool_includes_the_flange():
    for xy, expected in ((bench.CAMERA_XY_MM, 'gantry_camera_lens'), ((250., 0.), 'gantry_crossbar')):
        low, high = down(*xy), down(*xy, 900.)
        assert screen_clearance([(1, 'observation', [low])], *scene())['passed']
        report = screen_clearance([(1, 'observation', [low, high])], *scene())
        assert any(v['obstacle_id'] == expected for v in report['violations'])


def test_initial_foot_occupancy_and_overhanging_release_are_rejected():
    obs, problem = scene()
    obs[4]['xy_mm'] = [bench.POST_XY_MM[0][0], 125.]
    report = screen_clearance([(1, 'park', [down(0., 0.)])], obs, problem)
    assert any(v['stage'] == 'initial' and v['obstacle_id'] == 'gantry_left_foot'
               for v in report['violations'])
    obs, problem = scene()
    problem['markers']['1']['target']['x_mm'] = 600.
    steps = cycle()
    steps[6][2][-1, 0, 3] = .600
    report = screen_clearance(steps, obs, problem)
    assert any(v['stage'] == 'release_height' and v['obstacle_id'] == 'table_edge'
               for v in report['violations'])


def test_carried_envelope_follows_the_lift_and_transfer():
    for x, z, obstacle in ((500., 400., 'gantry_right_post'), (0., 250., 'arm_base_column')):
        steps = cycle()
        steps[4] = (1, 'transfer', [down(x, -250., z), down(x, 250., z)])
        report = screen_clearance(steps, *scene())
        assert any(v['stage'] == 'transfer' and v['obstacle_id'] == obstacle and v['body'] == 'carried'
                   for v in report['violations'])
    steps = cycle()
    steps[4] = (1, 'transfer', [down(0., -250.), down(0., 250.)])
    assert screen_clearance(steps, *scene())['passed']


def test_nominal_arm_can_hit_a_post_even_with_tool_clear():
    pytest.importorskip('mujoco')
    from arm.sim_joint import SimJointPlanner
    planner = SimJointPlanner(calibrated=False)
    q = np.array([[.25339, .46829, -.08113, 1.99664, .42221, 2.12689, .54674]])
    tcp = planner._fk_rows(q)
    assert tool_fixture_gap(tcp)[0] > 5.
    report = screen_clearance([(1, 'observation', tcp, q)], *scene(), planner=planner)
    assert any(v['body'] == 'link5' and v['obstacle_id'] == 'gantry_right_post'
               for v in report['violations'])


def test_nominal_view_swap_happens_before_beam_pruning(monkeypatch):
    from arm.sim_sequence import rank_item
    from test_sim_sequence import make_flow, observation
    flow = make_flow(1, False)
    start = down(-250., -90.)
    # The reflected historical ID04 point clears the post as a point TCP,
    # while the provisional camera and gripper envelope clips its margin.
    blocked, clear = down(-400., -3.), down(-300., 290.)
    assert tool_fixture_gap(np.stack([start, blocked]))[0] < 0.
    monkeypatch.setattr(flow, '_observation_options',
                        lambda *args: [([start, blocked], 'blocked'), ([start, clear], 'clear')])
    def cycle_for_view(*args, observation_path, alternate_grasp):
        return 0., False, [('observation', observation_path[-1], .04, .1)]
    monkeypatch.setattr(flow, 'nominal_cycle', cycle_for_view)
    choice, = rank_item(flow, start, observation(0.), start_j7_rad=0., limit=1)
    assert choice.style == 'clear'
