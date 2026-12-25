"""USB observation geometry only. No devices, SDK or local log files required."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arm.config import Config, offline_config
from arm.geometry import ArmError, yaw_of
from arm.m02 import mzi_view_rejection, park_pose, vertical_reach_bound_mm
from arm.pick_place import PickPlace


# Marker centers from 20261222T080115428110Z-snapshot, with a synthetic camera below.
XY = {1: (-406.713783, -372.997784), 2: (318.899274, -418.987255),
      4: (199.629469, -113.394330), 5: (357.294590, -259.776303),
      21: (360.265659, -100.061072), 22: (194.710419, -275.339332)}
# Synthetic 90-degree wrist camera, offset by (70, -35, -150) mm.
EYE = [[0., -1., 0., .070],
       [1.,  0., 0., -.035],
       [0.,  0., 1., -.150],
       [0.,  0., 0., 1.]]


def planner(marker=1, *, flag='mzi_pickup_margin', adaptive=True, tcp=172., height=400., **kwargs):
    data = offline_config().model_dump()
    offset = (0., 0., tcp, 0., 0., 0.)
    data['robot']['tcp_offset_mm_deg'] = data['calibration']['controller_tcp_offset_mm_deg'] = offset
    data['calibration']['hand_eye']['T_tcp_from_camera'] = EYE
    data['vision'].update(marker_selection='specified_id', marker_id=marker, observation_distance_mm=350.)
    data['motion'].update(adaptive_observation=adaptive, combine_observation_motion=True,
                          transfer_tcp_z_mm=height)
    cfg = Config.model_validate(data)
    if flag:
        cfg = cfg.model_copy(update={'motion': cfg.motion.model_copy(update={flag: True})})
    return PickPlace(cfg, None, None, lambda _: None, short_legs=True, **kwargs)


def options(flow, start=None):
    xy = np.array(XY[flow.config.vision.marker_id]) / 1000.
    return list(flow._observation_options(park_pose() if start is None else start, xy))


@pytest.mark.parametrize('marker,remaining', [(1, 5), (2, 6), (4, 9), (5, 9), (21, 9), (22, 9)])
def test_1601_view_filter_preserves_valid_order_and_optical_axis(marker, remaining):
    def signature(path, style):
        return style, tuple(p.tobytes() for p in path)

    raw = options(planner(marker, flag=None))
    assert len({yaw_of(path[-1]) for path, _ in raw}) == 9
    flow = planner(marker)
    kept = options(flow)
    assert len({yaw_of(path[-1]) for path, _ in kept}) == remaining
    assert [signature(*item) for item in kept] == [
        signature(path, style) for path, style in raw
        if all(np.linalg.norm(p[:2, 3]) * 1000. <= vertical_reach_bound_mm() for p in path[1:])]
    for path, _ in kept:
        aim = path[-1] @ flow.config.tcp_from_camera @ [0., 0., .35, 1.]
        np.testing.assert_allclose(aim[:2] * 1000., XY[marker], atol=1e-8)


@pytest.mark.parametrize('marker,flag', [(1, 'mzi_pickup_margin'), (4, 'mzi_remote_review'),
                                         (2, 'mzi_sim_control')])
def test_1601_rejected_sample_also_vetoes_intermediate_waypoint(marker, flag):
    # 20261222T080117633575Z-batch-plan, ID01 observation, sample 9.
    point = park_pose()
    point[:2, 3] = [-.4016901028075974, -.42858517667702145]
    cfg = planner(marker, flag=flag).config
    rejection = mzi_view_rejection(cfg, [park_pose(), point, park_pose()])
    assert rejection.code == 'OBSERVATION_REACH_LIMIT'
    assert '587.40' in str(rejection) and '585.28' in str(rejection)
    # The reach formula does not apply to tilted or low poses.
    tilted = point.copy()
    tilted[:3, :3] = Rotation.from_euler('x', 175., degrees=True).as_matrix()
    low = point.copy()
    low[2, 3] = .25
    assert mzi_view_rejection(cfg, [park_pose(), low, tilted]) is None


def test_outside_corner_removed_without_changing_direct_leg_or_switching_a_pinned_style():
    start = park_pose()
    start[:2, 3] = [-.5, -.1]
    raw = options(planner(flag=None), start)
    corner, style = next((path, style) for path, style in raw if style == 'current/y-first/1')
    assert np.linalg.norm(corner[-1][:2, 3]) < .48
    assert max(np.linalg.norm(p[:2, 3]) for p in corner) > .59
    kept = options(planner(), start)
    assert [s for path, s in kept if np.array_equal(path[-1], corner[-1])] == [
        'current/direct/1', 'current/direct/0']
    pinned = planner(planned_observation_style=style, planned_observation_yaw=yaw_of(corner[-1]))
    with pytest.raises(ArmError, match='OBSERVATION_ROUTE_CHANGED'):
        next(pinned._observation_paths(start, np.array(XY[1]) / 1000.))


def test_bad_preferred_yaw_falls_back_only_when_unpinned():
    flow = planner(planned_observation_yaw=0.)
    assert abs(yaw_of(options(flow)[0][0][-1])) > .1
    xy = np.array(XY[1]) / 1000.
    flow.planned_observation_style = 'current/direct/1'
    with pytest.raises(ArmError, match='OBSERVATION_ROUTE_CHANGED'):
        next(flow._observation_paths(park_pose(), xy))
    with pytest.raises(ArmError, match='OBSERVATION_REACH_LIMIT'):
        options(planner(adaptive=False))
    with pytest.raises(ArmError, match='OBSERVATION_REACH_LIMIT'):
        list(planner()._observation_options(park_pose(), [.8, 0.]))
    original = options(planner(adaptive=False, flag=None))[0][0][-1]
    with pytest.raises(ArmError, match='OBSERVATION_REACH_LIMIT'):
        options(planner(planned_route={'observation_tcp_m': original.tolist()}))


@pytest.mark.parametrize('changes', [{'flag': None}, {'tcp': 140.}, {'height': 350.}])
def test_non_usb_or_other_tool_geometry_keeps_original_view(changes):
    assert options(planner(adaptive=False, **changes))[0][1] == 'fixed'
