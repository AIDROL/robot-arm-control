"""No live xArm. Check the SDK requests and where the application waits."""
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arm.config import offline_config
from arm.geometry import ArmError, translated
from arm.offline import replay
from arm.pick_place import PickPlace


@pytest.fixture
def line():
    arm, _ = replay(offline_config())
    arm.chain_canceled = lambda: False
    arm.supervised = arm.initialized = arm.continuous_paths = True
    arm.diagnose_remote_tcp = False
    arm.sdk.version_number = (2, 8, 2)
    start = arm.read_tcp_pose()
    # 11:51 ID21. Three 69.242 mm clearance requests.
    goals = [translated(start, [0., 0., -.069242*i]) for i in (1, 2, 3)]
    steps = [('grasp_clearance', p, .02, .03) for p in goals]
    arm.sdk.get_inverse_kinematics = lambda pose, **kw: (0, [(pose[2]-400)/1000., *([0.]*6)])
    arm.sdk.get_forward_kinematics = lambda q, **kw: (0, [300., 200., 400.+q[0]*1000., *arm.sdk.pose[3:]])
    requests = []
    send = arm.sdk.set_position
    def record(*target, **kw):
        requests.append((target, kw))
        if kw.get('only_check_type'):
            return 0
        return send(*target, **kw)
    arm.sdk.set_position = record
    arm.wait_until_motion_complete = Mock(wraps=arm.wait_until_motion_complete)
    flow = PickPlace(arm.config, arm, None, lambda _: None, short_legs=True,
                     confirm_motion=lambda *_: True, auto_once=True, planned_observation_yaw=0.)
    return arm, flow, start, steps, requests


def test_clearance_one_wait_and_same_requests_as_preview(line):
    arm, flow, start, steps, requests = line
    events = []
    arm.emit = events.append
    arm.report_time = arm.clock()
    arm.sdk.realtime_tcp_speed = 19.94
    flow._preview_refined_chain(steps, origin=start)
    assert [kw['radius'] for _,kw in requests] == [0., 0., -1.]
    assert not arm.sdk.commands
    sample = flow._move_path('grasp_clearance', [(p, v) for _,p,v,_ in steps], .03)
    arm.wait_until_motion_complete.assert_called_once()
    assert len(requests) == 6
    for (goal,kw), sent in zip(requests[:3], requests[3:]):
        assert sent == (goal, {k:v for k,v in kw.items() if k != 'only_check_type'})
        assert kw['wait'] is False
    np.testing.assert_allclose(sample[0], steps[-1][1])
    nearest, = [e['nearest'] for e in events if e['event'] == 'through_point_feedback']
    assert len(nearest) == 2 and all(e['speed_mm_s'] == 19.94 and e['distance_mm'] < .001 for e in nearest)
    summary, = [e for e in events if e['event'] == 'controller_preview_finished']
    assert summary['controller_steps'] == 3 and summary['through_points'] == 2
    with pytest.raises(ArmError, match='PREVIEW'):
        flow._move_path('grasp_clearance', [(p,v) for _,p,v,_ in steps], .03)
    assert len(requests) == 6


@pytest.mark.parametrize('change', ['point', 'speed', 'acc', 'missing', 'drift', 'axial', 'limit', 'cancel'])
def test_changed_line_is_never_dispatched(line, change):
    arm, flow, start, steps, requests = line
    flow._preview_refined_chain(steps, origin=start)
    legs = [(p, v) for _,p,v,_ in steps]
    if change == 'point':
        legs[1][0][0,3] += .01
    if change == 'speed':
        legs[1] = (legs[1][0], .01)
    if change == 'missing':
        legs.pop()
    if change == 'drift':
        arm.sdk.pose[0] += 3.
    if change == 'axial':
        arm.sdk.pose[2] -= 5.
    if change == 'limit':
        arm.sdk.is_tcp_limit = lambda pose, **kw: (0, pose[2] < 280.)
    if change == 'cancel':
        arm.chain_canceled = lambda: True
    with pytest.raises(ArmError):
        flow._move_path('grasp_clearance', legs, .02 if change == 'acc' else .03)
    assert len(requests) == 3 and not arm.sdk.commands


def test_only_forward_collinear_motion_can_share_a_wait(line):
    from arm.strokes import path_radii
    _, _, start, steps, _ = line
    assert path_radii(start, steps) == {0:0., 1:0.}
    def path(deltas, labels=('transfer', 'transfer'), yaw=(0., 0.), rate=(.04, .04)):
        result = []
        for i,d in enumerate(deltas):
            p = translated(start, d)
            p[:3, :3] = start[:3,:3] @ Rotation.from_euler('z', yaw[i], degrees=True).as_matrix()
            result.append((labels[i], p, rate[i], .03))
        return path_radii(start, result)
    straight = [[.1,0,0],[.2,0,0]]
    assert path(straight, yaw=(45.,90.)) == {0:0.}
    assert not path(straight, yaw=(90.,180.))
    assert not path(straight, yaw=(0.,90.))
    assert not path(straight, labels=('grasp_approach','grasp_approach'))
    assert not path(straight, labels=('lift','transfer'))
    assert not path(straight, rate=(.02,.04))
    assert not path([[.1,0,0],[.1,.1,0]])
    assert not path([[.1,0,0],[-.1,0,0]])


@pytest.mark.parametrize('fault', ['cancel', 'drift', 'feedback', 'hold', 'offset'])
def test_partial_stroke_does_not_send_later_commands_after_fault(line, fault):
    arm, flow, start, steps, requests = line
    flow._preview_refined_chain(steps, origin=start)
    write = arm.sdk.set_position
    def interrupt(*target, **kw):
        code = write(*target, **kw)
        if fault == 'drift':
            arm.sdk.pose[0] += 10.
        elif fault == 'feedback':
            arm.sdk.state = 4
        elif fault == 'cancel':
            arm.chain_canceled = lambda: True
        elif fault == 'offset':
            arm.sdk.tcp_offset = [0.] * 6
            arm.sdk.tcp_offset[0] = 50.
        return code
    arm.sdk.set_position = interrupt
    if fault == 'hold':
        def hold():
            if len(requests) > 3:
                raise ArmError('GRIPPER_HOLD_LOST')
        arm.check_held = hold
    with pytest.raises(ArmError):
        flow._move_path('grasp_clearance', [(p,v) for _,p,v,_ in steps], .03, check_held=fault=='hold')
    assert len(requests) == 4
    arm.wait_until_motion_complete.assert_not_called()
