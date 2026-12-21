"""C02 five-tag direct batch, including the actual pick/place state machine.

Rounded inputs from batch 20261215T165622602942Z. All SDK, RGB-D and G2
feedback is synthetic. This tests control flow, not physical reachability.
"""
import numpy as np
import pytest

from arm.config import Config, offline_config
from arm.geometry import ArmError, marker_pose, wrap_yaw, yaw_of
from arm.m02 import park_pose, pending_pickups
from arm.offline import replay
from arm.pick_place import PickPlace
from arm.xarm import sdk_pose
from id1_task import plan_m02_orders


# Marker XY and top plane in millimetres, directed yaw in degrees.
SCAN = {21: (-22.162, -389.244, 192.27, 80.406),
        1: (363.313, -412.294, 195.28, 92.764),
        22: (158.477, -401.269, 191.70, 89.002),
        5: (504.469, 47.673, 199., -2.390),
        2: (297.560, 247.210, 200.25, -93.771)}
GOALS = {21: (179.916, -228.402, -6.097), 1: (453.360, -257.612, 173.903),
         22: (304.253, -382.480, 83.903), 5: (319.124, -243.272, 83.903),
         2: (348.759, 34.149, -96.097)}
START = [-98.923, -375.857, 401.271, -3.13476, -.000228, -2.290625]


def config_for(part):
    x, y, *_ = SCAN[part]
    tx, ty, yaw = GOALS[part]
    cfg = offline_config(task=dict(source=dict(x_mm=x, y_mm=y),
                                   target=dict(x_mm=tx, y_mm=ty, yaw_deg=yaw))).model_dump()
    cfg['vision'].update(marker_selection='specified_id', marker_id=part)
    cfg['grasp'].update(closing_axis_tcp=(0., 1., 0.), symmetric_180=True,
                        marker_to_pinch_mm=(0., 0., -40.))
    cfg['gripper'].update(tcp_to_pinch_mm=0., open_mm=75, close_mm=50, held_mm=None)
    cfg['placement'].update(z_offset_mm=0.)
    offset = (0., 0., 172., 0., 0., 0.)
    cfg['robot'].update(tcp_offset_mm_deg=offset)
    cfg['calibration'].update(controller_tcp_offset_mm_deg=offset)
    # Synthetic wrist camera with the bench's approximate in-plane displacement.
    eye = np.eye(4)
    eye[:3, 3] = [.0662, -.0322, -.1483]
    cfg['calibration']['hand_eye'].update(T_tcp_from_camera=eye.tolist())
    vertical = 20. if part == 2 else 30.
    motion = cfg['motion']
    motion.update(adaptive_observation=True, combine_observation_motion=True,
                  combine_transfer_motion=True, transfer_tcp_z_mm=400.,
                  pregrasp_clearance_mm=40., retreat_clearance_mm=100.,
                  clearance_transit_mm_s=vertical, speed_mm_s=40., release_speed_mm_s=5.)
    motion['pregrasp_profiles']['conservative'].update(
        observation_mm_s=40., transfer_mm_s=40., retreat_mm_s=40.,
        grasp_clearance_mm_s=vertical, lift_mm_s=vertical,
        approach_mm_s=5., trial_mm_s=5., transfer_acceleration_mm_s2=30.,
        lift_acceleration_mm_s2=30.)
    return Config.model_validate(cfg)


def connection(cfg, start, *, planning=False):
    part = cfg.vision.marker_id
    x, y, plane, yaw = SCAN[part]
    # D435 sees a lower top than the nominal overhead plane for the spare cube.
    z = 189.32 if part == 5 else plane
    arm, frames = replay(cfg, object_pose=marker_pose(np.array([x, y, z]) / 1000., np.deg2rad(yaw)))
    sdk = arm.sdk
    sdk.pose = list(start)
    sdk.version_number = (2, 8, 2)
    sdk.collision_sensitivity = 3
    sdk.self_collision_params = [1, 9, [0.] * 6]
    arm.supervised = arm.continuous_paths = True
    arm.diagnose_remote_tcp = False
    arm.chain_canceled = lambda: False
    arm.report_time = arm.clock()
    advance = arm.pause

    def tick(seconds):
        advance(seconds)
        arm.report_time = arm.clock()

    # A reversible mapping for Cartesian samples only. Keep the
    # offline SDK's separate J7-only rotation model for measured wrist turns.
    wrist_fk = sdk.get_forward_kinematics

    def inverse(pose, ref_angles=None, **kw):
        j7 = sdk.j7 if ref_angles is None else ref_angles[6]
        return 0, [*(np.array(pose[:3]) / 10000.), *(np.array(pose[3:]) / 100.), j7]

    def forward(q, **kw):
        if not any(q[:6]):
            return wrist_fk(q, **kw)
        return 0, [*(np.array(q[:3]) * 10000.), *(np.array(q[3:6]) * 100.)]

    def registers(request, **kw):
        assert request == [8, 3, 0, 0, 0, 4]
        assert sdk.tcp_from_marker is not None
        return 0, [8, 3, 8, 0, 2, 0, 0, 0, 90, 0, 35]

    arm.pause = tick
    sdk.get_inverse_kinematics = inverse
    sdk.get_forward_kinematics = forward
    sdk.set_rs485_data = registers
    if planning:
        arm.authorize = arm.gripper_authorize = None
    else:
        arm.supervised_pick_test = True
        arm.enable_direct_planning()
    return arm, frames


def test_direct_c02_five_pick_place_cycles_and_empty_return():
    run_five_parts(config_for, connection)


def run_five_parts(make_config, connect, *, expected_order=(21, 1, 2, 5, 22), first_id05=False):
    configs = {part: make_config(part) for part in SCAN}
    scene = {i: dict(xy_mm=[x, y], base_z_mm=z, yaw_deg=yaw)
             for i, (x, y, z, yaw) in SCAN.items()}
    markers = {str(i): dict(target=cfg.task.target.model_dump()) for i, cfg in configs.items()}
    markers['5'].update(role='splitter', base_size_mm=[80, 80])
    problem = dict(assembly_order=list(configs), markers=markers, removed_marker=dict(marker_id=4),
                   workflow=dict(scene_match_xy_mm=4., scene_match_yaw_deg=3.))
    pending = pending_pickups(problem, scene)
    planner, _ = connect(configs[pending[0]], START, planning=True)
    report, selections = plan_m02_orders(
        planner, planner.read_tcp_pose(), [configs[i] for i in pending], {i: scene[i] for i in pending},
        planner.chain_canceled, 2., problem, scene, per_item=True, direct=True, first_id05=first_id05)
    assert not planner.sdk.commands
    assert report['controller_steps'] == 0
    assert tuple(selections) == expected_order

    start, wrist = START, planner.sdk.j7
    for part, (yaw, flipped, scale, style, short) in selections.items():
        assert scale == 1. and short
        cfg = configs[part]
        arm, camera = connect(cfg, start)
        arm.sdk.j7 = wrist
        events = []
        arm.emit = events.append
        flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *_: True,
                         auto_once=True, short_legs=short, planned_observation_yaw=yaw,
                         planned_observation_style=style, planned_grasp_flip=flipped)
        result = flow.pick_place()
        assert result['marker_id'] == part and result['motion_completed'] and result['grasp_verified']
        assert not result['placement_confirmed']
        assert not arm.carrying and not flow.object_gripped and arm.sdk.tcp_from_marker is None
        ended = {e['stage']: e for e in events if e['event'] == 'ended'}
        assert ended['trial_lift']['active_hold_checked_s'] == 3.
        assert ended['trial_lift']['verification_method'] == 'g2_hold_after_trial_lift'
        phases = list(ended)
        assert phases.index('trial_lift') < phases.index('transfer') < phases.index('release')
        assert phases.index('release') < phases.index('retreat')
        assert [e['carrying'] for e in events if e['event'] == 'load_state'] == [True, False]
        assert [e['before_grip'] for e in events if e['event'] == 'transfer_route_selected'] == [True, False]
        assert ended['transfer']['actual_tcp_m'][2][3] == pytest.approx(.4)
        assert ended['close']['actual_tcp_m'][2][3] == pytest.approx(
            (ended['plan_grasp']['measured_marker_xyz_mm'][2] - 40.) / 1000.)
        actual = arm.sdk.marker_on_table
        scene[part].update(xy_mm=(actual[:2, 3] * 1000.).tolist(), yaw_deg=np.degrees(yaw_of(actual)))
        assert abs(np.degrees(wrap_yaw(yaw_of(actual) - cfg.task.target_yaw_rad))) < 3.
        assert part not in pending_pickups(problem, scene)
        start, wrist = sdk_pose(arm.read_tcp_pose()), arm.sdk.j7
        print(f"离线 ID{part:02d} 试提、搬运、放置、退回完成，模拟顶标 XY {np.round(actual[:2, 3] * 1000., 2)} mm")
    assert flow.park_after_release()['park_completed']
    np.testing.assert_allclose(flow.arm.read_tcp_pose(), park_pose(), atol=1e-8)
    assert pending_pickups(problem, scene) == []
    print('模拟空爪返回 −Y，五标终点均在容差内。')


def test_splitter_losing_g2_current_during_trial_never_transfers():
    cfg = config_for(5)
    arm, camera = connection(cfg, START)
    events = []
    read = arm.sdk.set_rs485_data

    def lose_current(request, **kw):
        code, data = read(request, **kw)
        if arm.sdk.pose[2] > 165.:  # Above the 149 mm close pose, within the 30 mm trial.
            data[-1] = 0
        return code, data

    arm.sdk.set_rs485_data = lose_current
    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *_: True,
                     auto_once=True, short_legs=True, planned_observation_yaw=-.35849,
                     planned_observation_style='current/direct/1', planned_grasp_flip=True)
    with pytest.raises(ArmError, match='GRIPPER_ACTIVE_HOLD_UNCONFIRMED'):
        flow.pick_place()
    assert flow.object_gripped and not flow.grasp_verified
    assert arm.sdk.tcp_from_marker is not None
    assert any(e['stage'] == 'trial_lift_motion' and e['event'] == 'started' for e in events)
    assert not any(e['stage'] in ('lift', 'transfer', 'release', 'park') for e in events)
