"""Regression based on 20261222T053159Z-3d86e85da8. Synthetic camera and SDK, no I/O."""
import numpy as np
import pytest

from arm.geometry import ArmError
from test_observation_replan import bench, moves
import id1_task as task

XY = np.array([.2808239912787029, -.2400707802054865])
START = [-404.999969, -329.999969, 276.378540, 3.141593, 0., -3.141593]
# Synthetic 90-degree wrist camera, offset by (70, -35, -150) mm.
EYE = [[0., -1., 0., .070],
       [1.,  0., 0., -.035],
       [0.,  0., 1., -.150],
       [0.,  0., 0., 1.]]


def case():
    flow, events = bench()
    arm, cfg = flow.arm, flow.config
    hand = cfg.calibration.hand_eye.model_copy(update={'T_tcp_from_camera':EYE})
    profiles = cfg.motion.pregrasp_profiles
    profile = profiles.conservative.model_copy(update={'split_long_moves':True})
    motion = cfg.motion.model_copy(update=dict(path_step_m=.005, path_step_rad=.05,
              pregrasp_profiles=profiles.model_copy(update=dict(conservative=profile))))
    flow.config = arm.config = arm.sdk.config = cfg.model_copy(update=dict(
        calibration=cfg.calibration.model_copy(update={'hand_eye':hand}), motion=motion,
        vision=cfg.vision.model_copy(update={'marker_id':5})))
    # Aim the camera offset radially outward for the first, inward TCP view.
    flow.planned_observation_yaw = np.arctan2(XY[1], XY[0]) - np.arctan2(-EYE[1][3], EYE[0][3])
    arm.sdk.pose = START.copy()
    arm.emit = events.append
    def limit(p, **kw):
        # A synthetic veto strip crosses every long approach, but leaves each
        # endpoint clear. A new preview from the settled midpoint can pass.
        return 0, bool(arm.sdk.pose[0] < -350 and abs(p[2]-400) < .01 and 185. < p[0] < 195.)
    arm.sdk.is_tcp_limit = limit
    return flow, events


def test_replay_01_to_05():
    flow, events = case()
    start = flow.arm.read_tcp_pose()
    target = next(flow._observation_paths(start, XY))[-1]
    token = task.SESSION_HARDWARE.set("offline")
    try:
        flow.staged_view = task.mzi_staged_entry(True)
        pose, _ = flow._go_to_observation(XY, gripper_needed=True)
    finally:
        task.SESSION_HARDWARE.reset(token)
    np.testing.assert_allclose(pose,target, atol=1e-7)
    assert len([e for e in events if e['event']=='empty_view_midpoint']) == 1

    assert not task.mzi_staged_entry(True)
    assert sum(e['event']=='static_veto_ik_diagnostic' for e in events) >= 12
    assert any(np.linalg.norm(np.subtract(p[:3], [-91.832,-259.608,400.])) < .01 for p in moves(flow.arm))


def test_disabled_rejects_all_nine_views_without_commands():
    flow, events = case()
    with pytest.raises(ArmError, match='OBSERVATION_PATH_REJECTED: 9 views rejected.*186[.]635.*sample 4'):
        flow._go_to_observation(XY, gripper_needed=True)
    assert not flow.arm.sdk.commands


@pytest.mark.parametrize('fault', ['none','prefix','unverified_opening','lost_ik'])
def test_batch_first_crossing_rebuilds_complete_forecast(tmp_path, monkeypatch, fault):
    import test_six_direct_cycle as six
    import test_full_bench_cycle as five
    from arm.xarm import XArm
    monkeypatch.setattr(XArm, 'connect', lambda *a,**kw: pytest.fail("physical arm access"))
    scene = {**six.SCAN_051023, 1:(-401.647,-328.219,192.278888,-.265),
             22:(-242.263,-477.555,190.301047,45.148), 2:(409.257,-385.618,193.315880,108.88),
             5:(280.824,-240.071,190.014,2.523)}
    monkeypatch.setattr(five,'SCAN',scene)
    token = task.SESSION_HARDWARE.set((task.LOCAL/'hardware-tcp172.yaml').read_text())
    try:
        problem, configs = six._export(tmp_path, scene, fast_z=True)
        observations = {i:dict(xy_mm=[x,y],base_z_mm=z,yaw_deg=a) for i,(x,y,z,a) in scene.items()}
        pending = task.pending_pickups(problem, observations)
        assert set(pending) == {2,4,5,21}
        arm,_ = six._connect(configs[5],START,planning=True)
        sdk = arm.sdk
        # Veto every direct view from the far side. Prefix must be independently clear.
        sdk.is_tcp_limit = lambda p, **kw: (0, bool(p[0] > ( -230 if fault == 'prefix' else 140.)))
        if fault == 'unverified_opening':
            sdk.grip = 35.
        if fault == 'lost_ik':
            inverse = sdk.get_inverse_kinematics
            sdk.get_inverse_kinematics = lambda p, **kw: (10, []) if p[0]>140 else inverse(p, **kw)
        def plan():
            return task.check_batch_routes(arm, arm.read_tcp_pose(), [configs[k] for k in (5,2,21,4)],
                      observations, arm.chain_canceled, speed_scale=2., park=True, short_legs=True,
                      per_item=True, direct=True)
        if fault == 'none':
            report, selections = plan()
            assert list(selections)==[5,2,21,4]
            n=report['entry_tcp_steps']
            assert len(report['segments'])>n
            assert report['parts'][0]['steps'][n]['stage']=='observation'
            assert report['empty_entry_midpoint_mm'][2] == 400.
            assert all(x['static_tcp_queried'] for x in report['segments'][:n])
            assert not report['segments'][n]['static_tcp_queried']
            # Mock complete continuation, with 01 and 22 retained as obstacles.
            from arm.pick_place import PickPlace
            from arm.xarm import sdk_pose
            from arm.geometry import yaw_of
            position, wrist = START, sdk.j7
            for part, (yaw, flip, rate, style, short) in selections.items():
                assert part not in (1, 22) and rate == 1.
                driver, camera = six._connect(configs[part], position)
                driver.sdk.j7 = wrist
                if part == 5:
                    driver.sdk.is_tcp_limit = lambda p, **kw: (0, bool(
                        driver.sdk.pose[0] < -350 and p[0] > 140.))
                events = []
                flow = PickPlace(configs[part], driver, camera, events.append,
                                 confirm_motion=lambda *_: True, auto_once=True, short_legs=short,
                                 planned_observation_yaw=yaw, planned_observation_style=style,
                                 planned_grasp_flip=flip, staged_view=task.mzi_staged_entry(True))
                result = flow.pick_place()
                assert result['motion_completed'] and result['grasp_verified']
                if part == 5:
                    assert sum(e['event']=='empty_view_midpoint' for e in events) == 1
                marker = driver.sdk.marker_on_table
                observations[part].update(xy_mm=(1000*marker[:2,3]).tolist(),
                                          yaw_deg=np.rad2deg(yaw_of(marker)))
                position, wrist = sdk_pose(driver.read_tcp_pose()), driver.sdk.j7
            assert flow.park_after_release()['park_completed']
            assert not task.pending_pickups(problem, observations)
        else:
            with pytest.raises(ArmError, match='GRIPPER_NOT_RELEASED' if fault=='unverified_opening'
                               else 'BATCH_NO_VALID_ROUTE'):
                plan()
        assert not arm.sdk.commands
    finally:
        task.SESSION_HARDWARE.reset(token)
