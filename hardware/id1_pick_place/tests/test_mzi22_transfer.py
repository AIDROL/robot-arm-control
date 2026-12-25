"""Offline replay of ID22 20261222T051026Z: measured poses with a mock controller."""
import numpy as np
import pytest
from arm.geometry import ArmError
from test_adaptive_transfer import id04
from arm.pick_place import PickPlace
import test_full_bench_cycle as five

VETOES = [(-21.056,-299.295,-79.255),(-22.336,-300.328,-90.659),
          (-18.497,-297.230,-67.342),(-26.710,-342.039,-85.308)]

def recorded(*, usb=True):
    flow, events, plan = id04(target=(-245., -480., 45.), pickup=(.29246490266, -.04630902091, .19030149126,
        np.pi - np.arcsin(.021162721546676328)))
    cfg=flow.config
    profiles=cfg.motion.pregrasp_profiles
    profile=profiles.conservative.model_copy(update=dict(split_long_moves=True,grasp_clearance_mm_s=20.,lift_mm_s=20.))
    motion=cfg.motion.model_copy(update=dict(mzi_remote_review=usb,ik_j2_floor_deg=-116.,clearance_transit_mm_s=20.,
             pregrasp_profiles=profiles.model_copy(update=dict(conservative=profile))))
    flow.config=flow.arm.config=flow.arm.sdk.config=cfg.model_copy(update=dict(motion=motion,
                        grasp=cfg.grasp.model_copy(update={'symmetric_180':True}),
                        vision=cfg.vision.model_copy(update={'marker_id':22})))
    def veto(p, **kwargs):
        return 0, bool(abs(p[2]-400.)<.01 and any(np.hypot(p[0]-x,p[1]-y)<.45 and
                          abs(np.rad2deg(p[5])-a)<.15 for x,y,a in VETOES))
    flow.arm.sdk.is_tcp_limit=veto
    return flow, events, plan


def test_original_incident_keeps_four_vetoes_without_usb_opt_in():
    flow, events, plan = recorded(usb=False)
    with pytest.raises(ArmError, match='TCP_LIMIT.*transfer, sample 18'):
        plan()
    assert [e['style'] for e in events if e['event']=='transfer_route_rejected'] == [
        'sync', 'early', 'late', 'outward']
    assert not flow.arm.sdk.commands
    flow.arm.sdk.set_position.assert_not_called()


@pytest.mark.parametrize('firmware_accepts', [True, False])
def test_measured_crossing_requires_full_firmware_review(firmware_accepts):
    flow, events, plan = recorded()
    arm, sdk = flow.arm, flow.arm.sdk
    arm.emit = events.append
    arm.gripper_initialized = sdk.gripper_enabled = True
    # The read-only replay also vetoed the rest of the remote transfer and the drop.
    sdk.is_tcp_limit = lambda p, **kw: (0, bool(p[0] < -21.))
    def check(*p, **kw):
        assert kw['only_check_type'] in (1, 2, 3)
        sdk.only_check_result = 21 if not firmware_accepts and p[0] < -21 else 0
        return int(sdk.only_check_result != 0)
    sdk.set_position.side_effect = check
    if firmware_accepts:
        _, route = plan()
        assert route['style'] == 'sync' and route['screened'] and route['strokes'] >= 4
        modes = [c.kwargs['only_check_type'] for c in sdk.set_position.call_args_list]
        assert modes == [1] + [3] * (len(modes) - 2) + [2]
        assert flow._transfer_review
        assert any(e['event']=='lower_review_passed' for e in events)
    else:
        with pytest.raises(ArmError, match='CONTROLLER_PREVIEW_REJECTED'):
            plan()
        assert not any(e['event']=='transfer_route_selected' for e in events)
    assert not sdk.commands


def test_local_limit_cannot_be_arbitrated():
    flow, events, plan = recorded()
    flow.arm.sdk.is_tcp_limit = lambda p, **kw: (0, bool(185.<p[0]<220.))
    with pytest.raises(ArmError, match='TCP_LIMIT'):
        plan()
    flow.arm.sdk.set_position.assert_not_called()
    assert not flow.arm.sdk.commands


@pytest.mark.parametrize("trial_id", [None, 5])
def test_wrong_trial_record_cannot_start_a_loaded_recheck(trial_id):
    from types import SimpleNamespace
    flow, _, _ = recorded()
    flow.arm.carrying = flow.object_gripped = flow.grasp_verified = flow.lift_completed = True
    with pytest.raises(ArmError, match="TRIAL_LIFT_UNVERIFIED"):
        record = SimpleNamespace(marker_id=trial_id) if trial_id is not None else None
        flow._preview_refined_chain([], origin=np.eye(4), screen_transfer=True, trial_record=record)
    flow.arm.sdk.set_position.assert_not_called()
    assert not flow.arm.sdk.commands


@pytest.mark.parametrize('part,expected', [(1, False), (2, False), (4, True), (5, True), (21, True), (22, True)])
def test_remote_review_scoped_to_passive_optics(part, expected):
    flow, _, _ = recorded()
    cfg = flow.config
    arm = flow.arm
    arm.config = cfg.model_copy(update={'vision':cfg.vision.model_copy(update={'marker_id':part})})
    start, end = np.eye(4), np.eye(4)
    end[0,3] = .5
    assert arm.remote_splitter(start, end) is expected
    end[0,3] = .220
    assert not arm.remote_splitter(start, end)


@pytest.mark.parametrize('failure', ['none', 'clears_after_lift', 'live', 'held_review'])
def test_measured_id22_requires_new_held_review_and_live_checks(monkeypatch, failure):
    monkeypatch.setitem(five.SCAN, 22, (292.465, -46.309, 190.30149, 178.787))
    monkeypatch.setitem(five.GOALS, 22, (-245., -480., 45.))
    base = five.config_for(22)
    cfg = base.model_copy(update={'motion':base.motion.model_copy(update={
        'mzi_remote_review':True, 'ik_j2_floor_deg':-116.})})
    arm, camera = five.connection(cfg, five.START)
    events, modes, sent = [], {True:[], False:[]}, []
    arm.emit = events.append
    flow = PickPlace(cfg, arm, camera, events.append, confirm_motion=lambda *_: True,
                     auto_once=True, short_legs=True, planned_observation_yaw=0.,
                     planned_observation_style='current/direct/1', planned_grasp_flip=True)
    sdk = arm.sdk
    original = sdk.set_position
    def limit(p, **kw):
        distance = np.linalg.norm(np.subtract(p[:2], sdk.pose[:2]))
        if p[0] < -21. and distance > 380.:
            return 0, not (arm.carrying and failure == 'clears_after_lift')
        return 0, bool(failure == 'live' and arm.carrying and sdk.pose[2] >= 399.9
                       and .01 < distance <= 220. and p[0] < -235.)
    def send(*p, **kw):
        if kw.get('only_check_type'):
            modes[arm.carrying].append(kw['only_check_type'])
            sdk.only_check_result = 21 if arm.carrying and failure=='held_review' and p[0] < -21. else 0
            return int(sdk.only_check_result != 0)
        if arm.carrying:
            distance = np.linalg.norm(np.subtract(p[:2], sdk.pose[:2]))
            if distance > .01:
                sent.append((distance, kw['radius']))
        return original(*p, **kw)
    sdk.is_tcp_limit, sdk.set_position = limit, send
    if failure in ('live', 'held_review'):
        with pytest.raises(ArmError, match='TCP_LIMIT' if failure=='live' else 'CONTROLLER_PREVIEW_REJECTED'):
            flow.pick_place()
        assert arm.carrying and flow.object_gripped and sdk.tcp_from_marker is not None
        assert not any(e['event']=='started' and e['stage'] in ('lower','release_height','release') for e in events)
        assert bool(sent) == (failure=='live')
    else:
        result = flow.pick_place()
        assert result['grasp_verified'] and result['motion_completed']
        assert not arm.carrying and sdk.tcp_from_marker is None
        assert len(sent)>=4
    for held, sequence in modes.items():
        if failure == 'held_review' and held:
            assert sequence[0] == 1 and sequence[-1] == 3
        else:
            assert len(sequence) >= 8 and sequence == [1] + [3]*(len(sequence)-2) + [2]
    assert all(d <= 220. and radius == -1. for d, radius in sent)
