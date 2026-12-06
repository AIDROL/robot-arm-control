import pytest
from arm.config import offline_config
from arm.geometry import ArmError
from arm.offline import replay


def test_gripper_status_requires_grasping_and_enabled():
    arm, _ = replay(offline_config())
    arm.sdk.gripper_enabled = True
    arm.sdk.grip = 30
    assert arm.check_held() == 30
    arm.sdk.get_gripper_status = lambda **kwargs: (0, 8)
    with pytest.raises(ArmError, match='GRIPPER_CLOSE_FAILED'):
        arm.check_held()


def test_failed_grip_records_raw_g2_status():
    from arm.config import offline_config
    from arm.offline import replay
    from arm.geometry import ArmError
    arm, _ = replay(offline_config())
    events = []
    arm.emit = events.append
    arm.sdk.get_gripper_status = lambda: (0, 8)
    with pytest.raises(ArmError, match='raw_status=8, state=stopped, enabled=True'):
        arm.check_held()
    assert events[-1]['raw_status'] == 8
    assert events[-1]['state'] == 'stopped'


def test_missing_native_status_is_not_success():
    arm, _ = replay(offline_config())
    arm.sdk.get_gripper_status = None
    with pytest.raises(ArmError, match='GRIPPER_STATUS_UNSUPPORTED'):
        arm.check_held()


def test_g2_probe_preserves_both_status_words_and_raw_current(monkeypatch):
    arm, _ = replay(offline_config())
    monkeypatch.setattr(arm.sdk, 'get_gripper_status', lambda: (0, 2))

    def read_registers(request, **kwargs):
        assert request == [8, 3, 0, 0, 0, 4]
        return 0, [8, 3, 8, 0, 10, 0, 0, 0, 90, 0, 35]

    monkeypatch.setattr(arm.sdk, 'set_rs485_data', read_registers, raising=False)
    status = arm.g2_probe_sample()
    assert (status['raw_status'], status['register_status']) == (2, 10)
    assert (status['q_axis_current_raw'], status['bus_current_raw']) == (90, 35)
    assert not status['enabled']


def test_pick_succeeds_without_camera_after_grasp():
    from arm.pick_place import PickPlace
    cfg = offline_config()
    arm, camera = replay(cfg)
    capture = camera.capture
    def guarded(timeout):
        if arm.sdk.tcp_from_marker is not None:
            raise AssertionError('camera used after closing')
        return capture(timeout)
    camera.capture = guarded
    flow = PickPlace(cfg, arm, camera, lambda row: None, confirm_lift=lambda: True)
    record = flow.pick_test()
    assert flow.object_gripped and flow.lift_completed and flow.object_lifted and flow.grasp_verified
    assert record.pose_source == 'pregrasp_estimate'


def test_rejected_confirmation_forbids_transfer():
    from arm.pick_place import PickPlace
    cfg = offline_config()
    arm, camera = replay(cfg)
    events = []
    flow = PickPlace(cfg, arm, camera, events.append, confirm_lift=lambda: False, allow_negative_release=True)
    with pytest.raises(ArmError, match='TRIAL_LIFT_UNVERIFIED'):
        flow.pick_place()
    assert flow.lift_completed and not flow.grasp_verified
    assert not any(row.get('stage') == 'transfer' for row in events)


def test_firmware_version_and_fault_are_checked():
    arm, _ = replay(offline_config())
    arm.sdk.get_gripper_version = lambda: (0, '3.4.2')
    with pytest.raises(ArmError, match='GRIPPER_STATUS_UNSUPPORTED'):
        arm.gripper_status()
    arm.sdk.get_gripper_version = lambda: (0, '3.4.3')
    arm.sdk.get_gripper_err_code = lambda **kwargs: (0, 9)
    assert arm.gripper_status()['fault'] == 9
    with pytest.raises(ArmError, match='GRIPPER_FEEDBACK_INVALID'):
        arm.check_held()


def test_native_status_communication_error_is_not_grasp():
    arm, _ = replay(offline_config())
    arm.sdk.get_gripper_status = lambda: (1, 10)
    with pytest.raises(ArmError, match='SDK_ERROR'):
        arm.check_held()


def test_status_loss_during_trial_blocks_transfer():
    from arm.pick_place import PickPlace
    cfg = offline_config()
    arm, camera = replay(cfg)
    events = []
    original = arm.sdk.get_gripper_status
    calls = 0
    def status():
        nonlocal calls
        if arm.sdk.tcp_from_marker is not None:
            calls += 1
        return (0, 8) if calls >= 3 else original()
    arm.sdk.get_gripper_status = status
    flow = PickPlace(cfg, arm, camera, events.append, allow_negative_release=True)
    with pytest.raises(ArmError, match='GRIPPER_CLOSE_FAILED'):
        flow.pick_place()
    assert not flow.grasp_verified
    assert not any(row.get('stage') == 'transfer' for row in events)


def test_empty_grip_is_rejected():
    arm, _ = replay(offline_config())
    arm.sdk.gripper_enabled = True
    arm.sdk.grip = arm.config.gripper.close_mm
    with pytest.raises(ArmError, match='GRIPPER_CLOSE_FAILED'):
        arm.check_held()


def test_grasping_state_can_use_no_universal_width_range():
    cfg = offline_config()
    cfg = cfg.model_copy(update={'gripper': cfg.gripper.model_copy(update={'held_mm': None})})
    arm, _ = replay(cfg)
    arm.sdk.gripper_enabled = True
    arm.sdk.grip = 60
    assert arm.check_held() == 60


def test_unverified_force_requires_explicit_supervised_gripper_authorization():
    cfg = offline_config()
    cfg = cfg.model_copy(update={'gripper': cfg.gripper.model_copy(update={'verified_max_force': None})})
    arm, _ = replay(cfg)
    with pytest.raises(ArmError, match='GRIPPER_FORCE_UNVERIFIED'):
        arm._check_force()
    arm.supervised = True
    with pytest.raises(ArmError, match='GRIPPER_FORCE_UNVERIFIED'):
        arm._check_force()
    arm.supervised_force_authorized = True
    arm._check_force()
    assert arm.config.gripper.verified_max_force is None


@pytest.mark.parametrize('current', [0, 2209])
def test_supervised_pick_without_enable_bit_requires_active_hold(current, monkeypatch):
    from arm.pick_place import PickPlace

    cfg = offline_config()
    arm, camera = replay(cfg)
    arm.supervised = True
    arm.supervised_pick_test = True
    original = arm.sdk.get_gripper_status
    monkeypatch.setattr(arm.sdk, 'get_gripper_status', lambda: (
        0, 2) if arm.sdk.tcp_from_marker is not None else original())
    monkeypatch.setattr(arm.sdk, 'set_rs485_data', lambda *args, **kwargs: (
        0, [8, 3, 8, 0, 2, 0, 0, 0, 100, *current.to_bytes(2, 'big')]), raising=False)
    stages = []
    events = []
    flow = PickPlace(cfg, arm, camera, events.append, confirm_lift=lambda: True,
                     confirm_motion=lambda stage, *_: stages.append(stage) or True)
    if current:
        flow.pick_test()
        assert flow.lift_completed and flow.object_lifted
        assert any(event.get('active_hold_checked_s') == 3. for event in events)
        assert 'trial_lift_motion' in stages
    else:
        with pytest.raises(ArmError, match='GRIPPER_ACTIVE_HOLD_UNCONFIRMED'):
            flow.pick_test()
        assert 'trial_lift_motion' not in stages
        assert not flow.lift_completed
