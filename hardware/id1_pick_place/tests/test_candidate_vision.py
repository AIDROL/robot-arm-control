import json
import pytest
from arm.config import offline_config, Config
from arm.geometry import ArmError
from arm.pick_place import PickPlace


def test_read_only_candidate_vision_never_fakes_verified():
    d=offline_config().model_dump(mode='json')
    d['calibration']['calibration_status']='unverified';d['calibration']['calibration_source']='measured'
    c=Config.model_validate(d)
    with pytest.raises(ArmError):c.verify_measured_calibration()
    from arm.offline import replay
    with pytest.raises(ArmError):replay(c)
    assert c.candidate_tcp_from_camera.shape==(4,4)


def test_candidate_vision_read_only_uses_candidate_transform():
    import numpy as np
    from arm.offline import replay
    from arm.geometry import transform
    d=offline_config().model_dump(mode='json');d['calibration']['calibration_status']='unverified';d['calibration']['calibration_source']='measured';c=Config.model_validate(d)
    arm,camera=replay(offline_config())
    flow=PickPlace(c,arm,camera,lambda _:None)
    expected=transform(translation=[.3,.2,.4]); arm.read_settled_pose=lambda:(expected,0)
    flow._observe=lambda *a:object()
    captured=[]
    class Tracker:
        def estimate(self,frame,base_from_camera,*args):captured.append(base_from_camera);return object()
    flow.tracker=Tracker(); flow._log_observation=lambda *args:None
    flow.candidate_vision_test()
    np.testing.assert_allclose(captured[0],expected@c.candidate_tcp_from_camera)
    assert not arm.sdk.commands
    with pytest.raises(ArmError):c.verify_measured_calibration()


def test_candidate_vision_cli_refuses_nonmeasured_before_hardware(tmp_path,monkeypatch):
    import yaml
    from arm import cli
    d=offline_config().model_dump(mode='json');d['robot']['ip']='192.0.2.1'
    for name,obj in [('task',d['task']),('hardware',{k:v for k,v in d.items() if k not in ('task','calibration')}),('calibration',d['calibration'])]:
        (tmp_path/f'{name}.yaml').write_text(yaml.safe_dump(obj))
    monkeypatch.setattr(cli.XArm,'connect',lambda *a,**k:pytest.fail('opened hardware'))
    logs=tmp_path/'logs'
    assert cli.main(['candidate-vision-test','--task',str(tmp_path/'task.yaml'),'--hardware',str(tmp_path/'hardware.yaml'),'--calibration',str(tmp_path/'calibration.yaml'),'--logs',str(logs)])==1
    assert json.loads(next(logs.glob('*/result.json')).read_text())['error_code']=='HAND_EYE_UNAVAILABLE'


def test_candidate_vision_retries_stale_startup_frames_but_does_not_move():
    from arm.offline import replay
    d=offline_config().model_dump(mode='json');d['calibration']['calibration_status']='unverified';d['calibration']['calibration_source']='measured';cfg=Config.model_validate(d)
    arm,camera=replay(offline_config());flow=PickPlace(cfg,arm,camera,lambda _:None)
    calls=[]
    def observe(*args):
        calls.append(1)
        if len(calls)<4:raise ArmError('STALE_FRAME')
        return object()
    flow._observe=observe;flow._log_observation=lambda *args:None
    class Tracker:
        def estimate(self,*args):return object()
    flow.tracker=Tracker();flow.candidate_vision_test()
    assert len(calls)==4
    assert not arm.sdk.commands


def test_reused_sample_retries_queued_frame_with_same_freshness_barrier():
    from arm.offline import replay

    cfg = offline_config()
    cfg = cfg.model_copy(update={"calibration": cfg.calibration.model_copy(update={
        "calibration_status": "unverified", "calibration_source": "measured"
    })})
    arm, camera = replay(offline_config())
    flow = PickPlace(cfg, arm, camera, lambda _: None)
    sample = arm.read_settled_pose()
    barriers = []
    result = object()

    def observe(pose_sample, timeout, details, *, fresh_after):
        assert pose_sample is sample
        barriers.append(fresh_after)
        if len(barriers) == 1:
            raise ArmError("STALE_FRAME")
        return result

    flow._observe = observe
    flow.tracker.estimate = lambda frame, *_: frame
    flow._log_observation = lambda *_: None
    assert flow.candidate_vision_test(sample=sample) is result
    assert len(barriers) == 2 and barriers[0] == barriers[1] >= sample[1]
