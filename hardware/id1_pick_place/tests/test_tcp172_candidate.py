import json
from pathlib import Path
import numpy as np
import pytest
import yaml
from arm.config import offline_config, Config
from arm.geometry import ArmError, grasp_pose, marker_pose, transform


def candidate_config():
    d=offline_config().model_dump(mode='json')
    d['robot']['tcp_offset_mm_deg']=[0,0,172,0,0,0]
    d['gripper']['tcp_to_pinch_mm']=1.5
    d['calibration'].update(calibration_status='unverified',calibration_source='measured',controller_tcp_offset_mm_deg=[0,0,172,0,0,0])
    d['calibration']['hand_eye']['T_tcp_from_camera']=[[1,0,0,.066],[0,1,0,-.03],[0,0,1,-.148],[0,0,0,1]]
    return Config.model_validate(d)


def test_candidate_offline_access_requires_matching_tcp_and_never_unlocks_real():
    cfg=candidate_config()
    np.testing.assert_allclose((transform(translation=[.4,.2,.3]) @ cfg.candidate_tcp_from_camera)[:3,3],[.466,.17,.152])
    assert cfg.sdk_tcp_offset_mm_rad==(0,0,172,0,0,0)
    with pytest.raises(ArmError,match='HAND_EYE_UNAVAILABLE'):cfg.verify_measured_calibration()
    bad=cfg.model_copy(update={'calibration':cfg.calibration.model_copy(update={'controller_tcp_offset_mm_deg':(0,0,0,0,0,0)})})
    with pytest.raises(ArmError,match='HAND_EYE_UNAVAILABLE'):bad.candidate_tcp_from_camera


def test_1_5mm_additional_geometry_does_not_reapply_172mm():
    m=marker_pose([.3,.2,.1],0)
    pose=grasp_pose(m,[0,0,-.02],.0015,[1,0,0])
    legacy=grasp_pose(m,[0,0,-.02],.1735,[1,0,0])
    assert pose[2,3]==pytest.approx(.0815)
    assert legacy[2,3]-pose[2,3]==pytest.approx(.172)


def test_offline_inspection_reports_candidate_without_hardware(tmp_path,monkeypatch):
    from arm import cli
    c=candidate_config();d=c.model_dump(mode='json')
    for name,obj in [('task',d['task']),('hardware',{k:v for k,v in d.items() if k not in ('task','calibration')}),('calibration',d['calibration'])]:
        (tmp_path/f'{name}.yaml').write_text(yaml.safe_dump(obj))
    monkeypatch.setattr(cli.XArm,'connect',lambda *a,**k: pytest.fail('hardware accessed'))
    logs=tmp_path/'logs'
    code=cli.main(['inspect-calibration','--task',str(tmp_path/'task.yaml'),'--hardware',str(tmp_path/'hardware.yaml'),'--calibration',str(tmp_path/'calibration.yaml'),'--logs',str(logs)])
    assert code==0
    result=json.loads(next(logs.glob('*/result.json')).read_text())
    assert result['mode']=='offline' and result['calibration']['status']=='unverified'
    assert result['calibration']['measured_calibration_verified'] is False
    np.testing.assert_allclose(np.array(result['calibration']['T_tcp_from_camera'])[:3,3],[.066,-.03,-.148])


def test_unverified_gripper_geometry_blocks_real_motion_before_hardware(tmp_path,monkeypatch):
    from arm import cli
    c=candidate_config();d=c.model_dump(mode='json')
    d['safety']['arm_motion_enabled']=True
    for name,obj in [('task',d['task']),('hardware',{k:v for k,v in d.items() if k not in ('task','calibration')}),('calibration',d['calibration'])]:
        (tmp_path/f'{name}.yaml').write_text(yaml.safe_dump(obj))
    monkeypatch.setattr(cli.XArm,'connect',lambda *a,**k: pytest.fail('hardware accessed'))
    logs=tmp_path/'logs'
    assert cli.main(['motion-test','--authorize-arm','--task',str(tmp_path/'task.yaml'),'--hardware',str(tmp_path/'hardware.yaml'),'--calibration',str(tmp_path/'calibration.yaml'),'--logs',str(logs)])==1
    result=json.loads(next(logs.glob('*/result.json')).read_text())
    assert result['error_code']=='TCP_TO_PINCH_UNVERIFIED'


def test_candidate_rejected_for_real_vision_even_when_tcp_matches(tmp_path,monkeypatch):
    from arm import cli
    c=candidate_config();d=c.model_dump(mode='json');d['robot']['ip']='192.0.2.10'
    for name,obj in [('task',d['task']),('hardware',{k:v for k,v in d.items() if k not in ('task','calibration')}),('calibration',d['calibration'])]:
        (tmp_path/f'{name}.yaml').write_text(yaml.safe_dump(obj))
    monkeypatch.setattr(cli.XArm,'connect',lambda *a,**k: pytest.fail('hardware accessed'))
    logs=tmp_path/'logs'
    assert cli.main(['vision-test','--task',str(tmp_path/'task.yaml'),'--hardware',str(tmp_path/'hardware.yaml'),'--calibration',str(tmp_path/'calibration.yaml'),'--logs',str(logs)])==1
    assert json.loads(next(logs.glob('*/result.json')).read_text())['error_code']=='HAND_EYE_UNAVAILABLE'


def test_zero_additional_tcp_compensation_is_supported():
    d=offline_config().model_dump(mode='json');d['robot']['tcp_offset_mm_deg']=[0,0,172,0,0,0]
    d['gripper']['tcp_to_pinch_mm']=0
    cfg=Config.model_validate(d)
    m=marker_pose([.3,.2,.1],0)
    actual=grasp_pose(m,[0,0,-.02],cfg.gripper.tcp_to_pinch_m,[1,0,0])
    assert actual[2,3]==pytest.approx(.08)
    assert cfg.gripper.tcp_to_pinch_verified is False


def test_default_gripper_does_not_reapply_legacy_tool_length():
    from arm.config import Gripper
    assert Gripper().tcp_to_pinch_mm == 0
