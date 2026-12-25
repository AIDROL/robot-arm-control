"""Offline checks for the isolated visual commissioning CLI."""
import os
import pytest
import mzi
from mzi_survey import summarize


def test_local_usb_mode_clears_inherited_network(monkeypatch):
    for key in ('MZI_HIK_URL','MZI_D435_URL','MZI_D435_INTRINSICS'):
        monkeypatch.setenv(key, 'test')
    mzi.configure_cameras({'camera_source':'usb'})
    assert not any(k in os.environ for k in ('MZI_HIK_URL','MZI_D435_URL','MZI_D435_INTRINSICS'))


@pytest.mark.parametrize('action',['assemble','plan','observe','move-screen','teach','ready'])
def test_debug_rejects_controller_commands(action, monkeypatch):
    monkeypatch.setattr(mzi.XArm, 'connect', lambda *a,**k:pytest.fail('controller access'))
    with pytest.raises(SystemExit) as exc:
        mzi.main([action])
    assert exc.value.code==2


def test_offline_check_and_safety_flags(monkeypatch):
    monkeypatch.setattr(mzi, 'wrist_camera', lambda *a:pytest.fail('camera access'))
    monkeypatch.setattr(mzi.XArm, 'connect', lambda *a,**k:pytest.fail('controller access'))
    assert mzi.main(['check'])==1
    cfg=mzi.config()
    assert not cfg.safety.arm_motion_enabled and not cfg.safety.gripper_motion_enabled


def test_summary_uses_real_base_coordinates_and_no_assumed_screen_size():
    p=mzi.read_problem(mzi.PROBLEM)
    poses={i:dict(xy_mm=[v['target']['x_mm'],v['target']['y_mm']],yaw_deg=v['target']['yaw_deg'])
           for i in mzi.IDS for v in [p['markers'][str(i)]]}
    poses[5],poses[22]=poses[22],poses[5]
    result=summarize(poses,p)
    assert result['missing_size']==[2]
    assert result['targets'][2]!=result['far']
    assert {tuple(a['ids']) for a in result['occupied_targets']}=={(5,22),(22,5)}
