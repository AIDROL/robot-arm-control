"""Offline integration checks. No hardware calls are permitted in these tests."""
from types import SimpleNamespace
from pathlib import Path
import json
import numpy as np
import pytest

from arm.geometry import ArmError
from arm.problem import base_radius
from arm.offline import replay
from arm.config import offline_config
from arm.xarm import XArm
import mzi_six as six


@pytest.fixture(autouse=True)
def no_devices(monkeypatch):
    def refuse(*a,**kw):
        pytest.fail("offline only")
    monkeypatch.setattr(XArm, 'connect', refuse)
    monkeypatch.setattr(six.bench,'isolated_snapshot', refuse)


def test_laser_screen_and_folded_paths():
    task=six.mzi.read_problem(six.PROBLEM)
    original=six.mzi.read_problem(six.mzi.PROBLEM)
    xy={}
    for k,spec in task['markers'].items():
        v=spec['target']
        old=original['markers'][k]['target']
        assert (v['x_mm'],v['y_mm'])==(-old['x_mm'],old['y_mm'])
        xy[int(k)]=np.array(six.mzi.target_xy(v))
    assert task['screen_positions']['far']==dict(x_mm=265,y_mm=-480,yaw_deg=180)
    assert base_radius(2,task['markers']['2'])==75
    assert task['markers']['1']['target']['yaw_deg']==0
    assert task['markers']['2']['target']['yaw_deg']==180
    for i,j,k in [(4,21,5),(4,22,5)]:
        incoming=xy[j]-xy[i]
        outgoing=xy[k]-xy[j]
        a=np.deg2rad(task['markers'][str(j)]['target']['yaw_deg'])
        normal=np.array([np.cos(a),np.sin(a)])
        unit=incoming/np.linalg.norm(incoming)
        assert unit@normal<0
        np.testing.assert_allclose(unit-2*(unit@normal)*normal,outgoing/np.linalg.norm(outgoing),atol=1e-9)
    assert task['markers']['4']['target']['yaw_deg']==task['markers']['5']['target']['yaw_deg']==0
    assert original['markers']['2']['base_size_mm'] is None


@pytest.mark.parametrize('value', [float('nan'),True,0,74.99])
def test_no_shrinking_screen_disk(value):
    with pytest.raises(ValueError):
        base_radius(2,dict(role='detector',base_radius_mm=value))


def test_reject_new_j2_margin_without_changing_controller():
    cfg=offline_config()
    arm,_=replay(cfg.model_copy(update={'motion':cfg.motion.model_copy(update={'ik_j2_floor_deg':-116.})}))
    arm.supervised=True
    arm.sdk.is_joint_limit=lambda *a,**kw:(0,False)
    q=np.deg2rad([-61.26093,-116.79033,43.52162,50.07377,83.75058,141.68427,277.48770])
    arm.sdk.get_inverse_kinematics=lambda *a,**kw:(0,q)
    with pytest.raises(ArmError,match="J2 规划余量"):
        arm._seeded_ik([0.]*6,np.zeros(7))
    q[1]=np.deg2rad(-115.)
    np.testing.assert_allclose(arm._seeded_ik([0.]*6,np.zeros(7)),q)
    arm.sdk.is_joint_limit=lambda *a,**kw:(0,True)
    with pytest.raises(ArmError,match="JOINT_LIMIT"):
        arm._seeded_ik([0.]*6,np.zeros(7))
    assert not arm.sdk.commands


@pytest.mark.parametrize('answer', ['','VERIFIED'])
@pytest.mark.parametrize('cruise', [False, True])
def test_session_scoped_review_and_direct_flags(tmp_path,monkeypatch,answer,cruise):
    monkeypatch.setattr(six.sys,'stdin',SimpleNamespace(isatty=lambda:True))
    monkeypatch.setattr(six,'hardware_profile',lambda:'frozen')
    monkeypatch.setattr(six,'evidence',lambda p:dict(id05_xy_differences_mm=[2.1,3.7]))
    monkeypatch.setattr(six.bench,'log_directory',lambda name:tmp_path)
    monkeypatch.setattr('builtins.input',lambda q:answer)
    calls=[]
    def batch(args):
        calls.append(args)
        assert six.bench.SESSION_HARDWARE.get()=='frozen'
        assert six.bench.SESSION_MZI_CRUISE.get() is cruise
        assert (six.bench.SESSION_SIM_CONTROL.get() is not None) is cruise
        assert six.bench.SESSION_MZI_KEEP_PLACED.get() is None
        assert {'--direct','--measured-pickups','--adaptive-m02','--batch-auto','--smooth','--transit-only'} <= set(args)
        assert args[args.index('--speed-scale')+1]=='2'
        assert args[0]=='run' and '--recover-ready' not in args
        p=json.loads(Path(args[args.index('--problem')+1]).read_text())
        assert not six.mzi.check_configuration(p)
        assert set(p['assembly_order'])=={1,2,4,5,21,22}
        return 3
    monkeypatch.setattr(six.bench,'main',batch)
    assert six.main(['direct'] + (['--sim-control','--cruise'] if cruise else []))==(3 if answer else 1)
    assert not six.bench.SESSION_MZI_CRUISE.get() and six.bench.SESSION_SIM_CONTROL.get() is None
    assert len(calls)==int(bool(answer))
    assert six.bench.SESSION_HARDWARE.get() is None
    assert six.read(six.PROBLEM)['registration_status']=='unconfirmed'


def test_noninteractive_rejected(monkeypatch):
    monkeypatch.setattr(six.sys,'stdin',SimpleNamespace(isatty=lambda:False))
    assert six.main(['direct'])==1
    assert six.main(['ik-test','missing','--joint','7'])==1



def test_layout_always_uses_left_screen(monkeypatch):
    args=[]
    monkeypatch.setattr(six.mzi,'main',lambda a:args.extend(a) or 0)
    assert six.main(['layout'])==0
    assert args==['layout','--problem',str(six.PROBLEM)]


def test_replay_metadata_and_separate_profile():
    # File checks only. A source distribution without this machine's bench
    # archive still runs all the standalone dispatch tests.
    if not all(p.exists() for p in (six.HARDWARE,six.HISTORY,six.BOARD)):
        pytest.skip('installation-specific test')
    cfg=six.mzi.config()
    assert not cfg.safety.arm_motion_enabled and not cfg.safety.gripper_motion_enabled
    assert six.evidence(six.read(six.PROBLEM))['id05_xy_differences_mm']==pytest.approx([2.06,3.70],abs=.01)
    assert six.hardware_profile() and six.bench.SESSION_HARDWARE.get() is None


@pytest.mark.parametrize("args", [["replay", "--fast-z"], ["layout", "--fast-z"],
                                  ["check", "--fast-z"], ["direct", "--fast"]])
def test_upper_speed_requires_explicit_direct_option(args):
    with pytest.raises(SystemExit):
        six.main(args)


def test_six_fast_z_export_and_rate_fallback(tmp_path, monkeypatch):
    """Drive the real CLI/export until all six jobs are ready. Never invoke a scan."""
    monkeypatch.setattr(six.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(six, "hardware_profile", lambda: "fixture")
    monkeypatch.setattr(six, "evidence", lambda p: dict(id05_xy_differences_mm=[2.1, 3.7]))
    monkeypatch.setattr(six.bench, "log_directory", lambda name: tmp_path)
    monkeypatch.setattr("builtins.input", lambda q: "VERIFIED")
    entry = six.bench.main
    batches = []

    def inspect(args):
        if args[0] == "run":
            batches.append({})
            assert (six.bench.SESSION_MZI_FAST_Z.get() is not None) == ("--fast-z" in args)
            return entry(args)
        assert args[:2] == ["check", "--task"]
        job = six.bench.Job.model_validate_json(Path(args[2]).read_text())
        batches[-1][job.marker_id] = job
        return 91 if len(batches[-1]) == 6 else 0

    monkeypatch.setattr(six.bench, "main", inspect)
    for opts in ([], ["--fast-z"], []):
        assert six.main(["direct", *opts]) == 91
        assert six.bench.SESSION_HARDWARE.get() is six.bench.SESSION_MZI_FAST_Z.get() is None
    normal, fast, repeated = batches
    assert normal == repeated
    assert set(normal) == set(fast) == {1, 2, 4, 5, 21, 22}
    for i, job in fast.items():
        expected = normal[i].model_dump()
        upper = 20. if i == 2 else 30.
        if i != 2:
            expected["clearance_transit_mm_s"] = upper
            expected["profile"].update(grasp_clearance_mm_s=upper, lift_mm_s=upper)
        assert job.model_dump() == expected
        assert job.profile.transfer_mm_s == job.profile.observation_mm_s == job.profile.retreat_mm_s == 40.
        assert job.profile.approach_mm_s == job.profile.trial_mm_s == job.release_speed_mm_s == 5.
        slower = six.bench.apply_validated_rate(job, .5)
        assert slower.profile.lift_mm_s == slower.profile.grasp_clearance_mm_s == upper / 2.
        assert slower.clearance_transit_mm_s == upper / 2.
        assert slower.release_speed_mm_s == 5.
    with pytest.raises(ValueError):
        six.bench.fast_z_job(normal[5])  # ID05 stays unavailable to generic callers.


@pytest.mark.parametrize("fault", ["no_session", "no_profile", "wrong_problem", "wrong_reference",
                                    "no_direct", "speed", "camera", "inventory", "review", "changed"])
def test_six_fast_z_rejects_wrong_scope_before_export(monkeypatch, tmp_path, fault):
    task = six.read(six.PROBLEM)
    task.update(registration_status="confirmed", camera_crosscheck_verified=True)
    if fault == "camera":
        task["camera_source"] = "network"
    if fault == "inventory":
        task["assembly_order"].remove(4)
    if fault == "review":
        task["registration_status"] = "unconfirmed"
    path, reference = tmp_path / "problem.json", tmp_path / "target-reference.json"
    path.write_text(json.dumps(task))
    if fault == "changed":
        task["markers"]["5"]["target"]["x_mm"] += 3
    scope = (tmp_path if fault == "wrong_problem" else path,
             tmp_path if fault == "wrong_reference" else reference, task)
    monkeypatch.setattr(six.bench, "SESSION_MZI_FAST_Z",
                        SimpleNamespace(get=lambda: None if fault == "no_session" else scope))
    monkeypatch.setattr(six.bench, "SESSION_HARDWARE",
                        SimpleNamespace(get=lambda: None if fault == "no_profile" else "fixture"))
    monkeypatch.setattr(six.bench, "plan_michelson", lambda *a, **kw: pytest.fail("unexpected export"))
    args = ["run", "--problem", str(path), "--scene-reference", str(reference), "--batch-auto",
            "--direct", "--adaptive-m02", "--measured-pickups", "--transit-only", "--smooth",
            "--speed-scale", "3" if fault == "speed" else "2", "--fast-z"]
    if fault == "no_direct":
        args.remove("--direct")
    if fault in {"camera", "inventory", "review", "changed"}:
        assert six.bench.main(args) == 1
    else:
        with pytest.raises(SystemExit):
            six.bench.main(args)
