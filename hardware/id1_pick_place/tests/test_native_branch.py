"""18:04 transfer: replay measured q in the actual production request monitor."""
import json
import numpy as np
import pytest
from arm.config import Config
from arm.geometry import ArmError
from arm.xarm import sdk_pose
from arm.sim_joint import SimJointPlanner
from arm.native_linear import estimate
from mzi_sim_replay import LOGS
from test_mzi_autoarm import controller, five, trace, no_hardware

ENTRY=LOGS/'20261225T100045526972Z-mzi-autoarm'
RUN=LOGS/'20261225T100228438475Z-run/arm/20261225T100228Z-cc3d0677d9'
DEFAULT=[[0.]*7,[1.]*7]


def reports(i):
    return [r for r in map(json.loads,(ENTRY/'feedback.jsonl').read_text().splitlines())
            if r['event']=='report' and r['segment']==i]


class PrefixReplayed(Exception):
    """The actual trace ends in midair. Never pretend to have reached the destination."""


@pytest.mark.parametrize('i,count',[(5,32),(7,58),(8,67),(9,47),(10,64),(11,32)])
def test_recorded_movel_at_measured_progress(i,count):
    # Predict from the first pose only. Feedback parameterises the comparison,
    # not the IK. No synthetic observations beyond the recorded stop.
    with np.load(ENTRY/f'stroke-{i:04}.npz') as z:
        assert z['native']=='MoveL'
        start,goal=z['reference_m'][[0,-1]]
        line=estimate(SimJointPlanner(),start,z['q_rad'][0],goal,float(z['speed']),float(z['acc']))
    rec=reports(i)
    assert len(rec)==count
    xyz=np.asarray([r['tcp'][:3] for r in rec])/1000.
    joints=np.asarray([r['q'] for r in rec])
    delta=goal[:3,3]-start[:3,3]
    def progress(x):
        return (x-start[:3,3])@delta/(delta@delta)
    xp=progress(line.reference_m[:,:3,3])
    pred=np.column_stack([np.interp(progress(xyz),xp,q) for q in line.q_rad.T])
    assert np.degrees(abs(pred-joints).max())<.3
    if i==11:
        assert .666 < progress(xyz).max() < .668
        assert np.degrees(line.metrics['peak_joint_speed_rad_s'])>10.


@pytest.mark.parametrize('case',['history','jump','weights','tcp'])
def test_replay_transfer_monitor(trace,case):
    cfg=Config.model_validate_json((RUN/'config.json').read_text())
    cfg=cfg.model_copy(update={'motion':cfg.motion.model_copy(update={
        'observation_reference_z_mm':193.29626,'observation_rpy_deg':(180.,0.,0.)})})
    with np.load(ENTRY/'stroke-0011.npz') as saved:
        start,goal=saved['reference_m'][[0,-1]]
        q0=saved['q_rad'][0]
    end=json.loads((RUN/'events.jsonl').read_text().splitlines()[-1])
    assert end['error_code']=='NATIVE_BRANCH_DEVIATION'
    frames=reports(11)
    assert len(frames)==32
    reproduced=json.loads((LOGS.parents[2]/'diagnostics/branch-1804/readonly-ik.json').read_text())
    curve=np.asarray(reproduced['q_rad']['photo'])
    assert np.min(np.max(abs(curve-frames[-1]['q']),axis=1))>.17
    arm,_=five.connection(cfg,sdk_pose(start))
    sdk=controller(arm,start,q0)
    arm.initialized=arm.gripper_initialized=sdk.gripper_enabled=arm.carrying=True
    arm.check_held=lambda:65.
    sdk.version_number=(2,8,101)
    sdk.get_xarm7_ik_redundancy=lambda:(0,DEFAULT if case!='weights' else [[0.]*7,[2.]*7])
    trace.phase,trace.marker='transfer',21
    seen=[]
    events=[]
    arm.emit=events.append
    def watch(*_,monitor,path_monitor,**kw):
        for j,r in enumerate(frames):
            sdk.q=np.array(r['q'])
            sdk.pose=list(r['tcp'])
            if j==12 and case=='jump':
                sdk.q[0]+=.35
            if j==12 and case=='tcp':
                sdk.pose[1]+=7.
            arm.pause(.2)
            path_monitor(arm.read_tcp_pose())
            monitor()
            seen.append(j)
        raise PrefixReplayed()
    arm.wait_until_motion_complete=watch
    def run():
        arm.move_pose(goal,.04,acceleration=.03,monitor=lambda:arm.check_held(),
                      expected_start=start,via=[np.array(end['through_tcp_m'][0])])
    if case=='history':
        with pytest.raises(PrefixReplayed):
            run()
        assert len(seen)==32 and len(sdk.moves)==1
        assert sdk.moves[0][0]=='MoveL' and sdk.moves[0][-1]['speed']<=38.
        np.testing.assert_allclose(sdk.moves[0][-2],sdk_pose(goal),rtol=0,atol=1.e-9)
        with np.load(trace.folder/'stroke-0001.npz') as data:
            assert data['verified_q_rad'].shape==(69,7)
            assert data['verified_tcp_m'].shape==(69,4,4)
            assert np.max(abs(np.diff(data['q_rad'],axis=0))/.01)<np.deg2rad(10.)
    else:
        code={'jump':'NATIVE_BRANCH_DEVIATION','weights':'NATIVE_REDUNDANCY_CONFIG',
              'tcp':'UNEXPECTED_PATH_DEVIATION'}[case]
        with pytest.raises(ArmError,match=code):
            run()
        assert len(sdk.moves)==int(case!='weights')
        if case=='jump':
            reject,=[r for r in events if r['event']=='native_branch_rejected']
            assert reject['max_error_rad']>.17 and len(reject['actual_q_rad'])==7
