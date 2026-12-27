"""Supervised empty vertical return from the measured 18:33 post-restart pose only.

No lateral travel, no gripper permission, no automatic handoff. Retain the
ordinary 389..400.5 mm photo entry gate for every native run.
"""
import sys
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

import id1_task as bench
import mzi_six as six
from mzi_photo import stationary
from mzi_sim_probe import _connection, _empty
from arm.geometry import ArmError, transform, rotation_error
from arm.joint_trace import JointTrace, CURRENT
from arm.safety import cancellation_signal, require_authorization
from arm.sim_batch import plan_stroke
from arm.sim_clearance import _link_boxes
from arm.sim_dispatch import compile_stroke, _rate_limits
from arm.sim_joint import SimJointPlanner
from arm.native_linear import require_default_ik
from arm.xarm import sdk_pose

START = transform(Rotation.from_euler('xyz',[3.126228,-.001160,-.706433]).as_matrix(),
                  [.293972076,.175400116,.465011261])
Q = np.array([.695635,-.303398,-.113750,1.564509,-.042652,1.877880,1.281620])


def check_origin(arm):
    m = arm.config.motion
    start,q = stationary(arm)
    require_default_ik(arm)
    if not (arm.config.vision.marker_id==21 and m.mzi_unified and m.mzi_sim_control
            and m.mzi_cruise and not m.high_transit and not m.mzi_fast_empty
            and not m.native_fast_empty and m.transfer_tcp_z_mm==400.
            and m.speed_mm_s==40. and m.max_joint_speed_rad_s==np.deg2rad(10.)
            and m.joint_acceleration_rad_s2==.5 and arm.gripper_authorize is None
            and arm.config.gripper.open_mm==75 and arm.config.gripper.tolerance_mm<=2.
            and np.linalg.norm(start[:3,3]-START[:3,3])<=.0001
            and rotation_error(start,START)<=.001 and np.max(abs(q-Q))<=.001):
        raise ArmError('VERTICAL_RETURN_ORIGIN')
    return start,q


def review(arm):
    start,q=check_origin(arm)
    goal=start.copy()
    goal[2,3]=.4
    model=SimJointPlanner()
    m=arm.config.motion
    step=plan_stroke(model,q,start,goal,m,.020,.030)
    for name,center,extent in _link_boxes(model,step.q_rad,step.tcp_m):
        if np.min(center[:,2]-extent[:,2])<250.:
            raise ArmError('PHOTO_LINK_CLEARANCE',name)
    def check(joints,pose):
        arm._check_chain_cancel()
        arm._joint_limits(joints)
        arm.check_workspace(pose)
        if not (.3999<=pose[2,3]<=.4652 and np.linalg.norm(pose[:2,3]-start[:2,3])<=.0003
                and rotation_error(pose,start)<.002):
            raise ArmError('VERTICAL_RETURN_PATH')
    points=compile_stroke(model,step,m,fk=arm._forward_pose,check=check)
    if len(points)!=8 or any(p.speed>np.deg2rad(5.5) or p.acceleration>.5 or
                             p.chord_error_mm>.20 for p in points):
        raise ArmError('VERTICAL_RETURN_PATH')
    for p in points:
        _rate_limits(arm.sdk,p)
    arm._check_start(start,q)
    return start,q,goal,points


def descend(trace,cfg,out):
    if (trace.native or trace is not CURRENT.get() or not trace.locked or trace.ip!=cfg.robot_ip
            or not cfg.safety.arm_motion_enabled or not cfg.safety.stop_and_watchdog_verified
            or not cfg.safety.paths_verified or cfg.robot.tcp_offset_mm_deg!=(0.,0.,172.,0.,0.,0.)):
        raise ArmError('INVALID_PHOTO_PROFILE')
    trace.phase='vertical_return'
    with cancellation_signal() as canceled:
        with _connection(cfg,canceled,out) as arm:
            start,q,goal,points=review(arm)
            protection=arm._check_direct_protection()
            steps=[('park',goal,.020,.030)]
            arm.check_direct_rates(steps,cfg.motion)
            rows=arm.plan_direct_batch(steps,entry_count=1)
            if len(rows)!=1 or rows[0].get('static_tcp_queried') is not True:
                raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
            arm._check_start(start,q)
        bench.write_json(out/'vertical.json',dict(start=sdk_pose(start),q=q.tolist(),goal=sdk_pose(goal),
                         points=[p.params() for p in points],chord_mm=[p.chord_error_mm for p in points]))
        print('仅空爪原 XY 竖直回到 Z400，八个关节路点。请确认全程无人、机身和腕线净空、光源关闭、在急停旁监督。',flush=True)
        printed=monotonic()
        if input('本次仅竖直回到 Z400 并停稳，确认请输入 VERTICAL，其他输入退出：').strip()!='VERTICAL':
            raise ArmError('JOB_CANCELED')
        if monotonic()-printed>120:
            raise ArmError('STALE_SCENE')
        def authorize():
            require_authorization(cfg.safety.arm_motion_enabled,True,canceled=canceled)
            trace.guard()
        authorize()
        with _connection(cfg,canceled,out,authorize=authorize) as arm:
            if arm._check_direct_protection()!=protection:
                raise ArmError('SELF_COLLISION_CHECK_UNAVAILABLE')
            arm._direct_protection=protection
            check_origin(arm)
            arm._check_start(start,q)
            arm.initialize_motion()
            fresh,angles,target,new=review(arm)
            if (np.linalg.norm(target[:3,3]-goal[:3,3])>.0001 or
                    any(np.max(abs(np.array(p.angles)-r.angles))>.001 for p,r in zip(points,new))):
                raise ArmError('VERTICAL_RETURN_PATH')
            # Pin the actual write sequence as well as the two planning passes.
            original=arm.emit
            written=0
            def record(event):
                nonlocal written
                if event['event']=='command':
                    if (event['method']!='set_servo_angle' or written>=len(new) or
                            event['arguments'] or event['options']!=new[written].params()):
                        raise ArmError('VERTICAL_RETURN_PATH')
                    written+=1
                original(event)
            arm.emit=record
            arm._check_start(fresh,angles)
            arm.move_pose(target,.020,acceleration=.030,expected_start=fresh,monitor=lambda:_empty(arm))
            actual,joints=stationary(arm)
            if not (written==8 and np.linalg.norm(actual[:3,3]-goal[:3,3])<=.0005
                    and rotation_error(actual,goal)<=.005 and np.max(abs(joints-new[-1].angles))<=.005):
                raise ArmError('VERTICAL_RETURN_MISMATCH')
            bench.write_json(out/'settled.json',dict(tcp=sdk_pose(actual),q=joints.tolist(),
                             state=bench.controller_snapshot(arm),g2=arm.gripper_status()))
            print('空爪竖直段已停稳',sdk_pose(actual),flush=True)


def main():
    if sys.argv[1:]!=['--vertical-only'] or not sys.stdin.isatty():
        raise ValueError('仅允许交互式 --vertical-only')
    profile=six.hardware_profile()
    out=bench.log_directory('mzi-vertical-return')
    problem=six.site_review(six.mzi.read_problem(six.PROBLEM),out)
    path=out/'problem.json'
    bench.write_json(path,problem)
    jobs=out/'jobs'
    bench.plan_michelson('--write-tasks',str(jobs),'--smooth','--transit-only','--speed-scale','2',problem=path)
    job=bench.Job.model_validate_json((jobs/'task-id21.json').read_text())
    base=six.mzi.config()
    trace=JointTrace(out,base.robot_ip)
    bindings=[(bench.SESSION_HARDWARE,profile),(bench.SESSION_SIM_CONTROL,(path,path,problem)),
              (bench.SESSION_MZI_CRUISE,True)]
    tokens=[(v,v.set(value)) for v,value in bindings]
    try:
        with trace.capture(base):
            xy=bench.XY(x_mm=job.target.xy_m[0]*1000.,y_mm=job.target.xy_m[1]*1000.)
            cfg,_,_=bench.prepare(job,xy,out)
            descend(trace,cfg,out)
    finally:
        for v,token in reversed(tokens):
            v.reset(token)


if __name__=='__main__':
    main()
