"""Two overhead observations with the G2 open at the rear of the work area."""
import numpy as np
from time import monotonic
from arm.geometry import ArmError, rotation_error
from arm.photo_pose import photo_pose, require_photo, is_photo
from arm.safety import cancellation_signal, require_authorization
from arm.sim_batch import plan_stroke
from arm.sim_joint import SimJointPlanner, SimPlanError
from arm.sim_dispatch import compile_stroke
from arm.m02 import GAP_MM
from arm.sim_clearance import _link_boxes, arm_fixture_gap
from arm.native_linear import FIRMWARE, check_profile, require_default_ik
from mzi_sim_probe import _connection, _empty
import id1_task as bench


_ENTRY_Y_MIN_M = -.29


def _recorded_return(start,q):
    """Recognise specific empty stops. Always plan from the live TCP and joints."""
    from scipy.spatial.transform import Rotation
    from arm.geometry import transform
    # Last stationary reports from PHOTO_RUNS 1637 and 1702, respectively.
    stops = (
        ([.275158,-.241046,.400012], [-3.141585,-.000009,-1.648142],
         [-.352196,-.345662,-.27777,1.332509,-.09655,1.665697,1.025116]),
        ([.274767761,-.274504028,.400008026], [-3.141592,-.000052,-1.856382],
         [-.3959,-.271652,-.311626,1.398005,-.086215,1.656953,1.152387]),
    )
    def matches(xyz,rpy,joints):
        stopped = transform(Rotation.from_euler('xyz',rpy).as_matrix(),xyz)
        return (np.linalg.norm(start[:3,3]-stopped[:3,3]) <= .0005
                and rotation_error(start,stopped) <= .005 and np.max(abs(q-joints)) <= .005)
    # 17:27, confirmed manual J1 adjustment. This point is on the opposite
    # side of the base. The earlier y-negative waypoint must not be reused.
    if matches([.384425140,.055901169,.399282715],[3.138761,-.001362,-.929904],
               [.53058,-.271652,-.311626,1.398005,-.086215,1.656953,1.152387]):
        return transform(Rotation.from_euler('xyz',[np.pi,0.,-.224]).as_matrix(),
                         [.332,.078,.400])
    if not any(matches(*stop) for stop in stops):
        raise ArmError('PHOTO_START_UNVERIFIED', '实测位姿不匹配已建模的空爪停点，禁止自动回位')
    return transform(Rotation.from_euler('xyz',[np.pi,0.,-.586569]).as_matrix(),
                     [.277098,-.070591,.400])


def _require_clearance_stop(start, q, motion, native, native_scope):
    """ID21 17:37:06. Only this measured pose can start south of the usual gate."""
    from scipy.spatial.transform import Rotation
    from arm.geometry import transform
    reference = transform(Rotation.from_euler('xyz',[3.141542,.000018,-3.135563]).as_matrix(),
                          [.288221191,-.346673798,.400007874])
    joints = [-.468842,-.049769,-.388811,1.612974,-.023384,1.658713,2.275833]
    if not (native is True and native_scope=='21' and motion.mzi_unified
            and motion.mzi_sim_control and motion.mzi_cruise and not motion.high_transit
            and not motion.native_fast_empty and not motion.mzi_fast_empty
            and motion.speed_mm_s==40. and motion.max_joint_speed_rad_s==np.deg2rad(10.)
            and motion.joint_acceleration_rad_s2==.5 and motion.transfer_tcp_z_mm==400.
            and np.linalg.norm(start[:3,3]-reference[:3,3]) <= .0001
            and rotation_error(start,reference) <= .001 and np.shape(q)==(7,)
            and np.max(abs(np.asarray(q)-joints)) <= .001):
        raise ArmError('PHOTO_START_UNVERIFIED', '仅允许 ID21 原速档从匹配 17:37 实测位姿的空爪停点回拍')


def _rear_entry(tcp, q):
    """Bounded approach around the 20:07 logged start and its projected Z400 exit."""
    p = tcp[:3, 3]
    reference = np.array([.173107,-.621567,.022689,1.296615,.004404,1.890667,1.446228])
    if (np.shape(q) != (7,) or not np.isfinite(q).all() or not np.isfinite(tcp).all()
            or not (.3995 <= p[2] <= .460 and np.linalg.norm(p[:2] - [.245479,.053178]) <= .003)
            or np.max(np.abs(q-reference)) > np.deg2rad(15.)
            or abs(np.arctan2(tcp[1,0],tcp[0,0])+1.251826) > .025
            or np.linalg.norm(tcp[:3,2]-[0,0,-1]) > .04):
        return False
    return True


def require_photo_clearance(model, line):
    gap, fixture, body = arm_fixture_gap(model, line.q_rad, line.tcp_m)
    if gap < GAP_MM:
        raise ArmError('PHOTO_LINK_CLEARANCE', f'{body} / {fixture} {gap:.2f} mm')
    for name, center, extent in _link_boxes(model, line.q_rad, line.tcp_m):
        if (center[:, 2] - extent[:, 2]).min() < 250.:
            raise ArmError('PHOTO_LINK_CLEARANCE', name)


def entry_strokes(start, q, motion, *, native=False, native_scope=None, timed_model=False):
    """No XY below the transit plane. Never home blindly from an unknown pose."""
    xyz = start[:3,3]
    rear = (native and timed_model and native_scope == 'six' and (motion.mzi_speed_100 or motion.mzi_speed_200)
            and _rear_entry(start,q))
    recovery = xyz[1] < _ENTRY_Y_MIN_M
    if (not motion.mzi_unified or not .389 <= xyz[2] <= (.460 if rear else .4005)
            or not .225 <= xyz[0] <= .425 or not xyz[1] <= .32
            or np.linalg.norm(start[:3,2]-[0,0,-1]) > .09):
        raise ArmError('PHOTO_START_UNVERIFIED',
                       f'当前 Base XYZ mm {np.round(xyz*1000.,2).tolist()}，'
                       '入口要求 Z 389–400.5 mm、X 225–425 mm、Y ≤ 320 mm、工具竖直向下。请核对首拍起点')
    goals = []
    if recovery:
        from scipy.spatial.transform import Rotation
        from arm.geometry import transform
        _require_clearance_stop(start,q,motion,native,native_scope)
        # 2026-12-25 diagnostics/firmware-28101/offline-return-1737.json
        goals = [transform(Rotation.from_euler('xyz',[np.pi,0.,yaw]).as_matrix(),xyz)
                 for yaw,xyz in ((-1.856,[.288,-.320,.400]),(-.586569,[.277098,-.070591,.400]))]
    if is_photo(start):
        require_photo(start,q)
        return []
    if xyz[2] < .3995 or xyz[2] > .4005:
        vertical = start.copy()
        vertical[2,3] = .400
        goals.append(vertical)
    if rear:
        from arm.geometry import transform
        from scipy.spatial.transform import Rotation
        goals.append(transform(Rotation.from_euler('xyz',[np.pi,0.,-.385]).as_matrix(),
                               [.262,.077,.400]))
    elif not recovery and rotation_error(start,photo_pose()) > np.deg2rad(80):
        if not native:
            raise ArmError('PHOTO_START_UNVERIFIED', '工具姿态变化超过 80°，需要匹配已建模的中间位')
        goals.append(_recorded_return(start,q))
    goals.append(photo_pose())
    model = SimJointPlanner()
    strokes = []
    for goal in goals:
        if rotation_error(start,goal) > np.deg2rad(80):
            raise ArmError('PHOTO_START_UNVERIFIED')
        speed, acceleration = min(.020,motion.speed_m_s), min(.03,motion.acceleration_m_s2)
        try:
            line = plan_stroke(model, q, start, goal, motion, speed, acceleration)
            if native:
                from arm.autoarm import compile_native
                cmd = compile_native(model,line,motion,'entry',timed_model=timed_model)
                expected = 'MoveL' if start[2,3] > .4005 else 'MoveJ'
                if cmd is None or (recovery and cmd.kind!='MoveJ') or (rear and cmd.kind != expected):
                    raise ArmError('PHOTO_ROUTE_REJECTED')
                line = cmd.line
            else:
                compile_stroke(model,line,motion,fk=lambda v:line.alignment @ model.fk(v))
        except SimPlanError as exc:
            raise ArmError('PHOTO_ROUTE_REJECTED',str(exc)) from exc
        if rear:
            xyz_path = line.tcp_m[:,:3,3]
            if (np.any(xyz_path < [.232,.040,.399]) or np.any(xyz_path > [.300,.125,.461])
                    or np.max(line.tcp_m[:,2,2]) > -np.cos(np.deg2rad(5.))
                    or np.max(np.abs(np.diff(line.q_rad,axis=0)/np.diff(line.t_s)[:,None])) > np.deg2rad(10.)):
                raise ArmError('PHOTO_ROUTE_REJECTED','空爪启动弧线超出已建模范围')
        require_photo_clearance(model, line)
        strokes.append(('park',goal,speed,acceleration))
        q, start = line.q_end, line.tcp_m[-1]
    require_photo(start,q)
    return strokes


def _opening(arm):
    """Return the already-open measurement. A closed or occupied jaw needs inspection."""
    arm._check_chain_cancel()
    arm._check_direct_protection()
    status = arm.gripper_status()
    grip = arm.config.gripper
    mm = status['position_mm']
    if (arm.carrying or arm.gripper_activated or arm._gripper_command_pending or arm._at_contact
            or status['state'] != 'stopped' or status['fault'] or grip.open_mm != 75
            or not 0 <= grip.tolerance_mm <= 2 or not 75.-grip.tolerance_mm <= mm <= 84.):
        raise ArmError('GRIPPER_NOT_RELEASED', f'启动开度 {mm} mm，状态 {status["state"]}，故障 {status["fault"]}')
    return mm


def stationary(arm, *, allow_trim=False):
    arm._idle(ready=True)
    arm._check_configured_setup()
    if allow_trim:
        _opening(arm)
    else:
        _empty(arm)
    tcp, _ = arm.read_settled_pose()
    q = arm.read_joint_angles()
    arm._check_start(tcp,q)
    arm.check_workspace(tcp)
    arm._joint_limits(q)
    state = bench.controller_snapshot(arm)
    if (state['mode'] != 0 or state['state'] != 2 or state['report_state'] != 2
            or state['faults'] != [0,0] or state['queued_commands'] != 0):
        raise ArmError('ROBOT_STATE_UNSAFE',str(state))
    return tcp,q


def prepare_standby(arm, trace, *, allow_trim=False):
    """Once at supervised batch entry, before any path or photo is requested."""
    snapshot = bench.controller_snapshot(arm)
    trace.push('initial_controller', **snapshot)
    if snapshot['faults'] == [0, 0] and snapshot['state'] == 2:
        return
    # SDK warnings can originate in IK previews. Only a residual W14 on
    # an already idle bench is eligible. Never reset a controller error,
    # protective stop, paused queue or interrupted carry from this path.
    state = snapshot['state']
    if (state not in (2, 5) or snapshot['faults'] not in ([0, 14], [0, 0])
            or trace.segment or trace.phase != 'entry' or not trace.locked
            or trace.ip != arm.config.robot_ip):
        raise ArmError('ROBOT_STATE_UNSAFE', str(snapshot))

    def verify(row):
        report = arm.report or {}
        if (arm.report_time is None or not 0 <= arm.clock() - arm.report_time <= .5
                or row != snapshot or row['report_state'] != state or row['mode'] != 0
                or row['queued_commands'] != 0 or arm.sdk.axis != 7
                or arm.sdk.is_simulation_robot is not False
                or list(arm.sdk.motor_enable_states[:7]) != [1]*7
                or report.get('cmdnum') != 0 or report.get('error_code') != 0
                or report.get('warn_code') != row['faults'][1]):
            raise ArmError('RECOVERY_PRECONDITIONS_CHANGED')
        trace.guard()
        arm._check_chain_cancel()
        arm._check_direct_protection()

    verify(snapshot)
    before = arm.read_joint_angles()
    arm.pause(.25)
    arm._check_configured_setup()
    try:
        if allow_trim:
            _opening(arm)
        else:
            _empty(arm)
    except ArmError as exc:
        trace.push('startup_gripper_rejected', reason=str(exc))
        raise
    after = arm.read_joint_angles()
    if not np.isfinite([before, after]).all() or np.max(abs(before - after)) > .0005:
        raise ArmError('ROBOT_NOT_IDLE')
    verify(bench.controller_snapshot(arm))
    if snapshot['faults'] == [0, 14]:
        trace.push('startup_clear_warning', warning=14)
        arm._call('clean_warn')
        arm.pause(.1)
        snapshot = dict(snapshot, faults=[0, 0])
        verify(bench.controller_snapshot(arm))
    if state == 5:
        trace.push('startup_request_ready')
        bench.restore_standby(arm, snapshot, expected_state=5)
    end = bench.controller_snapshot(arm)
    if end['state'] != 2 or end['report_state'] != 2 or end['faults'] != [0, 0] or end['queued_commands'] or end['mode']:
        raise ArmError('READY_NOT_CONFIRMED')
    trace.push('startup_ready', **end)


def trim_empty(arm, trace, opening, start, seed):
    """Single supervised empty adjustment, with a fresh connection before arm travel."""
    if not (trace.native is True and trace.native_scope == 'six' and trace.phase == 'entry' and trace.segment == 0
            and trace.locked and trace.ip == arm.config.robot_ip
            and (arm.config.motion.mzi_speed_100 or arm.config.motion.mzi_speed_200)
            and arm.config.safety.gripper_motion_enabled and start[2,3] >= .389):
        raise ArmError('INVALID_PHOTO_PROFILE')
    arm._idle(ready=True)
    arm._check_configured_setup()
    arm._check_start(start,seed)
    arm._joint_limits(seed)
    arm.check_workspace(start)
    current = _opening(arm)
    if not np.isfinite(opening) or abs(current-opening) > .5 or current <= 77.:
        raise ArmError('GRIPPER_POSITION_CHANGED')
    trace.push('startup_empty_trim', before_mm=current, target_mm=75.)
    arm.initialize_gripper()
    arm._check_start(start,seed)
    status = arm.gripper_status()
    if (status['state'] != 'stopped' or status['fault'] or not status['enabled'] or not 77. < status['position_mm'] <= 84.
            or abs(status['position_mm']-current) > .5):
        raise ArmError('GRIPPER_POSITION_CHANGED')
    arm.open_gripper()
    arm._check_start(start,seed)
    status = arm.gripper_status()
    if (status['state'] != 'stopped' or status['fault'] or not status['enabled']
            or not abs(status['position_mm']-75.) <= arm.config.gripper.tolerance_mm):
        raise ArmError('GRIPPER_OPEN_FAILED')
    trace.push('startup_trim_complete', opening_mm=status['position_mm'])


def move_to_photo(trace, job):
    out = trace.folder/'entry'
    out.mkdir()
    # Only use the job to build the authorized motion profile. No source point
    # is used for this empty traversal. All pick coordinates come from the scan.
    cfg,_,_ = bench.prepare(job,bench.XY(x_mm=job.target.xy_m[0]*1000.,
                                        y_mm=job.target.xy_m[1]*1000.),out)
    if (cfg.robot_ip != trace.ip or not cfg.motion.mzi_unified or
            not cfg.safety.paths_verified or not cfg.safety.stop_and_watchdog_verified
            or not cfg.safety.arm_motion_enabled or cfg.motion.transfer_tcp_z_mm != 400.):
        raise ArmError('INVALID_PHOTO_PROFILE')
    trace.reader.config = cfg
    trace.reader.supervised = True
    trace.reader.diagnose_remote_tcp = False
    with cancellation_signal() as canceled:
        with _connection(cfg,canceled,out) as arm:
            auto = (getattr(trace,'native',False) is True and trace.native_scope=='six'
                    and (cfg.motion.mzi_speed_100 or cfg.motion.mzi_speed_200))
            if cfg.motion.mzi_speed_200:
                if not auto:
                    raise ArmError('INVALID_NATIVE_SCOPE')
                require_default_ik(arm)
            if getattr(trace, 'native', False) is True and (cfg.motion.mzi_speed_100 or cfg.motion.mzi_speed_200):
                prepare_standby(arm, trace, allow_trim=auto)
            start,seed = stationary(arm,allow_trim=True) if auto else stationary(arm)
            opening = _opening(arm) if auto else cfg.gripper.open_mm
            trim = abs(opening-cfg.gripper.open_mm) > cfg.gripper.tolerance_mm
            protection = arm._check_direct_protection()
            native = getattr(trace,'native',False) is True
            timed_model = False
            if native:
                if not cfg.motion.mzi_speed_200:
                    check_profile(arm)
                timed_model = tuple(arm.sdk.version_number)==FIRMWARE
            scope = getattr(trace,'native_scope',None)
            steps = entry_strokes(start,seed,cfg.motion,native=native,native_scope=scope,
                                  timed_model=timed_model)
            rear = auto and timed_model and _rear_entry(start,seed)
            trace.entry_movej_only = bool(start[1,3] < _ENTRY_Y_MIN_M)
            trace.push('startup_path', initial_mm=(start[:3,3]*1000.).tolist(),
                       initial_q_rad=seed.tolist(), opening_mm=opening, trim=trim, rear=rear,
                       goals_mm=[(p[:3,3]*1000.).tolist() for _,p,_,_ in steps])
            if steps:
                arm.check_direct_rates(steps,cfg.motion)
                rows = arm.plan_direct_batch(steps,entry_count=len(steps))
                if len(rows)!=len(steps) or not all(r.get('static_tcp_queried') is True for r in rows):
                    raise ArmError('CONTROLLER_PREVIEW_INCOMPLETE')
            arm._check_start(start,seed)
        print('开拍前的空爪路径，Base mm', [np.round(t[:3,3]*1000.,1).tolist()
                                            for t in [start,*[p for _,p,_,_ in steps]]], flush=True)
        if trim:
            print(f'已读到开度 {opening:g} mm。PHOTO 后先将确认空载的 G2 调到 75 mm 并回读，随后自动回拍。')
        if rear:
            print('空爪自动回拍。先沿当前 XY 到 Z400，再经右后方中间位分两段转腕。核对头顶支架和腕线净空。')
        elif trace.entry_movej_only:
            print('匹配 17:37 的 ID21 空爪停点。三段 MoveJ 工具姿态依次转约 73°、73°、61°。'
                  '请核对整段关节弧线和腕部线缆净空。')
        elif native and len(steps)>1 and rotation_error(start,photo_pose())>np.deg2rad(80):
            print('匹配已建模的空爪入口，经高位中间点回到拍照位。请核对转腕和整段弧线净空。')
        print('尚未拍照。请核对上方无障碍、器件和线缆低于 220 mm、G2 空载张开、光源关闭、'
              '人员退出，全程在急停旁监督。拍照后直至整批结束不得入场或移动器件。')
        if input('授权上述空爪准备、回位和首拍请输入 PHOTO，其他输入取消：').strip()!='PHOTO':
            raise ArmError('JOB_CANCELED')
        def authorize():
            require_authorization(cfg.safety.arm_motion_enabled,True,canceled=canceled)
            trace.guard()
        authorize()
        if trim:
            with _connection(cfg,canceled,out,authorize=authorize,trim_only=True) as arm:
                if cfg.motion.mzi_speed_200:
                    require_default_ik(arm)
                arm._check_start(start,seed)
                if arm._check_direct_protection()!=protection:
                    raise ArmError('SELF_COLLISION_CHECK_UNAVAILABLE')
                arm._direct_protection = protection
                trim_empty(arm, trace, opening, start, seed)
        if steps:
            with _connection(cfg,canceled,out,authorize=authorize) as arm:
                live_tcp,live_q = stationary(arm)
                if native:
                    check_profile(arm)
                    if timed_model != (tuple(arm.sdk.version_number)==FIRMWARE):
                        raise ArmError('CONTROLLER_CONFIGURATION_CHANGED')
                if trace.entry_movej_only:
                    _require_clearance_stop(live_tcp,live_q,cfg.motion,native,scope)
                arm._check_start(start,seed)
                if arm._check_direct_protection()!=protection:
                    raise ArmError('SELF_COLLISION_CHECK_UNAVAILABLE')
                arm._direct_protection = protection
                arm.initialize_motion()
                arm._check_start(start,seed)
                if trace.entry_movej_only:
                    _require_clearance_stop(*stationary(arm),cfg.motion,native,scope)
                before, before_q = start, seed
                for _,goal,speed,acc in steps:
                    if rear:
                        trace.entry_movej_only = before[2,3] <= .4005
                        if not trace.entry_movej_only and (not _rear_entry(before,before_q)
                                or np.linalg.norm(before[:2,3]-goal[:2,3]) > .0001):
                            raise ArmError('PHOTO_START_UNVERIFIED')
                    _empty(arm)
                    arm._check_start(before,before_q)
                    arm.move_pose(goal,speed,acceleration=acc,expected_start=before,
                                  monitor=lambda: _empty(arm))
                    actual,q = stationary(arm)
                    if np.linalg.norm(actual[:3,3]-goal[:3,3])>.0005 or rotation_error(actual,goal)>.005:
                        raise ArmError('PHOTO_POSTURE_MISMATCH')
                    before, before_q = actual, q
                require_photo(actual,q)
        trace.guard()
        trace.reader._direct_protection = protection


def confirm_position(trace):
    trace.guard()
    pose,q = stationary(trace.reader)
    require_photo(pose,q)
    return pose,q


def snapshot(trace, problem_path, *, final=False):
    side = 'finish' if final else 'initial'
    trace.marker = 0
    trace.phase = 'hik_'+side
    if final:
        confirm_position(trace)
        trace.reader._check_start(*trace.initial_pose)
    else:
        trace.initial_pose = confirm_position(trace)
        trace.initial_time = monotonic()
    trace.push('capture')
    rows = bench.isolated_snapshot(problem_path,trace.folder/side)
    confirm_position(trace)
    trace.reader._check_start(*trace.initial_pose)
    if set(rows)!={1,2,4,5,21,22}:
        raise ArmError('PHOTO_MARKERS_INCOMPLETE',f'可见顶标 {sorted(rows)}')
    trace.push('captured')
    trace.phase = 'planning' if not final else 'finished'
    return rows


def before_pick(trace):
    confirm_position(trace)
    trace.reader._check_start(*trace.initial_pose)
    if monotonic()-trace.initial_time>120.:
        raise ArmError('STALE_SCENE','首拍已超过 120 秒，结束本批，不复用旧坐标')
    trace.guard()
