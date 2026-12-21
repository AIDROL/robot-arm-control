"""Independent geometric cross-check. No simulator, firmware or device access.

The robot's TCP veto, collision logic and payload response are NOT modelled.
The helper stays in tests and must never grant a real motion permission.
"""
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arm.geometry import ArmError, marker_pose, transform
import test_full_bench_cycle as bench
from arm.xarm import sdk_pose
from test_full_bench_cycle import SCAN, config_for, connection, run_five_parts


def geometry():
    path = Path(__file__).resolve().parents[3] / 'assets/xarm7_menagerie/xarm7_nohand.xml'
    tree = ElementTree.parse(path)
    # Ignore the scene placement of link_base. Site poses are base-relative.
    links = list(tree.find('.//body[@name="link_base"]').iter('body'))[1:]
    default = tree.find('.//default[@class="xarm7"]/joint')
    assert len(links) == 7 and default.get('axis') == '0 0 1'
    fixed, limits = [], []
    for link in links:
        offset = np.fromstring(link.get('pos', '0 0 0'), sep=' ')
        quat = np.fromstring(link.get('quat', '1 0 0 0'), sep=' ')
        fixed.append((offset, Rotation.from_quat(np.roll(quat, -1)).as_matrix()))
        limits.append(np.fromstring(link.find('joint').get('range', default.get('range')), sep=' '))
    return fixed, np.array(limits)


def evaluate(links, joints):
    rotation, point = np.eye(3), np.zeros(3)
    axes, origins = [], []
    for (offset, frame), c, s in zip(links, np.cos(joints), np.sin(joints)):
        point = point + rotation @ offset
        rotation = rotation @ frame
        origins.append(point)
        axes.append(rotation[:, 2])
        rotation = rotation @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    tcp = point + .172 * rotation[:, 2]
    jacobian = np.vstack((np.cross(axes, tcp - origins).T, np.array(axes).T))
    return transform(rotation, tcp), jacobian


def solve(links, seed, target):
    q = np.array(seed)
    for _ in range(45):
        actual, jacobian = evaluate(links, q)
        turn = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).as_rotvec()
        error = np.r_[target[:3, 3] - actual[:3, 3], turn]
        if np.linalg.norm(error) < 1e-9:
            return q
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-8 * np.eye(6), error)
        q += step * (.2 / max(.2, np.linalg.norm(step)))
    raise AssertionError(f'Nonconvergent nominal IK at {target[:3, 3]} m')


def from_sdk(pose):
    return transform(Rotation.from_euler('xyz', pose[3:]).as_matrix(), np.array(pose[:3]) / 1000.)


@pytest.mark.parametrize('fault', ['ik10', 'midpoint', 'jump', 'fk', 'limit', 'sdk', 'cancel', 'unreachable'])
def test_id05_redundant_reference_recovery(fault):
    # Measured seed at the 021823Z stop. Inject IK failures separately from
    # the recorded firmware 24, which is covered by test_splitter_lower.
    links, limits = geometry()
    q = np.deg2rad([4.509808, 5.960022, 7.092587, 102.522604, -.889173, 96.607732, 11.877988])
    start, jacobian = evaluate(links, q)
    goal = start.copy()
    goal[2, 3] -= .004
    null = np.linalg.svd(jacobian)[2][-1]
    arm, _ = connection(config_for(5), sdk_pose(start))
    sdk, events, references = arm.sdk, [], []
    arm.emit = events.append
    sdk.get_servo_angle = lambda **kw: (0, q.tolist())
    sdk.is_joint_limit = lambda j, **kw: (0, bool(np.any(j < limits[:, 0]) or np.any(j > limits[:, 1])))
    sdk.get_forward_kinematics = lambda j, **kw: (0, sdk_pose(evaluate(links, j)[0]))
    def inverse(p, ref_angles, **kw):
        ref = np.array(ref_angles)
        references.append(ref)
        if fault == 'midpoint' or abs(p[2] - goal[2, 3]*1000.) < 1e-5:
            if fault == 'sdk':
                return 1, []
            if fault == 'cancel' and len(references) == 3:
                arm.chain_canceled = lambda: True
            if abs(null @ (ref - q)) < .005 or fault == 'unreachable':
                return (0, q + .4*null) if fault == 'jump' else (10, [])
            if fault == 'limit':
                return 0, limits[:, 1] + 1.
            if fault == 'fk':
                return 0, q + .06*np.eye(7)[1]
        return 0, solve(links, ref, from_sdk(p))
    sdk.get_inverse_kinematics = inverse
    if fault in ('ik10', 'jump', 'midpoint'):
        recovered = arm.check_path([start, goal])
        np.testing.assert_allclose(evaluate(links, recovered)[0], goal, atol=1e-8)
        assert abs(null @ (references[-1] - q)) > .005
        assert np.max(np.abs(recovered - q)) <= .17
        assert any(e['event'] == 'ik_redundant_solution' for e in events)
    else:
        code = dict(fk='IK_FK_MISMATCH', limit='JOINT_LIMIT', sdk='returned 1',
                    cancel='JOB_CANCELED', unreachable='returned 10')[fault]
        with pytest.raises(ArmError, match=code):
            arm.check_path([start, goal])
    assert len(references) <= (1 if fault == 'sdk' else 6)
    assert not sdk.commands


@pytest.mark.parametrize('scenario, expected', [
    ('standard', (21, 1, 2, 5, 22)),
    ('shuffle', (5, 2, 1, 21, 22)),
    ('lower24', (21, 1, 2, 5, 22)),
    ('remote024819', (21, 1, 2, 5, 22)),
    ('lift030059', (5, 2, 22)),
])
def test_nominal_seven_axis_closed_loop(monkeypatch, scenario, expected):
    if scenario == 'shuffle':
        # Reassign the five slots, retaining each part's own marker plane.
        rng = np.random.default_rng(20261227)
        original = SCAN.copy()
        for part, slot in zip(original, rng.permutation(list(original))):
            x, y, _, _ = original[slot]
            _, _, z, yaw = original[part]
            dx, dy = rng.uniform(-9., 9., 2)
            monkeypatch.setitem(SCAN, part, (x + dx, y + dy, z, yaw + rng.uniform(-12., 12.)))
    links, limits = geometry()
    # Measured preflight of 20261215T165727Z-5e7be4370a. Preserve all seven
    # angles through five mock SDK sessions, including wrap counts.
    q = np.deg2rad([-136.699995, -16.320244, 25.566236, 80.565486, 6.923737, 95.278928, 19.87138])
    if scenario == 'remote024819':
        # 024301 overhead scan and initial angles from 024303, in radians.
        for part, slot in {21: (-14.738, -368.951, 192.27, 77.5473),
                           1: (331.852, -427.353, 195.28, 86.0153),
                           22: (156.382, -394.041, 191.70, 83.4447),
                           5: (239.082, 320.084, 199., 86.5328),
                           2: (400.566, 305.962, 200.25, -92.1749)}.items():
            monkeypatch.setitem(SCAN, part, slot)
        q = np.array([-.857857, -.301789, -.887993, 1.491912, -.239377, 1.680362, -.128465])
        monkeypatch.setattr(bench, 'START', [-158.998672, -385.999969, 399.999939, np.pi-3.4641e-7,
                                              0., np.arctan2(-.9987104817860712, -.05076783992483493)])
    if scenario == 'lift030059':
        # Restart from the five-tag 030056 scan, leaving ID01 and ID21 in place.
        for part, slot in {21: (180.06849, -225.59037, 192.27, -6.41476),
                           1: (451.89764, -257.00465, 195.28, 173.69596),
                           22: (156.36528, -394.02395, 191.70, 83.39739),
                           5: (239.09186, 320.05521, 199., 86.50883),
                           2: (344.33242, 32.42501, 200.2496, -95.87795)}.items():
            monkeypatch.setitem(SCAN, part, slot)
        q = np.array([.666716, -.237128, .477217, 1.44857, .107158, 1.658774, .361761])
        monkeypatch.setattr(bench, 'START', [127.868919, 381.55957, 399.622681, -3.141574, .001058, .780451])
    reviews = {False: [], True: []}

    def config(part):
        cfg = config_for(part)
        motion = cfg.motion.model_copy(update=dict(joint_min_deg=np.degrees(limits[:, 0]).tolist(),
                                                    joint_max_deg=np.degrees(limits[:, 1]).tolist()))
        return cfg.model_copy(update=dict(motion=motion))

    def connect(cfg, start, *, planning=False):
        arm, frames = connection(cfg, start, planning=planning)
        sdk = arm.sdk
        sdk.j7 = q[6]
        assert np.linalg.norm(evaluate(links, q)[0][:3, 3] - from_sdk(start)[:3, 3]) < .003

        def limited(joints, **kwargs):
            return 0, bool(np.any(joints < limits[:, 0]) or np.any(joints > limits[:, 1]))

        def wrist(*, servo_id, angle, **kwargs):
            assert servo_id == 7
            q[6] = sdk.j7 = angle
            assert not limited(q)[1]
            sdk.pose = sdk_pose(evaluate(links, q)[0])
            sdk.commands.append(('set_servo_angle', servo_id, angle))
            return 0

        def move(*pose, **kwargs):
            if kwargs.get('only_check_type'):
                assert scenario in ('lower24', 'remote024819', 'lift030059')
                assert cfg.vision.marker_id == 5 and not planning
                reviews[arm.carrying].append(kwargs['only_check_type'])
                reject = scenario == 'lower24' and not arm.carrying and len(reviews[False]) <= 2
                if scenario == 'lift030059':
                    # First check failed at both measured entries. Simulate
                    # acceptance on the identical check, never on a motion.
                    reject = len(reviews[arm.carrying]) == 1
                sdk.only_check_result = 24 if reject else 0
                if scenario == 'lower24' and not arm.carrying and len(reviews[False]) <= 5:
                    assert kwargs['speed'] == (30. if reject else 20.)
                return int(reject)
            for target in arm._segment_samples(from_sdk(sdk.pose), from_sdk(pose)):
                result = solve(links, q, target)
                assert np.max(np.abs(result - q)) <= .17 and not limited(result)[1]
                q[:] = result
            sdk.j7 = q[6]
            sdk.pose = list(pose)
            sdk.commands.append(('set_position', pose))
            return 0

        sdk.is_joint_limit = limited
        if scenario in ('remote024819', 'lift030059') and cfg.vision.marker_id == 5 and not planning:
            sdk.marker_on_table = (marker_pose([.235974, .325351, .189320787], 1.526060)
                                   if scenario == 'lift030059' else
                                   marker_pose([.23609733444, .32541706166, .18932074278], 1.52757189950))
            sdk.is_tcp_limit = lambda p, **kw: (0, bool(
                np.linalg.norm(np.subtract(p[:3], [319.124, -243.272, 400.])) < .01
                and np.linalg.norm(np.subtract(p[:2], sdk.pose[:2])) > 220.))
        if scenario == 'lower24' and cfg.vision.marker_id == 5 and not planning:
            # Inject a remote drop veto, then two entry refusals. The link
            # model itself cannot predict controller-specific responses.
            sdk.is_tcp_limit = lambda p, **kw: (0, bool(
                abs(p[1] + 243.272) < 1. and p[2] < 231. and abs(sdk.pose[1] - p[1]) > 220.))
        sdk.get_servo_angle = lambda **kw: (0, q.tolist())
        sdk.get_forward_kinematics = lambda joints, **kw: (0, sdk_pose(evaluate(links, joints)[0]))
        sdk.get_inverse_kinematics = lambda pose, ref_angles, **kw: (0, solve(links, ref_angles, from_sdk(pose)))
        sdk.set_position = move
        sdk.set_servo_angle = wrist
        return arm, frames

    run_five_parts(config, connect, expected_order=expected, first_id05=scenario == 'lift030059')
    if scenario == 'lift030059':
        assert reviews[False] == [1, 1] + [3]*13 + [2]
        assert reviews[True] == [1, 1] + [3]*8 + [2]
    if scenario == 'remote024819':
        assert reviews[False] == [1] + [3]*13 + [2]
        assert reviews[True] == [1] + [3]*8 + [2]
    if scenario == 'lower24':
        assert reviews[False] == [1, 1] + [1] + [3]*12 + [2]
        assert reviews[True] == [1] + [3]*7 + [2]
