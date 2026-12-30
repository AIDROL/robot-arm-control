"""Offline optical residuals from independent MuJoCo placement trials."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from hardware.id1_pick_place.arm import mzi_optics as optics
from . import bench_scene


def _check_mesh(data, trace, *, ideal_mirrors=False):
    segments = []
    for arm in ('transmitted_first', 'reflected_first'):
        a = 1
        start = data.site('ID01_optical_axis').xpos
        for hit in trace[arm]['hits']:
            x, y, z = hit['xyz_mm']
            end = np.array([*bench_scene.lab.world_xy(x, y), bench_scene.lab.TABLE_Z + z/1000.])
            segments.append((a, hit['id'], start, end))
            a, start = hit['id'], end
    try:
        trace['mesh_rays'] = bench_scene.mesh_clearance(data.model, data, segments,
                                                       ideal_mirrors=ideal_mirrors)
    except ValueError as error:
        trace.update(valid=False, obstruction=str(error))


def alignment(data, parts):
    """Compare measured axes and a bounded, ideal tip/tilt about each mirror face centre."""
    centers, axes = bench_scene.optical_axes(data)
    before = optics.trace_axes(parts, centers, axes)
    report = dict(before=before)
    if 'screen_separation_mm' not in before:
        return report
    _check_mesh(data, before)
    if before['valid'] or 'obstruction' in before:
        return report
    # Fit transverse position and slope separately. A single spot at one
    # screen distance does not imply parallel output beams.
    mirrors = (21, 22)
    bounds = [parts[i]['an']['max_limits'][key] for i in mirrors for key in ('pitch_deg', 'yaw_deg')]
    local_to_base = {i: optics.rotation(0.) @ data.body(f'ID{i:02d}').xmat.reshape(3, 3)
                     for i in mirrors}

    def adjusted(params):
        trial = axes.copy()
        for i, angles in zip(mirrors, params.reshape(2, 2)):
            turn = Rotation.from_euler('xz', angles, degrees=True)
            trial[i] = local_to_base[i] @ turn.apply([0., 1., 0.])
        return optics.trace_axes(parts, centers, trial)

    def residual(params):
        trace = adjusted(params)
        if 'screen_separation_mm' not in trace:
            return np.full(6, 1000.)
        a, b = trace['transmitted_first'], trace['reflected_first']
        return np.r_[np.subtract(a['hits'][-1]['xyz_mm'], b['hits'][-1]['xyz_mm']),
                     1000. * np.subtract(a['direction'], b['direction'])]

    result = least_squares(residual, np.zeros(4), bounds=np.asarray(bounds).T, max_nfev=50)
    report.update(ideal_tip_tilt_deg={i: dict(pitch=p, yaw=y) for i, (p, y)
                                      in zip(mirrors, result.x.reshape(2, 2))},
                  after=adjusted(result.x))
    _check_mesh(data, report['after'], ideal_mirrors=True)
    return report


def evaluate(trials, *, screen='near'):
    """Keep only moves ending at the design nodes. Never substitute missing results."""
    model = bench_scene.make_scene('mzi', screen=screen)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key('home').id)
    mj.mj_forward(model, data)
    parts = optics.load_protocol()['parts']
    combined = data.qpos.copy()
    result = dict(simulation_only=True, screen=screen, independent_returns={},
                  assumption='Independent settled poses, ideal fixed-pivot mirrors. No phase or actuator calibration.')
    for trial in trials:
        i = trial['marker_id']
        if 'target_xy_mm' not in trial and not trial['success']:
            result['independent_returns'][i] = dict(failed=trial['reason'])
            continue
        joint = model.joint(f'ID{i:02d}_free')
        a = joint.qposadr[0]
        xy = bench_scene.lab.base_xyz_mm(model.key('home').qpos[a:a+3])[:2]
        if not np.allclose(trial['target_xy_mm'], xy, atol=1e-5, rtol=0.):
            continue
        if i in result['independent_returns']:
            raise ValueError(f'Duplicate placement trial for ID{i:02d}')
        if not trial['success']:
            result['independent_returns'][i] = dict(failed=trial['reason'])
            continue
        qpos = np.asarray(trial['settled_qpos'])
        if qpos.shape != (model.nq,) or not np.isfinite(qpos).all():
            raise ValueError('Incompatible settled pose')
        data.qpos[:] = qpos
        mj.mj_forward(model, data)
        result['independent_returns'][i] = alignment(data, parts)
        combined[a:a+7] = qpos[a:a+7]
    ok = {i for i, v in result['independent_returns'].items() if 'before' in v}
    result['missing_or_failed'] = sorted(optics.MZI_IDS - ok)
    if not result['missing_or_failed']:
        data.qpos[:] = combined
        mj.mj_forward(model, data)
        result['combined_estimate'] = alignment(data, parts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials', type=Path, help='Output from bench_grasp_test --mzi-all --both-ways')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    batch = json.loads(args.trials.read_text())
    if not batch.get('mzi') or batch.get('screen') not in ('near', 'far'):
        parser.error('Expected an MZI placement report')
    result = evaluate(batch['trials'], screen=batch['screen'])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(args.output, 'missing or failed:', result['missing_or_failed'])


if __name__ == '__main__':
    main()
