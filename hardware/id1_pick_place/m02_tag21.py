"""Build the local M02 survey from recorded wrist measurements. No device access."""
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np

from bench_handoff import read_json, write_json
from overhead_locator import OverheadCalibration, summarize

ROOT = Path(__file__).resolve().parent
SITE = ROOT / 'config/site/sources/michelson-1213'
RUNS = (
    '20261213T121158Z-902b59df3b', '20261213T125436Z-cad3f02c79',
    '20261213T131043Z-de9e7ccdae', '20261213T135536Z-7aa7a5b538',
    '20261213T143145Z-6060b0748d', '20261214T031233Z-a65cd9b952',
)


def measured_height(folder, calibration_id, *, marker_id=21):
    cfg = read_json(folder / 'config.json')
    cal = cfg['calibration']
    if (cal['calibration_id'] != calibration_id or cal['calibration_status'] != 'verified'
            or cal['controller_tcp_offset_mm_deg'] != [0, 0, 172, 0, 0, 0]
            or cfg['vision']['marker_id'] != marker_id or cfg['vision']['marker_size_mm'] != 60
            or cfg['gripper']['tcp_to_pinch_mm'] != 0
            or cfg['grasp']['marker_to_pinch_mm'] != [0., 0., -40.]):
        raise ValueError(f'Incompatible ID{marker_id:02} measurement {folder.name}')
    events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
    sample, = [e for e in events if e['stage'] == 'depth_measurement' and e['event'] == 'sample']
    plan, = [e for e in events if e['stage'] == 'plan_grasp' and e['event'] == 'ended']
    if (sample['marker_id'] != marker_id or len(sample['valid_fractions']) != 5
            or sample['depth_m'] != plan['depth_m'] or 'error' in plan):
        raise ValueError(f'Unverified ID{marker_id:02} sample {folder.name}')
    # Top tag is level. The TCP target is 40 mm below the measured tag.
    return plan['grasp_tcp_m'][2][3] * 1000. - cfg['grasp']['marker_to_pinch_mm'][2]


def project_tag21(row, camera, z_mm):
    """Use the same rays and three-exposure median as live Hik localization."""
    if row['marker_id'] != 21:
        raise ValueError('Invalid ID21 survey')
    return project_tag(row, camera, z_mm)


def project_tag(row, camera, z_mm):
    if not np.isfinite(z_mm):
        raise ValueError('Invalid marker plane')
    frames = []
    for frame in row['frames']:
        corners = np.asarray(frame['corners_px'], dtype=float)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            raise ValueError('Missing marker corners')
        center = camera.points_on_plane(corners, z_mm).mean(axis=0)
        # A change of height scales all ray intersections about the optical
        # centre. The parallel plane preserves the measured in-plane yaw.
        frames.append(dict(frame, xy_mm=center[:2].tolist()))
    return summarize(SimpleNamespace(marker_id=row['marker_id'], z_mm=z_mm), frames)


def main():
    problem = read_json(SITE / 'bench-replay/M02-problem.json')
    reference = read_json(SITE / '20261213-203056/reference.json')
    setup = problem['simulation_tool']
    mount = problem['overhead']['base_mounting_height_mm']
    cfg = problem['markers']['21']
    if (mount != 8 or cfg['marker_size_mm'] != 60 or cfg['height_above_table_mm'] != 213.43
            or reference['21']['base_z_mm'] != 205.43):
        raise ValueError('Unexpected M02 source')
    samples = {}
    for run in RUNS:
        folder = ROOT / 'config/site/sources/pickups' / run
        samples[run] = measured_height(folder, setup['calibration_id'])
    z = round(median(samples.values()), 2)
    camera = OverheadCalibration.load(ROOT / 'config/site', mount)
    reference['21'] = project_tag21(reference['21'], camera, z)
    cfg['height_above_table_mm'] = round(z + mount, 2)
    problem['simulation_layout'] = '../bench-replay/M02-layout.json'
    out = SITE / 'measured-id21'
    out.mkdir(exist_ok=True)
    write_json(out / 'measurements.json', dict(calibration_id=setup['calibration_id'],
               base_z_mm_by_run=samples, median_base_z_mm=z, base_mounting_height_mm=mount))
    write_json(out / 'reference.json', reference)
    write_json(out / 'M02-problem.json', problem)
    print(f'ID21 median Z in base {z:.2f} mm, tabletop height {z+mount:.2f} mm')


if __name__ == '__main__':
    main()
