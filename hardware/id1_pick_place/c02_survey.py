"""Reproduce C02 tag planes from archived pickups, without using any drop targets."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from m02_tag21 import measured_height, project_tag
from overhead_locator import OverheadCalibration

ROOT = Path(__file__).resolve().parent
SITE = ROOT / 'config/site/sources/michelson-c02'
OUT = SITE / 'surveyed-cable'
# Last acquisition per marker is held out. It is never used to fit the plane.
PICKS = {
    1: ('20261213T121428Z-fb4b449eb7','20261213T131349Z-db0933d849',
        '20261213T135826Z-62fe7fb2db','20261213T143439Z-0634e81670',
        '20261214T041542Z-635bba4d63','20261214T044902Z-a251c64b12'),
    4: ('20261213T144038Z-dcb447855e','20261214T041306Z-7288f8ec2a',
        '20261214T044621Z-cf51520eb7'),
}


def read(path):
    return json.loads(path.read_text())


def surveyed_plane(row, camera, z):
    if sorted(i['exposure_us'] for i in row['frames']) != [30000,50000,70000]:
        raise ValueError('Missing survey exposures')
    return project_tag(row, camera, z)


def qualify(samples, holdout, xy_old, xy_new, side_old, side_new):
    if (len(samples) < 2 or not np.isfinite([*samples, holdout, xy_old, xy_new, side_old, side_new]).all()
            or np.ptp(samples) > 2. or abs(median(samples)-holdout) > 1.
            or xy_new >= xy_old or abs(side_new-60.) >= abs(side_old-60.)):
        raise ValueError('C02 independent pickup validation failed')
    return round(median(samples), 2)


def build():
    problem = read(SITE/'C02-problem.json')
    ref = read(SITE/'reference.json')
    mount = problem['overhead']['base_mounting_height_mm']
    camera = OverheadCalibration.load(ROOT/'config/site',mount)
    tool = problem['simulation_tool']
    records = {}
    for marker, ids in PICKS.items():
        key = str(marker)
        spec = problem['markers'][key]
        if (mount != 8 or ref[key]['marker_id'] != marker or spec['marker_size_mm'] != 60
                or not np.isclose(spec['height_above_table_mm']-mount,ref[key]['base_z_mm'])):
            raise ValueError('Unexpected baseline')
        heights = []
        for run in ids:
            folder = ROOT / 'config/site/sources/pickups' / run
            cfg = read(folder/'config.json')
            if (cfg['calibration']['calibration_source'] != 'measured'
                    or cfg['calibration']['hand_eye']['T_tcp_from_camera'] != tool['T_tcp_from_camera']
                    or cfg['robot']['tcp_offset_mm_deg'] != [0,0,172,0,0,0]):
                raise ValueError(f'Tool changed in {run}')
            heights.append(measured_height(folder,tool['calibration_id'],marker_id=marker))
        row = read(folder/'overhead.json')
        plan, = [r for r in map(json.loads,(folder/'events.jsonl').read_text().splitlines())
                 if r.get('stage')=='plan_grasp' and r.get('event')=='ended']
        wrist = plan['measured_marker_xyz_mm']
        if row['marker_id'] != marker or abs(wrist[2]-heights[-1]) > .01:
            raise ValueError('Mismatched pickup evidence')

        def errors(z):
            xy = surveyed_plane(row,camera,z)['xy_mm']
            quads = np.array([camera.points_on_plane(np.asarray(i['corners_px']),z) for i in row['frames']])
            sides = np.linalg.norm(quads-np.roll(quads,1,axis=1),axis=2)
            return float(np.linalg.norm(np.subtract(xy,wrist[:2]))), float(sides.mean())

        old = ref[key]['base_z_mm']
        before, after = errors(old),errors(round(median(heights[:-1]),2))
        z = qualify(heights[:-1],heights[-1],before[0],after[0],before[1],after[1])
        records[key] = dict(base_z_mm=z,previous_z_mm=old,train_z_mm=dict(zip(ids[:-1],heights[:-1])),
                            holdout_run=ids[-1],holdout_z_mm=heights[-1],xy_error_mm=[before[0],after[0]],
                            projected_edge_mm=[before[1],after[1]])
        spec['height_above_table_mm'] = round(z+mount,2)
        ref[key] = surveyed_plane(ref[key],camera,z)
    problem['simulation_layout'] = '../C02-layout.json'
    problem['workflow']['source_cable_crosses_id22'] = True
    return {'C02-problem.json':problem,'reference.json':ref,'measurements.json':records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    data = build()
    if args.write:
        OUT.mkdir(exist_ok=True)
        for name,value in data.items():
            (OUT/name).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    for name,value in data.items():
        if read(OUT/name) != value:
            raise ValueError(f'C02 测高记录不匹配 {name}')
    for marker,row in data['measurements.json'].items():
        print(f"ID{int(marker):02} 实测顶标基座 Z {row['base_z_mm']:.2f} mm，独立取料样本验证通过")
