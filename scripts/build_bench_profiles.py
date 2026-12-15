"""Compile C02/M02 jobs with the repository planner. No hardware access."""
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT/'hardware/id1_pick_place'
SITE = HW/'config/site'
SOURCES = SITE/'sources'
PROFILES = SITE/'profiles'
SCREEN_PINCH_MM = 40.0  # Operator-confirmed depth below the top tag, 2026-12-15.


def enable_screen(problem, layout):
    """Turn the original screen datum into a fifth target, never a live anchor."""
    screen = problem['fixed_screen']
    body, = (row['id'] for row in layout['components'] if row['role'] == 'detector')
    geom = layout['part_geometry'][body]
    height = geom['height_above_table_m'] * 1000.
    original_pinch = [v * 1000. for v in geom['marker_to_pinch_m']]
    if (screen['marker_id'] != 2 or layout['marker_ids'][body] != 2
            or body not in layout['fixed_components'] or '2' in problem['markers']
            or not isclose(height, screen['base_z_mm'] + problem['overhead']['base_mounting_height_mm'])
            or geom['marker_yaw_in_body_deg'] != 90. or geom['marker_in_body_m'][:2] != [0., 0.]
            or geom['grasp_yaw_adjustment_deg'] != 0. or geom['marker_size_mm'] != 60.
            or original_pinch != [0., 0., -14.25] or (geom['open_mm'], geom['close_mm']) != (75, 50)):
        raise ValueError('ID02 geometry differs from the surveyed layout or empty-gripper setup')

    # The archived value is a simulation grasp. Override it in both deployed
    # representations, leaving the survey, camera calibration and TCP intact.
    pinch = [0., 0., -SCREEN_PINCH_MM]
    geom['marker_to_pinch_m'] = [v / 1000. for v in pinch]
    # In overhead_locator yaw points toward the top edge (ArUco +Y).
    # Keep the current +4 mm model, not the reversed Dec 11 optical offset.
    x, y = screen['xy_mm']
    problem['markers']['2'] = dict(
        role='detector', simulation_body=body, height_above_table_mm=height,
        marker_size_mm=geom['marker_size_mm'], marker_yaw_in_body_deg=geom['marker_yaw_in_body_deg'],
        simulation_marker_in_body_xy_mm=[0., 0.], optical_center_in_marker_xy_mm=[4., 0.],
        target=dict(x_mm=x, y_mm=y, yaw_deg=screen['yaw_deg']),
        grasp_yaw_adjustment_deg=geom['grasp_yaw_adjustment_deg'],
        grasp=dict(marker_to_pinch_mm=pinch, open_mm=geom['open_mm'], close_mm=geom['close_mm'],
                   speed_mm_s=25, force=25),
        grasp_source='Operator-confirmed screen grip depth, 2026-12-15',
        original_grasp_source='mode5-five-empty-20261211T212114/problem.json',
        original_grasp_source_sha256='03bf23450e0e4415df4ac300f23cb14deac8f7efeb96a359433e6c3428925668',
        loaded_grasp_verified=False)
    problem['assembly_order'].append(2)
    del problem['fixed_screen']
    problem['review_scope'] = (
        'ID02 returns to the original top-tag datum. Receiving face ArUco +Y, +4 mm provisional. '
        'Revised screen grip depth and optical alignment await bench verification. '
        'Verify cable clearance and beam dump on site.')
    layout['fixed_components'].remove(body)
    layout['description'] = layout['description'].replace('fixed screen', 'movable screen')
    layout['screen_position_source'] = layout.pop('fixed_screen_position_source')


def build(name, source):
    source = SOURCES/source
    problem = json.loads((source/f'{name}-problem.json').read_text())
    if name == 'M02':
        origin = json.loads((SOURCES/'michelson-1213/bench-replay/M02-problem.json').read_text())
        origin['markers']['21']['height_above_table_mm'] = 200.27
        origin['simulation_layout'] = '../bench-replay/M02-layout.json'
        if origin != problem:
            raise ValueError('M02 survey changed')
    ref = json.loads((source/'reference.json').read_text())
    if set(ref) != {'1','2','4','5','21','22'} or problem['assembly_order'] != [21,1,22,4]:
        raise ValueError('Unexpected marker list')
    layout = json.loads((source/problem['simulation_layout']).read_text())
    enable_screen(problem, layout)
    # Intermediate targets force the controller to stop. Keep the physical
    # stage boundaries and full path sampling, without artificial subgoals.
    problem['workflow']['split_long_moves'] = False
    problem['workflow'].pop('entry_limits_mm_s', None)
    for k in problem['assembly_order']:
        z = problem['markers'][str(k)]['height_above_table_mm']-problem['overhead']['base_mounting_height_mm']
        if not isclose(z, ref[str(k)]['base_z_mm'], abs_tol=1e-6):
            raise ValueError('Survey plane mismatch')
    dest = PROFILES/name
    dest.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=PROFILES) as tmp:
        work = Path(tmp)
        (work/'layout.json').write_text(json.dumps(layout,indent=2,allow_nan=False)+'\n')
        shutil.copyfile(source/'reference.json',work/'reference.json')
        problem['simulation_layout'] = 'layout.json'
        problem['initial_pose_source'] = 'fresh Hik scan'
        (work/'problem.json').write_text(json.dumps(problem,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        cmd = [sys.executable,'-B','-m','scripts.plan_michelson_hardware','--problem',str(work/'problem.json')]
        (work/'report.json').write_bytes(subprocess.check_output(cmd,cwd=ROOT))
        for kind,opts in [('locate',[]),('batch',['--speed-scale','2','--smooth','--transit-only'])]:
            subprocess.run([*cmd,'--write-tasks',str(work/kind),*opts],cwd=ROOT,check=True)
        manifest = {str(p.relative_to(work)):sha256(p.read_bytes()).hexdigest()
                    for p in sorted(work.rglob('*')) if p.is_file()}
        for filename in manifest:
            (dest/filename).parent.mkdir(exist_ok=True)
            shutil.copyfile(work/filename,dest/filename)
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'{name} 已生成五件任务。ID02 夹深 {SCREEN_PINCH_MM:g} mm，待带件复核。ID05 仅占位。')


if __name__=='__main__':
    # ROS installs an unrelated 'scripts' package ahead of this repository.
    os.environ.pop('PYTHONPATH', None)
    runtime = (HW/'config/local/python').read_text().strip()
    subprocess.run([sys.executable,'-B',str(ROOT/'scripts/prepare_michelson_c02.py')],check=True)
    subprocess.run([runtime,'-B',str(HW/'c02_survey.py')],check=True)
    build('C02','michelson-c02/surveyed-cable')
    build('M02','michelson-1213/measured-id21')
