"""Compile verified C02/M02 jobs with the repository planner. No hardware access."""
from hashlib import sha256
import json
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
    for k in problem['assembly_order']:
        z = problem['markers'][str(k)]['height_above_table_mm']-problem['overhead']['base_mounting_height_mm']
        if abs(z-ref[str(k)]['base_z_mm']) > 1e-6:
            raise ValueError('Survey plane mismatch')
    dest = PROFILES/name
    dest.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=PROFILES) as tmp:
        work = Path(tmp)
        shutil.copyfile(source/problem['simulation_layout'],work/'layout.json')
        shutil.copyfile(source/'reference.json',work/'reference.json')
        problem['simulation_layout'] = 'layout.json'
        problem['initial_pose_source'] = 'fresh Hik scan'
        (work/'problem.json').write_text(json.dumps(problem,indent=2,ensure_ascii=False)+'\n')
        cmd = [sys.executable,'-B','-m','scripts.plan_michelson_hardware','--problem',str(work/'problem.json')]
        (work/'report.json').write_bytes(subprocess.check_output(cmd,cwd=ROOT))
        for kind,opts in [('locate',[]),('batch',['--speed-scale','2','--smooth','--transit-only'])]:
            subprocess.run([*cmd,'--write-tasks',str(work/kind),*opts],cwd=ROOT,check=True)
        manifest = {str(p.relative_to(work)):sha256(p.read_bytes()).hexdigest()
                    for p in sorted(work.rglob('*')) if p.is_file()}
        for name in manifest:
            (dest/name).parent.mkdir(exist_ok=True)
            shutil.copyfile(work/name,dest/name)
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    runtime = (HW/'config/local/python').read_text().strip()
    subprocess.run([sys.executable,'-B',str(ROOT/'scripts/prepare_michelson_c02.py')],check=True)
    subprocess.run([runtime,'-B',str(HW/'c02_survey.py')],check=True)
    build('C02','michelson-c02/surveyed-cable')
    build('M02','michelson-1213/measured-id21')
