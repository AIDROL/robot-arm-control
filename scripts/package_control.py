"""Build a local bench distribution from an explicit allowlist, never from runs/."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT/'hardware/id1_pick_place'
OUT = ROOT/'dist'
NAME = 'michelson-control'
FILES = ['AGENTS.md','ENGINE.md','pyproject.toml','CONTROL.md','main.py',
         'run-c02','run-m02','run-id1','id1_task.py','bench_profiles.py','bench_handoff.py',
         'crosscheck_cameras.py','hik_capture.py','layout_overlay.py','overhead_locator.py','task-id1.yaml',
         'config/local/python','config/local/hardware-tcp172.yaml','config/local/task-tcp172.yaml',
         'config/local/calibration-tcp172.yaml','config/site/hik_intrinsics.npz','config/site/hik_camera_to_base.json']


def package():
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)/NAME
        entries = [HW/p for p in FILES]
        for pattern in ['arm/*.py','arm/templates/*.yaml','config/*.yaml','docs/*.md',
                        'config/site/profiles/[CM]02/*.json','config/site/profiles/[CM]02/*/task-id??.json']:
            entries.extend(HW.glob(pattern))
        for src in entries:
            if src.is_symlink() or not src.resolve().is_relative_to(HW):
                raise ValueError(src)
            dst = folder/src.relative_to(HW)
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
        shutil.copyfile(ROOT/'LICENSE',folder/'LICENSE')
        for preset in ['c02','m02']:
            subprocess.run([str(folder/f'run-{preset}'),'check'],cwd=folder,check=True,stdout=subprocess.DEVNULL)
        shutil.rmtree(folder/'logs')
        sums = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(folder)}\n'
                       for p in sorted(folder.rglob('*')) if p.is_file())
        (folder/'SHA256SUMS').write_text(sums)
        archive = Path(tmp)/(NAME+'.tar.gz')
        with tarfile.open(archive,'w:gz') as out:
            out.add(folder,arcname=NAME)
        os.chmod(archive,0o600)
        archive.replace(OUT/archive.name)
        print(OUT/archive.name)


if __name__=='__main__':
    package()
