"""Offline-compiled bench jobs, independent of simulation and run history."""
from hashlib import sha256
from pathlib import Path
import json
import shutil

BASE = Path(__file__).resolve().parent
PROFILES = BASE / 'config/site/profiles'


def verify(folder):
    manifest = json.loads((folder/'manifest.json').read_text())
    problem = json.loads((folder/'problem.json').read_text())
    ids = [1, 4, 21, 22] if 'fixed_screen' in problem else [1, 2, 4, 21, 22]
    if (sorted(problem['assembly_order']) != ids
            or set(problem['markers']) != set(map(str, ids))
            or problem.get('spare_marker', {}).get('marker_id') != 5
            or ('fixed_screen' in problem and problem['fixed_screen']['marker_id'] != 2)
            or (2 in ids and problem['markers']['2']['role'] != 'detector')):
        raise ValueError('控制包工件与基准不符')
    jobs = {f'{kind}/task-id{k:02d}.json' for k in ids
            for kind in ('locate', 'batch')}
    expected = jobs | {'problem.json', 'layout.json', 'reference.json', 'report.json'}
    if set(manifest) != expected:
        raise ValueError('控制包任务清单不完整')
    for name, digest in manifest.items():
        if sha256((folder/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'控制包文件校验失败 {name}')
    return manifest


def export(problem, options):
    folder = problem.resolve().parent
    if folder.parent != PROFILES or folder.name not in ('C02', 'M02'):
        return None
    if problem.name != 'problem.json':
        raise ValueError('控制包任务文件名不符')
    manifest = verify(folder)
    if not options:
        return (folder/'report.json').read_text()
    kinds = {('--speed-scale', '1.0'): 'locate',
             ('--speed-scale', '2.0', '--smooth', '--transit-only'): 'batch'}
    kind = kinds.get(tuple(options[2:]))
    if options[0] != '--write-tasks' or not kind:
        raise ValueError('请使用 run-c02 或 run-m02 的已校验参数')
    target = Path(options[1])
    target.mkdir()
    for name in manifest:
        if name.startswith(kind + '/'):
            shutil.copyfile(folder/name, target/Path(name).name)
    return '已载入离线生成的任务参数，现场位置和路径仍需本轮测量与预检。'
