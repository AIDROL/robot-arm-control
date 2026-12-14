"""Offline-compiled bench jobs, independent of simulation and run history."""
from hashlib import sha256
from pathlib import Path
import json
import shutil

BASE = Path(__file__).resolve().parent
PROFILES = BASE / 'config/site/profiles'


def verify(folder):
    manifest = json.loads((folder/'manifest.json').read_text())
    jobs = {f'{kind}/task-id{k:02d}.json' for k in (1, 4, 21, 22)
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
    verify(folder)
    if not options:
        return (folder/'report.json').read_text()
    kinds = {('--speed-scale', '1.0'): 'locate',
             ('--speed-scale', '2.0', '--smooth', '--transit-only'): 'batch'}
    kind = kinds.get(tuple(options[2:]))
    if options[0] != '--write-tasks' or not kind:
        raise ValueError('请使用 run-c02 或 run-m02 的已校验参数')
    target = Path(options[1])
    target.mkdir()
    for k in (1,4,21,22):
        name = f'task-id{k:02}.json'
        shutil.copyfile(folder/kind/name, target/name)
    return '已载入离线生成的任务参数，现场位置和路径仍需本轮测量与预检。'
