"""Register C02 on the fixed screen using the measured local six-tag bench."""
import argparse
from hashlib import sha256
import json
from math import cos, sin, radians, dist, isclose
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'hardware/id1_pick_place/config/site/sources/michelson-1213'
OUT = ROOT / 'hardware/id1_pick_place/config/site/sources/michelson-c02'
SOURCE = Path.home() / 'Downloads/Michelson-C01-C10-layouts-only.zip'
MEMBER = 'C02.aruco.json'
SOURCE_HASH = 'b2573254b2daba9e895068f05c1f4eb5d097c16a613b6a73341b5b70451dbaae'


def checked(data, expected):
    if sha256(data).hexdigest() != expected:
        raise ValueError('C02 设计或现场基准文件有变化，请先复核')
    return json.loads(data)


def wrap(a):
    return (a + 180.) % 360. - 180.


def direction(a):
    return cos(radians(a)), sin(radians(a))


def targets(design, screen):
    elements = {row['aruco_id']: row for row in design['elements']}
    if (len(design['elements']) != 5 or {k:v['id'] for k,v in elements.items()} !=
            {1:'L1', 2:'CAM', 4:'BS1', 21:'M1', 22:'M2'}
            or design['constraints']['must_not_move'] != ['CAM']
            or elements[2]['pose'] != dict(x_mm=0, y_mm=0, theta_deg=0)
            or screen['marker_id'] != 2):
        raise ValueError('C02 器件或固定光屏与现场不匹配')
    # Project +X points to the upper edge of the tag (ArUco +Y).
    a = screen['yaw_deg']
    c, s = direction(a)
    x0, y0 = screen['xy_mm']
    center = [x0 + 4*c, y0 + 4*s]  # provisional receiving-plane offset
    goals = {}
    for k in (1, 4, 21, 22):
        pose = elements[k]['pose']
        x, y = pose['x_mm'], pose['y_mm']
        yaw = a + pose['theta_deg']
        if k == 4:
            # The local cube diagonal normal is at tag yaw + 45 (mod 180).
            # Use the same equivalent cube orientation as the measured bench.
            yaw += 180. - 45.
        goals[k] = dict(x_mm=center[0] + c*x - s*y, y_mm=center[1] + s*x + c*y, yaw_deg=wrap(yaw))
    xy = {k:(v['x_mm'],v['y_mm']) for k,v in goals.items()}
    xy[2] = center
    inc = direction(goals[1]['yaw_deg'])
    n = direction(goals[4]['yaw_deg']+45.)
    dot = inc[0]*n[0] + inc[1]*n[1]
    reflected = [v - 2*dot*u for v,u in zip(inc,n)]
    for k, length, sign, ray in ((1,135,-1,inc),(21,140,1,inc),(22,140,1,reflected),(2,275,-1,reflected)):
        expected = [v+sign*length*u for v,u in zip(xy[4],ray)]
        if dist(xy[k], expected) > 1e-6:
            raise ValueError(f'C02 光路几何错误 ID{k:02d}')
        if k in (21,22) and dist(direction(goals[k]['yaw_deg']), [-u for u in ray]) > 1e-6:
            raise ValueError(f'C02 反射镜朝向错误 ID{k:02d}')
    if not isclose(dist(xy[21],xy[22]), 140*2**.5):
        raise ValueError('C02 两臂不正交')
    return center, goals


def build(raw):
    design = checked(raw, SOURCE_HASH)
    problem = checked((SITE/'measured-id21/M02-problem.json').read_bytes(),
                      '7ee1ce41872b3fc3e8450eae8258a93b6687b6d31918ec07d3c453b232a60dc2')
    layout = checked((SITE/'bench-replay/M02-layout.json').read_bytes(),
                     'adff18bb28bf5a2201a2acfa75e57bdb80949d2618d4f16acb35a667e722b249')
    reference = checked((SITE/'measured-id21/reference.json').read_bytes(),
                        '54abe774281f6760bf7cf6ff324f97f79c775da840ff0411d521b923aa246c48')
    center, goals = targets(design, problem['fixed_screen'])
    problem.update(simulation_layout='C02-layout.json', initial_pose_source='fresh Hik scan',
                   splitter_optical_xy_mm=[goals[4]['x_mm'], goals[4]['y_mm']],
                   design_source=MEMBER, design_sha256=SOURCE_HASH,
                   review_scope='C02 placement only. Fixed screen +4 mm provisional. Cube splitter. Verify cable clearance and beam dump on site.')
    layout['description'] = 'C02 orthogonal 140 mm arms, fixed screen and cube splitter'
    for row in layout['components']:
        k = layout['marker_ids'][row['id']]
        if k == 2:
            x,y = center
            yaw = problem['fixed_screen']['yaw_deg']
        else:
            spec = problem['markers'][str(k)]
            if spec['role'] != row['role'] or spec['optical_center_in_marker_xy_mm'] != [0., 0.]:
                raise ValueError('C02 安装几何与现场不符')
            spec['target'] = goals[k]
            x,y,yaw = (goals[k][key] for key in ('x_mm','y_mm','yaw_deg'))
            # Preserve CAD support heights. The per-tag survey plane is used
            # by the hardware problem only, independently from the CAD model.
        row['optical_center_world_m'][:2] = [-y/1000.,x/1000.]
        row['yaw_rad'] = radians(yaw)
    return {'C02-problem.json':problem, 'C02-layout.json':layout, 'reference.json':reference}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--import-zip', action='store_true')
    args = parser.parse_args()
    if args.import_zip:
        with ZipFile(SOURCE) as archive:
            raw = archive.read(MEMBER)
    else:
        raw = (OUT/MEMBER).read_bytes()
    configs = build(raw)
    if args.import_zip:
        OUT.mkdir(exist_ok=True)
        (OUT/MEMBER).write_bytes(raw)
        for filename, obj in configs.items():
            (OUT/filename).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    for filename, obj in configs.items():
        if json.loads((OUT/filename).read_text()) != obj:
            raise ValueError(f'C02 文件与设计不符 {filename}')
    print('C02 固定 ID02，ID05 只占位，ID04 立方体，两臂各 140 mm。')
    for k, spec in configs['C02-problem.json']['markers'].items():
        t = spec['target']
        print(f"ID{int(k):02d} 目标 (mm) {t['x_mm']:.2f}, {t['y_mm']:.2f}  顶标角 {t['yaw_deg']:.2f}°")


if __name__ == '__main__':
    main()
