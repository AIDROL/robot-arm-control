"""WDIT2012 survey, in xArm Base millimetres. No SDK or renderer dependencies.

The WDIT2012 site profile uses the dimensionally matching AFT2012 CAD table.
The lens height is measured. Base and gantry registration remain provisional.
One-based hole (1, 1) is nearest the left front corner in IMG_6379.
"""
from dataclasses import dataclass
from math import atan2, hypot, isfinite

PROFILE = "wdit2012"
REGISTRATION = "photo_estimate"
TABLE_SIZE_MM = (1200., 2000., 200.)  # across, along, thickness
TABLE_HEIGHT_MM = 800.
HOLE_COUNTS = (46, 78)
PITCH_MM = 25.
ARM_HOLE = (23., 24.5)
POST_HOLES = ((2., 25.5), (46., 24.5))
TABLE_Z_MM = -8.  # top of base plate is the Base origin
PLATE_SIZE_MM = (125., 180.)
POST_WIDTH_MM = 30.
FOOT_LENGTH_MM = 110.
BAR_UNDERSIDE_MM = 1105.  # heights above the tabletop
LENS_BOTTOM_MM = 1090.  # measured from the tabletop to the lens front
CAMERA_OFFSET_MM = (-17., -77.5)  # relative to middle of crossbar
POST_MARGIN_MM = 25.  # allow one row of uncertainty
OVERHEAD_MARGIN_MM = 40.


def hole_xy_mm(column, row):
    return ((column - ARM_HOLE[0]) * PITCH_MM, (row - ARM_HOLE[1]) * PITCH_MM)


EDGE_MM = tuple((size - (n - 1) * PITCH_MM) / 2 for size, n in zip(TABLE_SIZE_MM, HOLE_COUNTS))
TABLE_MIN_MM = tuple(p - e for p, e in zip(hole_xy_mm(1, 1), EDGE_MM))
TABLE_MAX_MM = tuple(p + e for p, e in zip(hole_xy_mm(*HOLE_COUNTS), EDGE_MM))
POST_XY_MM = tuple(hole_xy_mm(*hole) for hole in POST_HOLES)
_dx, _dy = (right - left for left, right in zip(*POST_XY_MM))
if _dx <= 0:
    raise ValueError("Survey requires the left anchor before the right anchor")
BAR_YAW_RAD = atan2(_dy, _dx)
BAR_LENGTH_MM = hypot(_dx, _dy) + POST_WIDTH_MM
BAR_XY_MM = tuple((a + b) / 2 for a, b in zip(*POST_XY_MM))
CAMERA_XY_MM = tuple(a + b for a, b in zip(BAR_XY_MM, CAMERA_OFFSET_MM))


@dataclass(frozen=True)
class Fixture:
    name: str
    lo_mm: tuple[float, float, float]
    hi_mm: tuple[float, float, float]
    margin_mm: float  # planning allowance, excluded from contact geometry


def _box(name, xy, width, depth, bottom, top, margin):
    """Horizontal centre in Base, vertical dimensions above table."""
    x, y = xy
    if (not all(map(isfinite, (x, y, width, depth, bottom, top, margin)))
            or min(width, depth, top - bottom) <= 0 or margin < 0):
        raise ValueError(f"Invalid fixture dimensions for {name}")
    return Fixture(name, (x - width/2, y - depth/2, TABLE_Z_MM + bottom),
                   (x + width/2, y + depth/2, TABLE_Z_MM + top), margin)


def _gantry():
    w = POST_WIDTH_MM
    z = BAR_UNDERSIDE_MM
    for side, xy in zip(("left", "right"), POST_XY_MM):
        yield _box(f"gantry_{side}_foot", xy, w, FOOT_LENGTH_MM, 0., 6., POST_MARGIN_MM)
        yield _box(f"gantry_{side}_post", xy, w, w, 6., z, POST_MARGIN_MM)
        inward = 1 if side == "left" else -1
        yield _box(f"gantry_{side}_brace", (xy[0] + inward * (w/2 + 20.), xy[1]),
                   40., w, z - 45., z, OVERHEAD_MARGIN_MM)
    # The left foot appears one row farther back. Use the rotated beam's
    # enclosing box in the planner and the actual extrusion in MuJoCo.
    extra = w * (abs(_dx) + abs(_dy)) / hypot(_dx, _dy)
    yield _box("gantry_crossbar", BAR_XY_MM, _dx + extra, abs(_dy) + extra,
               z, z + w, OVERHEAD_MARGIN_MM)
    cx, cy = CAMERA_XY_MM
    yield _box("gantry_camera_bracket", (cx, (cy + BAR_XY_MM[1])/2),
               32., abs(cy - BAR_XY_MM[1]) + 20., z + w, z + w + 34., OVERHEAD_MARGIN_MM)
    yield _box("gantry_camera_housing", CAMERA_XY_MM, 36., 42.,
               LENS_BOTTOM_MM + 74., LENS_BOTTOM_MM + 122., OVERHEAD_MARGIN_MM)
    yield _box("gantry_camera_lens", CAMERA_XY_MM, 34., 34.,
               LENS_BOTTOM_MM, LENS_BOTTOM_MM + 74., OVERHEAD_MARGIN_MM)


BASE_PLATE = _box("arm_base_plate", (0., 0.), *PLATE_SIZE_MM, 0., -TABLE_Z_MM, 0.)
BASE_COLUMN = _box("arm_base_column", (0., 0.), 126., 126., -TABLE_Z_MM, 120. - TABLE_Z_MM, 0.)
# The power and signal leads leave the Base on the left. Conservative
# tabletop occupancy only. No assumption about the moving wrist cable.
BASE_LEADS = Fixture("arm_base_leads", (POST_XY_MM[0][0] - 10., -50., TABLE_Z_MM),
                     (-PLATE_SIZE_MM[0]/2, 95., TABLE_Z_MM + 65.), 10.)
FIXTURES = (*_gantry(), BASE_LEADS)
STATIC_OBSTACLES = (*FIXTURES, BASE_PLATE, BASE_COLUMN)
