"""Bounded alternative elbows for empty horizontal staging only."""
import numpy as np
from scipy.spatial.transform import Rotation

from .sim_joint import SimPlanError


def with_base_rotation(model, seed, delta):
    """Fix J1, continue the other six axes on the same nominal tool pose."""
    target = model.fk(seed)
    q = seed.copy()
    for angle in np.linspace(seed[0], seed[0] + delta, 1 + int(np.ceil(abs(delta)/.04)))[1:]:
        q[0] = angle
        for _ in range(10):
            point, rot = model._forward(q)
            error = np.r_[target[:3, 3] + model._origin - point,
                          .25 * Rotation.from_matrix(target[:3,:3] @ rot.T).as_rotvec()]
            if np.linalg.norm(error) < 1.e-9:
                model._check_joints(q)
                break
            change = np.linalg.solve(model._jacobian(point)[:, 1:], error)
            if not np.isfinite(change).all() or np.max(abs(change)) > .12:
                raise ValueError("discontinuous posture")
            q[1:] += change
        else:
            raise ValueError("unreachable posture")
    return q


def condition(model, q):
    point, _ = model._forward(q)
    return np.linalg.cond(model._jacobian(point))


def staging_candidates(model, source):
    """Favor base alignment and lower J3 excursion on the folded pickup side."""
    seed = source.q_end
    x, y = source.reference_m[-1, :2, 3]
    bearing = np.arctan2(y, x)
    if not (x < 0 and y < 0 and seed[2] < np.deg2rad(-45) and
            np.deg2rad(-130) < bearing-seed[0] < np.deg2rad(-25)):
        return
    initial = condition(model, seed)
    for degrees in (-20., -15., -10., -5.):
        try:
            q = with_base_rotation(model, seed, np.deg2rad(degrees))
        except (SimPlanError, np.linalg.LinAlgError, ValueError):
            continue
        if (abs(q[2]) < abs(seed[2]) and condition(model, q) < initial
                and np.max(abs(q - source.q_rad[0])) <= np.deg2rad(50.)
                and np.min(np.minimum(q-model.low,model.high-q)) >= np.deg2rad(10.)):
            yield q
