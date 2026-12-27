"""Device-free resolved-rate law shared with Isaac. SI units, Base Jacobian."""
import numpy as np


def bounded(x, limit):
    return x * min(1., limit / max(np.linalg.norm(x), 1.e-12))


def command_step(jac, dx, dr, measured, command, home, bounds, dt):
    """One Isaac servo update. The bench uses it to predict each IK knot."""
    linear = bounded(5. * dx, .12)
    angular = bounded(4. * dr, .8)
    inverse = jac.T @ np.linalg.solve(jac @ jac.T + .04**2 * np.eye(6), np.eye(6))
    velocity = inverse @ np.r_[linear, angular]
    velocity += (np.eye(7) - np.linalg.pinv(jac, rcond=1e-6) @ jac) @ (.08 * (home - measured))
    velocity *= min(1., .8 / max(abs(velocity).max(), 1e-12))
    target = np.clip(command + velocity * dt, measured - .07, measured + .07)
    return np.clip(target, bounds[:, 0] + .005, bounds[:, 1] - .005)
