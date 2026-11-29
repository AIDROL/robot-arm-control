"""Four-axis mirror alignment using quantized phase-scan detector measurements."""
import numpy as np


def align_mirrors(initial, measure, angle_limit, accept_visibility, max_updates):
    """Identify the detector response with small moves, then close the loop.

    The measurement callback receives mirror angles in radians. The pilot and
    all updates use only the observed spot centroid and fringe gradient.
    """
    target = np.zeros(4)
    latest = initial

    def acquired(sample):
        # Require substantial spatial overlap before trusting the sampled
        # fringe slope. Very faint overlap can produce an aliased estimate.
        return (sample['valid'] and sample.get('pixel_modulation_fraction', 0.) >= .35
                and np.linalg.norm(sample['relative_tilt_from_pixels_rad']) < .012)

    if not acquired(latest):
        # Gross placement error is most often tabletop yaw. Try each yaw,
        # then each pitch, without commanding arm motion or reading ray poses.
        for axis in (2, 0, 3, 1):
            for size in np.linspace(angle_limit * .25, angle_limit, 4):
                for sign in (1., -1.):
                    candidate = np.zeros(4)
                    candidate[axis] = sign * size
                    sample = measure(candidate, 'acquire')
                    if acquired(sample):
                        target, latest = candidate, sample
                        break
                if acquired(latest):
                    break
            if acquired(latest):
                break
        else:
            return target, 'DETECTOR_FRINGES_NOT_ACQUIRED'
    period = latest['fringe_tilt_alias_period_rad']
    units = np.array([.002, .002, .005, .005])

    def error(sample):
        if not sample['valid'] or sample.get('pixel_modulation_fraction', 0.) < .05:
            return None
        values = np.r_[sample['phase_mean_centroid_m'], sample['relative_tilt_from_pixels_rad']]
        return values if np.all(np.isfinite(values)) else None

    def difference(new, old):
        delta = new - old
        # Wrapped phase differences are local, including across the Nyquist seam.
        delta[2:] = (delta[2:] + period / 2.) % period - period / 2.
        return delta / units

    residual = error(latest)
    if residual is None:
        return target, 'DETECTOR_FRINGES_NOT_ACQUIRED'
    jacobian = np.empty((4, 4))
    probe_step = min(.0002, angle_limit / 4.)
    for axis in range(4):
        probe = target.copy()
        delta_angle = -probe_step if probe[axis] + probe_step > angle_limit else probe_step
        probe[axis] += delta_angle
        sample_error = error(measure(probe, 'jacobian'))
        if sample_error is None:
            return target, 'DETECTOR_SIGNAL_LOST_DURING_CALIBRATION'
        jacobian[:, axis] = difference(sample_error, residual) / delta_angle
    if np.linalg.cond(jacobian) > 1.e3:
        return target, 'DETECTOR_RESPONSE_IS_ILL_CONDITIONED'

    for _ in range(max_updates):
        if (latest['visibility'] >= max(.99, accept_visibility)
                and np.linalg.norm(residual[2:]) <= 5.e-6):
            return target, None
        step = np.linalg.solve(jacobian, -residual / units)
        step *= min(1., .004 / max(np.max(np.abs(step)), 1.e-15))
        for fraction in (1., .5, .25, .125):
            candidate = np.clip(target + step * fraction, -angle_limit, angle_limit)
            applied = candidate - target
            if np.linalg.norm(applied) < 1.e-8:
                continue
            sample = measure(candidate, 'feedback')
            candidate_error = error(sample)
            if candidate_error is None or np.linalg.norm(candidate_error / units) >= np.linalg.norm(residual / units):
                continue
            delta = difference(candidate_error, residual)
            update = np.outer(delta - jacobian @ applied, applied) / (applied @ applied)
            if np.linalg.cond(jacobian + update) < 1.e3:
                jacobian += update
            target, residual, latest = candidate, candidate_error, sample
            break
        else:
            return target, 'DETECTOR_FEEDBACK_STALLED'
    return target, 'DETECTOR_FEEDBACK_LIMIT'
