"""Reject a future stroke start before the preceding command is sent."""
import numpy as np

from .geometry import ArmError, checked_transform, rotation_error


POSITION_MM = 5.
ROTATION_DEG = 1.


def require_model_agreement(model, joints, tcp, stage):
    """Apply the absolute start-pose check before any local stroke registration."""
    nominal = checked_transform(model.fk(joints))
    tcp = checked_transform(tcp)
    distance = float(1000. * np.linalg.norm(nominal[:3, 3] - tcp[:3, 3]))
    angle = float(np.degrees(rotation_error(nominal, tcp)))
    if distance > POSITION_MM or angle > ROTATION_DEG:
        raise ArmError("MODEL_FORECAST_MISMATCH",
                       f"{stage}, gap_mm={distance:.6f}, gap_deg={angle:.6f}")
