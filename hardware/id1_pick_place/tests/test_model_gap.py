"""Recorded ID01 SDK branches and controlled gaps. No device or SDK connection."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arm.geometry import ArmError, transform
from arm.model_gap import require_model_agreement
from arm.sim_joint import SimJointPlanner
from arm.xarm import XArm, sdk_pose

LOG = Path(__file__).resolve().parents[1] / "logs"


def test_id01_prior_to_close_and_transfer():
    plan_path = LOG / "20261225T104425114540Z-batch-plan/plan.json"
    path = LOG / "20261225T104408959004Z-mzi-autoarm/stroke-0020.npz"
    if not plan_path.is_file() or not path.is_file():
        pytest.skip("Historical ID01 SDK traces not bundled")
    plan = json.loads(plan_path.read_text())
    end = [row for row in plan["segments"] if row["stage"] == "ID 01 transfer"][-1]
    q = np.deg2rad(end["end_joints_deg"])
    args = next(c["args"] for c in plan["sim_control"]["native"]
                if c["marker"] == 1 and c["stage"] == "transfer")
    tcp = transform(Rotation.from_euler("xyz", args[3:]).as_matrix(), np.array(args[:3])/1000.)
    old, fitted = SimJointPlanner(calibrated=False), SimJointPlanner()
    with pytest.raises(ArmError, match="MODEL_FORECAST_MISMATCH.*6.3576"):
        require_model_agreement(old, q, tcp, "ID 01 transfer")
    require_model_agreement(fitted, q, tcp, "ID 01 transfer")
    with np.load(path, allow_pickle=False) as data:
        points = list(zip(data["verified_q_rad"], data["verified_tcp_m"], strict=True))
    assert len(points) == 24
    for joints, goal in points:
        require_model_agreement(fitted, joints, goal, "transfer")
    with pytest.raises(ArmError, match="MODEL_FORECAST_MISMATCH.*5.7924"):
        require_model_agreement(old, *points[-1], "transfer")


@pytest.mark.parametrize("mm,deg", [(5.01, 0.), (0., 1.01)])
def test_before_grip_sdk_solution_checked_even_if_vendor_ik_agrees(mm,deg):
    model = SimJointPlanner()
    joints = model.home.copy()
    pose = model.fk(joints)
    pose[0, 3] += mm/1000.
    pose[:3, :3] = pose[:3, :3] @ Rotation.from_euler("x",deg,degrees=True).as_matrix()
    motion = SimpleNamespace(mzi_unified=True, position_tolerance_m=.001, rotation_tolerance_rad=.005)
    fake = SimpleNamespace(config=SimpleNamespace(motion=motion), _shared_predictor=model,
                           diagnose_remote_tcp=False, _seeded_ik=lambda *_: joints,
                           _continuous_ik_angles=lambda prev,raw: raw,
                           _forward_pose=lambda q: pose)
    fake._verify_ik_pose = lambda q,p: XArm._verify_ik_pose(fake,q,p)
    with pytest.raises(ArmError, match="MODEL_FORECAST_MISMATCH.*transfer sample 4"):
        XArm._ik_sample(fake,sdk_pose(pose),pose,joints,joints,None,"transfer",4,adaptive=False)
