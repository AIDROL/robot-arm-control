"""Recorded transfer endpoint and differential consistency of this bench's FK."""
import numpy as np
from scipy.spatial.transform import Rotation

from arm.sim_joint import SimJointPlanner


def test_id01_lower_start():
    q = np.array([-1.713239, .340303, -1.005582, 1.959539, .284282, 1.757675, .504263])
    tcp_mm = np.array([-404.999054, -329.999969, 400.000397])
    original = SimJointPlanner(calibrated=False)
    model = SimJointPlanner()
    assert np.linalg.norm(original.fk(q)[:3,3] * 1000 - tcp_mm) > 5.
    assert np.linalg.norm(model.fk(q)[:3,3] * 1000 - tcp_mm) < 1.
    np.testing.assert_allclose(model._fk_rows(q[None])[0], model.fk(q), atol=1e-12)
    p, _ = model._forward(q)
    jac = model._jacobian(p).copy()
    plus = model._fk_rows(q + np.eye(7)*1e-6)
    minus = model._fk_rows(q - np.eye(7)*1e-6)
    turn = Rotation.from_matrix(plus[:,:3,:3] @ minus[:,:3,:3].transpose(0,2,1)).as_rotvec()
    diff = np.c_[plus[:,:3,3]-minus[:,:3,3], .25*turn] / 2e-6
    np.testing.assert_allclose(diff.T, jac, atol=1e-8)


def test_id01_held_out_movel():
    import json
    from pathlib import Path
    from arm.native_linear import estimate

    folder = Path(__file__).resolve().parents[1] / 'logs/20261225T104408959004Z-mzi-autoarm'
    frames = [r for r in map(json.loads, (folder/'feedback.jsonl').read_text().splitlines())
              if r['event'] == 'report' and r['marker'] == 1]
    model = SimJointPlanner()
    for i in (14, 16, 17, 18, 19, 20):
        with np.load(folder / f"stroke-{i:04}.npz") as data:
            start, goal = data["reference_m"][[0,-1]]
            line = estimate(model, start, data["q_rad"][0], goal, float(data["speed"]), float(data["acc"]))
        rows = [r for r in frames if r['segment'] == i]
        xyz = np.array([r["tcp"][:3] for r in rows]) / 1000.
        delta = goal[:3, 3] - start[:3, 3]
        arc = (line.reference_m[:, :3, 3] - start[:3, 3]) @ delta
        sample = (xyz - start[:3, 3]) @ delta
        prediction = np.column_stack([np.interp(sample, arc, axis) for axis in line.q_rad.T])
        assert np.degrees(abs(prediction - np.array([r["q"] for r in rows])).max()) < .3


def test_recorded_lower_with_calibrated_link_transforms():
    import json
    from pathlib import Path
    from arm.config import Config
    from arm.sim_batch import plan_stroke

    run = (Path(__file__).resolve().parents[1] / "logs" /
           "20261225T104742344970Z-run/arm/20261225T104742Z-265100a1a8")
    motion = Config.model_validate_json((run / "config.json").read_text()).motion
    rows = list(map(json.loads, (run / "events.jsonl").read_text().splitlines()))
    stop = next(r for r in rows if r["stage"] == "transfer" and r["event"] == "ended")
    lower = rows[-1]
    assert lower["stage"] == "lower" and "MODEL_START_MISMATCH" in lower["error"]
    stroke = plan_stroke(SimJointPlanner(), np.array(stop["actual_joints_rad"]),
                         np.array(stop["actual_tcp_m"]), np.array(lower["target_tcp_m"]),
                         motion, lower["speed_m_s"], lower["acceleration_m_s2"])
    assert stroke.metrics["start_model_gap_mm"] < 1.
    assert stroke.metrics["start_model_gap_deg"] < .1
    np.testing.assert_allclose(stroke.reference_m[-1], lower["target_tcp_m"], atol=1.e-9)
