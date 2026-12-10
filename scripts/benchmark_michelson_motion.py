"""Estimate free-space retiming on a successful Isaac bench recording."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter


AIR_PHASES = {"observation clearance", "pregrasp", "align above grasp", "lift", "transfer", "retreat"}
JOINTS = [f"joint{index}" for index in range(1, 8)]
DERIVATIVE_NAMES = ("rad_s", "rad_s2", "rad_s3")
WINDOW = 9


def benchmark(folder, max_scale):
    result = json.loads((folder / "result.json").read_text())
    if (result["success"] is not True or result.get("stage") != "assembly"
            or not result.get("bench_capture") or result.get("unsafe_contacts") != []):
        raise ValueError("需要已通过全部摆放及接触检查的 Isaac 桌面记录")

    with np.load(folder / "physx-trajectory.npz") as trace:
        names = dict(zip(trace["native_joint_names"], trace["native_joint_qpos_indices"], strict=True))
        position = trace["measured_qpos"][:, [names[name] for name in JOINTS]]
        time = trace["time_s"]
        phase = trace["phase"]

    dt = float(np.median(np.diff(time)))
    if dt <= 0 or not np.allclose(np.diff(time), dt) or not np.isfinite(position).all():
        raise ValueError("关节记录必须等间距且数值有限")
    boundaries = np.r_[0, np.flatnonzero(phase[1:] != phase[:-1]) + 1, len(time)]
    air_segments = []
    for first, end in zip(boundaries[:-1], boundaries[1:]):
        label = str(phase[first])
        if label.partition(": ")[2] not in AIR_PHASES or end - first < WINDOW:
            continue
        positions = position[first:end]
        peaks = np.array([
            np.max(np.abs(savgol_filter(positions, WINDOW, 4, deriv=order, delta=dt, axis=0)), axis=0)
            for order in (1, 2, 3)
        ])
        air_segments.append((label, (end - first) * dt, peaks))
    if not air_segments:
        raise ValueError("记录中没有足够长的空中段")

    # Replay-derived envelopes allow comparisons within this recording only.
    envelope = np.max([peaks for _, _, peaks in air_segments], axis=0)
    rows = []
    for label, duration, peaks in air_segments:
        ratios = np.divide(envelope, peaks, out=np.full_like(peaks, np.inf), where=peaks > 1e-10)
        # Under uniform time compression, velocity, acceleration and jerk
        # grow with the first, second and third powers of the speed multiplier.
        constraints = ratios ** (1. / np.arange(1, 4)[:, None])
        order, joint = np.unravel_index(constraints.argmin(), constraints.shape)
        scale = float(min(max_scale, constraints[order, joint]))
        rows.append({
            "phase": label,
            "recorded_s": duration,
            "estimated_s": duration / scale,
            "estimated_scale": scale,
            "limiting_derivative": DERIVATIVE_NAMES[order],
            "limiting_joint": JOINTS[joint],
        })

    airborne_s = sum(row["recorded_s"] for row in rows)
    estimated_s = sum(row["estimated_s"] for row in rows)
    return {
        "scope": "offline estimate using observed simulated joint envelopes; rerun physics before use",
        "baseline_sim_s": result["time_s"],
        "baseline_unexpected_contacts": len(result["unsafe_contacts"]),
        "derivative_window_s": (WINDOW - 1) * dt,
        "baseline_airborne_s": airborne_s,
        "estimated_airborne_s": estimated_s,
        "estimated_saved_s": airborne_s - estimated_s,
        "phases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isaac_run", type=Path)
    parser.add_argument("--max-scale", type=float, default=1.25)
    args = parser.parse_args()
    if not 1. <= args.max_scale <= 2.:
        parser.error("--max-scale must be between 1 and 2")
    print(json.dumps(benchmark(args.isaac_run, args.max_scale), indent=2))


if __name__ == "__main__":
    main()
