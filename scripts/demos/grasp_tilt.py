"""Where does the tilt of the gear in the fingers come from? (GearMesh)

    sbatch jobs/job_demos.sh grasp_tilt --task gear_mesh --seeds 100,101,102,103,104

FORGE puts the held gear in the hand with the IDENTITY rotation relative to the hand (factory_env.py `randomize_initial_state`: get_handheld_asset_relative_pose, then a random shift of the
position only), then closes the gripper for 0.25 s. If the gear is tilted afterwards, the tilt appears while the fingers close. This probe checks it: for each seed the reset is traced (the
server's `trace_next_reset` / `reset_trace`: the PhysX pose of the held gear and of the base after EVERY physics step of the reset) and the angle between the gear's axis and the base's is
printed at each step of the LAST pass of the reset (the one that counts), with the phase that was running.
Read: ~0 deg at the first step (placement), then growing during the closing = the tilt is a consequence of the grasp, not an intended start.
"""
from __future__ import annotations

import argparse

import numpy as np

from scripts.demos.single_env import SingleEnv


def axis_z_xyzw(q):
    """z axis of a PhysX quaternion (x, y, z, w) rotated: where the object's axis points."""
    x, y, z, w = (float(v) for v in np.asarray(q, dtype=np.float64).reshape(-1)[:4])
    return np.array([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)])


def tilt_deg(q_held, q_fixed):
    """Angle (deg) between the axis of the held gear and the axis of the base, PhysX quaternions (x, y, z, w)."""
    a, b = axis_z_xyzw(q_held), axis_z_xyzw(q_fixed)
    return float(np.rad2deg(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


def last_pass(phases):
    """Indices of the records of the last pass of the reset (labels 'pass N: method')."""
    n = max(int(p.split(":")[0].split()[1]) for p in phases if p.startswith("pass "))
    return [i for i, p in enumerate(phases) if p.startswith(f"pass {n}:")]


def main(argv=None):
    p = argparse.ArgumentParser(description="Tilt of the held gear at each physics step of the reset (see the top of the file).")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--seeds", default="100,101,102,103,104", help="seeds to trace")
    args = p.parse_args(argv)
    env = SingleEnv(args.host, args.port, hold_steps=5, gripper_can_open=False)
    if env.debug("task_geometry").get("task") not in (None, "gear_mesh"):
        raise SystemExit("this probe needs the GearMesh server: sbatch jobs/job_demos.sh grasp_tilt --task gear_mesh")
    for seed in (int(s) for s in args.seeds.split(",") if s.strip()):
        env.debug("trace_next_reset")
        env.reset(seed)
        trace = env.debug("reset_trace")
        if isinstance(trace, dict) and "error" in trace:
            raise SystemExit(trace["error"])
        idx = last_pass(trace["phases"])
        held, fixed = np.asarray(trace["held_pose"])[:, 0], np.asarray(trace["fixed_pose"])[:, 0]      # (T, 7): position, quaternion x y z w
        series = [(trace["phases"][i].split(": ")[1], tilt_deg(held[i, 3:7], fixed[i, 3:7])) for i in idx]
        print(f"\nseed {seed}: last pass of the reset, {len(series)} physics steps; tilt of the gear's axis from the base's (deg) after each step:")
        for k, (phase, t) in enumerate(series):
            print(f"  step {k:3d}  {phase:28s} {t:6.2f}")
        print(f"  -> first step {series[0][1]:.2f} deg, largest {max(t for _, t in series):.2f}, last {series[-1][1]:.2f}")


if __name__ == "__main__":
    main()
