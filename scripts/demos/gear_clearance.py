"""GearMesh: is the gear low enough in the fingers for the hand to reach the seated pose? (read-only probe, then the same seeds with the correction)

    sbatch jobs/job_demos.sh gear_clearance --task gear_mesh --first-seed 1000 --count 100
    sbatch jobs/job_demos.sh gear_clearance --task gear_mesh --seeds 100,101,102,103,104 --margin 1.0     # also the same seeds with the correction (reset_gear_clearance_mm 1 mm)

For every seed the server resets (the real FORGE reset, the correction OFF) and measures, from the simulated poses and the meshes of the robot, the base and the two free gears
(src/envs/isaaclab/gear_clearance.py): the hand is moved rigidly to where it would be with the gear SEATED (its origin on the success pose) and the smallest height of a point of the robot over what stands on
the table there is printed. Negative = the hand would go through the base or a free gear: that start cannot be completed (the gear is too high in the fingers). With it, the link that is the closest, how far the gear is
above its seated pose (`z_disp`), where the gear sits in the fingers (`grasp`: gear origin minus fingertip, z) and the tilt of the gear's axis.

With --margin M (mm) each seed is reset a second time with the correction on (`reset_gear_clearance_mm` = M): a start whose clearance is under M gets its gear moved down in the fingers by the difference, at most
--max-lowering (8) mm. Printed: the lowering, the clearance afterwards (read from the simulation, not computed), and, for every seed that was NOT lowered, how far its gear is from where the plain reset put it: it must be
0.000 mm (the good starts are not touched). The numbers to read first: how many seeds have a negative clearance (the problem), the smallest clearance of the others (how close the good ones are), whether the link at fault is
always the same, and that the check agrees with what you saw in the teleop client on your 2-3 bad seeds.
"""
from __future__ import annotations

import argparse

import numpy as np

from scripts.demos.single_env import SingleEnv


def seed_list(args):
    if args.seeds:
        return [int(s) for s in args.seeds.split(",") if s.strip()]
    return list(range(args.first_seed, args.first_seed + args.count))


def read(env):
    r = env.debug("gear_clearance")
    if isinstance(r, dict) and "error" in r and len(r) == 1:
        raise SystemExit(r["error"])
    link = r["link"][0] if isinstance(r["link"], (list, tuple)) else r["link"]
    return {"clearance": float(np.asarray(r["clearance_mm"]).reshape(-1)[0]), "link": str(link), "z_disp": float(np.asarray(r["z_disp_mm"]).reshape(-1)[0]),
            "grasp": float(np.asarray(r["grasp_offset_mm"]).reshape(-1)[0]), "tilt": float(np.asarray(r["tilt_deg"]).reshape(-1)[0]), "last": r.get("last_reset")}


def held_position_mm(env):
    return np.asarray(env.debug("peg_pose")["pos"], dtype=np.float64).reshape(-1)[:3] * 1000.0


def main(argv=None):
    p = argparse.ArgumentParser(description="GearMesh: clearance of the hand at the seated pose, per seed (see the top of the file).")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--seeds", default="", help="comma-separated seeds (else --first-seed and --count)")
    p.add_argument("--first-seed", type=int, default=1000)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--margin", type=float, default=0.0, help="mm: also reset every seed with the correction on, at this margin (0 = measure only)")
    p.add_argument("--max-lowering", type=float, default=8.0, help="mm: the most the correction moves a gear (a start that needs more is left as it is)")
    args = p.parse_args(argv)
    env = SingleEnv(args.host, args.port, hold_steps=5, gripper_can_open=False)
    task = env.debug("task_geometry").get("task")
    if task != "gear_mesh":
        raise SystemExit(f"this probe is for GearMesh, the server runs {task}: sbatch jobs/job_demos.sh gear_clearance --task gear_mesh ...")
    seeds = seed_list(args)
    rows = []
    print(f"{'seed':>6} {'clearance':>10} {'closest link':<28} {'z_disp':>7} {'grasp':>7} {'tilt':>5}" + (f" | {'lowered':>8} {'after':>8} {'moved':>7}" if args.margin > 0 else ""), flush=True)
    for seed in seeds:
        env.debug("gear_clearance_set", margin_mm=0.0, max_mm=args.max_lowering)
        env.reset(seed)
        plain = read(env)
        plain_pos = held_position_mm(env)
        row = {"seed": seed, **plain}
        line = f"{seed:>6} {plain['clearance']:>+9.2f}  {plain['link']:<28} {plain['z_disp']:>7.2f} {plain['grasp']:>7.2f} {plain['tilt']:>5.2f}"
        if args.margin > 0:
            env.debug("gear_clearance_set", margin_mm=args.margin, max_mm=args.max_lowering)
            env.reset(seed)
            fixed = read(env)
            last = (fixed["last"] or [{}])[0]
            moved = float(np.linalg.norm(held_position_mm(env) - plain_pos))
            row.update(lowered=float(last.get("lowering_mm", 0.0)), after=fixed["clearance"], moved=moved, done=bool(last.get("done", False)), needed=float(last.get("needed_mm", 0.0)))
            line += f" | {row['lowered']:>8.2f} {row['after']:>+8.2f} {moved:>7.3f}" + ("" if row["done"] or row["needed"] <= 0 else "  CANNOT: needs %.2f mm" % row["needed"])
        rows.append(row)
        print(line, flush=True)
    c = np.array([r["clearance"] for r in rows])
    print(f"\n{len(rows)} seeds. clearance (mm) of the hand over the table at the seated pose: min {c.min():+.2f}, 5th percentile {np.percentile(c, 5):+.2f}, median {np.median(c):+.2f}, max {c.max():+.2f}")
    print(f"  negative (the start cannot be completed): {int((c < 0).sum())}   under 1 mm: {int((c < 1).sum())}   under 2 mm: {int((c < 2).sum())}")
    bad = [r for r in rows if r["clearance"] < 0]
    if bad:
        links = {}
        for r in bad:
            links[r["link"]] = links.get(r["link"], 0) + 1
        print("  negative seeds: " + ", ".join(f"{r['seed']} ({r['clearance']:+.2f})" for r in bad))
        print("  closest link of the negative seeds: " + ", ".join(f"{k} x{v}" for k, v in sorted(links.items(), key=lambda kv: -kv[1])))
    g = np.array([r["grasp"] for r in rows])
    print(f"  grasp (gear origin minus fingertip, z, mm): min {g.min():.2f}, median {np.median(g):.2f}, max {g.max():.2f}")
    if args.margin > 0:
        untouched = [r for r in rows if r["lowered"] == 0.0]
        print(f"  correction at {args.margin:g} mm: lowered {len(rows) - len(untouched)} seeds, mean {np.mean([r['lowered'] for r in rows if r['lowered'] > 0] or [0.0]):.2f} mm; "
              f"cannot fix {sum(1 for r in rows if r['needed'] > 0 and not r['done'])}; the start of the {len(untouched)} others moved by at most {max([r['moved'] for r in untouched] or [0.0]):.3f} mm (must be 0)")
        after = np.array([r["after"] for r in rows])
        print(f"  clearance after the correction: min {after.min():+.2f} mm; under the margin: {int((after < args.margin - 1e-6).sum())}")


if __name__ == "__main__":
    main()
