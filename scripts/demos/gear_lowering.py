"""GearMesh: a gear held too high in the fingers. Where it sits per seed, what lowering it does, and whether a lowering stays.

    sbatch jobs/job_demos.sh gear_lowering --task gear_mesh --first-seed 1000 --count 100                      # measure only
    sbatch jobs/job_demos.sh gear_lowering --task gear_mesh --seeds 2011,2012,2013,2061 --trial                # does a gear written lower in the closed fingers stay there? (writes, diagnostic)
    sbatch jobs/job_demos.sh gear_lowering --task gear_mesh --seeds 2011,2012,2013,2061 --below 15            # the reset with the lowering on (reset_gear_lower_below_mm 15), stage 0
    sbatch jobs/job_demos.sh gear_lowering --task gear_mesh --seeds 2011,2012,2013,2061 --below 15 --stage 1  # ... at the end of the whole reset

`grasp` is the gear's origin minus the fingertip, z, in mm (negative: below the fingertip; FORGE places it at -16.5, the pads then move it). The 50 teleoperated demonstrations of seeds 2000-2063 have grasp <= -15.2,
13 of the 14 seeds skipped because the task would not go on have grasp >= -14.5 (docs/demos/demos.md): a gear held less than about 15 mm below the fingertip is too high.

Default: for every seed the real FORGE reset (the lowering OFF) and the grasp it gives, the tilt of the gear's axis; with --below B (mm) the same seed is reset a second time with the lowering on: a gear with
grasp > -B is moved straight down in the closed fingers to --target (16.5) mm below the fingertip, at most --max (20) mm. Printed: the grasp after the reset, how far the gear is from where the plain reset put it
(`moved`: 0.000 mm for every seed that was not lowered, the good starts are not touched) and the grasp error against the target. If `moved` is far from the lowering, or the grasp after is not the target, the lowering did
not stay: use --trial to see why.

--trial: for every seed that is too high (grasp > -B, B = --below, 15 by default) the gear is written lower by what is missing to --target, then the physics is stepped --steps times with nothing else changed, and the grasp is
printed after the write and after steps 1, 2, 4, ... : it STAYS at the written value, is PUSHED BACK to where it was (the contacts or the fingers return it), or ends elsewhere. That tells whether the write is overwritten
(it stays in the trial, but not in the reset: stage 1 or a later write is needed) or the contacts push the gear back (it does not stay in the trial either).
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
    r = env.debug("gear_grasp")
    if isinstance(r, dict) and "error" in r and len(r) == 1:
        raise SystemExit(r["error"])
    return {"grasp": float(np.asarray(r["grasp_offset_mm"]).reshape(-1)[0]), "tilt": float(np.asarray(r["tilt_deg"]).reshape(-1)[0]), "last": (r.get("last_reset") or [{}])[0]}


def held_position_mm(env):
    return np.asarray(env.debug("peg_pose")["pos"], dtype=np.float64).reshape(-1)[:3] * 1000.0


def run_trial(env, seeds, args):
    marks = [i for i in (1, 2, 4, 8, 16, 32, 64, 128) if i <= args.steps]
    print(f"{'seed':>6} {'grasp':>7} {'written':>8} " + " ".join(f"{'+' + str(i):>7}" for i in marks) + "  verdict", flush=True)
    for seed in seeds:
        env.debug("gear_lower_set", below_mm=0.0)
        env.reset(seed)
        g0 = read(env)["grasp"]
        if -g0 >= args.below:
            print(f"{seed:>6} {g0:>7.2f}  held low enough: skipped", flush=True)
            continue
        lowering = args.target + g0
        series = np.asarray(env.debug("gear_lower_trial", lowering_mm=lowering, steps=args.steps)["grasp_offset_mm"], dtype=np.float64).reshape(args.steps + 1, -1)[:, 0]
        written, final = g0 - lowering, series[-1]
        verdict = "STAYS" if abs(final - written) < 0.5 else ("PUSHED BACK" if abs(final - g0) < 0.5 else "ENDS ELSEWHERE")
        print(f"{seed:>6} {g0:>7.2f} {written:>8.2f} " + " ".join(f"{series[i]:>7.2f}" for i in marks) + f"  {verdict}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="GearMesh: a gear held too high in the fingers (see the top of the file).")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--seeds", default="", help="comma-separated seeds (else --first-seed and --count)")
    p.add_argument("--first-seed", type=int, default=1000)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--below", type=float, default=0.0, help="mm: also reset every seed with the lowering on (reset_gear_lower_below_mm); with --trial: which seeds are too high (15 when 0)")
    p.add_argument("--target", type=float, default=16.5, help="mm below the fingertip where a lowered gear ends")
    p.add_argument("--max", type=float, default=20.0, help="mm: the most a gear is lowered (a start that needs more is left as it is)")
    p.add_argument("--stage", type=int, default=0, choices=(0, 1), help="0 = lower at the end of the closing of the fingers, 1 = after the hold step that ends the reset")
    p.add_argument("--trial", action="store_true", help="diagnostic: write the gear lower and step the physics, see the top of the file")
    p.add_argument("--steps", type=int, default=32, help="with --trial: physics steps taken after the write")
    args = p.parse_args(argv)
    if args.trial and args.below <= 0:
        args.below = 15.0
    env = SingleEnv(args.host, args.port, hold_steps=5, gripper_can_open=False)
    task = env.debug("task_geometry").get("task")
    if task != "gear_mesh":
        raise SystemExit(f"this probe is for GearMesh, the server runs {task}: sbatch jobs/job_demos.sh gear_lowering --task gear_mesh ...")
    seeds = seed_list(args)
    if args.trial:
        return run_trial(env, seeds, args)
    rows = []
    print(f"{'seed':>6} {'grasp':>7} {'tilt':>5}" + (f" | {'lowered':>8} {'grasp after':>11} {'moved':>7}" if args.below > 0 else ""), flush=True)
    for seed in seeds:
        env.debug("gear_lower_set", below_mm=0.0, target_mm=args.target, max_mm=args.max, stage=args.stage)
        env.reset(seed)
        plain = read(env)
        plain_pos = held_position_mm(env)
        row = {"seed": seed, "grasp": plain["grasp"], "tilt": plain["tilt"]}
        line = f"{seed:>6} {plain['grasp']:>7.2f} {plain['tilt']:>5.2f}"
        if args.below > 0:
            env.debug("gear_lower_set", below_mm=args.below, target_mm=args.target, max_mm=args.max, stage=args.stage)
            env.reset(seed)
            fixed = read(env)
            last = fixed["last"]
            row.update(lowered=float(last.get("lowering_mm", 0.0)), after=fixed["grasp"], moved=float(np.linalg.norm(held_position_mm(env) - plain_pos)),
                       needed=float(last.get("needed_mm", 0.0)), done=bool(last.get("done", False)))
            line += f" | {row['lowered']:>8.2f} {row['after']:>11.2f} {row['moved']:>7.3f}" + ("" if row["done"] or row["needed"] <= 0 else "  CANNOT: needs %.2f mm" % row["needed"])
        rows.append(row)
        print(line, flush=True)
    g = np.array([r["grasp"] for r in rows])
    print(f"\n{len(rows)} seeds. grasp (gear origin minus fingertip, z, mm): min {g.min():.2f}, 5th percentile {np.percentile(g, 5):.2f}, median {np.median(g):.2f}, max {g.max():.2f}")
    for b in (14.6, 15.0, 15.2):
        print(f"  held less than {b:g} mm below the fingertip: {int((-g < b).sum())}")
    if args.below > 0:
        lowered = [r for r in rows if r["lowered"] > 0.0]
        untouched = [r for r in rows if r["needed"] <= 0.0]
        print(f"  lowering at {args.below:g} mm (target {args.target:g}, stage {args.stage}): lowered {len(lowered)} seeds, cannot do {sum(1 for r in rows if r['needed'] > 0 and not r['done'])}; "
              f"the start of the {len(untouched)} good ones moved by at most {max([r['moved'] for r in untouched] or [0.0]):.3f} mm (must be 0)")
        if lowered:
            err = np.array([r["after"] + args.target for r in lowered])
            print(f"  lowered seeds: grasp error against the target (after - (-target)): mean {err.mean():+.2f} mm, worst {np.abs(err).max():.2f} mm; "
                  f"{sum(1 for r in lowered if -r['after'] >= args.below)} of {len(lowered)} end at least {args.below:g} mm below the fingertip")


if __name__ == "__main__":
    main()
