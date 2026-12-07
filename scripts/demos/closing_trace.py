"""GearMesh: what the gear does while the fingers close at the reset, for the starts of the FIXED evaluation, with and without the hold of `reset_grasp_hold`.

    sbatch jobs/job_demos.sh closing_trace --task gear_mesh --seed 42 --n-episodes 500 --envs-per-server 100 --holds 0,99 --out reports/closing_trace_gear_mesh

74 of the 500 starts of the fixed evaluation have the gear held less than 15 mm below the fingertip (docs/demos/demos.md; scripts/demos/eval_starts.py). FORGE writes the gear into the hand at
z = -16.5 mm (its own placement: medium_gear_base_offset z + height / 2 * 1.1) minus a noise of 0 to 3 mm, opens nothing, and closes the fingers for 0.25 s with gravity off; nothing checks the
height afterwards. So a start that ends above -15 mm was pushed up by at least 1.5 mm WHILE the fingers closed. This tool says when, by how much, and what the fingers did meanwhile.

It plays no episode. For each value N of --holds it sets `reset_grasp_hold` (debug op `grasp_hold`: 0 = FORGE's reset as it was, N > 0 = for the first N iterations of the closing a gear that has risen
above `--hold-mm` (16.5) below the fingertip is put back down to it, ForgeEnvJointPosPi05._hold_gear_ceiling; 99 = the whole closing), and for each round of the evaluation (the same `reset(seed, round)` as
eval_starts.py: K = --envs-per-server environments, same master --seed) it traces the reset (`trace_next_reset` / `reset_trace`: the PhysX state after EVERY physics step) and reads from the LAST pass of the
reset (the one that counts), from the record after the gear was written into the hand to the end:
  grasp     the gear's origin minus the fingertip, z, mm (negative = below), after each physics step
  fingers   the distance between the origins of the two finger bodies, mm
  tilt      the angle between the gear's axis and the fixed gear's axis, deg
  rel       the gear's origin minus the fingertip's, in the FINGERTIP's own frame (x, y, z, mm): x along the pad's width, y across the closing of the fingers; lateral = hypot(x, y)
  finger_y  the y of the left and the right finger body in the same frame (mm): one finger moving alone, or both, shows who pushes the gear
Escapes (7 Dec. 2026, 7-9 of 500 starts end more than 30 mm below the fingertip or with the fingers closed on nothing): `escapes()` says, for these and for all the others, where the gear sat
sideways at the first record and at its largest, and what the fingers did; the first record tells whether the gear was written off-centre (placement), the rest whether it was pushed out.
Printed per value of N: how many starts end invalid (the final grasp, from the trace, against 15 mm); whether the gear already sat outside FORGE's placement (-19.5 ... -16.5 mm) after the first
physics step (it then moved in that step: contact at the first step, i.e. the gear was written into the pads); for the invalid starts, the physics step at which the gear first went above -15 mm and how
much it rose, next to the same numbers for the valid ones; and a check that the final grasp of the trace is the one the reset reports (`start`). `--out` writes <out>.npz (the series) and <out>.json (the summary).
Use the same GPU model as the evaluation (L40S) and the same --seed / --n-episodes / --envs-per-server (the starts depend on them, docs/envs/isaaclab_env.md N2). `--expect` = the JSON of eval_starts.py:
with N = 0 the grasp of every start must be the one it measured (the trace is read only).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.envs.client import VectorEnvClient
from src.envs.isaaclab.gear_lowering import MIN_HELD_MM, held_ok

FINGERTIP, LEFT, RIGHT = "panda_fingertip_centered", "panda_leftfinger", "panda_rightfinger"
PLACED_MM = (-19.5, -16.5)        # FORGE's placement: z = -16.5 mm, noise 0 ... -3 mm (factory_tasks_cfg.py GearMesh held_asset_pos_noise [0.003, 0, 0.003], z forced to [-1, 0])
TRACE_KEYS = ["link_pose", "held_pose", "fixed_pose"]
ESCAPE_MM = -30.0                 # a gear this far below the fingertip at the end of the closing has slipped down (valid starts are -45.8 ... -15 by the criterion: it has no lower bound)
CLOSED_ON_NOTHING_MM = 40.0       # fingers this close at the end: the pads met without the gear between them (escaped starts: 20.4 mm; a held gear: about 62-66 mm)
IN_HAND_MM = 80.0                 # a gear farther than this from the fingertip (median of the environments) is not in the hand yet


def axis_z(q):
    """z axis of quaternions (..., 4) in PhysX order x y z w: (..., 3)."""
    x, y, z, w = (np.asarray(q, dtype=np.float64)[..., i] for i in range(4))
    return np.stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1)


def to_frame(q, v):
    """Vectors v (..., 3) written in the frame of quaternions q (..., 4) (PhysX order x y z w): R(q)^T v."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u, w = -q[..., :3], q[..., 3:4]                                              # the inverse rotation: the conjugate quaternion
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def last_pass(phases):
    """Indices of the records of the last pass of the reset (labels 'pass N: method')."""
    n = max(int(p.split(":")[0].split()[1]) for p in phases if p.startswith("pass "))
    return [i for i, p in enumerate(phases) if p.startswith(f"pass {n}:")]


def analyze(trace: dict) -> dict:
    """The closing of the fingers in the last pass of a reset trace (`reset_trace` of a server with K environments, bodies FINGERTIP / LEFT / RIGHT at least).
    Returns {grasp_mm, fingers_mm, tilt_deg: (S, K) float64, rel_mm: (S, K, 3), finger_y_mm: (S, K, 2), first: index in the pass of the first record after the gear was written into the hand}. S records, the first one the state after
    the first physics step with the gear in the hand. The write is the record after the last one in which the gear's median distance to the fingertip is IN_HAND_MM or more (before it the gear is at its default pose)."""
    names = list(trace["body_names"])
    for b in (FINGERTIP, LEFT, RIGHT):
        if b not in names:
            raise ValueError(f"the trace has no body {b!r} (bodies: {names})")
    idx = np.asarray(last_pass(list(trace["phases"])))
    link = np.asarray(trace["link_pose"], dtype=np.float64)[idx]               # (T, K, B, 7)
    held = np.asarray(trace["held_pose"], dtype=np.float64)[idx]               # (T, K, 7)
    fixed = np.asarray(trace["fixed_pose"], dtype=np.float64)[idx]
    tip = link[:, :, names.index(FINGERTIP), :3]
    grasp_all = (held[..., 2] - tip[..., 2]) * 1e3
    far = np.median(np.linalg.norm(held[..., :3] - tip, axis=-1), axis=1) * 1e3          # (T,) median over the environments of the distance gear - fingertip, mm
    outside = np.flatnonzero(far >= IN_HAND_MM)
    if len(outside) == 0 or outside[-1] + 1 >= len(far):
        raise ValueError(f"cannot find where the gear is written into the hand: its median distance to the fingertip is {far.min():.0f} ... {far.max():.0f} mm, last record {far[-1]:.0f} mm "
                         f"(it must be {IN_HAND_MM:g} mm or more before the write and less after)")
    first = int(outside[-1]) + 1                                                          # the record after the last one with the gear away from the hand
    a, b = axis_z(held[..., 3:7]), axis_z(fixed[..., 3:7])
    tilt = np.rad2deg(np.arccos(np.clip((a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)), -1.0, 1.0)))
    d = np.linalg.norm(link[:, :, names.index(LEFT), :3] - link[:, :, names.index(RIGHT), :3], axis=-1) * 1e3
    q_tip = link[:, :, names.index(FINGERTIP), 3:7]
    rel = to_frame(q_tip, held[..., :3] - tip) * 1e3                                               # (T, K, 3) the gear in the fingertip's frame, mm
    fy = np.stack([to_frame(q_tip, link[:, :, names.index(b), :3] - tip)[..., 1] for b in (LEFT, RIGHT)], axis=-1) * 1e3     # (T, K, 2) left, right finger body
    return {"grasp_mm": grasp_all[first:], "fingers_mm": d[first:], "tilt_deg": tilt[first:], "rel_mm": rel[first:], "finger_y_mm": fy[first:], "first": first}


def per_env(grasp, min_held_mm: float = MIN_HELD_MM) -> dict:
    """What the series of each environment says. grasp (S, K) mm. above = the gear is above -min_held_mm at the record."""
    grasp = np.asarray(grasp, dtype=np.float64)
    above = grasp > -min_held_mm
    ever = above.any(axis=0)
    cross = np.where(ever, above.argmax(axis=0), -1)                           # first record above the limit, -1 = never
    return {"first_mm": grasp[0], "final_mm": grasp[-1], "max_mm": grasp.max(axis=0), "rise_mm": grasp.max(axis=0) - grasp[0], "cross_step": cross,
            "invalid_final": grasp[-1] > -min_held_mm, "placed_ok": (grasp[0] >= PLACED_MM[0] - 0.5) & (grasp[0] <= PLACED_MM[1] + 0.5)}


def _med(x):
    return float(np.median(x)) if len(x) else float("nan")


def summarize(grasp, fingers, label: str = "") -> dict:
    """Summary of one value of --holds from the series of all rounds: grasp, fingers (S, E) with E = all environments of all rounds."""
    p = per_env(grasp)
    bad, good = p["invalid_final"], ~p["invalid_final"]
    crossed = bad & (p["cross_step"] >= 0)
    return {"label": label, "n": int(len(bad)), "n_invalid_final": int(bad.sum()), "n_ever_above_limit": int((p["cross_step"] >= 0).sum()),
            "n_outside_placement_at_first_step": int((~p["placed_ok"]).sum()), "n_outside_placement_at_first_step_among_invalid": int((~p["placed_ok"] & bad).sum()),
            "invalid": {"median_first_mm": _med(p["first_mm"][bad]), "median_final_mm": _med(p["final_mm"][bad]), "median_rise_mm": _med(p["rise_mm"][bad]),
                        "median_cross_step": _med(p["cross_step"][crossed]), "median_finger_first_mm": _med(fingers[0][bad]), "median_finger_final_mm": _med(fingers[-1][bad])},
            "valid": {"median_first_mm": _med(p["first_mm"][good]), "median_final_mm": _med(p["final_mm"][good]), "median_rise_mm": _med(p["rise_mm"][good]),
                      "max_rise_mm": float(p["rise_mm"][good].max()) if good.any() else float("nan"), "median_finger_first_mm": _med(fingers[0][good]), "median_finger_final_mm": _med(fingers[-1][good])},
            "steps": int(len(grasp))}


def escapes(grasp, fingers, rel, finger_y, esc_mm: float = ESCAPE_MM, closed_mm: float = CLOSED_ON_NOTHING_MM) -> dict:
    """The starts that end escaped (final grasp below esc_mm, or the fingers closed on nothing: final finger-body distance below closed_mm) against all the others.
    grasp, fingers (S, E); rel (S, E, 3) the gear in the fingertip's frame; finger_y (S, E, 2) left and right finger body, mm.
    Per escaped start: the lateral offset (hypot of rel x, y) at the first record, its largest value, the record at which the grasp first went below esc_mm (-1 = never), the lateral offset
    there, and the y of the two fingers at the first and the last record."""
    grasp, fingers = np.asarray(grasp, dtype=np.float64), np.asarray(fingers, dtype=np.float64)
    rel, fy = np.asarray(rel, dtype=np.float64), np.asarray(finger_y, dtype=np.float64)
    lat = np.hypot(rel[..., 0], rel[..., 1])                                                   # (S, E)
    esc = (grasp[-1] < esc_mm) | (fingers[-1] < closed_mm)
    below = grasp < esc_mm
    when = np.where(below.any(axis=0), below.argmax(axis=0), -1)
    rows = []
    for e in np.flatnonzero(esc):
        w = int(when[e])
        rows.append({"col": int(e), "grasp_first": float(grasp[0, e]), "grasp_final": float(grasp[-1, e]), "fingers_final": float(fingers[-1, e]),
                     "lat_first": float(lat[0, e]), "lat_max": float(lat[:, e].max()), "lat_final": float(lat[-1, e]), "below_at": w,
                     "lat_at_below": float(lat[w, e]) if w >= 0 else float("nan"),
                     "rel_first": rel[0, e].tolist(), "rel_final": rel[-1, e].tolist(), "finger_y_first": fy[0, e].tolist(), "finger_y_final": fy[-1, e].tolist()})

    def group(m):
        if not m.any():
            return {"n": 0}
        return {"n": int(m.sum()), "lat_first_median": _med(lat[0][m]), "lat_first_max": float(lat[0][m].max()), "lat_max_median": _med(lat.max(axis=0)[m]), "lat_max_max": float(lat.max(axis=0)[m].max()),
                "abs_x_first_median": _med(np.abs(rel[0, :, 0])[m]), "abs_y_first_median": _med(np.abs(rel[0, :, 1])[m]),
                "finger_y_final_median": [_med(fy[-1, :, 0][m]), _med(fy[-1, :, 1][m])]}
    return {"n_escaped": int(esc.sum()), "criterion": f"final grasp < {esc_mm:g} mm or final finger distance < {closed_mm:g} mm", "escaped": group(esc), "others": group(~esc), "rows": rows,
            "n_fingers_final_below_60": int((fingers[-1] < 60.0).sum()), "fingers_final_percentiles": [float(x) for x in np.percentile(fingers[-1], [0, 1, 5, 50, 95, 100])]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="What the gear does while the fingers close at the reset, with and without the hold (see the top of the file).")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--seed", type=int, default=42, help="the evaluation's master seed (default 42)")
    p.add_argument("--n-episodes", type=int, default=500, help="the evaluation's number of episodes: ceil(n / K) rounds are traced")
    p.add_argument("--envs-per-server", type=int, default=100, metavar="K", help="the evaluation's K; the server of this job runs as many environments")
    p.add_argument("--holds", default="0,99", help="values of reset_grasp_hold to compare (0 = FORGE's reset, 99 = the whole closing); the first one should be 0")
    p.add_argument("--hold-mm", type=float, default=None, help="the ceiling of the hold, mm below the fingertip (default: the server's, 16.5)")
    p.add_argument("--rounds", type=int, default=0, help="trace only this many rounds (0 = all of the evaluation's); for a quick look")
    p.add_argument("--expect", default="", help="JSON written by eval_starts.py: with hold 0 the grasp of every start must be its start_grasp_mm")
    p.add_argument("--show", type=int, default=10, help="how many invalid starts to print in detail, per value of --holds")
    p.add_argument("--watch", default="", help="comma-separated episodes to print in detail whatever they do (the escaped starts of a hold are always printed)")
    p.add_argument("--series", action="store_true", help="print the grasp after every physics step for the starts shown")
    p.add_argument("--out", default="", help="write <out>.npz (the series) and <out>.json (the summary)")
    args = p.parse_args(argv)

    env = VectorEnvClient([(args.host, args.port)])
    k = env.num_envs
    if k != args.envs_per_server:
        raise SystemExit(f"the server runs {k} environments, --envs-per-server is {args.envs_per_server}: the starts of the evaluation are those of a server with {args.envs_per_server}")
    holds = [int(h) for h in args.holds.split(",") if h.strip()]
    rounds = math.ceil(args.n_episodes / k)
    if args.rounds > 0:
        rounds = min(rounds, args.rounds)
    expect = None
    if args.expect:
        expect = np.asarray(json.loads(Path(args.expect).read_text())["start_grasp_mm"], dtype=np.float64)
    bodies = [FINGERTIP, LEFT, RIGHT]
    store, summaries = {}, {}
    for hold in holds:
        info = env.debug("grasp_hold", steps=hold, **({} if args.hold_mm is None else {"mm": args.hold_mm}))[0]
        print(f"\n=== reset_grasp_hold {info['steps']} (ceiling {info['mm']:g} mm below the fingertip){'  = FORGE as it was' if hold == 0 else ''} ===", flush=True)
        series, fingers, tilts, rels, fys, reported, ids = [], [], [], [], [], [], []
        for rnd in range(rounds):
            env.debug("trace_next_reset")
            res = env.reset(seed=args.seed, round=rnd)
            trace = env.debug("reset_trace", keys=TRACE_KEYS, bodies=bodies)[0]
            if isinstance(trace, dict) and "error" in trace:
                raise SystemExit(trace["error"])
            a = analyze(trace)
            series.append(a["grasp_mm"]); fingers.append(a["fingers_mm"]); tilts.append(a["tilt_deg"]); rels.append(a["rel_mm"]); fys.append(a["finger_y_mm"])
            if res.start is not None:
                reported.append(np.asarray(res.start["start_grasp_mm"], dtype=np.float64))
            ids.append(np.arange(rnd * k, (rnd + 1) * k))
            print(f"  round {rnd}: {a['grasp_mm'].shape[0]} records of the closing, first at index {a['first']} of the last pass", flush=True)
        n_steps = min(s.shape[0] for s in series)                                  # the passes of all rounds have the same length; be safe
        grasp = np.concatenate([s[-n_steps:] for s in series], axis=1)             # (S, rounds * K)
        fing = np.concatenate([s[-n_steps:] for s in fingers], axis=1)
        tilt = np.concatenate([s[-n_steps:] for s in tilts], axis=1)
        ep = np.concatenate(ids)
        rel = np.concatenate([s[-n_steps:] for s in rels], axis=1)                 # (S, rounds * K, 3)
        fy = np.concatenate([s[-n_steps:] for s in fys], axis=1)                   # (S, rounds * K, 2)
        summ = summarize(grasp, fing, label=f"hold {hold}")
        summaries[hold] = summ
        store.update({f"grasp_mm_hold{hold}": grasp, f"fingers_mm_hold{hold}": fing, f"tilt_deg_hold{hold}": tilt, f"rel_mm_hold{hold}": rel, f"finger_y_mm_hold{hold}": fy})
        if reported:
            store[f"start_grasp_mm_hold{hold}"] = np.concatenate(reported)           # the reset's own report: the grasp after the hold step that ends the reset
        pe = per_env(grasp)
        print(f"  starts ending invalid (final grasp above -{MIN_HELD_MM:g} mm): {summ['n_invalid_final']} of {summ['n']}   |   ever above it during the closing: {summ['n_ever_above_limit']}   |   {summ['steps']} records per start")
        print(f"  outside FORGE's placement ({PLACED_MM[0]:g} ... {PLACED_MM[1]:g} mm, +-0.5) after the FIRST physics step: {summ['n_outside_placement_at_first_step']} (of them invalid at the end: {summ['n_outside_placement_at_first_step_among_invalid']})")
        for name in ("invalid", "valid"):
            d = summ[name]
            print(f"  {name:8s}: grasp first {d['median_first_mm']:+7.2f} -> final {d['median_final_mm']:+7.2f} mm (median); rise {d['median_rise_mm']:5.2f} mm"
                  + (f", first above the limit at record {d['median_cross_step']:.0f}" if name == "invalid" else f", at most {d['max_rise_mm']:.2f}")
                  + f"; fingers {d['median_finger_first_mm']:.1f} -> {d['median_finger_final_mm']:.1f} mm")
        if reported:
            rep = np.concatenate(reported)
            print(f"  the trace's final grasp against the reset's own report (`start`): largest difference {np.abs(rep - grasp[-1]).max():.3f} mm; invalid by the report: {int((rep > -MIN_HELD_MM).sum())}")
        if hold == 0 and expect is not None:                                       # eval_starts.py reads the grasp AFTER the reset (`start`), not at the end of the closing: compare with the report
            if not reported:
                print("  --expect: this server does not report its starts (`start`), nothing to compare")
            else:
                m = min(len(expect), len(ep))
                diff = np.abs(expect[ep[:m]] - rep[:m])
                print(f"  against eval_starts.py (the reset's own report): largest difference {diff.max():.4f} mm over {m} starts" + ("  -> the same starts" if diff.max() < 1e-2 else "  -> NOT the same starts (other K, seed, GPU or settings?)"))
        bad = ep[pe["invalid_final"]]
        for e in bad[:args.show]:
            col = int(np.flatnonzero(ep == e)[0])
            print(f"    episode {e:>4} (env {e % k:>3}): grasp {grasp[0, col]:+7.2f} -> max {grasp[:, col].max():+7.2f} -> final {grasp[-1, col]:+7.2f} mm; fingers {fing[0, col]:.1f} -> {fing[-1, col]:.1f} mm; tilt max {tilt[:, col].max():.1f} deg")
            if args.series:
                print("      " + " ".join(f"{g:+.1f}" for g in grasp[:, col]))
        esc = escapes(grasp, fing, rel, fy)
        print(f"  invalid by the FULL criterion of the reset's report (gear_lowering.held_ok: height and finger distance, from the last record): {int((~held_ok(grasp[-1], fing[-1])).sum())} of {len(ep)}")
        summ["n_invalid_full_criterion"] = int((~held_ok(grasp[-1], fing[-1])).sum())
        summ["escapes"] = {k: v for k, v in esc.items() if k != "rows"}
        print(f"  ESCAPES ({esc['criterion']}): {esc['n_escaped']} of {len(ep)};  final finger distance percentiles 0/1/5/50/95/100: " + " / ".join(f"{x:.1f}" for x in esc["fingers_final_percentiles"]) + f";  below 60 mm: {esc['n_fingers_final_below_60']}")
        for name in ("escaped", "others"):
            g = esc[name]
            if g["n"]:
                print(f"    {name:8s} n={g['n']:>3}: lateral first record median {g['lat_first_median']:.2f} max {g['lat_first_max']:.2f} mm; largest lateral median {g['lat_max_median']:.2f} max {g['lat_max_max']:.2f} mm; |x| first {g['abs_x_first_median']:.2f}, |y| first {g['abs_y_first_median']:.2f} mm; finger y at the end (left, right) {g['finger_y_final_median'][0]:+.1f}, {g['finger_y_final_median'][1]:+.1f} mm")
        watch = {int(x) for x in args.watch.split(",") if x.strip()}
        shown = sorted({int(ep[r["col"]]) for r in esc["rows"]} | watch)
        for e in shown:
            col = int(np.flatnonzero(ep == e)[0])
            r = next((r for r in esc["rows"] if r["col"] == col), None)
            lat_c = np.hypot(rel[:, col, 0], rel[:, col, 1])
            print(f"    escape check, episode {e:>4} (env {e % k:>3}){'' if r else '  [not escaped by the criterion]'}: grasp {grasp[0, col]:+7.2f} -> {grasp[-1, col]:+7.2f} mm; fingers {fing[0, col]:.1f} -> {fing[-1, col]:.1f} mm; "
                  f"lateral {lat_c[0]:.2f} -> max {lat_c.max():.2f} (record {int(lat_c.argmax())}) -> {lat_c[-1]:.2f} mm; rel x,y first ({rel[0, col, 0]:+.2f}, {rel[0, col, 1]:+.2f}) final ({rel[-1, col, 0]:+.2f}, {rel[-1, col, 1]:+.2f}) mm; "
                  f"finger y first ({fy[0, col, 0]:+.1f}, {fy[0, col, 1]:+.1f}) final ({fy[-1, col, 0]:+.1f}, {fy[-1, col, 1]:+.1f}); grasp below {ESCAPE_MM:g} at record {r['below_at'] if r else '-'}")
            if args.series:
                print("      grasp   " + " ".join(f"{g:+.1f}" for g in grasp[:, col]))
                print("      lateral " + " ".join(f"{g:.1f}" for g in lat_c))
                print("      fingers " + " ".join(f"{g:.1f}" for g in fing[:, col]))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out.with_suffix(".npz"), episode=np.arange(rounds * k), **store)
        out.with_suffix(".json").write_text(json.dumps({"master_seed": args.seed, "n_episodes": args.n_episodes, "envs_per_server": k, "rounds": rounds, "holds": holds, "summaries": {str(h): v for h, v in summaries.items()}}, indent=1))
        print(f"\nwritten: {out.with_suffix('.npz')} and {out.with_suffix('.json')}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
