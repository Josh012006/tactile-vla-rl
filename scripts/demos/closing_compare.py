"""GearMesh: what `reset_grasp_hold` changes, from the series that closing_trace.py wrote (read only, numpy only, runs in seconds on a login node).

    python -m scripts.demos.closing_compare --npz reports/closing_trace_gear_mesh.npz --out reports/closing_compare_gear_mesh.json

closing_trace.py traced the closing of the fingers for the starts of the fixed evaluation with the hold OFF (0) and ON (99) and saved, per start, the series of the grasp (the gear's origin minus the fingertip,
z, mm), of the distance between the finger bodies and of the tilt of the gear. This tool compares the two on the SAME starts and answers what the hold does besides turning the invalid starts into valid ones:
  1. the starts the hold should not touch (the gear never rose above the ceiling, -16.5 mm) must end where they ended without it, to the last digit: how many do, and the largest difference;
  2. the starts that were valid without the hold but rose above the ceiling: how many, and by how much the hold lowers them (the distribution of the valid starts is changed for those);
  3. where the gears end: lowest and highest final grasp with and without, and how many sit lower than -30 mm (a gear that slipped down in the fingers; -45 mm was an escaped gear) or exactly at the ceiling;
  4. the tilt of the gear (largest over the closing, and at its end): with and without, for all starts and for the ones the hold acts on;
  5. the finger-body distance at the end (same measure as closing_trace.py: NOT an opening).
The "final" grasp is the last record of the closing (before the hold step that ends the reset: it can differ from the start the reset reports by up to 3.4 mm, measured 7 Dec. 2026); the reset's own report, when the
npz has it (`start_grasp_mm_hold<N>`, closing_trace.py of 7 Dec. 2026 or later), is compared as well. Nothing here says whether a task can be completed from a held start.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.envs.isaaclab.gear_lowering import MIN_HELD_MM

TOL_MM = 1e-4                       # two finals closer than this are "the same" (positions are float32 metres: the same physics gives exactly 0)
SLIPPED_MM = -30.0                  # a gear this far below the fingertip has slipped down in the fingers (valid starts are -45.8 ... -15; the escaped gear of seed 2062 was at -45)


def _stats(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "min": float(x.min()), "median": float(np.median(x)), "mean": float(x.mean()), "max": float(x.max())}


def compare(base: dict, hold: dict, ceiling_mm: float = 16.5, min_held_mm: float = MIN_HELD_MM, tol_mm: float = TOL_MM) -> dict:
    """base, hold: {"grasp_mm", "fingers_mm", "tilt_deg": (S, E) arrays} of the same E starts, the hold OFF and ON."""
    gb, gh = np.asarray(base["grasp_mm"], dtype=np.float64), np.asarray(hold["grasp_mm"], dtype=np.float64)
    if gb.shape[1] != gh.shape[1]:
        raise ValueError(f"the two series are not of the same starts: {gb.shape[1]} against {gh.shape[1]}")
    n = gb.shape[1]
    fb, fh = gb[-1], gh[-1]
    delta = fh - fb                                                        # > 0: the gear ends higher with the hold, < 0: lower
    above_base = gb.max(axis=0) > -ceiling_mm                              # the gear rose above the ceiling without the hold: the hold may act on it
    above_hold = gh.max(axis=0) > -ceiling_mm
    same = np.abs(delta) <= tol_mm
    valid_b, valid_h = fb <= -min_held_mm, fh <= -min_held_mm
    tb, th = np.asarray(base["tilt_deg"], dtype=np.float64), np.asarray(hold["tilt_deg"], dtype=np.float64)
    never = ~above_base
    acted = above_base
    out = {
        "n": int(n), "ceiling_mm": ceiling_mm, "min_held_mm": min_held_mm,
        "invalid_final": {"without_hold": int((~valid_b).sum()), "with_hold": int((~valid_h).sum())},
        "never_above_ceiling_without_hold": {"n": int(never.sum()), "ending_identically": int((never & same).sum()), "largest_difference_mm": float(np.abs(delta[never]).max()) if never.any() else 0.0},
        "above_ceiling_without_hold": {"n": int(acted.sum()), "of_them_invalid_without_hold": int((acted & ~valid_b).sum()), "of_them_valid_without_hold": int((acted & valid_b).sum()),
                                       "change_of_final_mm_with_hold": _stats(delta[acted]), "change_of_final_mm_valid_without_hold": _stats(delta[acted & valid_b]),
                                       "ending_higher_with_hold": int((acted & (delta > tol_mm)).sum())},
        "above_ceiling_with_hold_during_closing": int(above_hold.sum()),
        "final_grasp_mm": {"without_hold": _stats(fb), "with_hold": _stats(fh)},
        "slipped_below_30_mm": {"without_hold": int((fb < SLIPPED_MM).sum()), "with_hold": int((fh < SLIPPED_MM).sum())},
        "ending_at_the_ceiling_with_hold": int((np.abs(fh + ceiling_mm) <= 0.05).sum()),
        "tilt_deg": {"max_over_closing_without_hold": _stats(tb.max(axis=0)), "max_over_closing_with_hold": _stats(th.max(axis=0)),
                     "final_without_hold": _stats(tb[-1]), "final_with_hold": _stats(th[-1]),
                     "starts_with_tilt_over_5_deg": {"without_hold": int((tb.max(axis=0) > 5.0).sum()), "with_hold": int((th.max(axis=0) > 5.0).sum())},
                     "max_tilt_of_the_starts_the_hold_acts_on": {"without_hold": _stats(tb.max(axis=0)[acted]), "with_hold": _stats(th.max(axis=0)[acted])},
                     "max_tilt_of_the_starts_it_does_not": {"without_hold": _stats(tb.max(axis=0)[never]), "with_hold": _stats(th.max(axis=0)[never])}},
    }
    if "fingers_mm" in base and "fingers_mm" in hold:
        fgb, fgh = np.asarray(base["fingers_mm"], dtype=np.float64)[-1], np.asarray(hold["fingers_mm"], dtype=np.float64)[-1]
        out["finger_body_distance_final_mm"] = {"without_hold": _stats(fgb), "with_hold": _stats(fgh), "abs_difference": _stats(np.abs(fgh - fgb))}
    if "start_grasp_mm" in base and "start_grasp_mm" in hold:                # the reset's own report (after the hold step that ends the reset)
        rb, rh = np.asarray(base["start_grasp_mm"], dtype=np.float64), np.asarray(hold["start_grasp_mm"], dtype=np.float64)
        out["reset_report"] = {"invalid_without_hold": int((rb > -min_held_mm).sum()), "invalid_with_hold": int((rh > -min_held_mm).sum()), "change_mm_with_hold": _stats(rh - rb),
                               "starts_changed": int((np.abs(rh - rb) > tol_mm).sum()), "largest_report_minus_closing_end_mm": {"without_hold": float(np.abs(rb - fb).max()), "with_hold": float(np.abs(rh - fh).max())}}
    return out


def render(r: dict) -> str:
    L = []
    f = lambda d: f"min {d['min']:+.2f}  median {d['median']:+.2f}  max {d['max']:+.2f}" if d.get("n") else "(none)"
    L.append(f"{r['n']} starts, ceiling {r['ceiling_mm']:g} mm, valid = grasp at most -{r['min_held_mm']:g} mm (end of the closing)")
    L.append(f"invalid at the end of the closing: {r['invalid_final']['without_hold']} without the hold, {r['invalid_final']['with_hold']} with it")
    a = r["never_above_ceiling_without_hold"]
    L.append(f"1. starts whose gear never rose above the ceiling without the hold: {a['n']}; ending identically with it (|difference| <= {TOL_MM:g} mm): {a['ending_identically']}; largest difference {a['largest_difference_mm']:.6f} mm")
    b = r["above_ceiling_without_hold"]
    L.append(f"2. starts whose gear rose above the ceiling without the hold: {b['n']} ({b['of_them_invalid_without_hold']} invalid, {b['of_them_valid_without_hold']} valid without the hold)")
    L.append(f"   change of their final grasp with the hold (negative = lower): {f(b['change_of_final_mm_with_hold'])}; the valid ones alone: {f(b['change_of_final_mm_valid_without_hold'])}; ending HIGHER with the hold: {b['ending_higher_with_hold']}")
    L.append(f"   starts above the ceiling at some record of the closing WITH the hold: {r['above_ceiling_with_hold_during_closing']} (the hold writes before each physics step, so the step after the write can still push)")
    L.append(f"3. final grasp, mm: without the hold {f(r['final_grasp_mm']['without_hold'])}; with it {f(r['final_grasp_mm']['with_hold'])}")
    L.append(f"   slipped below -30 mm: {r['slipped_below_30_mm']['without_hold']} without, {r['slipped_below_30_mm']['with_hold']} with; ending at the ceiling (+-0.05 mm) with the hold: {r['ending_at_the_ceiling_with_hold']}")
    t = r["tilt_deg"]
    L.append(f"4. tilt of the gear, largest over the closing, deg: without {f(t['max_over_closing_without_hold'])}; with {f(t['max_over_closing_with_hold'])}; starts over 5 deg: {t['starts_with_tilt_over_5_deg']['without_hold']} without, {t['starts_with_tilt_over_5_deg']['with_hold']} with")
    L.append(f"   the starts the hold acts on: without {f(t['max_tilt_of_the_starts_the_hold_acts_on']['without_hold'])}; with {f(t['max_tilt_of_the_starts_the_hold_acts_on']['with_hold'])}")
    L.append(f"   the others: without {f(t['max_tilt_of_the_starts_it_does_not']['without_hold'])}; with {f(t['max_tilt_of_the_starts_it_does_not']['with_hold'])}; tilt at the end of the closing: without {f(t['final_without_hold'])}; with {f(t['final_with_hold'])}")
    if "finger_body_distance_final_mm" in r:
        d = r["finger_body_distance_final_mm"]
        L.append(f"5. finger-body distance at the end, mm (not an opening): without {f(d['without_hold'])}; with {f(d['with_hold'])}; |difference| median {d['abs_difference']['median']:.3f}, max {d['abs_difference']['max']:.3f}")
    if "reset_report" in r:
        q = r["reset_report"]
        L.append(f"reset's own report (after the hold step that ends the reset): invalid {q['invalid_without_hold']} without, {q['invalid_with_hold']} with; starts changed by the hold {q['starts_changed']}; change {f(q['change_mm_with_hold'])}")
    return "\n".join(L)


def load(npz, hold: int) -> dict:
    out = {"grasp_mm": npz[f"grasp_mm_hold{hold}"], "fingers_mm": npz[f"fingers_mm_hold{hold}"], "tilt_deg": npz[f"tilt_deg_hold{hold}"]}
    if f"start_grasp_mm_hold{hold}" in npz.files:
        out["start_grasp_mm"] = npz[f"start_grasp_mm_hold{hold}"]
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="What reset_grasp_hold changes, from the npz of closing_trace.py (see the top of the file).")
    p.add_argument("--npz", required=True, help="the .npz written by closing_trace.py --out")
    p.add_argument("--base", type=int, default=0, help="the value of reset_grasp_hold of the reference series (default 0 = FORGE's reset)")
    p.add_argument("--hold", type=int, default=99, help="the value of reset_grasp_hold to compare (default 99)")
    p.add_argument("--ceiling-mm", type=float, default=16.5, help="the ceiling of the hold, mm below the fingertip (default 16.5)")
    p.add_argument("--out", default="", help="write the result as JSON")
    args = p.parse_args(argv)
    npz = np.load(args.npz)
    for h in (args.base, args.hold):
        if f"grasp_mm_hold{h}" not in npz.files:
            raise SystemExit(f"{args.npz} has no series for reset_grasp_hold {h} (it has: {sorted(k for k in npz.files if k.startswith('grasp_mm_hold'))})")
    r = compare(load(npz, args.base), load(npz, args.hold), ceiling_mm=args.ceiling_mm)
    print(f"reset_grasp_hold {args.base} against {args.hold}, {args.npz}")
    print(render(r))
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"npz": args.npz, "base": args.base, "hold": args.hold, **r}, indent=1))
        print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
