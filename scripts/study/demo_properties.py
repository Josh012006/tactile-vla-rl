"""Level A of the study (section 6.2 of docs/studies/q1_demo_properties.md): properties of each demonstration set, from the .npz files only.

    python -m scripts.study.demo_properties --demos-root demos/isaaclab --out reports/study_q1/properties \
        --cells-csv reports/study_q1/stage1/cells.csv

No GPU, no server, no evaluation. For each task (peg_insert, gear_mesh, nut_thread) and each set (scripted, noisy, teleop) it computes the properties of
section 7 (definitions and constants: src/analysis/properties.py) and writes, in --out:

    table.md           one table per task: each property per set (mean over the demos [95 % bootstrap interval over the demos]), the eta squared
                       between the three sets, and the success rate of the set where the evaluations exist (--cells-csv); then the ranking by eta
                       squared, the number of independent dimensions, and the sign of the differences across the tasks
    per_demo.csv       one row per demonstration, every per-demonstration property
    sets.csv           one row per task, set and property: value, lower and upper bound
    ranking.csv        one row per task and property: eta squared, means of the three sets
    rank.csv           one row per task: effective rank of the properties
    noisy_split.csv    the noisy set cut in two (episodes with noise injected, file name ending in _noisy, and the others), next to scripted and teleop
    checks.csv         one row per task and set: files read, share of demos whose last recorded state satisfies the success test, force percentiles

Level A describes. It does not attribute success to a property: with three sets per task, a property is confounded with every other difference between the sets.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from src.analysis import properties as P

MODEL_ORDER = ("pi05", "pi0_fast")


def find_files(root, task, name, n_demos):
    folder = Path(root) / f"{P.TASKS[task]['folder']}_Robotiq_{name}"
    files = sorted(folder.glob("ep_*.npz"))
    return folder, files[:n_demos] if n_demos else files, len(files)


def fmt(v, digits=3):
    if v is None or not np.isfinite(v):
        return "-"
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.{digits}g}"


def cell(est):
    v, lo, hi = est
    if not np.isfinite(v):
        return "-"
    return f"{fmt(v)} [{fmt(lo)}, {fmt(hi)}]" if np.isfinite(lo) else fmt(v)


def read_success(path):
    """{(task, demos): {model: (mean_pct, n_runs)}} from the cells.csv of scripts/study/runs_table.py, complete configurations only."""
    out = {}
    if not path:
        return out
    if not Path(path).exists():
        print(f"[warn] --cells-csv {path} does not exist: no success rate in the tables. Find it with: find reports -name cells.csv")
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                n = int(float(r["n_runs"]))
                inc = int(float(r.get("n_runs_incomplete") or 0))
                if n == 0:
                    continue
                out.setdefault((r["task"], r["demos"]), {})[r["model"]] = (float(r["mean_pct"]), n, inc)
            except (KeyError, ValueError):
                continue
    if not out:
        print(f"[warn] --cells-csv {path} has no usable row (columns task, model, demos, n_runs, mean_pct, n_runs_incomplete): no success rate in the tables.")
    return out


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="Level A: properties of each demonstration set (3 tasks x scripted, noisy, teleop), from the .npz files.")
    p.add_argument("--demos-root", default="demos/isaaclab", help="Folder that holds Forge<Task>_Robotiq_<set>.")
    p.add_argument("--out", default="reports/study_q1/properties")
    p.add_argument("--tasks", nargs="+", default=list(P.TASKS), choices=list(P.TASKS))
    p.add_argument("--sets", nargs="+", default=list(P.SETS), choices=list(P.SETS))
    p.add_argument("--n-demos", type=int, default=50, help="First demonstrations (by file name) of each set; 0 = all.")
    p.add_argument("--n-boot", type=int, default=1000, help="Bootstrap samples over the demonstrations.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cells-csv", default=None, help="cells.csv of scripts/study/runs_table.py: adds the success rate of each set where the evaluations exist.")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    success = read_success(args.cells_csv)
    names = list(P.PER_DEMO)

    per_demo_rows, set_rows, check_rows, rank_rows, ranking_rows, split_rows = [], [], [], [], [], []
    rng_split = np.random.default_rng(args.seed + 1)                       # separate stream: the intervals of the main tables do not depend on the split
    md = [f"# Properties of the demonstration sets (level A)\n",
          f"{args.n_demos or 'all'} first demonstrations of each set; interval = 95 % bootstrap over the demonstrations ({args.n_boot} samples). "
          "The success rate is the mean of the runs of the configuration (primary outcome, checkpoints 2000 to 4000), shown only where the evaluations exist. "
          "A property that differs between sets is not thereby a cause of the success rate: the sets differ in every property at once.\n"]
    cross = {}                                                              # task -> {metric: (eta2, mean per set)}

    for task in args.tasks:
        est, tables, labels = {}, [], []
        split = None                                                        # the noisy set cut in two: episodes with noise injected (file name ends in _noisy) and the others
        for name in args.sets:
            folder, files, n_found = find_files(args.demos_root, task, name, args.n_demos)
            if not files:
                print(f"[skip] {task} / {name}: no ep_*.npz in {folder}")
                continue
            if args.n_demos and n_found < args.n_demos:
                print(f"[warn] {task} / {name}: {n_found} files, fewer than --n-demos {args.n_demos}")
            demos = []
            for f in files:
                try:
                    demos.append((f.name, P.load_demo(f)))
                except Exception as e:                                       # a file that cannot be read is reported, not hidden
                    print(f"[warn] {f}: {type(e).__name__}: {e}")
            if len(demos) < 3:
                print(f"[skip] {task} / {name}: fewer than 3 readable demos")
                continue
            arrays = [d for _, d in demos]
            arr = P.set_arrays(arrays, task)
            est[name] = P.bootstrap(arr, args.n_boot, rng)
            if name == "noisy":
                injected = np.array([Path(fname).stem.endswith("_noisy") for fname, _ in demos])
                print(f"[info] {task} / noisy: {int(injected.sum())} episodes with noise injected (file name ends in _noisy), {int((~injected).sum())} without")
                split = {"arr": arr, "injected": injected}
            tables.append(arr["table"])
            labels += [name] * len(demos)
            for (fname, _), row in zip(demos, arr["table"]):
                per_demo_rows.append([task, name, fname] + [f"{v:.6g}" for v in row])
            chk = [P.sanity(d, task) for d in arrays]
            force = np.concatenate([d["force"] for d in arrays])
            check_rows.append([task, name, len(demos), n_found, f"{np.mean([c['final_ok'] for c in chk]):.3f}",
                               f"{np.median([c['final_xy_n'] for c in chk]):.3g}", f"{np.median([c['final_h'] for c in chk]):.3g}",
                               f"{np.percentile(force, 50):.3g}", f"{np.percentile(force, 95):.3g}", f"{force.max():.3g}"])
            for metric, (v, lo, hi) in est[name].items():
                set_rows.append([task, name, metric, f"{v:.6g}", f"{lo:.6g}", f"{hi:.6g}"])
        if len(est) < 2:
            continue
        sets = [s for s in args.sets if s in est]
        table = np.vstack(tables)
        eta = {m: P.eta_squared(table[:, i], labels) for i, m in enumerate(names)}
        er = P.effective_rank(table, names)
        rank_rows.append([task, len(table), len(er["columns"]), er["n80"], er["n90"], f"{er['participation_ratio']:.3g}"])
        cross[task] = {m: (eta.get(m, np.nan), {s: est[s][m][0] for s in sets}) for m in P.ALL_METRICS}
        for m in P.ALL_METRICS:
            ranking_rows.append([task, m, P.ALL_METRICS[m][0], f"{cross[task][m][0]:.4g}"] + [f"{est[s][m][0]:.6g}" if s in est else "" for s in args.sets])

        md.append(f"\n## {task}\n")
        md.append("| Property | " + " | ".join(sets) + " | eta squared |")
        md.append("|---|" + "---|" * (len(sets) + 1))
        for group in P.ORDER:
            md.append(f"| **{group}** |" + " |" * (len(sets) + 1))
            for m, (g, label) in P.ALL_METRICS.items():
                if g != group:
                    continue
                e = eta.get(m, np.nan)
                md.append(f"| {label} | " + " | ".join(cell(est[s][m]) for s in sets) + f" | {fmt(e) if m in eta else 'n/a (set level)'} |")
        have = [s for s in sets if (task, s) in success]
        if success and not have:
            print(f"[warn] {task}: --cells-csv has no row for task '{task}' with demos in {sets}; rows found: {sorted(success)}")
        if have:
            md.append("| **SFT success rate (%)** |" + " |" * (len(sets) + 1))
            models = sorted({m for s in have for m in success[(task, s)]}, key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else 9, m))
            for model in models:
                cells_ = []
                for s in sets:
                    v = success.get((task, s), {}).get(model)
                    cells_.append("-" if v is None else f"{v[0]:.1f} ({v[1]} runs{', incomplete' if v[2] else ''})")
                md.append(f"| {model} | " + " | ".join(cells_) + " | |")
        if split is not None and "scripted" in est:
            inj = split["injected"]
            parts = {}
            for label, mask in (("noisy, without injection", ~inj), ("noisy, injected", inj)):
                if mask.sum() >= 3:
                    sub = {"table": split["arr"]["table"][mask], "bins": split["arr"]["bins"][mask]}
                    parts[f"{label} (n={int(mask.sum())})"] = P.bootstrap(sub, args.n_boot, rng_split)
            if len(parts) == 2:
                cols = {f"scripted (n={len(tables[sets.index('scripted')])})": est["scripted"], **parts}
                if "teleop" in est:
                    cols[f"teleop (n={len(tables[sets.index('teleop')])})"] = est["teleop"]
                md.append(f"\n### {task}: the noisy set cut in two\n")
                md.append("The median path and the DTW neighbours are those of the whole noisy set; everything else is computed on the episodes of the column only.\n")
                md.append("| Property | " + " | ".join(cols) + " |")
                md.append("|---|" + "---|" * len(cols))
                for group in P.ORDER:
                    md.append(f"| **{group}** |" + " |" * len(cols))
                    for m, (g, label) in P.ALL_METRICS.items():
                        if g == group:
                            md.append(f"| {label} | " + " | ".join(cell(e[m]) for e in cols.values()) + " |")
                for col, e in cols.items():
                    for m, (v, lo, hi) in e.items():
                        split_rows.append([task, col, m, f"{v:.6g}", f"{lo:.6g}", f"{hi:.6g}"])
            else:
                md.append(f"\n### {task}: the noisy set cut in two\n\nNot done: {int(inj.sum())} episodes with noise injected and {int((~inj).sum())} without, at least 3 are needed in each.")
        md.append(f"\nIndependent dimensions among the {len(er['columns'])} per-demonstration properties ({len(table)} demos): "
                  f"{er['n80']} components for 80 % of the variance, {er['n90']} for 90 %, participation ratio {er['participation_ratio']:.2f}"
                  f"{' (3 or fewer: report as a bundle)' if er['n80'] <= 3 else ''}.")
        ranked = sorted([(v, m) for m, v in eta.items() if np.isfinite(v)], reverse=True)
        md.append("\nRanking by eta squared (between-set variation / total variation of the demonstrations): " +
                  ", ".join(f"{m} {v:.2f}" for v, m in ranked[:10]) + ".")

    if len(cross) >= 2:
        md.append("\n## Across tasks\n")
        md.append("Eta squared per task, and the sign of the difference of the set means (+ = larger in the first set named).\n")
        tasks = list(cross)
        md.append("| Property | " + " | ".join(f"eta2 {t}" for t in tasks) + " | teleop - scripted | noisy - scripted | teleop - noisy |")
        md.append("|---|" + "---|" * (len(tasks) + 3))

        for m, (g, label) in P.ALL_METRICS.items():
            row = []
            for a, b in (("teleop", "scripted"), ("noisy", "scripted"), ("teleop", "noisy")):
                s = []
                for t in tasks:
                    means = cross[t][m][1]
                    if a in means and b in means and np.isfinite(means[a]) and np.isfinite(means[b]):
                        s.append("+" if means[a] > means[b] else "-" if means[a] < means[b] else "0")
                    else:
                        s.append("?")
                row.append("".join(s) + (" (same sign)" if len(set(s)) == 1 and "?" not in s and "0" not in s else ""))
            md.append(f"| {label} | " + " | ".join(fmt(cross[t][m][0], 2) for t in tasks) + " | " + " | ".join(row) + " |")
        md.append("\nThe signs follow the order of the tasks of the header.")

    if check_rows:
        md.append("\n## Checks on the files\n")
        md.append("| Task | Set | Demos read | Files found | Last state satisfies the success test | Median final xy (tol.) | Median final h | Force median / p95 / max (N) |")
        md.append("|---|---|---|---|---|---|---|---|")
        for r in check_rows:
            md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {float(r[4]) * 100:.0f} % | {r[5]} | {r[6]} | {r[7]} / {r[8]} / {r[9]} |")
        md.append("\nThe success test is xy <= 1 tolerance and h <= 1 (a task whose last recorded state mostly fails it has a wrong success height in `properties.TASKS`). "
                  "NutThread also requires the hand yaw, which the demonstrations do not record.")

    (out / "table.md").write_text("\n".join(md) + "\n")
    write_csv(out / "per_demo.csv", ["task", "set", "file"] + names, per_demo_rows)
    write_csv(out / "sets.csv", ["task", "set", "property", "value", "lo95", "hi95"], set_rows)
    write_csv(out / "ranking.csv", ["task", "property", "group", "eta_squared"] + ["mean_" + s for s in args.sets], ranking_rows)
    write_csv(out / "rank.csv", ["task", "n_demos", "n_properties", "n_components_80", "n_components_90", "participation_ratio"], rank_rows)
    write_csv(out / "noisy_split.csv", ["task", "column", "property", "value", "lo95", "hi95"], split_rows)
    write_csv(out / "checks.csv", ["task", "set", "n_read", "n_found", "share_final_ok", "median_final_xy_n", "median_final_h", "force_p50", "force_p95", "force_max"], check_rows)
    print("\n".join(md))
    print(f"\nfiles in {out}: table.md per_demo.csv sets.csv ranking.csv rank.csv noisy_split.csv checks.csv")
    if not per_demo_rows:
        sys.exit(f"no demonstration found under {args.demos_root}  (try: ls -d {args.demos_root}/Forge*_Robotiq_*)")


if __name__ == "__main__":
    main()
