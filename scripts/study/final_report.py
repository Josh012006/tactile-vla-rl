"""Final report of the SFT evaluations of every task: the baselines (no touch), the touch runs with the MLP and the CNN encoder (E1, E2, E3) and the extracted touch features (E7). READ-ONLY, CPU, numpy only.

    python -m scripts.study.final_report --out reports/final
    python -m scripts.study.final_report --out reports/final --mail-to me@mila.quebec          # also sends the report (sections 0 to 2) by mail, when a mailer exists on the node

What it reads. The run folders `<runs-root>/<task>/<task>_<model>_lora_<demos>_seed<N>` (seeds --seeds, default 42 43 44) and, in each, the first of the --eval-subdir folders (default
`eval_500_traj`, then `eval_500`) that holds complete results (`results/<step>.json` with at least --n-episodes episodes; more are cut to the first n). Only the checkpoints of the grid of the touch
study are used: a multiple of --every (400) up to --last (4000); and step 0 (the initial state). The step 0 of a touch run is the one of its no-touch run (the touch output layer starts at zero), so the report FIRST copies it there with
scripts/study/copy_step0.py: the only thing it writes besides its own files; a destination that already has a step 0 is never touched; --no-copy-step0 turns it off.

The variant of a run comes from the end of its demos type:  <demos>  no touch;  <demos>_taxels_force / _taxels / _force  E1 / E2 / E3 with the MLP encoder;  <demos>_cnn_<touch>  with the CNN
encoder;  <demos>_features  E7, the extracted touch features (docs/touch/features.md).

What a number is. The primary outcome of a run is the mean success rate (%) of its checkpoints of the window --window (2000 4000: 6 checkpoints on the grid of 400); a run that lacks one of them has no
primary outcome and is counted as incomplete. A cell (task, model, demos type, variant) shows the mean of its complete runs +- the SD between runs (n runs). A difference between two variants is
taken seed by seed (same seed, same task, model and demos type) and shown as mean +- SE of the n paired differences, in points of success rate.

What it writes in --out: report.md (everything), runs.csv (one row per run: variant, results done, primary outcome, rate at --last) and checkpoints.csv (one row per run and checkpoint,
step 0 included: successes, episodes, success rate: what every curve is made from). It prints and mails sections 0 to 2 and 4; section 4 holds the successes of every run at every step, enough to draw any curve.
"""
from __future__ import annotations

import argparse
import csv
import math
import shutil
import smtplib
import subprocess
import sys
import time
from email.message import EmailMessage
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.study import copy_step0 as C0  # noqa: E402
from src.analysis import results as R  # noqa: E402

TASKS = ("peg_insert", "gear_mesh", "nut_thread", "whiteboard_wipe")
# the longest suffix first: `_cnn_taxels_force` before `_taxels_force`, which comes before `_force`
SUFFIXES = (("_cnn_taxels_force", "E1 CNN"), ("_cnn_taxels", "E2 CNN"), ("_cnn_force", "E3 CNN"), ("_taxels_force", "E1 MLP"), ("_taxels", "E2 MLP"), ("_force", "E3 MLP"),
            ("_features", "E7 features"))
BASE = "no touch"
VARIANT_ORDER = (BASE, "E1 MLP", "E1 CNN", "E2 MLP", "E2 CNN", "E3 MLP", "E3 CNN", "E7 features")
REFERENCES = (BASE, "E1 MLP", "E1 CNN")             # what E7 is compared with in section 2
E7 = "E7 features"
DEMOS_ORDER = ("teleop", "scripted", "noisy")


def split_demos(demos: str) -> Tuple[str, str]:
    """`noisy_cnn_taxels_force` -> (`noisy`, `E1 CNN`); `teleop` -> (`teleop`, `no touch`); an unknown suffix stays in the demos type."""
    for suffix, variant in SUFFIXES:
        if demos.endswith(suffix):
            return demos[:-len(suffix)], variant
    return demos, BASE


def grid(window: Tuple[int, int], every: int) -> List[int]:
    return [s for s in range(every, window[1] + 1, every) if window[0] <= s <= window[1]]


def load_run(run: R.Run, subdirs: Sequence[str], n_episodes: int, every: int, last: int) -> Dict[int, Tuple[int, int]]:
    """step -> (successes, episodes) of the first folder of `subdirs` that holds complete results, on the grid of `every` up to `last`, step 0 included."""
    for sub in subdirs:
        results, _ = R.load_checkpoints(run.path, sub, n_episodes)
        if results:
            return {s: (int(v.sum()), int(len(v))) for s, v in results.items() if 0 <= s <= last and s % every == 0}
    return {}


def collect(runs_root: Path, tasks: Sequence[str], seeds: Sequence[int], subdirs: Sequence[str], n_episodes: int, every: int, last: int, window: Tuple[int, int]) -> List[dict]:
    need = grid(window, every)
    rows = []
    for task in tasks:
        runs, _ = R.find_runs(runs_root / task, ["*_seed*"], seeds)
        for run in runs:
            base, variant = split_demos(run.demos)
            done = load_run(run, subdirs, n_episodes, every, last)
            rates = {s: 100.0 * k / n for s, (k, n) in done.items()}
            complete = bool(need) and all(s in rates for s in need)
            rows.append({"run": run.name, "task": run.task, "model": run.model, "demos": base, "variant": variant, "seed": run.seed, "n_done": len(done),
                         "rates": rates, "counts": done, "complete": complete, "primary": float(np.mean([rates[s] for s in need])) if complete else None, "final": rates.get(last)})
    return rows


def mean_sd(values: Sequence[float]) -> Tuple[Optional[float], Optional[float], int]:
    v = np.array(values, dtype=float)
    return (float(v.mean()) if len(v) else None, float(v.std(ddof=1)) if len(v) > 1 else None, len(v))


def fmt(values: Sequence[float]) -> str:
    m, sd, n = mean_sd(values)
    if m is None:
        return "n/a"
    return f"{m:.1f} +- {'n/a' if sd is None else f'{sd:.1f}'} ({n})"


def table(header: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines) + "\n"


def model_label(m: str) -> str:
    return R.MODEL_LABEL.get(m, m)


def order_demos(ds) -> List[str]:
    return sorted(ds, key=lambda d: (DEMOS_ORDER.index(d) if d in DEMOS_ORDER else len(DEMOS_ORDER), d))


def paired(rows: Sequence[dict], task: str, model: str, demos: str, a: str, b: str) -> List[float]:
    """The differences a - b of the primary outcome, seed by seed, over the seeds where both runs are complete."""
    pick = {v: {r["seed"]: r["primary"] for r in rows if (r["task"], r["model"], r["demos"], r["variant"]) == (task, model, demos, v) and r["complete"]} for v in (a, b)}
    return [pick[a][s] - pick[b][s] for s in sorted(set(pick[a]) & set(pick[b]))]


def section_status(rows: Sequence[dict], tasks: Sequence[str], variants: Sequence[str], step0: str = "") -> str:
    out = ["## 0. Status of the evaluations", "", "Runs with every checkpoint of the window evaluated / runs found, by task and variant (all models and demos types together).", ""]
    body = []
    for task in tasks:
        cols = []
        for v in variants:
            mine = [r for r in rows if r["task"] == task and r["variant"] == v]
            cols.append(f"{sum(r['complete'] for r in mine)}/{len(mine)}" if mine else "-")
        body.append([task] + cols)
    out.append(table(["task"] + list(variants), body))
    if step0:
        out += [step0, ""]
    missing = [r for r in rows if not r["complete"] and r["variant"] == E7]
    if missing:
        out.append(f"E7 runs not complete yet ({len(missing)}): " + ", ".join(f"{r['run']} ({r['n_done']} results)" for r in missing[:40]) + (" ..." if len(missing) > 40 else ""))
        out.append("")
    return "\n".join(out)


def section_cells(rows: Sequence[dict], tasks: Sequence[str], variants: Sequence[str], window: Tuple[int, int], last: int) -> str:
    out = ["## 1. Success rate by task, model, demos type and variant", ""]
    for key, label, what in (("primary", f"mean over the checkpoints {window[0]}-{window[1]}", "primary"), ("final", f"checkpoint {last}", "final")):
        out += [f"### {label}", "", "Success rate (%), mean over the runs +- SD between runs (n runs).", ""]
        for task in tasks:
            mine = [r for r in rows if r["task"] == task]
            if not mine:
                continue
            body = []
            for model in sorted({r["model"] for r in mine}):
                for demos in order_demos({r["demos"] for r in mine if r["model"] == model}):
                    cols = []
                    for v in variants:
                        vals = [r[key] for r in mine if (r["model"], r["demos"], r["variant"]) == (model, demos, v) and r[key] is not None and (key == "final" or r["complete"])]
                        cols.append(fmt(vals))
                    body.append([model_label(model), demos] + cols)
            out += [f"**{task}**", "", table(["model", "demos"] + list(variants), body)]
    return "\n".join(out)


def section_e7(rows: Sequence[dict], tasks: Sequence[str]) -> str:
    out = ["## 2. Do the extracted features (E7) beat the raw touch?", "",
           "Difference of the primary outcome, E7 minus a reference, seed by seed: mean +- SE in points (n paired seeds). Positive = E7 is better.", ""]
    pooled: Dict[str, List[float]] = {ref: [] for ref in REFERENCES}
    for task in tasks:
        mine = [r for r in rows if r["task"] == task and r["variant"] == E7]
        body = []
        for model in sorted({r["model"] for r in mine}):
            for demos in order_demos({r["demos"] for r in mine if r["model"] == model}):
                cols = []
                for ref in REFERENCES:
                    d = paired(rows, task, model, demos, E7, ref)
                    m, sd, n = mean_sd(d)
                    if m is None:
                        cols.append("n/a")
                        continue
                    se = "n/a" if sd is None else f"{sd / math.sqrt(n):.1f}"
                    cols.append(f"{m:+.1f} +- {se} ({n})")
                    pooled[ref].append(m)
                body.append([model_label(model), demos] + cols)
        if body:
            out += [f"**{task}**", "", table(["model", "demos"] + [f"E7 - {ref}" for ref in REFERENCES], body)]
    out += ["**All cells together** (task x model x demos type, each cell counted once, its mean difference):", ""]
    body = []
    for ref in REFERENCES:
        d = pooled[ref]
        body.append([f"E7 - {ref}", f"{np.mean(d):+.1f}" if d else "n/a", f"{sum(x > 0 for x in d)} / {len(d)}" if d else "n/a"])
    out += [table(["comparison", "mean difference (points)", "cells where E7 is higher"], body)]
    return "\n".join(out)


def section_curves(rows: Sequence[dict], tasks: Sequence[str], variants: Sequence[str], window: Tuple[int, int], every: int, last: int) -> str:
    out = ["## 3. Curves: success rate (%) by checkpoint", "", "Mean over the seeds that have the checkpoint; (n) is how many do.", ""]
    steps = list(range(0, last + 1, every))
    for task in tasks:
        mine = [r for r in rows if r["task"] == task]
        for model in sorted({r["model"] for r in mine}):
            for demos in order_demos({r["demos"] for r in mine if r["model"] == model}):
                present = [v for v in variants if any((r["model"], r["demos"], r["variant"]) == (model, demos, v) and r["rates"] for r in mine)]
                if not present:
                    continue
                body = []
                for s in steps:
                    cols = []
                    for v in present:
                        vals = [r["rates"][s] for r in mine if (r["model"], r["demos"], r["variant"]) == (model, demos, v) and s in r["rates"]]
                        cols.append(f"{np.mean(vals):.1f} ({len(vals)})" if vals else "-")
                    body.append([str(s)] + cols)
                out += [f"**{task}, {model_label(model)}, {demos}**", "", table(["step"] + present, body)]
    return "\n".join(out)


def section_data(rows: Sequence[dict], every: int, last: int) -> str:
    """One line per run: its number of episodes per checkpoint and the successes at every step (empty = not evaluated): what any curve is drawn from."""
    steps = list(range(0, last + 1, every))
    out = ["## 4. Data for the curves", "", "One line per run: `run,n` (episodes per checkpoint), then the number of successes at each step (empty = not evaluated). Success rate = successes / n.", "", "```",
           "run,n," + ",".join(str(s) for s in steps)]
    for r in sorted(rows, key=lambda r: r["run"]):
        n = max((v[1] for v in r["counts"].values()), default="")
        out.append(f"{r['run']},{n}," + ",".join(str(r["counts"][s][0]) if s in r["counts"] else "" for s in steps))
    return "\n".join(out + ["```", ""])


def build(rows: Sequence[dict], tasks: Sequence[str], window: Tuple[int, int], every: int, last: int, n_episodes: int, seeds: Sequence[int], step0: str = "") -> Tuple[str, str]:
    """(the sections 0 to 2 and 4: the mail, the whole report)."""
    variants = [v for v in VARIANT_ORDER if any(r["variant"] == v for r in rows)]
    head = (f"# SFT evaluations: baselines, touch (MLP, CNN) and extracted features\n\nGenerated {time.strftime('%Y-%m-%d %H:%M')}. Seeds {' '.join(map(str, seeds))}; {n_episodes} episodes per "
            f"checkpoint; checkpoints every {every} up to {last}; primary outcome = mean over {window[0]}-{window[1]}. {len(rows)} runs found.\n")
    main_part = "\n".join([head, section_status(rows, tasks, variants, step0), section_cells(rows, tasks, variants, window, last), section_e7(rows, tasks)])
    data = section_data(rows, every, last)
    return main_part + "\n" + data, main_part + "\n" + section_curves(rows, tasks, variants, window, every, last) + "\n" + data


def send_mail(to: str, subject: str, body: str) -> str:
    """Sends `body` with the node's `mail`/`mailx`, else `sendmail`, else SMTP on localhost; returns what happened (the report is on disk either way)."""
    for cmd in (["mail", "-s", subject, to], ["mailx", "-s", subject, to]):
        if shutil.which(cmd[0]):
            r = subprocess.run(cmd, input=body, text=True, capture_output=True)
            return f"sent with {cmd[0]}" if r.returncode == 0 else f"{cmd[0]} failed: {r.stderr.strip()}"
    msg = EmailMessage()
    msg["To"], msg["Subject"], msg["From"] = to, subject, to
    msg.set_content(body)
    sendmail = shutil.which("sendmail") or ("/usr/sbin/sendmail" if Path("/usr/sbin/sendmail").exists() else None)
    if sendmail:
        r = subprocess.run([sendmail, "-t"], input=msg.as_string(), text=True, capture_output=True)
        return "sent with sendmail" if r.returncode == 0 else f"sendmail failed: {r.stderr.strip()}"
    try:
        with smtplib.SMTP("localhost", 25, timeout=20) as s:
            s.send_message(msg)
        return "sent with SMTP on localhost"
    except OSError as e:
        return f"no mailer on this node ({e}); the report is on disk"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="reports/final", metavar="DIR", help="folder of report.md and runs.csv (created)")
    ap.add_argument("--runs-root", default="runs/sft", metavar="DIR", help="folder with one subfolder per task (default runs/sft)")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), metavar="TASK")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--eval-subdir", nargs="+", default=["eval_500_traj", "eval_500"], metavar="DIR", help="evaluation folders, the first with complete results is used")
    ap.add_argument("--n-episodes", type=int, default=500)
    ap.add_argument("--every", type=int, default=400, help="grid of the checkpoints (default 400)")
    ap.add_argument("--last", type=int, default=4000)
    ap.add_argument("--window", nargs=2, type=int, default=list(R.DEFAULT_WINDOW), metavar=("FIRST", "LAST"))
    ap.add_argument("--no-copy-step0", action="store_true", help="do not copy the step 0 of the no-touch runs to the touch runs first")
    ap.add_argument("--mail-to", metavar="ADDRESS", help="send sections 0 to 2 and 4 (the data of the curves) to this address")
    args = ap.parse_args(argv)
    window = (args.window[0], args.window[1])

    step0 = ""
    if not args.no_copy_step0:
        count = C0.copy_step0(args.runs_root, args.tasks, "*_seed*", args.eval_subdir[0], args.eval_subdir, args.n_episodes, apply=True)
        step0 = (f"Step 0 copied from the no-touch runs to the touch runs: {count['copy']} copied, {count['have']} already there, {count['no source']} without a source (no complete step 0 on the "
                 f"no-touch run), {count['partial dest']} partial destinations left alone.")
        print(step0)
    rows = collect(Path(args.runs_root), args.tasks, args.seeds, args.eval_subdir, args.n_episodes, args.every, args.last, window)
    short, full = build(rows, args.tasks, window, args.every, args.last, args.n_episodes, args.seeds, step0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(full)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "task", "model", "demos", "variant", "seed", "checkpoints_done", "complete", "primary_pct", f"step_{args.last}_pct"])
        for r in rows:
            w.writerow([r["run"], r["task"], r["model"], r["demos"], r["variant"], r["seed"], r["n_done"], r["complete"],
                        "" if r["primary"] is None else round(r["primary"], 3), "" if r["final"] is None else round(r["final"], 3)])
    with open(out / "checkpoints.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "task", "model", "demos", "variant", "seed", "step", "n_success", "n_episodes", "success_pct"])
        for r in rows:
            for s in sorted(r["counts"]):
                k, n = r["counts"][s]
                w.writerow([r["run"], r["task"], r["model"], r["demos"], r["variant"], r["seed"], s, k, n, round(100.0 * k / n, 3)])
    print(short)
    print(f"\nWritten: {out / 'report.md'} (with the curves), {out / 'runs.csv'}, {out / 'checkpoints.csv'}")
    if args.mail_to:
        body = short + f"\n\nThe full report (with the curves) is in {out.resolve() / 'report.md'}\n"
        print("mail:", send_mail(args.mail_to, f"SFT final report ({time.strftime('%Y-%m-%d')})", body))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
