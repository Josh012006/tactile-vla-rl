"""Run-level results of the SFT evaluations: one table per checkpoint, per run and per configuration (docs/studies/q1_demo_properties.md, section 5).

What it reads. Run folders `<runs-root>/<task>_<model>_<lora|full>_<demos>_seed<N>` (the naming of scripts/sft.py) and in each the COMPLETE results of the evaluation folder
(`<eval-subdir>/results/<step>.json`, written by scripts.eval_sft once every episode of a checkpoint is done). Nothing in this file depends on the task: GearMesh and NutThread
runs are read the same way.

Three levels, each a list of rows (dicts) that `write_csv` writes as is:
    checkpoint rows   one per run and checkpoint: n episodes, successes, success rate, binomial SE, Wilson 95 % interval
    run rows          one per run: the PRIMARY OUTCOME, the mean of the success rates of the checkpoints of the window (default 2000 to 4000), and the spread of those checkpoints.
                      A run that lacks one checkpoint of the window has no primary outcome (it is reported, never averaged over fewer checkpoints). The maximum over checkpoints is
                      never used: it is biased upward by the checkpoint-to-checkpoint variation.
    cell rows         one per configuration (task, model, lora|full, demos): mean of the run outcomes, spread BETWEEN runs (the training seeds), standard error and 95 % interval
                      of the mean (Student, S - 1 degrees of freedom), smallest and largest run.
All rates are in percent (points), rounded to 4 decimals; the column names end in `_pct`.

The spread between the runs of a cell is what the power calculation of the study needs (section 5 of the study document): `pooled_sd` pools the cells and `mde_points` turns it into the
smallest difference between two demonstration types that a two-sided t test detects with 80 % power at the 5 % level.
"""
from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.eval.episodes import wilson95

RUN_RE = re.compile(r"^(?P<config>.+)_seed(?P<seed>\d+)$")                                                     # <config>_seed<N>
CONFIG_RE = re.compile(r"^(?P<task>.+?)_(?P<model>pi05|pi0_fast|pi0)_(?P<mode>lora|full)_(?P<demos>.+)$")      # <task>_<model>_<lora|full>_<demos>
DEFAULT_WINDOW = (2000, 4000)
# Student's t, two-sided 95 %, by degrees of freedom; a df between two tabulated ones takes the lower one (the larger t: never too narrow). The table of scripts/plot_sft_seeds.py.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}
# Smallest detectable difference between two groups of `n` runs, in units of the standard deviation between runs: (t[0.975, df] + t[0.80, df]) * sqrt(2 / n), df = 2 (n - 1).
# Two-sided t test, 5 % level, 80 % power (a simulation of the same test gives 3.05 and 1.80).
MDE_FACTOR = {3: 3.03, 6: 1.79}

CHECKPOINT_COLUMNS = ("run", "task", "model", "mode", "demos", "seed", "step", "n_episodes", "n_success", "success_pct", "se_pct", "wilson_lo_pct", "wilson_hi_pct")
RUN_COLUMNS = ("run", "task", "model", "mode", "demos", "seed", "window", "n_checkpoints", "n_expected", "complete", "primary_pct", "window_sd_pct", "window_min_pct", "window_max_pct")
CELL_COLUMNS = ("task", "model", "mode", "demos", "n_runs", "seeds", "mean_pct", "sd_pct", "se_pct", "ci95_halfwidth_pct", "min_pct", "max_pct", "n_runs_incomplete")
EPISODE_COLUMNS = ("run", "step", "episode", "seed", "success", "steps", "start_sha")


@dataclass(frozen=True)
class Run:
    name: str
    path: Path
    task: str
    model: str
    mode: str
    demos: str
    seed: int

    @property
    def config(self) -> str:
        return RUN_RE.match(self.name).group("config")           # type: ignore[union-attr]

    def labels(self) -> Dict[str, object]:
        return {"run": self.name, "task": self.task, "model": self.model, "mode": self.mode, "demos": self.demos, "seed": self.seed}


# -- reading ---------------------------------------------------------------------------------------------------------------------------------
def parse_run_name(name: str) -> Optional[Dict[str, object]]:
    """{"task", "model", "mode", "demos", "seed"} of a run folder name, None when it does not follow `<task>_<model>_<lora|full>_<demos>_seed<N>`."""
    run = RUN_RE.match(name)
    config = CONFIG_RE.match(run.group("config")) if run else None
    if not (run and config):
        return None
    return {**config.groupdict(), "seed": int(run.group("seed"))}


def find_runs(runs_root: Path, patterns: Sequence[str] = ("*_seed*",), seeds: Optional[Iterable[int]] = None) -> Tuple[List[Run], List[str]]:
    """The run folders of `runs_root` that match a glob pattern and follow the naming (restricted to `seeds` when given), sorted by name, and the names that were skipped."""
    wanted = None if seeds is None else {int(s) for s in seeds}
    found: Dict[str, Run] = {}
    skipped: List[str] = []
    for pattern in patterns:
        for folder in sorted(Path(runs_root).glob(pattern)):
            if not folder.is_dir():
                continue
            parts = parse_run_name(folder.name)
            if parts is None:
                skipped.append(folder.name)
                continue
            if wanted is not None and parts["seed"] not in wanted:
                continue
            found[folder.name] = Run(folder.name, folder, str(parts["task"]), str(parts["model"]), str(parts["mode"]), str(parts["demos"]), int(parts["seed"]))
    return [found[k] for k in sorted(found)], skipped


def load_checkpoints(run_dir: Path, eval_subdir: str, n_episodes: int, episodes: Optional[List[dict]] = None) -> Tuple[Dict[int, np.ndarray], List[int]]:
    """step -> success (bool array) of the first `n_episodes` episodes, for the COMPLETE results of the run's evaluation folder that hold at least `n_episodes` episodes (the episodes are
    a fixed list, so the first n are the same episodes everywhere); and the steps whose result holds fewer or cannot be read. With `episodes`, the per-episode rows are appended to it."""
    folder = Path(run_dir) / eval_subdir / "results"
    results: Dict[int, np.ndarray] = {}
    incomplete: List[int] = []
    if not folder.is_dir():
        return results, incomplete
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text())
            step = int(data["step"])
            successes = [bool(x) for x in data["successes"]]
        except (ValueError, KeyError, TypeError):
            incomplete.append(int(path.stem) if path.stem.isdigit() else -1)
            continue
        if int(data.get("n_episodes", 0)) < n_episodes or len(successes) < n_episodes:
            incomplete.append(step)
            continue
        results[step] = np.array(successes[:n_episodes])
        if episodes is not None:
            for e in data.get("episodes", [])[:n_episodes]:
                episodes.append({"run": Path(run_dir).name, "step": step, "episode": e.get("episode"), "seed": e.get("seed"), "success": bool(e.get("success")),
                                 "steps": e.get("steps"), "start_sha": e.get("start_sha")})
    return results, sorted(incomplete)


# -- the numbers -----------------------------------------------------------------------------------------------------------------------------
def t_critical(df: int) -> float:
    """Student's t for a two-sided 95 % interval with `df` degrees of freedom (1.96 above 30)."""
    if df < 1:
        raise ValueError("at least 2 runs are needed for an interval")
    if df > 30:
        return 1.96
    return T95[max(k for k in T95 if k <= df)]


def pct(x: float) -> float:
    return round(100.0 * float(x), 4)


def checkpoint_rows(run: Run, results: Mapping[int, np.ndarray]) -> List[dict]:
    rows = []
    for step in sorted(results):
        s = results[step]
        n, k = int(len(s)), int(s.sum())
        p = k / n
        lo, hi = wilson95(k, n)
        rows.append({**run.labels(), "step": step, "n_episodes": n, "n_success": k, "success_pct": pct(p), "se_pct": pct(math.sqrt(p * (1 - p) / n)),
                     "wilson_lo_pct": pct(lo), "wilson_hi_pct": pct(hi)})
    return rows


def expected_steps(rows: Iterable[Mapping], window: Tuple[int, int]) -> List[int]:
    """The checkpoints of the window: those that at least one run has (every run of an experiment is evaluated on the same ones)."""
    lo, hi = window
    return sorted({int(r["step"]) for r in rows if lo <= int(r["step"]) <= hi})


def run_rows(runs: Sequence[Run], rows_by_run: Mapping[str, Sequence[Mapping]], window: Tuple[int, int] = DEFAULT_WINDOW) -> List[dict]:
    """One row per run: the primary outcome (mean success rate over the checkpoints of the window; empty when the run lacks one of them) and the spread of those checkpoints."""
    expected = expected_steps((r for rows in rows_by_run.values() for r in rows), window)
    out = []
    for run in runs:
        by_step = {int(r["step"]): float(r["success_pct"]) for r in rows_by_run.get(run.name, ())}
        present = [s for s in expected if s in by_step]
        values = np.array([by_step[s] for s in present])
        complete = bool(expected) and len(present) == len(expected)
        out.append({**run.labels(), "window": f"{window[0]}-{window[1]}", "n_checkpoints": len(present), "n_expected": len(expected), "complete": complete,
                    "primary_pct": round(float(values.mean()), 4) if complete else None,
                    "window_sd_pct": round(float(values.std(ddof=1)), 4) if complete and len(values) > 1 else None,
                    "window_min_pct": round(float(values.min()), 4) if complete else None, "window_max_pct": round(float(values.max()), 4) if complete else None})
    return out


def cell_rows(rows_of_runs: Sequence[Mapping]) -> List[dict]:
    """One row per configuration (task, model, mode, demos) from the run rows: mean of the complete runs' primary outcomes, their spread BETWEEN runs (ddof 1), the standard error of
    the mean and its 95 % half-width (Student, n - 1 degrees of freedom). The spread is empty with fewer than 2 complete runs."""
    cells: Dict[Tuple, List[Mapping]] = {}
    for r in rows_of_runs:
        cells.setdefault((r["task"], r["model"], r["mode"], r["demos"]), []).append(r)
    out = []
    for key in sorted(cells):
        runs = cells[key]
        done = [r for r in runs if r["complete"]]
        v = np.array([float(r["primary_pct"]) for r in done])
        n = len(v)
        sd = float(v.std(ddof=1)) if n > 1 else None
        se = sd / math.sqrt(n) if sd is not None else None
        out.append({"task": key[0], "model": key[1], "mode": key[2], "demos": key[3], "n_runs": n, "seeds": " ".join(str(r["seed"]) for r in sorted(done, key=lambda r: r["seed"])),
                    "mean_pct": round(float(v.mean()), 4) if n else None, "sd_pct": round(sd, 4) if sd is not None else None, "se_pct": round(se, 4) if se is not None else None,
                    "ci95_halfwidth_pct": round(t_critical(n - 1) * se, 4) if se is not None else None,
                    "min_pct": round(float(v.min()), 4) if n else None, "max_pct": round(float(v.max()), 4) if n else None, "n_runs_incomplete": len(runs) - n})
    return out


def pooled_sd(cells: Sequence[Mapping]) -> Optional[float]:
    """The spread between runs pooled over the cells that have one: sqrt(sum (n - 1) s^2 / sum (n - 1))."""
    num = den = 0.0
    for c in cells:
        if c.get("sd_pct") is not None:
            df = int(c["n_runs"]) - 1
            num += df * float(c["sd_pct"]) ** 2
            den += df
    return math.sqrt(num / den) if den else None


def mde_points(sd: float, runs_per_group: int) -> float:
    """Smallest difference (points) between two groups of `runs_per_group` runs with a between-run spread `sd` that a two-sided t test detects (5 % level, 80 % power)."""
    if runs_per_group not in MDE_FACTOR:
        raise KeyError(f"no factor for {runs_per_group} runs per group (known: {sorted(MDE_FACTOR)})")
    return MDE_FACTOR[runs_per_group] * sd


# -- writing ---------------------------------------------------------------------------------------------------------------------------------
def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow(["" if r.get(c) is None else r.get(c) for c in columns])


MODEL_LABEL = {"pi05": "pi0.5", "pi0": "pi0", "pi0_fast": "pi0-FAST"}
DEMOS_ORDER = ["teleop", "noisy", "scripted"]


def cells_markdown(cells: Sequence[Mapping], window: Tuple[int, int] = DEFAULT_WINDOW) -> str:
    """The cells as a table: one row per (task, model), one column per demonstration type, `mean +- SD (n runs)` in percent."""
    demos = sorted({c["demos"] for c in cells}, key=lambda d: (DEMOS_ORDER.index(d) if d in DEMOS_ORDER else len(DEMOS_ORDER), d))
    groups = sorted({(c["task"], c["model"], c["mode"]) for c in cells})
    lines = [f"Primary outcome: mean success rate (%) over the checkpoints {window[0]} to {window[1]}; mean over runs +- SD between runs (n runs).", "",
             "| task | model | " + " | ".join(demos) + " |", "|---|---|" + "---|" * len(demos)]
    for task, model, mode in groups:
        cols = []
        for d in demos:
            c = next((c for c in cells if (c["task"], c["model"], c["mode"], c["demos"]) == (task, model, mode, d)), None)
            if c is None or c["mean_pct"] is None:
                cols.append("n/a")
            else:
                sd = "n/a" if c["sd_pct"] is None else f"{c['sd_pct']:.1f}"
                cols.append(f"{c['mean_pct']:.1f} +- {sd} ({c['n_runs']})")
        lines.append(f"| {task} | {MODEL_LABEL.get(model, model)} ({mode}) | " + " | ".join(cols) + " |")
    return "\n".join(lines) + "\n"
