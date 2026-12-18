"""Success-rate curves of SFT runs trained with several seeds: ONE curve per configuration (model x demos), with the uncertainty that the seeds show.

    python -m scripts.plot_sft_seeds --out runs/sft/peg_insert/curves_seeds
    python -m scripts.plot_sft_seeds --out /some/folder --runs-root runs/sft/peg_insert --glob '*_seed4[234]' --seeds 42 43 44 --anatomy-step 4000
    python -m scripts.plot_sft_seeds --out /some/folder --runs-root runs/sft/gear_mesh --eval-subdir eval_500 --n-episodes 500 --title "GearMesh, SFT"

What it reads. Run folders `<runs-root>/<config>_seed<N>` (the naming convention of scripts/sft.py: `<task>_<model>_lora_<demos>_seed<N>`), and in each of them the complete results of the
evaluation folder `<eval-subdir>` (`results/<step>.json`, written by scripts.eval_sft once every episode of a checkpoint is done). Runs with the same `<config>` and different seeds make one
curve. No simulation, no GPU, no model: JSON and matplotlib only.

What a point is (one configuration, one checkpoint; S seeds, n episodes each, the SAME n episodes for every seed and checkpoint).
    p_s    = successes_s / n                                     the success rate of seed s
    mean   = (p_1 + ... + p_S) / S                               the value plotted (= the success rate over the S * n episodes together)
    s^2    = sum_s (p_s - mean)^2 / (S - 1)                      spread between the seeds
    v_bin  = (1 / S) sum_s p_s (1 - p_s) / n                     the evaluation noise ONE seed has anyway (binomial)
    SE     = sqrt(max(s^2, v_bin) / S)                           the band is +-1 SE
    ci95   = t(S - 1) * SE                                       the interval at 95 % (Student; reported in curves.json and table.md, not drawn)
The spread between the seeds contains both sources of noise: the training (another seed, another run) and the evaluation (n episodes). The binomial standard error that the single-run curves
show (scripts.eval_sft) only has the second one. With S = 3 the estimate of s has two degrees of freedom and can be small by chance when the seeds happen to agree: the floor v_bin keeps the
band from going below the evaluation noise that is always there. A checkpoint is plotted only when EVERY seed has a complete result for it (a seed still being evaluated removes the point,
it does not make a mean of fewer seeds); a result with more than --n-episodes episodes is cut to its first n (the episodes are a fixed list, so the first n are the same episodes everywhere).

Touch runs. A configuration whose demos end in a touch suffix (`<demos>_taxels_force` = E1, `_taxels` = E2, `_force` = E3, e.g. `peg_insert_pi05_lora_noisy_taxels_force`) is drawn with the colour of its
no-touch baseline (`noisy`) and a pattern of its own: dashed line, square markers, hatched band (E2: dash-dot, triangles; E3: dotted, diamonds). A panel then shows, for ONE task and model, each
demos type with and without touch, e.g.
    python -m scripts.plot_sft_seeds --runs-root runs/sft/nut_thread --glob 'nut_thread_pi05_lora_scripted_seed4[234]' 'nut_thread_pi05_lora_scripted_taxels_force_seed4[234]' ... --every 400
`--every 400` keeps the checkpoints that are a multiple of 400 (the grid of the touch evaluations), so that every curve has its points at the same iterations.
`--color-by touch` is the other view, for the runs of ONE demos type (teleop): no touch, E1, E2 and E3 on the same panel, one colour per variant as on the slides (no touch grey dashed, E1 blue, E2 teal,
E3 orange), e.g. --glob 'nut_thread_pi05_lora_teleop_seed4[234]' 'nut_thread_pi05_lora_teleop_taxels_force_seed4[234]' 'nut_thread_pi05_lora_teleop_taxels_seed4[234]' 'nut_thread_pi05_lora_teleop_force_seed4[234]'.
With `--palette blue` (MLP runs) or `--palette rose` (CNN runs) E1, E2 and E3 are three shades of that colour (dark to light) instead: the MLP and the CNN each get their own figure in the same colour family.

CNN runs. `<demos>_cnn_<touch>` (e.g. `nut_thread_pi05_lora_teleop_cnn_taxels_force`, scripts/study configs `touch_cnn/`) is the touch run with the CNN encoder; `<demos>_<touch>` is the MLP (the default encoder), `<demos>` has
no touch. `--color-by encoder` compares them: one panel per (task, model, demos type) holding up to three curves, one colour per encoder (no touch = base grey, MLP blue, CNN red), the touch code (E1/E2/E3) as the
pattern. The SAME command draws them separately or all together, by what the globs select:
    base + MLP + CNN (E1) of every demos type:  --color-by encoder --glob '*_lora_teleop_seed4[234]' '*_lora_teleop_taxels_force_seed4[234]' '*_lora_teleop_cnn_taxels_force_seed4[234]' ... --every 400
    base + MLP only / base + CNN only:          the same command without the other glob
    MLP and CNN E1 and E2 (patterns tell E1/E2): add '*_lora_teleop_taxels_seed4[234]' '*_lora_teleop_cnn_taxels_seed4[234]'
The default view (`--color-by demos`) and `--color-by touch` do not tell the MLP from the CNN: they refuse a panel that holds both for the same demos type and touch code (and say to use `--color-by encoder`);
a panel with the CNN only has its touch pattern labelled "(CNN)" in the legend.

What it writes in --out (the folder is created):
    overview.{png,pdf}         one panel per (task, model) (--color-by encoder: per (task, model, demos type)), one colour per demos type: the mean with its +-1 SE band (touch runs: same colour, own pattern)
    per_config.{png,pdf}       one panel per configuration: every seed (thin lines), the mean (thick) and the band: what the seeds do
    anatomy_<config>_<step>.{png,pdf}   with --anatomy-step: how one point is made (the seeds, the mean, +-1 SE, the 95 % interval); one file per configuration
    curves.json                every number (per seed, mean, SE, 95 % half-width) per configuration, and the rule above
    table.md                   what goes on a slide: one row per checkpoint, one column per configuration, "mean +- SE" in %
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.eval.curve import TITLE_FONT_SIZE, wrapped_title  # noqa: E402

DEFAULT_RUNS_ROOT = "runs/sft/peg_insert"
DEFAULT_EVAL_SUBDIR = "eval_500"
DEFAULT_N_EPISODES = 500
RUN_RE = re.compile(r"^(?P<config>.+)_seed(?P<seed>\d+)$")                                      # <config>_seed<N>
CONFIG_RE = re.compile(r"^(?P<task>.+?)_(?P<model>pi05|pi0_fast|pi0)_(?P<mode>lora|full)_(?P<demos>.+)$")   # <task>_<model>_<lora|full>_<demos>
MODEL_LABEL = {"pi05": "pi0.5", "pi0": "pi0", "pi0_fast": "pi0-FAST"}
MODEL_ORDER = ["pi05", "pi0", "pi0_fast"]
DEMOS_ORDER = ["teleop", "noisy", "scripted"]
DEMOS_COLOR = {"teleop": "#1F5FBF", "noisy": "#E27415", "scripted": "#525863"}
FALLBACK_COLORS = ["#2A9D8F", "#8E44AD", "#C0392B", "#7F8C8D"]                                   # demos types that have no fixed colour
# touch variant -> (label, line style, marker, hatch of the band); None = no touch. The suffix of the demos in the run name: <demos>_<suffix>.
TOUCH_ORDER = [None, "taxels_force", "taxels", "force"]
TOUCH_LABEL = {None: "no touch", "taxels_force": "E1 taxels + force", "taxels": "E2 taxels", "force": "E3 force"}
TOUCH_STYLE = {None: ("-", "o", None), "taxels_force": ("--", "s", "///"), "taxels": ("-.", "^", "\\\\\\"), "force": (":", "D", "xxx")}
# --color-by touch (the runs of ONE demos type, e.g. teleop, with and without each touch variant): one colour per touch variant, as on the slides; no touch is the dashed grey line.
TOUCH_COLOR = {None: "#525863", "taxels_force": "#1F5FBF", "taxels": "#2A9D8F", "force": "#E27415"}
# --palette (with --color-by touch): `slides` = TOUCH_COLOR; `blue` = three blues (the MLP runs), `rose` = three roses (the CNN runs, the colour of --color-by encoder), dark -> light for E1, E2, E3. No touch stays grey dashed.
TOUCH_PALETTES = {"slides": TOUCH_COLOR,
                  "blue": {None: "#525863", "taxels_force": "#123F8C", "taxels": "#3A7BD5", "force": "#86B6F2"},
                  "rose": {None: "#525863", "taxels_force": "#9B1F3D", "taxels": "#D1495B", "force": "#F0929F"}}
# --color-by encoder (the runs of ONE demos type: no touch = "base", touch with the MLP encoder, touch with the CNN encoder): one colour per encoder, the touch code stays a pattern.
# A run name carries the encoder before the touch code: `<demos>_cnn_<touch>` is the CNN, `<demos>_<touch>` the MLP (the default encoder), `<demos>` has no touch.
ENCODER_ORDER = [None, "mlp", "cnn"]
ENCODER_LABEL = {None: "no touch (base)", "mlp": "MLP", "cnn": "CNN"}
ENCODER_COLOR = {None: "#525863", "mlp": "#1F5FBF", "cnn": "#D1495B"}
CNN_MARK = "cnn"                                                                                  # `<demos>_cnn_<touch>`
COLOR_BY = ["demos", "touch", "encoder"]
SEED_LINESTYLES = ["-", "--", ":", "-."]
# Student's t, two-sided 95 %, by degrees of freedom; a df between two tabulated ones takes the lower one (the larger t: never too narrow).
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}
RULE = ("point = mean of the S seeds' success rates; band = +-1 SE with SE = sqrt(max(s^2, v_bin) / S), s^2 = variance of the seeds' rates (S - 1 degrees of freedom), "
        "v_bin = mean of p (1 - p) / n; ci95 = t(S - 1) * SE")


# -- the numbers ------------------------------------------------------------------------------------------------------------------------------
def t_critical(df: int) -> float:
    """Student's t for a two-sided 95 % interval with `df` degrees of freedom (1.96 above 30)."""
    if df < 1:
        raise ValueError("at least 2 seeds are needed for an interval")
    if df > 30:
        return 1.96
    return T95[max(k for k in T95 if k <= df)]


def aggregate(p: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`p`: (S seeds, T checkpoints) success rates, each out of n episodes. Returns (mean, se, ci95 half-width), each of length T. See the module docstring for the rule."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[0] < 2:
        raise ValueError(f"the success rates must be (seeds, checkpoints) with at least 2 seeds, got shape {p.shape}")
    seeds = p.shape[0]
    mean = p.mean(axis=0)
    spread = p.var(axis=0, ddof=1)
    binomial = (p * (1 - p) / n).mean(axis=0)
    se = np.sqrt(np.maximum(spread, binomial) / seeds)
    return mean, se, t_critical(seeds - 1) * se


# -- the runs ---------------------------------------------------------------------------------------------------------------------------------
def split_run_name(name: str) -> Optional[Tuple[str, int]]:
    """`peg_insert_pi05_lora_noisy_seed43` -> (`peg_insert_pi05_lora_noisy`, 43); None when the name does not end in `_seed<N>`."""
    m = RUN_RE.match(name)
    return (m.group("config"), int(m.group("seed"))) if m else None


def split_variant(demos: str) -> Tuple[str, Optional[str], Optional[str]]:
    """`noisy_taxels_force` -> (`noisy`, `mlp`, `taxels_force`); `teleop_cnn_taxels` -> (`teleop`, `cnn`, `taxels`); `teleop` -> (`teleop`, None, None).
    The longest touch suffix wins (`taxels_force` before `force`); the `cnn` mark before it is the encoder, no mark means the MLP, the default encoder."""
    for touch in sorted((t for t in TOUCH_ORDER if t), key=len, reverse=True):
        if demos.endswith("_" + touch) and len(demos) > len(touch) + 1:
            base = demos[:-len(touch) - 1]
            if base.endswith("_" + CNN_MARK) and len(base) > len(CNN_MARK) + 1:
                return base[:-len(CNN_MARK) - 1], "cnn", touch
            return base, "mlp", touch
    return demos, None, None


def split_demos(demos: str) -> Tuple[str, Optional[str]]:
    """`noisy_taxels_force` -> (`noisy`, `taxels_force`); `teleop_cnn_taxels_force` -> (`teleop`, `taxels_force`); `teleop` -> (`teleop`, None): the demos type and the touch code, whatever the encoder."""
    base, _, touch = split_variant(demos)
    return base, touch


def parse_config(name: str) -> dict:
    """task, model, mode and demos of a configuration name; a name that does not follow the convention keeps itself as its task and demos label."""
    m = CONFIG_RE.match(name)
    if m:
        return m.groupdict()
    return {"task": "", "model": "", "mode": "", "demos": name}


def find_runs(runs_root: Path, patterns: Sequence[str]) -> Tuple[Dict[str, Dict[int, Path]], List[str]]:
    """config -> {seed: run folder} for the folders of `runs_root` that match one of the glob `patterns` and end in `_seed<N>` (and hold a config.json). Also the names skipped."""
    found: Dict[str, Dict[int, Path]] = {}
    skipped: List[str] = []
    for pattern in patterns:
        for folder in sorted(runs_root.glob(pattern)):
            if not (folder.is_dir() and (folder / "config.json").is_file()):
                continue
            parts = split_run_name(folder.name)
            if parts is None:
                skipped.append(folder.name)
                continue
            config, seed = parts
            found.setdefault(config, {})[seed] = folder
    return found, skipped


def load_results(run_dir: Path, eval_subdir: str, n_episodes: int) -> Dict[int, Tuple[np.ndarray, List[int]]]:
    """step -> (success of the first `n_episodes` episodes, their episode seeds), for the COMPLETE results of the run's evaluation folder that hold at least `n_episodes` episodes."""
    folder = run_dir / eval_subdir / "results"
    out: Dict[int, Tuple[np.ndarray, List[int]]] = {}
    if not folder.is_dir():
        return out
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text())
        if int(data.get("n_episodes", 0)) < n_episodes:
            continue
        out[int(data["step"])] = (np.array([bool(x) for x in data["successes"][:n_episodes]]), [int(s) for s in data["seeds"][:n_episodes]])
    return out


@dataclass
class Curve:
    name: str                 # the configuration, e.g. peg_insert_pi05_lora_noisy
    task: str
    model: str
    demos: str
    seeds: List[int]
    steps: List[int]          # the checkpoints that EVERY seed has
    p: np.ndarray             # (len(seeds), len(steps)) success rates
    mean: np.ndarray
    se: np.ndarray
    ci95: np.ndarray
    n: int

    @property
    def panel(self) -> Tuple[str, str]:
        return (self.task, self.model)

    @property
    def label(self) -> str:
        return self.demos

    @property
    def base_demos(self) -> str:
        """The demos type without its touch suffix: `noisy` for `noisy_taxels_force`."""
        return split_demos(self.demos)[0]

    @property
    def touch(self) -> Optional[str]:
        """`taxels_force` (E1), `taxels` (E2), `force` (E3) or None for a run without touch."""
        return split_demos(self.demos)[1]

    @property
    def encoder(self) -> Optional[str]:
        """`mlp` or `cnn` for a touch run (`<demos>_cnn_<touch>` is the CNN), None for a run without touch (the base)."""
        return split_variant(self.demos)[1]


def build_curves(runs: Dict[str, Dict[int, Path]], seeds: Sequence[int], eval_subdir: str, n_episodes: int, notes: List[str]) -> List[Curve]:
    """One Curve per configuration that has every seed of `seeds` and at least one checkpoint complete for all of them. `notes` collects what was left out and why.
    Raises ValueError when two results do not hold the same episodes (they would not be comparable)."""
    reference: Optional[List[int]] = None
    curves: List[Curve] = []
    for name in sorted(runs):
        missing = [s for s in seeds if s not in runs[name]]
        if missing:
            notes.append(f"{name}: no run for seed(s) {missing}: left out")
            continue
        per_seed = {s: load_results(runs[name][s], eval_subdir, n_episodes) for s in seeds}
        for s in seeds:
            for step, (_, episode_seeds) in per_seed[s].items():
                if reference is None:
                    reference = episode_seeds
                elif episode_seeds != reference:
                    raise ValueError(f"{runs[name][s].name}, step {step}: its episodes (their seeds) are not the ones of the other results: the evaluations are not comparable")
        steps = sorted(set.intersection(*(set(per_seed[s]) for s in seeds)))
        for s in seeds:
            extra = sorted(set(per_seed[s]) - set(steps))
            if extra:
                notes.append(f"{name} seed {s}: step(s) {extra} left out (not complete for every seed)")
        if not steps:
            notes.append(f"{name}: no checkpoint is complete for every seed ({eval_subdir}, {n_episodes} episodes): left out")
            continue
        p = np.array([[per_seed[s][t][0].mean() for t in steps] for s in seeds])
        mean, se, ci = aggregate(p, n_episodes)
        info = parse_config(name)
        curves.append(Curve(name, info["task"], info["model"], info["demos"], list(seeds), steps, p, mean, se, ci, n_episodes))
    return curves


def thin(curves: Sequence[Curve], every: int) -> List[Curve]:
    """The curves restricted to the checkpoints that are a multiple of `every` (400: the grid of the touch evaluations), so that all of them have their points at the same iterations.
    A curve left with no checkpoint is dropped."""
    out: List[Curve] = []
    for c in curves:
        keep = [j for j, t in enumerate(c.steps) if t % every == 0]
        if not keep:
            continue
        out.append(Curve(c.name, c.task, c.model, c.demos, c.seeds, [c.steps[j] for j in keep], c.p[:, keep], c.mean[keep], c.se[keep], c.ci95[keep], c.n))
    return out


def order_key_panel(panel: Tuple[str, ...]) -> Tuple[str, int, str, int, str]:
    """(task, model) or (task, model, demos) -> sort key: task, model (pi0.5, pi0, pi0-FAST), demos (teleop, noisy, scripted, the others)."""
    task, model = panel[0], panel[1]
    demos = panel[2] if len(panel) > 2 else ""
    return (task, MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER), model, DEMOS_ORDER.index(demos) if demos in DEMOS_ORDER else len(DEMOS_ORDER), demos)


def order_key_demos(demos: str) -> Tuple[int, str, int, int]:
    """teleop, noisy, scripted, the others; within a demos type: no touch, then E1, E2, E3, and for one touch code the MLP before the CNN."""
    base, encoder, touch = split_variant(demos)
    return (DEMOS_ORDER.index(base) if base in DEMOS_ORDER else len(DEMOS_ORDER), base, TOUCH_ORDER.index(touch), ENCODER_ORDER.index(encoder))


def panel_of(c: Curve, color_by: str = "demos") -> Tuple[str, ...]:
    """The panel of a curve: (task, model); with `--color-by encoder` one panel per (task, model, demos type), each with its base, MLP and CNN curves."""
    return (c.task, c.model, c.base_demos) if color_by == "encoder" else c.panel


def group_panels(curves: Sequence[Curve], color_by: str = "demos") -> List[Tuple[Tuple[str, ...], List[Curve]]]:
    """[(panel, curves)] with the panels and the curves in the order of the figures (models pi0.5 then pi0-FAST; demos teleop, noisy, scripted, the others after)."""
    panels: Dict[Tuple[str, ...], List[Curve]] = {}
    for c in curves:
        panels.setdefault(panel_of(c, color_by), []).append(c)
    return [(k, sorted(panels[k], key=lambda c: order_key_demos(c.demos))) for k in sorted(panels, key=order_key_panel)]


def colors_for(curves: Sequence[Curve], color_by: str = "demos", palette: str = "slides") -> Dict[Optional[str], str]:
    """color_by `demos`: demos type (without its touch suffix: a touch run has the colour of its baseline) -> colour: the fixed ones for teleop / noisy / scripted, then the fallbacks in order for any other.
    color_by `touch`: touch variant (None, taxels_force, taxels, force) -> its colour (of `palette`: slides, blue or rose), for the variants that the curves have.
    color_by `encoder`: encoder (None = base, mlp, cnn) -> its colour, for the encoders that the curves have."""
    if color_by == "touch":
        return {t: TOUCH_PALETTES[palette][t] for t in TOUCH_ORDER if any(c.touch == t for c in curves)}
    if color_by == "encoder":
        return {e: ENCODER_COLOR[e] for e in ENCODER_ORDER if any(c.encoder == e for c in curves)}
    colors: Dict[str, str] = {}
    spare = iter(FALLBACK_COLORS)
    for demos in sorted({c.base_demos for c in curves}, key=order_key_demos):
        colors[demos] = DEMOS_COLOR.get(demos) or next(spare, "#000000")
    return colors


def panel_title(panel: Tuple[str, ...]) -> str:
    task, model = panel[0], panel[1]
    demos = panel[2] if len(panel) > 2 else ""
    title = " ".join(x for x in (task.replace("_", " "), MODEL_LABEL.get(model, model)) if x) or "all runs"
    return f"{title} · {demos}" if demos else title


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


# -- the figures ------------------------------------------------------------------------------------------------------------------------------
def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def rc_context():
    plt = pyplot()
    return plt.rc_context({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})


def y_limit(curves: Sequence[Curve], ymax: Optional[float]) -> float:
    """The top of the y axis, in %: the requested one, else the highest value drawn (a seed or the band) rounded up to the next 10, at least 10."""
    if ymax is not None:
        return float(ymax)
    top = max(max(float(c.p.max()), float((c.mean + c.se).max())) for c in curves)
    return max(10.0, 10.0 * math.ceil(100 * top / 10.0 - 1e-9))


def style_axis(ax, ylim: float, xlabel: bool, ylabel: bool) -> None:
    ax.set_ylim(-0.03 * ylim, ylim)
    ax.grid(True, alpha=0.4, linestyle="--")
    if xlabel:
        ax.set_xlabel("SFT training iteration (0 = initial state of the run)")
    if ylabel:
        ax.set_ylabel("Success rate (%)")


def color_of(c: Curve, colors: Dict[Optional[str], str], color_by: str) -> str:
    if color_by == "touch":
        return colors[c.touch]
    if color_by == "encoder":
        return colors[c.encoder]
    return colors[c.base_demos]


def check_color_by_touch(curves: Sequence[Curve]) -> None:
    """`--color-by touch` gives one colour per touch variant: a panel must then hold ONE curve per variant (the runs of one demos type), else two curves would share a colour."""
    for panel, group in group_panels(curves):
        variants = [c.touch for c in group]
        if len(set(variants)) != len(variants):
            names = ", ".join(c.name for c in group)
            raise SystemExit(f"--color-by touch: {panel_title(panel)} has several curves with the same touch variant ({names}); use --glob to keep the runs of one demos type (e.g. teleop), "
                             "or --color-by encoder to compare no touch, MLP and CNN")


def check_color_by_encoder(curves: Sequence[Curve]) -> None:
    """`--color-by encoder` gives one colour per encoder (base, MLP, CNN) and one panel per (task, model, demos type): a panel must hold ONE curve per (encoder, touch code)."""
    for panel, group in group_panels(curves, "encoder"):
        variants = [(c.encoder, c.touch) for c in group]
        if len(set(variants)) != len(variants):
            names = ", ".join(c.name for c in group)
            raise SystemExit(f"--color-by encoder: {panel_title(panel)} has several curves with the same encoder and touch code ({names}); use --glob to keep one of each")


def check_color_by_demos(curves: Sequence[Curve]) -> None:
    """The default view tells the demos type by the colour and the touch code by the pattern, not the encoder: the MLP and the CNN version of one (demos, touch code) in a panel would look alike."""
    for panel, group in group_panels(curves):
        variants = [(c.base_demos, c.touch) for c in group]
        if len(set(variants)) != len(variants):
            names = ", ".join(c.name for c in group)
            raise SystemExit(f"{panel_title(panel)} has an MLP and a CNN curve for the same demos type and touch code ({names}), which the default colours cannot tell apart; "
                             "use --color-by encoder (no touch, MLP and CNN on the same panel), or --glob to keep one encoder")


def draw_mean(ax, c: Curve, color: str, with_seeds: bool, color_by: str = "demos") -> None:
    """The band, (with_seeds: every seed,) and the mean. color_by `demos`: a touch run keeps the colour of its baseline and has its own pattern (dashed line, other marker, hatched band).
    color_by `touch`: the colour says the variant; no touch is dashed, the touch variants solid, each with its marker, bands filled.
    color_by `encoder`: the colour says the encoder (base, MLP, CNN), the touch code keeps its line style and marker, bands filled."""
    steps = np.array(c.steps)
    linestyle, marker, hatch = TOUCH_STYLE[c.touch]
    if color_by == "touch":
        linestyle, hatch = ("--" if c.touch is None else "-"), None
    elif color_by == "encoder":
        hatch = None                                                                       # the colour already says the encoder: filled bands, the touch code stays line style + marker
    low, high = 100 * np.maximum(0.0, c.mean - c.se), 100 * np.minimum(1.0, c.mean + c.se)
    if hatch is None:
        ax.fill_between(steps, low, high, color=color, alpha=0.18, linewidth=0)
    else:
        ax.fill_between(steps, low, high, facecolor="none", edgecolor=color, hatch=hatch, alpha=0.45, linewidth=0)
    if with_seeds:
        for i, row in enumerate(c.p):
            ax.plot(steps, 100 * row, color=color, linewidth=1.0, alpha=0.65, linestyle=SEED_LINESTYLES[i % len(SEED_LINESTYLES)])
        linestyle = "-"                                                                    # the seeds already use the line styles: the mean of a configuration stays solid
    ax.plot(steps, 100 * c.mean, color=color, linewidth=2.4, linestyle=linestyle, marker=marker, markersize=4.5 if marker != "o" else 3.5, solid_capstyle="round")


def touch_legend_label(curves: Sequence[Curve], t: Optional[str]) -> str:
    """`--color-by touch` legend label of a touch variant: when the figure has CNN runs (E1/E2) and the runs of this variant are all MLP (E3 has no CNN version), the label says "(MLP)"."""
    label = TOUCH_LABEL[t]
    touch = [c for c in curves if c.touch]
    if t and any(c.encoder == "cnn" for c in touch) and all(c.encoder == "mlp" for c in touch if c.touch == t):
        label += " (MLP)"
    return label


def touch_handles(curves: Sequence[Curve]) -> list:
    """Legend entries for the patterns that are drawn (no touch / E1 / E2 / E3), empty when no run has touch: then the colours say everything."""
    from matplotlib.lines import Line2D
    present = [t for t in TOUCH_ORDER if any(c.touch == t for c in curves)]
    if not any(t for t in present):
        return []
    handles = []
    for t in present:
        linestyle, marker, _ = TOUCH_STYLE[t]
        label = TOUCH_LABEL[t]
        if t and all(c.encoder == "cnn" for c in curves if c.touch == t):
            label += " (CNN)"                                                                      # the runs of this code are all CNN: say so
        handles.append(Line2D([0], [0], color="#444444", linewidth=2.4, linestyle=linestyle, marker=marker, markersize=5, label=label))
    return handles


def encoder_handles(curves: Sequence[Curve], colors: Dict[Optional[str], str]) -> list:
    """`--color-by encoder` legend: one entry per encoder (colour), then the touch codes (pattern) when the panels hold more than one of them."""
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=colors[e], linewidth=2.4, linestyle="-" if e is None else "--", marker="o" if e is None else "s", markersize=4.5, label=ENCODER_LABEL[e]) for e in colors]
    codes = [t for t in TOUCH_ORDER if t and any(c.touch == t for c in curves)]
    if len(codes) > 1:
        for t in codes:
            linestyle, marker, _ = TOUCH_STYLE[t]
            handles.append(Line2D([0], [0], color="#444444", linewidth=2.4, linestyle=linestyle, marker=marker, markersize=5, label=TOUCH_LABEL[t]))
    return handles


def default_title(curves: Sequence[Curve], seeds: Sequence[int], n: int) -> str:
    tasks = sorted({c.task for c in curves if c.task})
    where = ", ".join(t.replace("_", " ") for t in tasks)
    return (f"SFT{', ' + where if where else ''}: success rate vs. checkpoint, mean of {len(seeds)} seeds ({', '.join(str(s) for s in seeds)}), "
            f"band = ±1 SE across seeds, {n} episodes per checkpoint")


def figure_overview(curves: Sequence[Curve], title: str, ymax: Optional[float], color_by: str = "demos", palette: str = "slides"):
    """One panel per (task, model), at most 3 per row; one coloured curve per demos type (color_by `touch`: per touch variant): the mean and its band."""
    plt = pyplot()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    panels = group_panels(curves, color_by)
    cols = min(3, len(panels))
    rows = math.ceil(len(panels) / cols)
    colors = colors_for(curves, color_by, palette)
    ylim = y_limit(curves, ymax)
    with rc_context():
        fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 4.3 * rows + 0.9), squeeze=False, sharey=True)
        for k, (panel, group) in enumerate(panels):
            ax = axes[k // cols][k % cols]
            for c in group:
                draw_mean(ax, c, color_of(c, colors, color_by), with_seeds=False, color_by=color_by)
            ax.set_title(panel_title(panel), weight="bold")
            style_axis(ax, ylim, xlabel=(k // cols == rows - 1), ylabel=(k % cols == 0))
        for k in range(len(panels), rows * cols):
            axes[k // cols][k % cols].axis("off")
        if color_by == "touch":
            handles = [Line2D([0], [0], color=colors[t], linewidth=2.4, linestyle="--" if t is None else "-", marker=TOUCH_STYLE[t][1], markersize=5, label=touch_legend_label(curves, t)) for t in colors]
        elif color_by == "encoder":
            handles = encoder_handles(curves, colors)
        else:
            handles = [Line2D([0], [0], color=colors[d], linewidth=2.4, marker="o", markersize=4, label=d) for d in sorted(colors, key=order_key_demos)]
            handles += touch_handles(curves)
        handles.append(Patch(facecolor="#888888", alpha=0.25, label="±1 SE across seeds"))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.0))
        fig.suptitle(wrapped_title(title), fontsize=TITLE_FONT_SIZE, fontweight="bold", y=0.995)
        fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    return fig


def figure_per_config(curves: Sequence[Curve], title: str, ymax: Optional[float], color_by: str = "demos", palette: str = "slides"):
    """One panel per configuration (rows = (task, model), columns = demos): every seed, the mean and the band."""
    plt = pyplot()
    from matplotlib.lines import Line2D
    panels = group_panels(curves, color_by)
    cols = max(len(g) for _, g in panels)
    colors = colors_for(curves, color_by, palette)
    ylim = y_limit(curves, ymax)
    with rc_context():
        fig, axes = plt.subplots(len(panels), cols, figsize=(4.4 * cols, 3.5 * len(panels) + 0.9), squeeze=False, sharey=True)
        for r, (panel, group) in enumerate(panels):
            for k in range(cols):
                ax = axes[r][k]
                if k >= len(group):
                    ax.axis("off")
                    continue
                c = group[k]
                draw_mean(ax, c, color_of(c, colors, color_by), with_seeds=True, color_by=color_by)
                ax.set_title(f"{panel_title(panel[:2])} · {c.demos}", weight="bold", fontsize=11)
                style_axis(ax, ylim, xlabel=(r == len(panels) - 1), ylabel=(k == 0))
        seeds = curves[0].seeds
        handles = [Line2D([0], [0], color="#444444", linewidth=1.0, alpha=0.7, linestyle=SEED_LINESTYLES[i % len(SEED_LINESTYLES)], label=f"seed {s}") for i, s in enumerate(seeds)]
        handles.append(Line2D([0], [0], color="#444444", linewidth=2.4, marker="o", markersize=4, label="mean (band: ±1 SE)"))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.0))
        fig.suptitle(wrapped_title(title), fontsize=TITLE_FONT_SIZE, fontweight="bold", y=0.995)
        fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    return fig


def figure_anatomy(c: Curve, step: int, color_by: str = "demos", palette: str = "slides"):
    """How the point of configuration `c` at checkpoint `step` is made: the seeds' success rates, their mean with +-1 SE, and the 95 % interval."""
    plt = pyplot()
    j = c.steps.index(step)
    color = color_of(c, colors_for([c], color_by, palette), color_by)
    values = 100 * c.p[:, j]
    mean, se, ci = 100 * c.mean[j], 100 * c.se[j], 100 * c.ci95[j]
    with rc_context():
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        xs = np.arange(len(values))
        ax.scatter(xs, values, s=60, color=color, zorder=3)
        for x, v, s in zip(xs, values, c.seeds):
            ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=10)
        xm = len(values) + 0.6
        ax.hlines(mean, -0.6, xm, color=color, linewidth=1.0, linestyle="--", zorder=1)
        ax.errorbar([xm], [mean], yerr=[[se], [se]], fmt="o", color=color, markersize=9, linewidth=5, alpha=0.9, capsize=0, zorder=3)
        ax.annotate(f"mean {mean:.1f}\n±1 SE = {se:.1f}", (xm, mean), textcoords="offset points", xytext=(16, -4), fontsize=10, va="center")
        xc = xm + 1.5
        ax.errorbar([xc], [mean], yerr=[[ci], [ci]], fmt="none", ecolor="#888888", elinewidth=1.5, capsize=7, zorder=2)
        ax.annotate(f"95 %: ±{ci:.1f}\n(t, {len(values) - 1} df)", (xc, mean + ci), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10)
        ax.set_xticks(list(xs) + [xm, xc])
        ax.set_xticklabels([f"seed {s}" for s in c.seeds] + ["point", "95 % interval"])
        ax.set_xlim(-0.6, xc + 1.0)
        low, high = min(values.min(), mean - ci), max(values.max(), mean + ci)
        pad = 0.15 * (high - low + 1e-9)
        ax.set_ylim(low - pad, high + 2.2 * pad)                                          # room for the label above the interval
        ax.set_ylabel("Success rate (%)")
        ax.grid(True, axis="y", alpha=0.4, linestyle="--")
        ax.set_title(wrapped_title(f"{c.name}, checkpoint {step}: {c.n} episodes per seed"), fontsize=TITLE_FONT_SIZE, fontweight="bold")
        fig.tight_layout()
    return fig


def save_figure(fig, out_dir: Path, stem: str, formats: Sequence[str]) -> List[Path]:
    plt = pyplot()
    written = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        written.append(path)
    plt.close(fig)
    return written


# -- the numbers on disk ----------------------------------------------------------------------------------------------------------------------
def curves_payload(curves: Sequence[Curve], eval_subdir: str, n: int) -> dict:
    return {"rule": RULE, "eval_subdir": eval_subdir, "n_episodes": n,
            "configs": {c.name: {"task": c.task, "model": c.model, "demos": c.demos, "base_demos": c.base_demos, "encoder": c.encoder, "touch": c.touch, "seeds": c.seeds, "steps": c.steps,
                                 "success_rate_by_seed": {str(s): [float(x) for x in c.p[i]] for i, s in enumerate(c.seeds)},
                                 "mean": [float(x) for x in c.mean], "se": [float(x) for x in c.se], "ci95_half_width": [float(x) for x in c.ci95]}
                        for c in curves}}


def table_markdown(curves: Sequence[Curve]) -> str:
    """One row per checkpoint (on the left), one column per configuration: `mean +- SE` in %, `-` where the configuration has no complete point."""
    ordered = [c for _, group in group_panels(curves) for c in group]
    steps = sorted({t for c in ordered for t in c.steps})
    header = "| step | " + " | ".join(f"{panel_title(c.panel)} {c.demos}" for c in ordered) + " |"
    lines = [header, "|---|" + "---|" * len(ordered)]
    for t in steps:
        cells = []
        for c in ordered:
            cells.append(f"{pct(c.mean[c.steps.index(t)])} ± {pct(c.se[c.steps.index(t)])}" if t in c.steps else "-")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    seeds = ", ".join(str(s) for s in ordered[0].seeds)
    lines += ["", f"Success rate in %, mean of seeds {seeds} ± 1 SE across seeds ({ordered[0].n} episodes per seed and checkpoint). {RULE}."]
    return "\n".join(lines) + "\n"


# -- the command ------------------------------------------------------------------------------------------------------------------------------
def resolve_dir(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() or path.exists() else ROOT / value


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, metavar="DIR", help="folder where the figures, curves.json and table.md are written (created if needed)")
    ap.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT, metavar="DIR", help=f"folder that holds the run folders <config>_seed<N> (default {DEFAULT_RUNS_ROOT})")
    ap.add_argument("--glob", nargs="+", default=["*_seed*"], metavar="PATTERN", help="shell patterns on the run folder names inside --runs-root (default '*_seed*'; quote them)")
    ap.add_argument("--seeds", type=int, nargs="+", metavar="N", help="the training seeds to use (default: the seeds that EVERY configuration has); a configuration without one of them is left out")
    ap.add_argument("--eval-subdir", default=DEFAULT_EVAL_SUBDIR, metavar="NAME", help=f"evaluation folder of each run (default {DEFAULT_EVAL_SUBDIR})")
    ap.add_argument("--n-episodes", type=int, default=DEFAULT_N_EPISODES, metavar="N", help=f"episodes per checkpoint (default {DEFAULT_N_EPISODES}): results with fewer are ignored, with more are cut to the first N")
    ap.add_argument("--title", help="title of the figures (small font, wrapped); default: describes the seeds, the band and the number of episodes")
    ap.add_argument("--color-by", choices=COLOR_BY, default="demos", help="`demos` (default): one colour per demos type, a touch run with the colour of its baseline and its own pattern; "
                    "`touch`: one colour per touch variant (no touch grey dashed, E1 blue, E2 teal, E3 orange), for the runs of ONE demos type, e.g. teleop; "
                    "`encoder`: one colour per encoder (no touch grey, MLP blue, CNN red), one panel per (task, model, demos type) with its base, MLP and CNN curves, the touch code as a pattern")
    ap.add_argument("--palette", choices=list(TOUCH_PALETTES), default="slides", help="with `--color-by touch`: `slides` (default: E1 blue, E2 teal, E3 orange), `blue` (three blues, for the MLP runs) "
                    "or `rose` (three roses, for the CNN runs); E1 is the darkest, E3 the lightest, no touch stays grey dashed")
    ap.add_argument("--every", type=int, metavar="N", help="keep only the checkpoints that are a multiple of N (400: the grid of the touch evaluations; default: all)")
    ap.add_argument("--ymax", type=float, metavar="PERCENT", help="top of the y axis in % (default: the highest value drawn, rounded up to the next 10)")
    ap.add_argument("--anatomy-step", type=int, nargs="+", metavar="STEP", help="also draw how the point of this checkpoint is made, one figure per configuration (anatomy_<config>_<step>)")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"], metavar="EXT", help="image formats (default: png pdf)")
    args = ap.parse_args(argv)

    runs_root = resolve_dir(args.runs_root)
    if not runs_root.is_dir():
        raise SystemExit(f"no runs folder {runs_root}")
    runs, skipped = find_runs(runs_root, args.glob)
    if skipped:
        print(f"ignored (the name does not end in _seed<N>): {', '.join(skipped)}")
    if not runs:
        raise SystemExit(f"no run folder matches {args.glob} in {runs_root} (a run folder has a config.json and a name ending in _seed<N>)")
    notes: List[str] = []
    if args.seeds:
        seeds = sorted(set(args.seeds))
    else:
        seeds = sorted(set.intersection(*(set(v) for v in runs.values())))
        for name, found in sorted(runs.items()):
            unused = sorted(set(found) - set(seeds))
            if unused:
                notes.append(f"{name}: seed(s) {unused} not used (not every configuration has them; --seeds chooses)")
    if len(seeds) < 2:
        raise SystemExit(f"at least 2 seeds are needed for an uncertainty; the configurations share {seeds}")
    try:
        curves = build_curves(runs, seeds, args.eval_subdir, args.n_episodes, notes)
    except ValueError as e:
        raise SystemExit(str(e))
    if args.every and curves:
        if args.every < 1:
            raise SystemExit("--every must be at least 1")
        curves = thin(curves, args.every)
    for note in notes:
        print(f"note: {note}")
    if not curves:
        raise SystemExit(f"nothing to plot: no configuration has a checkpoint complete for seeds {seeds} in {args.eval_subdir} with {args.n_episodes} episodes")
    if args.palette != "slides" and args.color_by != "touch":
        raise SystemExit("--palette only goes with --color-by touch")
    if args.color_by == "touch":
        check_color_by_touch(curves)
    elif args.color_by == "encoder":
        check_color_by_encoder(curves)
    else:
        check_color_by_demos(curves)
    anatomy_steps = args.anatomy_step or []
    for c in curves:
        for t in anatomy_steps:
            if t not in c.steps:
                raise SystemExit(f"{c.name}: checkpoint {t} is not complete for every seed (available: {c.steps})")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = Path.cwd() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    title = args.title or default_title(curves, seeds, args.n_episodes)
    written: List[Path] = []
    written += save_figure(figure_overview(curves, title, args.ymax, args.color_by, args.palette), out_dir, "overview", args.formats)
    written += save_figure(figure_per_config(curves, title, args.ymax, args.color_by, args.palette), out_dir, "per_config", args.formats)
    for c in curves:
        for t in anatomy_steps:
            written += save_figure(figure_anatomy(c, t, args.color_by, args.palette), out_dir, f"anatomy_{c.name}_{t}", args.formats)
    (out_dir / "curves.json").write_text(json.dumps(curves_payload(curves, args.eval_subdir, args.n_episodes), indent=2))
    (out_dir / "table.md").write_text(table_markdown(curves))
    written += [out_dir / "curves.json", out_dir / "table.md"]
    print(f"{len(curves)} configuration(s), seeds {seeds}, {args.n_episodes} episodes per checkpoint ({args.eval_subdir}); written in {out_dir}:")
    for path in written:
        print(f"  {path.name}")
    for c in curves:
        print(f"  {c.name}: {len(c.steps)} checkpoints, last {c.steps[-1]}: {pct(c.mean[-1])} ± {pct(c.se[-1])} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
