"""Confirmatory contrasts between demonstration types (docs/studies/q1_demo_properties.md, section 5). Numpy only; no scipy.

Data: the run-level outcomes (one number per training run: the mean success rate over the checkpoints of the window, `primary_pct` of runs.csv), of ONE task.
Model: the cell means, one cell per (model, demonstration type), with one common residual variance MSE = sum of squared deviations from the cell means / sum (n - 1) (degrees of freedom
df = number of runs - number of cells). It is the two-way model `outcome ~ model * demos`, the interaction included, so a contrast of one model uses the same MSE as the others.

Contrast `plus - minus` (e.g. noisy - scripted):
    per model   difference of the two cell means; SE = sqrt(MSE (1/n_plus + 1/n_minus)); t with df degrees of freedom
    pooled      mean over the models of the per-model differences (each model weighs the same, whatever its number of runs); SE = sqrt(MSE sum_m (1/M)^2 (1/n_plus,m + 1/n_minus,m))
    interaction F test that the contrast is the same in every model: F = [sum_m (d_m - dbar_w)^2 / c_m] / ((M - 1) MSE), c_m = 1/n_plus,m + 1/n_minus,m, dbar_w the mean of the d_m weighted by 1/c_m,
                with (M - 1, df) degrees of freedom. Only with 2 models or more.
Confidence intervals: estimate +- t[0.975, df] SE. p-values: two-sided, exact (Student). Holm correction over the confirmatory contrasts of each view (pooled; each model).
The confirmatory contrasts are CONFIRMATORY = (noisy - scripted, teleop - scripted), read on the pooled estimate; teleop - noisy is EXPLORATORY (no correction). The per-model rows are secondary.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

CONFIRMATORY: Tuple[Tuple[str, str], ...] = (("noisy", "scripted"), ("teleop", "scripted"))
EXPLORATORY: Tuple[Tuple[str, str], ...] = (("teleop", "noisy"),)
POOLED = "pooled"
COLUMNS = ("task", "view", "contrast", "status", "estimate_pts", "se_pts", "df", "t", "p", "p_holm", "ci95_lo_pts", "ci95_hi_pts", "n_plus", "n_minus", "interaction_F", "interaction_p")


# -- Student and F distributions (regularised incomplete beta, Lentz continued fraction) --------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    tiny, eps = 1e-300, 1e-15
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """P(|T| >= |t|) for Student's T with df degrees of freedom."""
    if math.isinf(t):
        return 0.0
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def t_critical(df: float, level: float = 0.95) -> float:
    """t such that P(|T| >= t) = 1 - level (bisection on t_two_sided_p)."""
    lo, hi, target = 0.0, 1.0, 1.0 - level
    while t_two_sided_p(hi, df) > target:
        hi *= 2.0
        if hi > 1e9:
            raise ValueError("t_critical does not converge")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if t_two_sided_p(mid, df) > target else (lo, mid)
    return 0.5 * (lo + hi)


def f_sf(f: float, d1: float, d2: float) -> float:
    """P(F >= f) for Fisher's F with (d1, d2) degrees of freedom."""
    if f <= 0.0:
        return 1.0
    return betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * f))


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the order given."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    out = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        out[i] = running
    return out


# -- the model ---------------------------------------------------------------------------------------------------------------------------------
Cells = Dict[str, Dict[str, List[float]]]          # model -> demonstration type -> run outcomes


def group_runs(rows: Iterable[Mapping], task: Optional[str] = None) -> Cells:
    """Cells {model: {demos: [primary outcome of each complete run]}} of the run rows (`runs.csv`, or `run_rows`) of one task. The model label is `<model> (<mode>)`."""
    cells: Cells = {}
    for r in rows:
        if task is not None and r["task"] != task:
            continue
        if str(r["complete"]) != "True" or r["primary_pct"] in (None, ""):
            continue
        cells.setdefault(f"{r['model']} ({r['mode']})", {}).setdefault(str(r["demos"]), []).append(float(r["primary_pct"]))
    return cells


def residual_variance(cells: Cells) -> Tuple[float, int]:
    """(MSE, df): pooled within-cell variance of all the cells and its degrees of freedom."""
    ss, df = 0.0, 0
    for by_demos in cells.values():
        for v in by_demos.values():
            if len(v) > 1:
                mean = sum(v) / len(v)
                ss += sum((x - mean) ** 2 for x in v)
                df += len(v) - 1
    if df == 0:
        raise ValueError("no cell has two runs: no residual variance")
    return ss / df, df


def _mean(v: Sequence[float]) -> float:
    return sum(v) / len(v)


def _stats(est: float, var: float, df: int) -> Dict[str, float]:
    se = math.sqrt(var)
    if se == 0.0:
        t, p = (math.copysign(math.inf, est) if est else 0.0), (0.0 if est else 1.0)
    else:
        t = est / se
        p = t_two_sided_p(t, df)
    half = t_critical(df) * se
    return {"estimate_pts": est, "se_pts": se, "df": df, "t": t, "p": p, "ci95_lo_pts": est - half, "ci95_hi_pts": est + half}


def contrast(cells: Cells, plus: str, minus: str, mse: float, df: int) -> Dict[str, Dict[str, object]]:
    """The contrast `plus - minus` per model and pooled, with the interaction test. Models lacking either cell are left out (and named in `left_out` of the pooled row)."""
    per: Dict[str, Dict[str, object]] = {}
    used: List[Tuple[str, float, float, int, int]] = []
    left_out = []
    for model, by_demos in sorted(cells.items()):
        if plus not in by_demos or minus not in by_demos:
            left_out.append(model)
            continue
        a, b = by_demos[plus], by_demos[minus]
        d, c = _mean(a) - _mean(b), 1.0 / len(a) + 1.0 / len(b)
        used.append((model, d, c, len(a), len(b)))
        per[model] = {**_stats(d, mse * c, df), "n_plus": len(a), "n_minus": len(b)}
    if not used:
        raise ValueError(f"no model has both {plus} and {minus}")
    m = len(used)
    pooled = _stats(sum(d for _, d, _, _, _ in used) / m, mse * sum(c for _, _, c, _, _ in used) / m ** 2, df)
    pooled.update({"n_plus": sum(u[3] for u in used), "n_minus": sum(u[4] for u in used), "left_out": left_out, "interaction_F": None, "interaction_p": None})
    if m >= 2 and mse > 0:
        w = [1.0 / c for _, _, c, _, _ in used]
        dbar = sum(wi * d for wi, (_, d, _, _, _) in zip(w, used)) / sum(w)
        f = sum(wi * (d - dbar) ** 2 for wi, (_, d, _, _, _) in zip(w, used)) / ((m - 1) * mse)
        pooled["interaction_F"], pooled["interaction_p"] = f, f_sf(f, m - 1, df)
    per[POOLED] = pooled
    return per


def analyse(rows: Iterable[Mapping], task: Optional[str] = None) -> Tuple[List[dict], Dict[str, float]]:
    """All the rows of the contrast table of one task and {"mse", "sd", "df", "n_runs"}. Holm over the confirmatory contrasts within each view (pooled, and each model)."""
    cells = group_runs(rows, task)
    if not cells:
        raise ValueError("no complete run")
    mse, df = residual_variance(cells)
    out: List[dict] = []
    views: Dict[str, List[dict]] = {}
    for status, pairs in (("confirmatory", CONFIRMATORY), ("exploratory", EXPLORATORY)):
        for plus, minus in pairs:
            try:
                res = contrast(cells, plus, minus, mse, df)
            except ValueError:
                continue
            for view, r in res.items():
                label = status if (status == "exploratory" or view == POOLED) else "secondary"
                row = {"task": task or "", "view": view, "contrast": f"{plus} - {minus}", "status": label, "p_holm": None, "interaction_F": None, "interaction_p": None}
                row.update({k: r[k] for k in ("estimate_pts", "se_pts", "df", "t", "p", "ci95_lo_pts", "ci95_hi_pts", "n_plus", "n_minus")})
                if view == POOLED:
                    row["interaction_F"], row["interaction_p"] = r["interaction_F"], r["interaction_p"]
                out.append(row)
                if status == "confirmatory":
                    views.setdefault(view, []).append(row)
    for rows_of_view in views.values():
        for row, adj in zip(rows_of_view, holm([r["p"] for r in rows_of_view])):
            row["p_holm"] = adj
    n_runs = sum(len(v) for by in cells.values() for v in by.values())
    return out, {"mse": mse, "sd": math.sqrt(mse), "df": df, "n_runs": n_runs}


def contrasts_markdown(rows: Sequence[Mapping], info: Mapping[str, float], task: str = "") -> str:
    def fmt_p(p):
        return "" if p is None else ("<0.0001" if p < 1e-4 else f"{p:.4f}")
    lines = [f"Task {task}: contrasts of the run-level primary outcome (percentage points); residual SD {info['sd']:.2f} points, {info['df']} degrees of freedom, {info['n_runs']} runs.",
             "Confirmatory: the pooled rows (Holm over the two contrasts). The per-model rows are secondary; teleop - noisy is exploratory (no correction).", "",
             "| view | contrast | status | estimate [95 % CI] | t (df) | p | p Holm | interaction p |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['view']} | {r['contrast']} | {r['status']} | {r['estimate_pts']:+.1f} [{r['ci95_lo_pts']:+.1f}, {r['ci95_hi_pts']:+.1f}] | {r['t']:.2f} ({r['df']}) | "
                     f"{fmt_p(r['p'])} | {fmt_p(r['p_holm'])} | {fmt_p(r['interaction_p'])} |")
    return "\n".join(lines) + "\n"
