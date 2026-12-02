"""src/analysis/contrasts.py and scripts/study/contrasts.py: the distributions against scipy, the contrasts against an independent least-squares fit, Holm, the interaction, the script. CPU only."""
import csv
import math

import numpy as np
import pytest

from scripts.study import contrasts as script
from src.analysis import contrasts as C

MODELS = ("pi05", "pi0_fast")


def make_rows(values, task="peg_insert"):
    """values: {(model, demos): [outcomes]} -> run rows as runs.csv has them."""
    rows = []
    for (model, demos), v in values.items():
        for k, x in enumerate(v):
            rows.append({"task": task, "model": model, "mode": "lora", "demos": demos, "seed": 42 + k, "complete": "True", "primary_pct": x})
    return rows


@pytest.fixture
def values():
    rng = np.random.default_rng(3)
    base = {("pi05", "teleop"): 54, ("pi05", "noisy"): 28, ("pi05", "scripted"): 22, ("pi0_fast", "teleop"): 50, ("pi0_fast", "noisy"): 18, ("pi0_fast", "scripted"): 15}
    return {k: list(m + rng.normal(0, 2.5, 3)) for k, m in base.items()}


# -- distributions ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("t, df", [(0.0, 5), (0.5, 4), (1.42, 12), (2.78, 12), (15.0, 12), (-2.2, 3), (3.0, 100)])
def test_the_t_p_value_is_scipy_s(t, df):
    stats = pytest.importorskip("scipy.stats")
    assert C.t_two_sided_p(t, df) == pytest.approx(2 * stats.t.sf(abs(t), df), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("df", [1, 2, 4, 10, 12, 30, 200])
def test_the_critical_value_is_scipy_s(df):
    stats = pytest.importorskip("scipy.stats")
    assert C.t_critical(df) == pytest.approx(stats.t.ppf(0.975, df), rel=1e-9)


@pytest.mark.parametrize("f, d1, d2", [(0.3, 1, 12), (1.0, 1, 12), (4.7, 2, 12), (2.2, 3, 30), (10.0, 1, 4)])
def test_the_f_tail_is_scipy_s(f, d1, d2):
    stats = pytest.importorskip("scipy.stats")
    assert C.f_sf(f, d1, d2) == pytest.approx(stats.f.sf(f, d1, d2), rel=1e-9)


def test_holm_follows_the_step_down_rule_and_keeps_the_order():
    assert C.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert C.holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert C.holm([0.30, 0.01, 0.02]) == pytest.approx([0.30, 0.03, 0.04])
    assert C.holm([0.4, 0.6]) == pytest.approx([0.8, 0.8])
    assert C.holm([0.9, 0.9]) == pytest.approx([1.0, 1.0])


# -- contrasts against an independent least-squares fit -------------------------------------------------------------------------------------
def ols_contrast(values, plus, minus, weights_by_model):
    """Cell-means regression y ~ 0 + cell by lstsq; contrast = sum of weights on the cells; variance from (X'X)^-1 and the residual variance."""
    cells = sorted(values)
    col = {c: i for i, c in enumerate(cells)}
    X, y = [], []
    for c in cells:
        for v in values[c]:
            row = np.zeros(len(cells))
            row[col[c]] = 1.0
            X.append(row)
            y.append(v)
    X, y = np.array(X), np.array(y)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    df = len(y) - len(cells)
    mse = float(((y - X @ beta) ** 2).sum() / df)
    cvec = np.zeros(len(cells))
    for m, w in weights_by_model.items():
        cvec[col[(m, plus)]] += w
        cvec[col[(m, minus)]] -= w
    est = float(cvec @ beta)
    se = math.sqrt(mse * float(cvec @ np.linalg.inv(X.T @ X) @ cvec))
    return est, se, df, mse


def test_pooled_and_per_model_contrasts_equal_the_least_squares_fit(values):
    cells = C.group_runs(make_rows(values))
    mse, df = C.residual_variance(cells)
    res = C.contrast(cells, "noisy", "scripted", mse, df)
    est, se, df_ols, mse_ols = ols_contrast(values, "noisy", "scripted", {"pi05": 0.5, "pi0_fast": 0.5})
    assert df == df_ols == 12 and mse == pytest.approx(mse_ols)
    assert res[C.POOLED]["estimate_pts"] == pytest.approx(est) and res[C.POOLED]["se_pts"] == pytest.approx(se)
    est1, se1, *_ = ols_contrast(values, "noisy", "scripted", {"pi05": 1.0})
    assert res["pi05 (lora)"]["estimate_pts"] == pytest.approx(est1) and res["pi05 (lora)"]["se_pts"] == pytest.approx(se1)


def test_unequal_runs_per_cell_keep_the_equal_weight_per_model_and_the_right_df(values):
    values = dict(values)
    values[("pi0_fast", "scripted")] = values[("pi0_fast", "scripted")][:2]
    values[("pi05", "noisy")] = values[("pi05", "noisy")] + [30.0]
    cells = C.group_runs(make_rows(values))
    mse, df = C.residual_variance(cells)
    res = C.contrast(cells, "noisy", "scripted", mse, df)
    est, se, df_ols, mse_ols = ols_contrast(values, "noisy", "scripted", {"pi05": 0.5, "pi0_fast": 0.5})
    assert df == df_ols == 18 - 6 + 0 and mse == pytest.approx(mse_ols)
    assert res[C.POOLED]["estimate_pts"] == pytest.approx(est) and res[C.POOLED]["se_pts"] == pytest.approx(se)
    assert (res[C.POOLED]["n_plus"], res[C.POOLED]["n_minus"]) == (7, 5)


def test_the_interaction_f_equals_the_nested_model_f_test(values):
    stats = pytest.importorskip("scipy.stats")
    rows = C.group_runs(make_rows(values))
    mse, df = C.residual_variance(rows)
    f, p = (lambda r: (r["interaction_F"], r["interaction_p"]))(C.contrast(rows, "teleop", "noisy", mse, df)[C.POOLED])
    # same contrast, tested as a t statistic on the difference of the two models' differences: F = t^2 with (1, df)
    d = [np.mean(values[(m, "teleop")]) - np.mean(values[(m, "noisy")]) for m in MODELS]
    var = mse * 4 * (1 / 3)
    assert f == pytest.approx((d[0] - d[1]) ** 2 / var) and p == pytest.approx(2 * stats.t.sf(abs(d[0] - d[1]) / math.sqrt(var), df))


def test_exactly_equal_cells_give_no_effect_and_no_division_by_zero():
    cells = C.group_runs(make_rows({(m, d): [10.0, 12.0, 14.0] for m in MODELS for d in ("teleop", "noisy", "scripted")}))
    mse, df = C.residual_variance(cells)
    r = C.contrast(cells, "noisy", "scripted", mse, df)[C.POOLED]
    assert r["estimate_pts"] == 0 and r["p"] == pytest.approx(1.0) and r["ci95_lo_pts"] < 0 < r["ci95_hi_pts"]


def test_without_any_spread_a_difference_has_p_zero():
    rows = make_rows({(m, d): [x, x, x] for m in MODELS for d, x in (("teleop", 50.0), ("noisy", 30.0), ("scripted", 20.0))})
    res, info = C.analyse(rows, "peg_insert")
    assert info["sd"] == 0 and all(r["p"] == 0.0 for r in res if r["view"] == C.POOLED)


# -- table -----------------------------------------------------------------------------------------------------------------------------------
def test_the_table_has_confirmatory_rows_holm_and_an_exploratory_row(values):
    rows, info = C.analyse(make_rows(values), "peg_insert")
    by = {(r["view"], r["contrast"]): r for r in rows}
    assert len(rows) == 9 and info["df"] == 12 and info["n_runs"] == 18
    pooled_noisy, pooled_teleop = by[(C.POOLED, "noisy - scripted")], by[(C.POOLED, "teleop - scripted")]
    assert pooled_noisy["status"] == pooled_teleop["status"] == "confirmatory" and by[("pi05 (lora)", "noisy - scripted")]["status"] == "secondary"
    assert by[(C.POOLED, "teleop - noisy")]["status"] == "exploratory" and by[(C.POOLED, "teleop - noisy")]["p_holm"] is None
    ps = sorted([pooled_noisy["p"], pooled_teleop["p"]])
    assert min(pooled_noisy["p_holm"], pooled_teleop["p_holm"]) == pytest.approx(2 * ps[0]) and max(pooled_noisy["p_holm"], pooled_teleop["p_holm"]) == pytest.approx(max(2 * ps[0], ps[1]))
    assert pooled_teleop["ci95_lo_pts"] < pooled_teleop["estimate_pts"] < pooled_teleop["ci95_hi_pts"]
    assert "pooled | noisy - scripted | confirmatory" in C.contrasts_markdown(rows, info, "peg_insert")


def test_incomplete_runs_are_left_out_and_a_missing_demo_type_drops_the_contrast(values):
    rows = make_rows(values)
    rows[0]["complete"], rows[0]["primary_pct"] = "False", ""
    cells = C.group_runs(rows)
    assert len(cells["pi05 (lora)"]["teleop"]) == 2
    no_noisy = [r for r in make_rows(values) if r["demos"] != "noisy"]
    res, _ = C.analyse(no_noisy, "peg_insert")
    assert {r["contrast"] for r in res} == {"teleop - scripted"}
    with pytest.raises(ValueError):
        C.analyse([], "peg_insert")


def test_a_single_model_has_no_interaction_and_the_pooled_row_is_that_model(values):
    one = [r for r in make_rows(values) if r["model"] == "pi05"]
    res, info = C.analyse(one, "peg_insert")
    pooled = next(r for r in res if r["view"] == C.POOLED and r["contrast"] == "noisy - scripted")
    single = next(r for r in res if r["view"] == "pi05 (lora)" and r["contrast"] == "noisy - scripted")
    assert info["df"] == 6 and pooled["interaction_p"] is None and pooled["estimate_pts"] == pytest.approx(single["estimate_pts"]) and pooled["p"] == pytest.approx(single["p"])


def test_a_task_is_analysed_alone(values):
    rows = make_rows(values, "peg_insert") + make_rows({k: [v + 50 for v in vs] for k, vs in values.items()}, "gear_mesh")
    a, _ = C.analyse(rows, "peg_insert")
    b, _ = C.analyse(rows, "gear_mesh")
    assert [r["estimate_pts"] for r in a] == pytest.approx([r["estimate_pts"] for r in b]) and {r["task"] for r in a} == {"peg_insert"}


# -- script ----------------------------------------------------------------------------------------------------------------------------------
def test_the_script_reads_runs_csv_and_writes_the_two_files(values, tmp_path, capsys):
    columns = ("run", "task", "model", "mode", "demos", "seed", "window", "n_checkpoints", "n_expected", "complete", "primary_pct")      # as runs.csv
    path = tmp_path / "runs.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in make_rows(values):
            w.writerow({**{c: "" for c in columns}, **r})
    assert script.main(["--runs-csv", str(path), "--out", str(tmp_path / "o")]) == 0
    out = list(csv.DictReader(open(tmp_path / "o" / "contrasts.csv")))
    assert len(out) == 9 and list(out[0]) == list(C.COLUMNS) and {r["task"] for r in out} == {"peg_insert"}
    assert "pooled | teleop - scripted | confirmatory" in (tmp_path / "o" / "contrasts.md").read_text()
    assert "residual SD" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        script.main(["--runs-csv", str(path), "--out", str(tmp_path / "o2"), "--task", "nothing"])
