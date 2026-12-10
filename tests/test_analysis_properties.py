"""Tests of src/analysis/properties.py and scripts/study/demo_properties.py on synthetic demonstrations (no cluster data needed)."""
import numpy as np
import pytest

from src.analysis import properties as P


def fake_demo(T=60, x0=4.0, y0=3.0, z0=30.0, push=0.0, noise=0.0, seed=0, force=0.0):
    """A straight descent from (x0, y0, z0) mm to the seated pose, offsets in metres, arrays with the names of a demonstration file."""
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, T)[:, None]
    off = (np.array([[x0, y0, z0]]) * (1 - u)) / 1000.0
    off = off + rng.normal(0, noise, off.shape) / 1000.0
    q = np.cumsum(np.full((T, 7), 0.002), axis=0) + rng.normal(0, noise * 1e-3, (T, 7))
    act = q + 0.01 + push
    f = np.zeros((T, 3))
    f[:, 2] = force
    return {"actions": np.hstack([act, np.zeros((T, 1))]), "joint_position": q, "peg_socket_offset": off, "ft_force": f}


def save(path, d):
    np.savez(path, **d, prompt=np.array("x"), seed=np.array(0))


def test_load_cuts_observations_to_the_actions(tmp_path):
    d = fake_demo()
    d["joint_position"] = np.vstack([d["joint_position"], d["joint_position"][-1:]])            # T + 1 rows, as in a rollout file
    d["peg_socket_offset"] = np.vstack([d["peg_socket_offset"], d["peg_socket_offset"][-1:]])
    d["ft_force"] = np.vstack([d["ft_force"], d["ft_force"][-1:]])
    save(tmp_path / "ep_0000_seed1.npz", d)
    x = P.load_demo(tmp_path / "ep_0000_seed1.npz")
    assert x["act"].shape == (60, 7) and x["q"].shape == (60, 7) and x["off"].shape == (60, 3) and x["force"].shape == (60,)
    assert x["off"][0, 0] == pytest.approx(4.0)                                                  # metres to millimetres


def test_straight_descent_values(tmp_path):
    save(tmp_path / "a.npz", fake_demo(force=2.0))
    d = P.load_demo(tmp_path / "a.npz")
    m = P.demo_metrics(d, "peg_insert")
    assert m["steps"] == 60 and m["steps_frac"] == pytest.approx(60 / 150)
    assert m["init_xy_n"] == pytest.approx(5.0 / 2.5)                                             # hypot(4, 3) = 5 mm
    assert m["init_h"] == pytest.approx(30.0)                                                     # success height of the peg: 1 mm
    assert m["path_eff"] == pytest.approx(1.0, abs=1e-6)                                          # straight line
    assert m["reversals"] == 0.0
    assert m["has_contact"] == 0.0 and np.isnan(m["t_contact"]) and m["spikes"] == 0.0            # 2 N is under both thresholds
    assert m["final_xy_n"] == pytest.approx(0.0, abs=1e-9)
    assert m["band_lt2"] + m["band_2_10"] + m["band_10_25"] + m["band_ge25"] == pytest.approx(1.0)
    assert m["lead_mrad"] == pytest.approx(10.0, abs=1e-6)                                        # target - position = 0.01 rad
    assert m["jerk_mrad"] == pytest.approx(0.0, abs=1e-9)
    assert m["disp_mean_mrad"] == pytest.approx(np.sqrt(7) * 2.0, rel=1e-6)
    assert P.sanity(d, "peg_insert")["final_ok"] == 1.0


def test_height_uses_the_task_success_height(tmp_path):
    save(tmp_path / "a.npz", fake_demo(z0=30.0))
    d = P.load_demo(tmp_path / "a.npz")
    assert P.demo_metrics(d, "nut_thread")["init_h"] == pytest.approx(30.0 / 0.75)


def test_reversal_and_contact_and_spikes(tmp_path):
    d = fake_demo(T=60, z0=30.0)
    off = d["peg_socket_offset"].copy()
    off[40:44, 2] += 0.004 * np.arange(1, 5)                                                       # a rise of 4 mm over 4 steps after engagement
    d["peg_socket_offset"] = off
    f = np.zeros((60, 3))
    f[10:12, 2] = 12.0
    f[30:33, 2] = 15.0
    d["ft_force"] = f
    save(tmp_path / "a.npz", d)
    m = P.demo_metrics(P.load_demo(tmp_path / "a.npz"), "peg_insert")
    assert m["reversals"] >= 1.0
    assert m["spikes"] == 2.0
    assert m["t_contact"] == 10.0 and m["has_contact"] == 1.0
    assert m["force_peak"] == pytest.approx(15.0)


def test_dtw_and_bins():
    a = np.linspace(0, 1, 20)[:, None] * np.ones((1, 3))
    assert P.dtw(a, a) == 0.0
    assert P.dtw(a, a + 0.1) > 0.0
    xy = np.array([0.0, 1.5, 100.0])
    h = np.array([0.5, 3.0, 1000.0])
    b = P.bin_index(xy, h)
    assert b.min() >= 0 and b.max() == P.NB_BINS - 1 and len(set(b)) == 3


def test_eta_squared_and_rank():
    rng = np.random.default_rng(0)
    labels = ["a"] * 50 + ["b"] * 50 + ["c"] * 50
    separated = np.concatenate([rng.normal(m, 0.1, 50) for m in (0, 5, 10)])
    same = rng.normal(0, 1, 150)
    assert P.eta_squared(separated, labels) > 0.99
    assert P.eta_squared(same, labels) < 0.1
    assert np.isnan(P.eta_squared(np.ones(150), labels))
    base = rng.normal(0, 1, 150)
    table = np.column_stack([base, base * 2 + rng.normal(0, 0.01, 150), -base + rng.normal(0, 0.01, 150), rng.normal(0, 1, 150)])
    r = P.effective_rank(table, ["a", "b", "c", "d"])
    assert r["n80"] <= 2 and len(r["columns"]) == 4


def test_set_level_and_bootstrap():
    rng = np.random.default_rng(1)
    # build the arrays directly (what load_demo returns)
    demos = []
    for i in range(12):
        d = fake_demo(T=50 + i, x0=1 + i % 5, y0=2, z0=20 + i, seed=i, noise=0.02)
        demos.append({"act": d["actions"][:, :7], "q": d["joint_position"], "off": d["peg_socket_offset"] * 1000.0, "force": np.linalg.norm(d["ft_force"], axis=1)})
    arr = P.set_arrays(demos, "peg_insert")
    assert arr["table"].shape == (12, len(P.PER_DEMO))
    est = P.bootstrap(arr, 50, rng)
    assert set(est) == set(P.ALL_METRICS)
    v, lo, hi = est["steps"]
    assert lo <= v <= hi
    assert est["init_h_range"][0] == pytest.approx(11.0, abs=0.3)                                      # z0 from 20 to 31 mm, success height 1 mm
    assert 0 < est["occupancy"][0] <= 1
    assert est["steps_cv"][0] > 0


def test_command_end_to_end(tmp_path, monkeypatch, capsys):
    from scripts.study import demo_properties as S
    root = tmp_path / "demos"
    for task_folder in ("ForgePegInsert",):
        for kind, push in (("scripted", 0.0), ("noisy", 0.01), ("teleop", 0.03)):
            folder = root / f"{task_folder}_Robotiq_{kind}"
            folder.mkdir(parents=True)
            for i in range(8):
                suffix = "_noisy" if kind == "noisy" and i % 3 == 0 else ""                                 # noise injected in some episodes of the noisy set
                save(folder / f"ep_{i:04d}_seed{i}{suffix}.npz", fake_demo(T=50 + 5 * (kind == "teleop") + i, x0=1 + i % 4, y0=2, z0=20 + i, push=push, noise=0.03, seed=i, force=3.0 * (kind == "teleop")))
    cells = tmp_path / "cells.csv"
    cells.write_text("task,model,mode,demos,n_runs,seeds,mean_pct,sd_pct,se_pct,ci95_halfwidth_pct,min_pct,max_pct,n_runs_incomplete\n"
                     "peg_insert,pi05,lora,teleop,3,42 43 44,54.4,2.8,1.6,7,51,57,0\n")
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["demo_properties", "--demos-root", str(root), "--out", str(out), "--tasks", "peg_insert", "--n-demos", "8", "--n-boot", "30", "--cells-csv", str(cells)])
    S.main()
    text = (out / "table.md").read_text()
    assert "## peg_insert" in text and "SFT success rate" in text and "54.4" in text and "eta squared" in text
    assert "the noisy set cut in two" in text and "noisy, injected (n=3)" in text and "noisy, without injection (n=5)" in text
    for f in ("per_demo.csv", "sets.csv", "ranking.csv", "rank.csv", "noisy_split.csv", "checks.csv"):
        assert (out / f).exists()
    assert len((out / "per_demo.csv").read_text().strip().splitlines()) == 1 + 24


def test_warns_when_cells_csv_is_missing_or_does_not_match(tmp_path, monkeypatch, capsys):
    from scripts.study import demo_properties as S
    root = tmp_path / "demos"
    for kind in ("scripted", "teleop"):
        folder = root / f"ForgePegInsert_Robotiq_{kind}"
        folder.mkdir(parents=True)
        for i in range(5):
            save(folder / f"ep_{i:04d}_seed{i}.npz", fake_demo(T=50 + i, seed=i, noise=0.03))
    base = ["demo_properties", "--demos-root", str(root), "--tasks", "peg_insert", "--sets", "scripted", "teleop", "--n-demos", "5", "--n-boot", "20"]
    monkeypatch.setattr("sys.argv", base + ["--out", str(tmp_path / "a"), "--cells-csv", str(tmp_path / "nope.csv")])
    S.main()
    assert "does not exist" in capsys.readouterr().out
    other = tmp_path / "cells.csv"
    other.write_text("task,model,mode,demos,n_runs,seeds,mean_pct,sd_pct,se_pct,ci95_halfwidth_pct,min_pct,max_pct,n_runs_incomplete\n"
                     "gear_mesh,pi05,lora,teleop,3,42 43 44,10,1,1,1,9,11,0\n")
    monkeypatch.setattr("sys.argv", base + ["--out", str(tmp_path / "b"), "--cells-csv", str(other)])
    S.main()
    assert "has no row for task 'peg_insert'" in capsys.readouterr().out
