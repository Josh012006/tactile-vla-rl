"""The extracted touch features (src/touch/extract.py, src/touch/feature_stats.py): values on hand-made windows, shapes, bounds, padding, z-score, the statistics file."""
import json

import numpy as np
import pytest

from src.touch import extract as X
from src.touch import feature_stats as FS
from src.touch.history import episode_window_index

L = X.WINDOW
rng = np.random.default_rng(0)


def tactile_window(n=3, value=0.0):
    return np.full((n, L, 2, 7, 4), value, dtype=np.float64)


def force_window(n=3):
    return np.zeros((n, L, 3), dtype=np.float64)


def test_the_layout_dimensions():
    assert X.dim(True, True) == 133 and X.vector_dim(True, True) == 21 and X.grid_dim(True) == 112
    assert X.dim(False, True) == 123 and X.vector_dim(False, True) == 11
    assert X.dim(True, False) == 10 and X.vector_dim(True, False) == 10 and X.grid_dim(False) == 0
    assert X.NAMES == tuple(f.name for f in X.FEATURES) and len(X.FEATURES) == 14
    assert [f.name for f in X.layout(True, True)][-2:] == ["taxel_force", "taxel_contrast"]      # the image channels come last


def test_no_contact_gives_zeros_without_division_by_zero():
    f = X.compute(tactile_window(), force_window())
    for name in ("force_vec", "force_norm", "force_lat_ratio", "force_delta", "win_force_mean", "win_force_std", "taxel_total", "taxel_asym", "taxel_cop", "taxel_area",
                 "win_taxel_mean", "win_taxel_std", "taxel_force", "taxel_contrast"):
        assert np.all(f[name] == 0), name


def test_lateral_ratio_uses_the_normal_axis_and_is_capped():
    w = force_window(2)
    w[0, :, :] = [3.0, 0.0, 5.0]                           # normal = z: lateral 3 / (5 + 1)
    w[1, :, :] = [30.0, 0.0, 1.0]                          # very lateral: capped
    r = X.compute(None, w, normal_axis=2)["force_lat_ratio"][:, 0]
    assert r[0] == pytest.approx(0.5 / 3.0) and r[1] == pytest.approx(1.0)
    r0 = X.compute(None, w, normal_axis=0)["force_lat_ratio"][:, 0]                 # another normal axis changes the answer
    assert r0[0] != pytest.approx(r[0])


def test_force_delta_and_window_statistics():
    w = force_window(1)
    w[0, -1] = [0.0, 0.0, 4.0]
    f = X.compute(None, w)
    assert f["force_delta"][0, 2] == pytest.approx(np.log1p(4.0))
    assert f["force_vec"][0, 2] == pytest.approx(np.log1p(4.0))
    assert f["win_force_mean"][0, 0] == pytest.approx(np.log1p(4.0 / L))
    assert f["win_force_std"][0, 0] > 0
    steady = force_window(1) + [1.0, 2.0, 3.0]
    g = X.compute(None, steady)
    assert np.all(g["force_delta"] == 0) and g["win_force_std"][0, 0] == pytest.approx(0.0)


def test_taxel_features_on_one_loaded_finger():
    t = tactile_window(1)
    t[0, -1, 0, 0, 0] = 2.0                                  # finger 0, row 0, col 0 (a corner)
    f = X.compute(t, None)
    assert f["taxel_asym"][0, 0] == pytest.approx(1.0)                              # all the load is on finger 0
    assert f["taxel_cop"][0, 0] == pytest.approx(-1.0) and f["taxel_cop"][0, 1] == pytest.approx(-1.0)
    assert np.all(f["taxel_cop"][0, 2:] == 0)                                       # the other finger has no contact
    assert f["taxel_area"][0, 0] == pytest.approx(1 / 28) and f["taxel_area"][0, 1] == 0
    assert f["taxel_total"][0, 0] == pytest.approx(np.log1p(2.0))
    assert f["taxel_contrast"].reshape(2, 7, 4)[0, 0, 0] == pytest.approx(2.0 / (2.0 + X.CONTACT_FLOOR_N))   # appeared this step
    assert np.count_nonzero(f["taxel_contrast"]) == 1


def test_contrast_is_signed_bounded_and_zero_under_the_floor():
    t = tactile_window(1)
    t[0, -2] = 3.0
    t[0, -1] = 1.0
    c = X.compute(t, None)["taxel_contrast"]
    assert np.all(c < 0) and np.all(c >= -1)
    low = tactile_window(1, 0.05)
    low[0, -1] = 0.09
    assert np.all(X.compute(low, None)["taxel_contrast"] == 0)


def test_bounds_on_random_windows():
    t = rng.gamma(1.0, 2.0, size=(64, L, 2, 7, 4)) * (rng.random((64, L, 2, 7, 4)) < 0.6)
    w = rng.normal(0, 5, size=(64, L, 3))
    f = X.compute(t, w)
    assert np.all(np.abs(f["taxel_cop"]) <= 1 + 1e-9) and np.all(np.abs(f["taxel_asym"]) <= 1 + 1e-9)
    assert np.all((f["force_lat_ratio"] >= 0) & (f["force_lat_ratio"] <= 1))
    assert np.all((f["taxel_area"] >= 0) & (f["taxel_area"] <= 1))
    assert np.all(np.abs(f["taxel_contrast"]) <= 1 + 1e-9)
    assert all(np.all(np.isfinite(v)) for v in f.values())
    assert {k: v.shape[1] for k, v in f.items()} == {x.name: x.size for x in X.FEATURES}


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="no signal"):
        X.compute()
    with pytest.raises(ValueError, match="window"):
        X.compute(np.zeros((2, 2, 7, 4)), None)
    with pytest.raises(ValueError, match="negative"):
        X.compute(tactile_window() - 1.0, None)
    bad = force_window()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        X.compute(None, bad)
    with pytest.raises(ValueError, match="normal_axis"):
        X.compute(None, force_window(), normal_axis=3)


def test_normalise_standardises_clips_and_zeroes_constants():
    raw = {"force_vec": np.array([[1.0, 2.0, 100.0]]), "force_lat_ratio": np.array([[0.4]])}
    out = X.normalise(raw, {"force_vec": np.array([0.0, 2.0, 0.0])}, {"force_vec": np.array([1.0, 0.0, 1.0])})
    assert out["force_vec"].tolist() == [[1.0, 0.0, X.Z_CLIP]]                      # std 0 -> 0, clipped to +-10
    assert out["force_lat_ratio"][0, 0] == 0.4                                      # no z-score: untouched


def make_episodes(n=4, steps=40):
    out = []
    for _ in range(n):
        t = rng.gamma(1.0, 2.0, size=(steps, 2, 7, 4)) * (rng.random((steps, 2, 7, 4)) < 0.5)
        f = rng.normal(0, 2, size=(steps, 3)) + [0.0, 0.0, 5.0]
        out.append((t, f))
    return out


def write_demos(folder, episodes):
    folder.mkdir(parents=True, exist_ok=True)
    for i, (t, f) in enumerate(episodes):
        np.savez(folder / f"ep_{i:03d}.npz", tactile=t.astype(np.float32), ft_force=f.astype(np.float32), image=np.zeros((len(t), 2, 2, 3), np.uint8))


def test_statistics_file_roundtrip_and_values(tmp_path):
    episodes = make_episodes()
    write_demos(tmp_path / "demos", episodes)
    stats, survey = FS.compute_for_folder(tmp_path / "demos", survey_bins=5)
    assert stats.episodes == 4 and stats.steps == 160 and stats.normal_axis == 2
    assert set(stats.mean) == {f.name for f in X.FEATURES if f.norm == "z"}
    # the mean of a feature over the set is the mean of the features of every window, built the way training builds them
    wins = np.concatenate([e[0][episode_window_index(len(e[0]), L)] for e in episodes])
    fwin = np.concatenate([e[1][episode_window_index(len(e[1]), L)] for e in episodes])
    expect = X.compute(wins.astype(np.float32).astype(np.float64), fwin.astype(np.float32).astype(np.float64), normal_axis=2)
    assert stats.mean["taxel_force"] == pytest.approx(expect["taxel_force"].mean(axis=0), abs=1e-6)
    assert stats.std["force_vec"] == pytest.approx(expect["force_vec"].std(axis=0), abs=1e-6)
    assert survey["taxel_force"]["bin_mean"].shape == (5, 56) and survey["force_vec"]["eta2"].shape == (3,)
    path = stats.save(tmp_path / "out" / "stats.json")
    again = FS.load(path)
    assert again.normal_axis == 2 and again.mean["taxel_force"] == pytest.approx(stats.mean["taxel_force"])
    z = X.extract(wins[:5], fwin[:5], again, True, True)
    assert z.shape == (5, 133) and z.dtype == np.float32 and np.all(np.abs(z) <= X.Z_CLIP)


def test_statistics_with_other_constants_are_refused(tmp_path):
    write_demos(tmp_path / "demos", make_episodes(2))
    stats, _ = FS.compute_for_folder(tmp_path / "demos")
    path = stats.save(tmp_path / "s.json")
    raw = json.loads(path.read_text())
    raw["constants"]["window"] = 4
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="write them again"):
        FS.load(path)


def test_statistics_need_the_signal_the_model_reads(tmp_path):
    folder = tmp_path / "demos"
    folder.mkdir()
    for i, (t, f) in enumerate(make_episodes(2)):
        np.savez(folder / f"ep_{i}.npz", ft_force=f.astype(np.float32))
    stats, _ = FS.compute_for_folder(folder)
    stats.require(True, False, "test")
    with pytest.raises(ValueError):
        stats.require(False, True, "test")


def test_a_mixed_set_is_refused(tmp_path):
    folder = tmp_path / "demos"
    folder.mkdir()
    (t0, f0), (t1, f1) = make_episodes(2)
    np.savez(folder / "ep_0.npz", tactile=t0.astype(np.float32), ft_force=f0.astype(np.float32))
    np.savez(folder / "ep_1.npz", ft_force=f1.astype(np.float32))
    with pytest.raises(ValueError, match="do not mix"):
        FS.compute_for_folder(folder)
