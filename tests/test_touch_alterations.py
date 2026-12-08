"""The touch statistics, the `constant` control, the alterations of the taxels (src/touch/stats.py, src/touch/perturb.py) and what carries them into the SFT and the evaluation. numpy only."""
import argparse
import json

import numpy as np
import pytest

from src.algos import demos as demos_mod
from src.algos import sft
from src.envs import protocol as P
from src.touch import perturb as PT
from src.touch import stats as ST
from src.touch.features import TouchSpec, required_keys
from test_client_server import Running, servers  # noqa: F401  (the `servers` fixture)
from test_sft_demos import write_demo


def arrays(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return {"wrist_force": rng.normal(size=(n, 3)) * np.array([1.0, 2.0, 3.0]), "grip_effort": rng.random(n) * 5,
            "taxels": np.abs(rng.normal(size=(n, 2, 7, 4))) * np.linspace(0.5, 4.0, 56).reshape(2, 7, 4)}


def stats_file(tmp_path, name="teleop.json", **kw):
    return ST.TouchStats.from_arrays(arrays(**kw), "demos/x", 5).save(tmp_path / name)


# -- the statistics file -------------------------------------------------------------------------------------------------------------
def test_the_statistics_are_per_channel_in_raw_units_and_after_the_map(tmp_path):
    a = arrays()
    s = ST.TouchStats.from_arrays(a, "demos/x", 5)
    taxels = a["taxels"].reshape(40, -1)
    assert s.signals["taxels"]["raw_mean"].shape == (56,) and s.signals["wrist_force"]["raw_std"].shape == (3,) and s.signals["grip_effort"]["log_mean"].shape == (1,)
    np.testing.assert_allclose(s.signals["taxels"]["raw_std"], taxels.std(0))
    np.testing.assert_allclose(s.signals["taxels"]["log_mean"], np.log1p(taxels).mean(0))             # positive readings: sign(x) * log1p(|x|) = log1p(x)
    np.testing.assert_allclose(s.signals["wrist_force"]["log_mean"], (np.sign(a["wrist_force"]) * np.log1p(np.abs(a["wrist_force"]))).mean(0))
    assert (s.episodes, s.steps) == (5, 40)


def test_the_file_round_trips_and_is_read_once_per_version(tmp_path):
    path = stats_file(tmp_path)
    again = ST.load(path)
    assert ST.load(path) is again and again.source == "demos/x"
    np.testing.assert_allclose(again.signals["taxels"]["raw_std"], ST.TouchStats.from_arrays(arrays()).signals["taxels"]["raw_std"], rtol=1e-12)
    assert json.loads(path.read_text())["version"] == ST.VERSION
    assert list(json.loads(path.read_text())["signals"]) == ["wrist_force", "grip_effort", "taxels"]   # the order of the vector


def test_a_bad_statistics_file_is_refused_with_its_remedy(tmp_path):
    with pytest.raises(FileNotFoundError, match="compute_touch_stats"):
        ST.load(tmp_path / "none.json")
    (tmp_path / "old.json").write_text(json.dumps({"version": 0, "signals": {}}))
    with pytest.raises(ValueError, match="not a touch statistics file"):
        ST.load(tmp_path / "old.json")
    with pytest.raises(ValueError, match="unknown signal"):
        ST.TouchStats.from_arrays({"nope": np.zeros((3, 1))})
    with pytest.raises(ValueError, match="must be"):
        ST.TouchStats.from_arrays({"taxels": np.zeros((3, 10))})
    with pytest.raises(ValueError, match="non-finite"):
        ST.TouchStats.from_arrays({"grip_effort": np.array([1.0, np.nan])})


def test_the_constant_vector_follows_the_layout_of_the_touch_vector(tmp_path):
    s = ST.load(stats_file(tmp_path))
    v = s.constant_vector(("wrist_force", "grip_effort", "taxels"))
    assert v.shape == (60,) and v.dtype == np.float32
    np.testing.assert_allclose(v[:3], s.signals["wrist_force"]["log_mean"], rtol=1e-6)
    np.testing.assert_allclose(v[3:4], s.signals["grip_effort"]["log_mean"], rtol=1e-6)
    np.testing.assert_allclose(v[4:], s.signals["taxels"]["log_mean"], rtol=1e-6)
    partial = ST.TouchStats.from_arrays({"taxels": arrays()["taxels"]})
    assert partial.constant_vector(("taxels",)).shape == (56,)
    with pytest.raises(ValueError, match="recorded without them"):
        partial.constant_vector(("wrist_force", "taxels"), "action_head")


def test_statistics_of_a_demonstration_folder_count_every_step_and_refuse_a_mix(tmp_path):
    folder = tmp_path / "ForgePegInsert_Robotiq_teleop"
    for i, steps in enumerate((6, 4, 5)):
        write_demo(folder, f"ep_{i:04d}_seed{i}.npz", steps, seed=i)
    s = ST.compute_for_folder(folder)
    assert (s.episodes, s.steps) == (3, 15) and s.has("wrist_force", "grip_effort", "taxels")
    first_two = ST.compute_for_folder(folder, max_episodes=2)
    assert (first_two.episodes, first_two.steps) == (2, 10)
    mixed = tmp_path / "mixed"
    write_demo(mixed, "ep_0000_seed0.npz", 5, seed=0)
    write_demo(mixed, "ep_0001_seed1.npz", 5, seed=1, tactile=False)
    with pytest.raises(ValueError, match="do not mix"):
        ST.compute_for_folder(mixed)
    bare = tmp_path / "bare"
    write_demo(bare, "ep_0000_seed0.npz", 5, seed=0, tactile=False)
    assert not ST.compute_for_folder(bare).has("taxels") and ST.compute_for_folder(bare).has("wrist_force")
    with pytest.raises(FileNotFoundError):
        ST.compute_for_folder(tmp_path / "empty")


def test_the_command_writes_the_file_and_refuses_to_overwrite_it(tmp_path, capsys):
    from scripts.demos import compute_touch_stats as cli
    folder = tmp_path / "ForgePegInsert_Robotiq_teleop"
    for i in range(3):
        write_demo(folder, f"ep_{i:04d}_seed{i}.npz", 5, seed=i)
    out = tmp_path / "touch_stats" / "peg_insert" / "teleop.json"
    assert cli.main(["--demos-dir", str(folder), "--output", str(out), "--max-episodes", "2"]) == 0
    text = capsys.readouterr().out
    assert "2 episodes, 10 steps" in text and "taxels" in text and "channels that never move: 0" in text and out.is_file()
    assert json.loads(out.read_text())["episodes"] == 2
    with pytest.raises(SystemExit, match="--force"):
        cli.main(["--demos-dir", str(folder), "--output", str(out)])
    assert cli.main(["--demos-dir", str(folder), "--output", str(out), "--force"]) == 0 and json.loads(out.read_text())["episodes"] == 3
    with pytest.raises(SystemExit, match="no ep_"):
        cli.main(["--demos-dir", str(tmp_path / "nowhere"), "--output", str(tmp_path / "x.json")])


# -- input: constant -----------------------------------------------------------------------------------------------------------------
def test_the_constant_control_needs_its_statistics_and_asks_for_no_signal(tmp_path):
    with pytest.raises(ValueError, match="needs `touch_stats`"):
        TouchSpec(use_tactile=True, input="constant")
    with pytest.raises(ValueError, match="no effect unless input is constant"):
        TouchSpec(use_tactile=True, touch_stats="x.json")
    with pytest.raises(ValueError, match="no effect while no signal"):
        TouchSpec(input="constant", touch_stats="x.json")
    with pytest.raises(ValueError, match="not defined for the force proxy"):
        TouchSpec(use_force=True, force_mode="proxy", input="constant", touch_stats="x.json")
    spec = TouchSpec.from_mapping({"use_tactile": True, "input": "constant", "touch_stats": "x.json"}, "action_head")
    assert spec.keys == () and required_keys({"action_head": spec}) == () and spec.dim == 56 and "constant" in spec.describe()
    assert spec != TouchSpec(use_tactile=True) and spec != TouchSpec(use_tactile=True, input="constant", touch_stats="y.json")


def test_the_constant_is_the_same_row_for_every_environment_whatever_the_observation(tmp_path):
    path = stats_file(tmp_path)
    s = ST.load(path)
    spec = TouchSpec(use_tactile=True, input="constant", touch_stats=str(path))
    obs = {P.JOINT_POSITION: np.zeros((4, 7), np.float32)}                                       # no touch key at all: a constant needs none
    batch = spec.build_batch(obs)
    assert batch.shape == (4, 56) and batch.dtype == np.float32 and (batch == batch[0]).all()
    np.testing.assert_allclose(batch[0], s.signals["taxels"]["log_mean"], rtol=1e-6)
    both = TouchSpec(use_tactile=True, use_force=True, input="constant", touch_stats=str(path))
    np.testing.assert_allclose(both.build_batch(obs)[2], s.constant_vector(("wrist_force", "grip_effort", "taxels")), rtol=1e-6)
    only_force = TouchSpec(use_force=True, force_signals=("grip_effort",), input="constant", touch_stats=str(path))
    np.testing.assert_allclose(only_force.build_batch(obs)[0], s.signals["grip_effort"]["log_mean"], rtol=1e-6)
    with pytest.raises(FileNotFoundError, match="compute_touch_stats"):
        TouchSpec(use_tactile=True, input="constant", touch_stats=str(tmp_path / "missing.json")).build_batch(obs)
    with pytest.raises(RuntimeError, match="constant_vector"):
        TouchSpec(use_tactile=True).constant_vector()


# -- the alterations -----------------------------------------------------------------------------------------------------------------
STD = np.linspace(0.5, 2.0, 56).astype(np.float32)


def taxels(n=6, seed=1):
    return (np.abs(np.random.default_rng(seed).normal(size=(n, 2, 7, 4))) + 0.5).astype(np.float32)


def perturber(condition, seed=0):
    return PT.TactilePerturber(condition, STD, seed)


def test_a_clean_condition_changes_nothing_and_never_changes_its_input():
    x = taxels()
    before = x.copy()
    out = perturber(PT.preset("clean")).apply(x, [3] * 6, range(6))
    np.testing.assert_array_equal(out, x)
    out = perturber(PT.preset("dead_25")).apply(x, [3] * 6, range(6))
    np.testing.assert_array_equal(x, before) and out is not x


def test_a_pad_that_is_dead_is_dead_for_the_whole_episode_and_only_for_that_episode():
    p = perturber(PT.preset("dead_25"))
    x = taxels(n=30)
    out = p.apply(x, [7] * 15 + [8] * 15, list(range(15)) * 2).reshape(30, 56)
    dead_a, dead_b = (out[:15] == 0).all(0), (out[15:] == 0).all(0)
    assert dead_a.sum() == dead_b.sum() == 14 and (out[:15][:, ~dead_a] != 0).all()                 # 25 % of 56 pads, the same ones at every step
    assert not (dead_a == dead_b).all()                                                             # another episode, another pattern
    assert ((out[:15] == 0).sum(1) == 14).all()                                                      # never a pad that comes back to life half way


def test_the_alteration_of_a_row_does_not_depend_on_the_batch_it_is_in():
    p = perturber(PT.preset("noise_0.3"))
    x = taxels(n=8)
    keys, steps = [4, 4, 4, 5, 5, 6, 6, 6], [0, 1, 2, 0, 1, 0, 1, 2]
    whole = p.apply(x, keys, steps)
    for i in (0, 3, 7):
        np.testing.assert_array_equal(p.apply(x[i:i + 1], keys[i:i + 1], steps[i:i + 1])[0], whole[i])
    np.testing.assert_array_equal(p.apply(x[::-1], keys[::-1], steps[::-1])[::-1], whole)           # nor on the order
    np.testing.assert_array_equal(perturber(PT.preset("noise_0.3")).apply(x, keys, steps), whole)   # nor on the object: a function of (seed, draw, key, step)
    assert not np.array_equal(perturber(PT.preset("noise_0.3"), seed=1).apply(x, keys, steps), whole)
    assert not np.array_equal(p.apply(x, keys, steps, draw=1), whole)                                # another epoch, another failure


def test_the_noise_is_a_multiple_of_the_standard_deviation_of_each_taxel_and_new_at_every_step():
    p = perturber(PT.Perturbation(noise=1.0))
    x = np.zeros((4000, 2, 7, 4), np.float32)
    out = p.apply(x, [1] * 4000, range(4000)).reshape(4000, 56)
    np.testing.assert_allclose(out.std(0), STD, rtol=0.1)                                            # unit noise: the deviation of each taxel
    assert abs(out.mean()) < 0.05 and not np.allclose(out[0], out[1])
    small = perturber(PT.preset("noise_0.1")).apply(x[:2000], [1] * 2000, range(2000)).reshape(2000, 56)
    np.testing.assert_allclose(small.std(0), 0.1 * STD, rtol=0.15)


def test_the_gain_is_one_number_per_pad_for_the_whole_episode_inside_its_range():
    p = perturber(PT.preset("gain_30"))
    x = np.ones((10, 2, 7, 4), np.float32)
    out = p.apply(x, [2] * 10, range(10)).reshape(10, 56)
    assert (out == out[0]).all() and (out[0] >= 0.7 - 1e-6).all() and (out[0] <= 1.3 + 1e-6).all() and out[0].std() > 0.05
    other = p.apply(x[:1], [3], [0]).reshape(56)
    assert not np.allclose(other, out[0])


def test_a_finger_off_silences_the_28_taxels_of_one_finger():
    out = perturber(PT.preset("finger_off")).apply(taxels(n=12), [5] * 6 + [9] * 6, list(range(6)) * 2).reshape(12, 56)
    for rows in (out[:6], out[6:]):
        zero = (rows == 0).all(0)
        assert zero.sum() == 28 and (zero[:28].all() or zero[28:].all()) and (rows[:, ~zero] != 0).all()


# PegInsert and GearMesh read 16 taxels of 56 (8 per finger), NutThread all of them (assets/touch_stats/<task>/teleop.json): a dead pad is drawn among the ones that read something.
PEG_ACTIVE = [1, 2, 5, 6, 9, 10, 13, 14, 29, 30, 33, 34, 37, 38, 41, 42]


def sparse_std(active=PEG_ACTIVE):
    std = np.zeros(56, np.float32)
    std[list(active)] = 1.0
    return std


def sparse_taxels(n, active=PEG_ACTIVE):
    x = np.zeros((n, 56), np.float32)
    x[:, list(active)] = 1.0
    return x.reshape(n, 2, 7, 4)


def test_dead_pads_are_drawn_among_the_taxels_that_read_something_and_their_number_is_the_same_in_every_episode():
    std = sparse_std()
    for name, expected in (("dead_10", 2), ("dead_25", 4)):                                         # round(0.10 * 16) and round(0.25 * 16)
        p = PT.TactilePerturber(PT.preset(name), std, 0)
        for key in range(40):
            out = p.apply(sparse_taxels(3), [key] * 3, range(3)).reshape(3, 56)
            dead = (out == 0).all(0) & (std > 0)
            assert dead.sum() == expected and (out[:, std == 0] == 0).all()                         # always that many of the 16, whichever the episode
            assert (out[:, (std > 0) & ~dead] == 1).all()                                           # the others are untouched
    full = PT.TactilePerturber(PT.preset("dead_25"), np.ones(56, np.float32), 0)                      # all the 56 active (NutThread): 14 of 56, as before
    assert ((full.apply(taxels(n=2), [4, 4], [0, 1]).reshape(2, 56) == 0).all(0)).sum() == 14


def test_the_levels_stay_nested_among_the_active_taxels():
    std = sparse_std()
    for key in range(20):
        d10 = (PT.TactilePerturber(PT.preset("dead_10"), std, 1).apply(sparse_taxels(2), [key] * 2, [0, 1]).reshape(2, 56) == 0).all(0) & (std > 0)
        d25 = (PT.TactilePerturber(PT.preset("dead_25"), std, 1).apply(sparse_taxels(2), [key] * 2, [0, 1]).reshape(2, 56) == 0).all(0) & (std > 0)
        assert d10.sum() == 2 and d25.sum() == 4 and (d25 | ~d10).all()


def test_a_finger_off_always_removes_half_of_what_PegInsert_reads_and_never_picks_a_finger_that_reads_nothing():
    std = sparse_std()
    p = PT.TactilePerturber(PT.preset("finger_off"), std, 0)
    fingers = set()
    for key in range(30):
        out = p.apply(sparse_taxels(1), [key], [0]).reshape(56)
        assert (out > 0).sum() == 8                                                                  # 8 of the 16 active taxels remain
        fingers.add(bool(out[:28].any()))
    assert fingers == {True, False}                                                                  # both fingers are chosen over the episodes
    one_finger = PT.TactilePerturber(PT.preset("finger_off"), sparse_std(range(8)), 0)             # all the active taxels on the first finger
    for key in range(30):
        assert not one_finger.apply(sparse_taxels(1, range(8)), [key], [0]).any()                   # the finger that reads something is always the one switched off


def test_the_levels_are_nested_for_one_episode():
    x = taxels(n=5)
    keys, steps = [11] * 5, range(5)
    dead10 = (perturber(PT.preset("dead_10")).apply(x, keys, steps).reshape(5, 56) == 0).all(0)
    dead25 = (perturber(PT.preset("dead_25")).apply(x, keys, steps).reshape(5, 56) == 0).all(0)
    assert dead10.sum() == 6 and dead25.sum() == 14 and (dead25 | ~dead10).all()                      # the 6 pads of 10 % are among the 14 of 25 %
    g10 = perturber(PT.preset("gain_10")).apply(np.ones((1, 2, 7, 4), np.float32), [11], [0]).reshape(56) - 1
    g30 = perturber(PT.preset("gain_30")).apply(np.ones((1, 2, 7, 4), np.float32), [11], [0]).reshape(56) - 1
    np.testing.assert_allclose(g30, 3 * g10, atol=1e-6)                                               # the same direction, three times the deviation
    n1 = perturber(PT.preset("noise_0.1")).apply(np.zeros((3, 2, 7, 4), np.float32), [11] * 3, range(3))
    n3 = perturber(PT.preset("noise_0.3")).apply(np.zeros((3, 2, 7, 4), np.float32), [11] * 3, range(3))
    np.testing.assert_allclose(n3, 3 * n1, atol=1e-6)


def test_conditions_are_checked_and_the_presets_are_the_ones_of_the_study():
    assert list(PT.PRESETS) == ["clean", "noise_0.1", "noise_0.3", "gain_10", "gain_30", "dead_10", "dead_25", "finger_off"]
    assert PT.preset("dead_25") == PT.Perturbation(dead=0.25) and PT.preset("clean").clean and not PT.preset("noise_0.1").clean
    for bad in ({"noise": -1}, {"gain": 1.0}, {"dead": 1.5}, {"finger_off": 1}, {"noise": True}):
        with pytest.raises(ValueError):
            PT.Perturbation(**bad)
    with pytest.raises(ValueError, match="unknown touch perturbation"):
        PT.preset("dead_99")
    with pytest.raises(ValueError, match="56 finite"):
        PT.TactilePerturber(PT.preset("clean"), np.ones(10))
    with pytest.raises(ValueError, match="56 values per row"):
        perturber(PT.preset("dead_10")).apply(np.ones((2, 5)), [0, 0], [0, 1])
    with pytest.raises(ValueError, match="one episode key"):
        perturber(PT.preset("dead_10")).apply(taxels(n=2), [0], [0, 1])


def test_the_random_training_condition_is_drawn_per_episode_and_epoch_and_stays_in_its_range():
    rnd = PT.RandomPerturbation(max_noise=0.3, max_gain=0.3, max_dead=0.25, p_finger_off=0.1, p_clean=0.2, p_each=0.5)
    draws = [rnd.draw(np.random.default_rng(i)) for i in range(400)]
    assert 0.1 < np.mean([d.clean for d in draws]) < 0.3 and all(d.noise <= 0.3 and d.gain <= 0.3 and d.dead <= 0.25 for d in draws)
    assert all(d.clean or d.finger_off or d.noise or d.gain or d.dead for d in draws) and any(d.finger_off for d in draws)
    p = perturber(rnd, seed=42)
    x = taxels(n=20)
    keys = [i // 5 for i in range(20)]
    a, b = p.apply(x, keys, range(20), draw=0), p.apply(x, keys, range(20), draw=1)
    np.testing.assert_array_equal(p.apply(x, keys, range(20), draw=0), a)                              # a function of (seed, epoch, episode, step)
    assert not np.array_equal(a, b)
    for i in range(4):                                                                               # inside an episode the dead pads do not change
        rows = a[5 * i:5 * i + 5].reshape(5, 56)
        assert len({tuple((r == 0).nonzero()[0]) for r in rows}) == 1
    with pytest.raises(ValueError, match="probability"):
        PT.RandomPerturbation(p_clean=1.5)
    with pytest.raises(ValueError, match="no kind of alteration"):
        PT.RandomPerturbation(p_each=0.0)


def test_the_touch_perturb_block_of_the_sft_is_checked(tmp_path):
    path = stats_file(tmp_path)
    assert PT.check_config(None) is None
    assert PT.check_config({"stats": str(path), "max_dead": 0.1}) == {"stats": str(path), "max_dead": 0.1}
    for bad, match in (({"max_dead": 0.1}, "stats is required"), ({"stats": "x", "max_dad": 1}, "unknown keys"), ({"stats": "x", "max_dead": 2}, "dead"),
                       ("stats", "mapping"), ({"stats": ""}, "stats is required")):
        with pytest.raises(ValueError, match=match):
            PT.check_config(bad)
    assert PT.training_perturber(None, 42) is None
    p = PT.training_perturber({"stats": str(path)}, 42)
    assert isinstance(p.condition, PT.RandomPerturbation) and p.seed == 42
    np.testing.assert_allclose(p.std, ST.load(path).raw_std("taxels"))
    with pytest.raises(FileNotFoundError):
        PT.training_perturber({"stats": str(tmp_path / "none.json")}, 42)
    cfg = sft.load_config(overrides={"touch_perturb": {"stats": str(path)}})
    assert cfg.touch_perturb == {"stats": str(path)}
    with pytest.raises(ValueError, match="unknown keys"):
        sft.load_config(overrides={"touch_perturb": {"stats": "x", "oops": 1}})


# -- the training data: one alteration per episode and epoch --------------------------------------------------------------------------
def demo_set(tmp_path, episodes=(6, 5, 4), horizon=3):
    folder = tmp_path / "ForgePegInsert_Robotiq_teleop"
    for i, steps in enumerate(episodes):
        write_demo(folder, f"ep_{i:04d}_seed{i}.npz", steps, seed=i)
    return demos_mod.load_demos([str(folder)], horizon, default_prompt="x")[0]


def test_the_rows_of_a_demonstration_set_know_their_step_inside_their_episode(tmp_path):
    ds = demo_set(tmp_path)
    assert ds.step_of.tolist() == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 0, 1, 2, 3] and ds.episode_of.tolist() == [0] * 6 + [1] * 5 + [2] * 4


def test_sampling_with_a_perturber_alters_the_taxels_only_and_coherently_per_episode(tmp_path):
    ds = demo_set(tmp_path)
    p = perturber(PT.preset("dead_25"), seed=3)
    rows = np.arange(len(ds))
    plain, _, target = ds.sample(rows)
    obs, prompts, target2 = ds.sample(rows, p, draw=2)
    np.testing.assert_array_equal(target, target2)
    for key in obs:
        if key != P.TACTILE:
            np.testing.assert_array_equal(obs[key], plain[key])                                           # images, joints, forces: untouched
    np.testing.assert_array_equal(ds.obs[P.TACTILE], plain[P.TACTILE])                                   # the demonstrations themselves are not changed
    dead = (obs[P.TACTILE].reshape(len(ds), 56) == 0)
    for episode in range(3):
        mine = dead[ds.episode_of == episode]
        assert (mine == mine[0]).all() and mine[0].sum() >= 14
    shuffled = np.random.default_rng(0).permutation(len(ds))
    again, _, _ = ds.sample(shuffled, p, draw=2)
    np.testing.assert_array_equal(again[P.TACTILE], obs[P.TACTILE][shuffled])                              # whatever the batch
    plain_obs, _, _ = ds.sample(rows, None)
    np.testing.assert_array_equal(plain_obs[P.TACTILE], plain[P.TACTILE])


def test_sampling_with_a_perturber_needs_taxels(tmp_path):
    folder = tmp_path / "bare"
    write_demo(folder, "ep_0000_seed0.npz", 5, seed=0, tactile=False)
    ds = demos_mod.load_demos([str(folder)], 3, default_prompt="x")[0]
    with pytest.raises(KeyError, match="hold none"):
        ds.sample([0, 1], perturber(PT.preset("dead_10")))


def test_the_epoch_is_a_function_of_the_step_alone():
    assert [sft.epoch_of(s, 64, 640) for s in (0, 9, 10, 19, 20)] == [0, 0, 1, 1, 2]
    assert sft.epoch_of(5, 64, 0) == 320                                                              # an empty set does not divide by zero


def test_full_batch_hands_the_perturber_and_the_epoch_to_the_set(tmp_path):
    ds = demo_set(tmp_path)

    class Policy:
        def training_batch(self, obs, prompts, target):
            return obs, target

    p = perturber(PT.preset("dead_25"))
    obs, _ = sft.full_batch(Policy(), ds, np.arange(6), p, 4)
    expected, _, _ = ds.sample(np.arange(6), p, 4)
    np.testing.assert_array_equal(obs[P.TACTILE], expected[P.TACTILE])
    obs0, _ = sft.full_batch(Policy(), ds, np.arange(6))
    np.testing.assert_array_equal(obs0[P.TACTILE], ds.obs[P.TACTILE][:6])                              # without a perturber: what it always was


def test_a_resume_refuses_another_alteration(tmp_path):
    path = stats_file(tmp_path)
    saved = {"demos": ["a"], "touch_perturb": {"stats": str(path)}, "steps": 10, "lr": 1e-4, "lr_end": 1e-4}
    mine = sft.load_config(overrides={"demos": ["a"], "steps": 10, "touch_perturb": {"stats": str(path)}})
    base = {k: v for k, v in sft.dataclasses.asdict(mine).items()}
    sft.check_resume_compatible({**base}, mine)
    with pytest.raises(ValueError, match="cannot resume: touch_perturb"):
        sft.check_resume_compatible({**base, "touch_perturb": None}, mine)
    assert "touch_perturb" in sft.FROZEN_ON_RESUME and saved["touch_perturb"]


# -- the SFT script: files are checked before anything heavy is loaded --------------------------------------------------------------------------
def test_the_sft_checks_the_touch_files_of_its_settings(tmp_path):
    from scripts import sft as cli
    path = stats_file(tmp_path)
    ds = demo_set(tmp_path / "d")

    def model_cfg(**head):
        return {"name": "pi05", "family": "pi05", "action_head": {"use_tactile": True, **head}, "vlm": {}}

    plain = sft.load_config()
    assert cli.check_touch_files(plain, model_cfg(), ds) == []
    lines = cli.check_touch_files(plain, model_cfg(input="constant", touch_stats=str(path)), ds)
    assert len(lines) == 1 and "constant" in lines[0]
    with pytest.raises(SystemExit, match="touch statistics not found"):
        cli.check_touch_files(plain, model_cfg(input="constant", touch_stats=str(tmp_path / "none.json")), ds)
    perturbed = sft.load_config(overrides={"touch_perturb": {"stats": str(path)}})
    lines = cli.check_touch_files(perturbed, model_cfg(), ds)
    assert len(lines) == 1 and "altered" in lines[0]
    with pytest.raises(SystemExit, match="use_tactile: true and input: real"):
        cli.check_touch_files(perturbed, {"name": "pi05", "family": "pi05", "action_head": {"use_force": True}}, ds)
    with pytest.raises(SystemExit, match="use_tactile: true and input: real"):
        cli.check_touch_files(perturbed, model_cfg(input="shuffled"), ds)
    with pytest.raises(SystemExit, match="touch statistics not found"):
        cli.check_touch_files(sft.load_config(overrides={"touch_perturb": {"stats": str(tmp_path / "none.json")}}), model_cfg(), ds)
    bare = tmp_path / "bare"
    write_demo(bare, "ep_0000_seed0.npz", 5, seed=0, tactile=False)
    with pytest.raises(SystemExit, match="needs the taxels"):
        cli.check_touch_files(perturbed, model_cfg(), demos_mod.load_demos([str(bare)], 3, default_prompt="x")[0])


# -- the evaluation -------------------------------------------------------------------------------------------------------------------------
def test_the_episode_filter_alters_the_playing_environments_by_their_episode_seed():
    p = perturber(PT.preset("dead_25"), seed=1)
    obs = {P.TACTILE: taxels(n=4), P.JOINT_POSITION: np.zeros((4, 7), np.float32)}
    f = p.episode_filter({0: 100, 2: 102, 3: 103})
    out = f(obs, [0, 0, 5, 7])
    np.testing.assert_array_equal(out[P.TACTILE][1], obs[P.TACTILE][1])                              # environment 1 plays nothing: left as it is
    np.testing.assert_array_equal(out[P.JOINT_POSITION], obs[P.JOINT_POSITION])
    assert (out[P.TACTILE][[0, 2, 3]].reshape(3, 56) == 0).sum(1).tolist() == [14, 14, 14]
    again = p.episode_filter({3: 103})(obs, [0, 0, 0, 7])
    np.testing.assert_array_equal(again[P.TACTILE][3], out[P.TACTILE][3])                              # an episode has the same sensor whoever plays beside it
    assert obs[P.TACTILE][0].any() and not np.array_equal(obs[P.TACTILE], out[P.TACTILE])             # the observation the environment sent is not modified
    with pytest.raises(KeyError, match="robotiq_2f85_tsf"):
        f({P.JOINT_POSITION: np.zeros((4, 7))}, [0] * 4)


def test_the_rollout_gives_the_policy_the_filtered_observation_and_records_the_real_one(servers):  # noqa: F811
    from src.envs.client import VectorEnvClient
    from src.eval import rollout
    from src.models.interface import CallablePolicy

    class Idle:                                    # never inserts: holds joint 0 at 0, and keeps what it was given
        def __init__(self):
            self.calls = []

        def __call__(self, obs):
            self.calls.append(obs)
            return {"actions": np.zeros((10, 8), np.float32), "policy_timing": {"infer_ms": 1.0}}

    s = servers(num_envs=2, max_steps=20, seed=0)
    model, seen = Idle(), []

    def altered(obs, steps_done):
        seen.append(list(steps_done))
        return {**obs, P.WRIST_IMAGE: np.full_like(obs[P.WRIST_IMAGE], 77)}

    cfg = {"output_semantics": "absolute_targets", "action_horizon": 10}
    with VectorEnvClient([s.endpoint]) as env:
        out = rollout.run_rollout(env, CallablePolicy(model, cfg), steps=12, replan=4, obs_filter=altered, record_series=True)
    assert seen == [[0, 0], [4, 4], [8, 8]]                                                          # the steps each environment has taken, at every call of the model
    assert all((c["observation/wrist_image_left"] == 77).all() for c in model.calls)                    # the policy saw the altered observation
    plain = Idle()
    with VectorEnvClient([s.endpoint]) as env:
        rollout.run_rollout(env, CallablePolicy(plain, cfg), steps=12, replan=4)
    assert not any((c["observation/wrist_image_left"] == 77).all() for c in plain.calls)               # without a filter: as the server sent it
    assert len(out["envs"]) == 2 and all("series" in e for e in out["envs"])


def eval_args(**kw):
    base = dict(touch_perturb=None, touch_stats=None, touch_perturb_seed=0)
    return argparse.Namespace(**{**base, **kw})


def head_cfg(**head):
    return {"name": "pi05", "family": "pi05", "action_head": head, "vlm": {}}


def test_the_evaluation_adds_nothing_to_the_protocol_without_alterations():
    from scripts import eval_sft
    assert eval_sft.touch_setup(eval_args(), head_cfg(use_tactile=True)) == ({}, None)
    assert eval_sft.touch_setup(eval_args(), {"name": "pi05", "family": "pi05"}) == ({}, None)


def test_the_evaluation_of_altered_taxels_is_in_the_protocol_and_refused_for_a_model_that_would_not_notice(tmp_path):
    from scripts import eval_sft
    path = stats_file(tmp_path)
    args = eval_args(touch_perturb="dead_25", touch_stats=str(path), touch_perturb_seed=7)
    extra, p = eval_sft.touch_setup(args, head_cfg(use_tactile=True, use_force=True))
    assert extra["touch_perturb"]["name"] == "dead_25" and extra["touch_perturb"]["condition"]["dead"] == 0.25 and extra["touch_perturb"]["seed"] == 7
    assert len(extra["touch_perturb"]["stats_sha"]) == 64 and p.seed == 7 and p.condition == PT.preset("dead_25")
    other, _ = eval_sft.touch_setup(eval_args(touch_perturb="dead_10", touch_stats=str(path)), head_cfg(use_tactile=True))
    assert other["touch_perturb"] != extra["touch_perturb"]                                              # one condition per folder
    for cfg in (head_cfg(use_force=True), head_cfg(use_tactile=True, input="zeros"), {"name": "pi05", "family": "pi05"},
                head_cfg(use_tactile=True, input="constant", touch_stats=str(path))):
        with pytest.raises(SystemExit, match="does not read them as they are"):
            eval_sft.touch_setup(args, cfg)
    with pytest.raises(SystemExit, match="needs --touch-stats"):
        eval_sft.touch_setup(eval_args(touch_perturb="dead_25"), head_cfg(use_tactile=True))
    with pytest.raises(SystemExit, match="is for --touch-perturb"):
        eval_sft.touch_setup(eval_args(touch_stats=str(path)), head_cfg(use_tactile=True))
    with pytest.raises(SystemExit, match="unknown touch perturbation"):
        eval_sft.touch_setup(eval_args(touch_perturb="dead_99", touch_stats=str(path)), head_cfg(use_tactile=True))
    with pytest.raises(SystemExit, match="compute_touch_stats"):
        eval_sft.touch_setup(eval_args(touch_perturb="dead_25", touch_stats=str(tmp_path / "none.json")), head_cfg(use_tactile=True))


def test_the_constant_of_a_model_is_in_the_protocol_with_the_hash_of_its_file(tmp_path):
    from scripts import eval_sft
    path = stats_file(tmp_path)
    extra, p = eval_sft.touch_setup(eval_args(), head_cfg(use_tactile=True, input="constant", touch_stats=str(path)))
    assert p is None and list(extra["touch_stats_sha"]) == ["action_head"] and len(extra["touch_stats_sha"]["action_head"]) == 64
    with pytest.raises(SystemExit, match="touch statistics not found"):
        eval_sft.touch_setup(eval_args(), head_cfg(use_tactile=True, input="constant", touch_stats=str(tmp_path / "none.json")))


def test_a_batch_hands_the_episode_seeds_of_its_environments_to_the_alterations(servers):  # noqa: F811
    from test_eval_episodes import FakePolicy, play
    asked, calls = [], []

    class Recorder:                                  # what run_batch needs of a TactilePerturber
        def episode_filter(self, seeds):
            asked.append(dict(seeds))
            return lambda obs, steps_done: (calls.append(list(steps_done)), obs)[1]

    recs, _ = play(servers(num_envs=4, max_steps=20), FakePolicy(), episodes={1: (1, 101), 3: (3, 103)}, touch_perturber=Recorder())
    assert asked == [{1: 101, 3: 103}] and calls and len(recs) == 2                                  # the seed of each playing environment, and the filter is used at every model call
    plain, _ = play(servers(num_envs=4, max_steps=20), FakePolicy(), episodes={1: (1, 101), 3: (3, 103)})
    assert [(r["env"], r["traj_sha"]) for r in recs] == [(r["env"], r["traj_sha"]) for r in plain]     # a filter that changes nothing changes nothing
