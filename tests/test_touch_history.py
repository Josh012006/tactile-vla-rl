"""src/touch/history.py: the window of the last steps of the touch signals is the same object in the training set (DemoSet), in the rollouts (TouchHistory, run_rollout) and in the
statistics (episode_window_index), so a model trained on windows is evaluated on the same windows."""
import numpy as np
import pytest

from src.algos import demos
from src.envs import protocol as P
from src.envs.client import VectorEnvClient
from src.eval import rollout
from src.models.interface import CallablePolicy
from src.touch import extract as X
from src.touch.features import TouchSpec
from src.touch.history import TouchHistory, episode_window_index, window_rows, with_touch_window
from test_client_server import Running, servers  # noqa: F401
from test_sft_demos import PROMPT, write_demo


def test_episode_window_index_repeats_the_first_step():
    index = episode_window_index(5, 4)
    assert index.tolist() == [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 2], [0, 1, 2, 3], [1, 2, 3, 4]]
    with pytest.raises(ValueError):
        episode_window_index(0, 4)


def test_window_rows_never_cross_into_the_previous_episode():
    step_of = np.array([0, 1, 2, 0, 1, 2, 3])                      # two episodes of 3 and 4 steps
    assert window_rows([3, 4, 6], step_of, 3).tolist() == [[3, 3, 3], [3, 3, 4], [4, 5, 6]]


def test_history_fills_the_first_window_with_the_reset_frame_and_slides():
    h = TouchHistory(2, 3)
    frame = lambda v: {P.FT_FORCE: np.full((2, 3), v, np.float32), P.TACTILE: np.full((2, 2, 7, 4), v, np.float32)}   # noqa: E731
    h.push(frame(1.0))
    assert np.all(h.window()[P.TOUCH_WINDOW_FORCE] == 1.0)
    h.push(frame(2.0))
    h.push(frame(3.0))
    w = h.window()
    assert w[P.TOUCH_WINDOW_FORCE][0, :, 0].tolist() == [1.0, 2.0, 3.0] and w[P.TOUCH_WINDOW_TACTILE].shape == (2, 3, 2, 7, 4)
    h.push(frame(4.0), first=np.array([True, False]))                  # environment 0 restarted: its window is the new frame only
    w = h.window()
    assert w[P.TOUCH_WINDOW_FORCE][0, :, 0].tolist() == [4.0, 4.0, 4.0] and w[P.TOUCH_WINDOW_FORCE][1, :, 0].tolist() == [2.0, 3.0, 4.0]


def test_history_copies_what_it_is_given_and_refuses_an_observation_without_touch():
    h = TouchHistory(1, 2)
    obs = {P.FT_FORCE: np.zeros((1, 3), np.float32)}
    h.push(obs)
    obs[P.FT_FORCE][:] = 9.0                                          # the client reuses its arrays
    assert np.all(h.window()[P.TOUCH_WINDOW_FORCE] == 0.0)
    with pytest.raises(KeyError, match="no touch signal"):
        TouchHistory(1, 2).push({P.JOINT_POSITION: np.zeros((1, 7))})
    assert with_touch_window({"a": 1}, None) == {"a": 1}


@pytest.fixture
def folder(tmp_path):
    f = tmp_path / "ForgePegInsert_Robotiq_scripted"
    for i, steps in enumerate((6, 5, 9)):
        write_demo(f, f"ep_{i:04d}_seed{i}.npz", steps, seed=i)
    return f


def test_the_training_windows_are_the_rollout_windows_and_give_the_same_vector(folder):
    """One episode played back through TouchHistory gives, at every step, the window the DemoSet serves for that row, and so the same extracted vector."""
    train, _ = demos.load_demos([str(folder)], horizon=4, default_prompt=PROMPT)
    train.touch_window = X.WINDOW
    rows = np.arange(len(train))
    obs, _, _ = train.sample(rows)
    assert obs[P.TOUCH_WINDOW_TACTILE].shape == (len(train), X.WINDOW, 2, 7, 4) and obs[P.TOUCH_WINDOW_FORCE].shape == (len(train), X.WINDOW, 3)
    for episode in range(3):
        mine = rows[train.episode_of == episode]
        history = TouchHistory(1, X.WINDOW)
        for k, r in enumerate(mine):
            history.push({P.TACTILE: train.obs[P.TACTILE][r][None], P.FT_FORCE: train.obs[P.FT_FORCE][r][None]})
            played = history.window()
            assert np.array_equal(played[P.TOUCH_WINDOW_TACTILE][0], obs[P.TOUCH_WINDOW_TACTILE][r]), (episode, k)
            assert np.array_equal(played[P.TOUCH_WINDOW_FORCE][0], obs[P.TOUCH_WINDOW_FORCE][r]), (episode, k)
        a = train.obs[P.TACTILE][mine]
        assert np.array_equal(a[episode_window_index(len(mine), X.WINDOW)], obs[P.TOUCH_WINDOW_TACTILE][mine])      # and the statistics' own index


def test_a_perturbed_step_is_the_same_in_every_window_that_contains_it(folder):
    from src.touch import perturb
    train, _ = demos.load_demos([str(folder)], horizon=4, default_prompt=PROMPT)
    train.touch_window = 4
    perturber = perturb.TactilePerturber(perturb.preset(next(iter(perturb.PRESETS))), np.ones(56, np.float32), seed=3) if hasattr(perturb, "TactilePerturber") else None
    if perturber is None:
        pytest.skip("no perturber")
    obs, _, _ = train.sample(np.arange(len(train)), perturber, 0)
    window = obs[P.TOUCH_WINDOW_TACTILE]
    current = obs[P.TACTILE]
    for r in range(len(train)):
        assert np.array_equal(window[r, -1], current[r])                                  # the last frame of the window is the current (altered) reading
        if train.step_of[r] >= 1:
            assert np.array_equal(window[r, -2], current[r - 1])                          # the one before is the previous step's altered reading


def test_run_rollout_gives_the_policy_the_windows_of_every_step(servers, folder):  # noqa: F811
    """Over a real socket against the fake simulator (tactile = the step counter): the windows seen at plan time end with the current reading and hold the previous steps."""
    s = servers(num_envs=2, max_steps=50, seed=0, with_tactile=True)
    from src.touch import feature_stats as FS
    stats_file = FS.compute_for_folder(folder)[0].save(folder.parent / "stats.json")
    seen = []

    class Recording(CallablePolicy):
        def plan(self, obs, prompt, num_samples=1, **kwargs):
            seen.append({k: np.array(v) for k, v in obs.items() if k in (P.TACTILE, P.TOUCH_WINDOW_TACTILE, P.TOUCH_WINDOW_FORCE)})
            return super().plan(obs, prompt, num_samples, **kwargs)

    def model(obs):
        return {"actions": np.zeros((4, 8), np.float32)}

    policy = Recording(model, {"output_semantics": "absolute_targets", "action_horizon": 4})
    assert policy.touch_window == 1
    policy.touch = {"action_head": TouchSpec(use_tactile=True, features="extracted", feature_stats=str(stats_file), feature_window=5)}
    assert policy.touch_window == 5
    with VectorEnvClient([s.endpoint]) as env:
        rollout.run_rollout(env, policy, steps=12, replan=4)
    assert len(seen) == 3
    for plan, o in enumerate(seen):
        window = o[P.TOUCH_WINDOW_TACTILE]
        assert window.shape == (2, 5, 2, 7, 4)
        assert np.array_equal(window[:, -1], o[P.TACTILE])                              # the last frame is the reading the policy is given
        clock = window[:, :, 0, 0, 0]
        expected_last = clock[:, -1]
        assert np.all(np.diff(clock, axis=1) >= 0) and np.all(clock[:, 0] >= max(expected_last.min() - 4, 0) - 1e-6)
        if plan == 0:
            assert np.all(clock == clock[:, :1])                                         # the reset frame repeated
        else:
            assert np.all(np.diff(clock, axis=1) == 1)                                   # consecutive env steps: the history is pushed after EVERY step, not only at plan time
