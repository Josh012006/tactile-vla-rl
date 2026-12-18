"""The RL's continuous reward (`reward_mode: progress`, agreed with the group on 17 Dec. 2026 for the whiteboard task): the reward of a plan is the gain of the task's progress over it, the episode is terminal
only on a clean board, a time-out is bootstrapped from, and the progress travels from the server to the buffer (rollout, episode archive)."""
import dataclasses

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("flax")
pytest.importorskip("optax")

from src.algos import rl_run as RUN  # noqa: E402
from src.algos import rl_rollout as RR  # noqa: E402
from src.algos.rl_buffer import ReplayBuffer  # noqa: E402
from src.algos.rl_config import REWARD_MODES, load_rl_config  # noqa: E402
from rl_fakes import CFG, MAX_STEPS, REPLAN, FakeEnv  # noqa: E402
from test_rl_buffer import H, episode  # noqa: E402
from test_rl_rollout import actor_of  # noqa: E402
from test_rl_run import make_run  # noqa: E402


def progress_buffer(gamma=0.5):
    return ReplayBuffer(40, H, gamma, step_reward=-1.0, reward_mode="progress")


def with_progress(plans, success, values):
    return dataclasses.replace(episode(plans, success), progress=np.asarray(values, np.float32))


def test_the_mode_is_known_to_the_config_and_the_buffer():
    assert "progress" in REWARD_MODES
    assert load_rl_config(overrides={**CFG, "reward_mode": "progress"}).reward_mode == "progress"
    with pytest.raises(ValueError, match="reward_mode"):
        ReplayBuffer(10, H, 0.5, reward_mode="nope")


def test_the_reward_of_a_plan_is_the_gain_of_the_progress_and_a_clean_board_is_the_only_terminal():
    buf = progress_buffer()
    ids = buf.add_episode(with_progress(3, True, [0.0, 0.3, 0.6, 1.0]), warmup=False)
    assert buf.reward[ids[:-1]] == pytest.approx([0.3, 0.3, 0.4])
    assert buf.terminal[ids].tolist() == [False, False, True, False] and not buf.needs_candidates[ids[-1]]
    assert buf.vmu[ids[:-1]] == pytest.approx([0.3 + 0.5 * (0.3 + 0.5 * 0.4), 0.3 + 0.5 * 0.4, 0.4])      # the return-to-go, gamma 0.5


def test_a_time_out_is_bootstrapped_from_even_when_the_threshold_was_reached():
    buf = progress_buffer()
    ids = buf.add_episode(with_progress(2, True, [0.0, 0.5, 0.95]), warmup=False)         # `success` (the 0.90 threshold) is reached, the board is not clean: the episode was cut
    assert buf.reward[ids[:-1]] == pytest.approx([0.5, 0.45])
    assert not buf.terminal[ids].any() and buf.needs_candidates[ids[-1]]
    assert buf.episodes[-1]["success"] is True                                              # the success flag is still recorded, it plays no part in the reward


def test_the_progress_must_be_there_and_have_one_value_per_state():
    with pytest.raises(ValueError, match="needs episode.progress"):
        progress_buffer().add_episode(episode(2, True), warmup=False)
    with pytest.raises(ValueError, match="episode.progress must be"):
        progress_buffer().add_episode(with_progress(2, True, [0.0, 1.0]), warmup=False)


def test_the_other_modes_do_not_read_the_progress():
    buf = ReplayBuffer(40, H, 0.5, step_reward=-1.0)
    ids = buf.add_episode(with_progress(3, True, [0.0, 0.3, 0.6, 1.0]), warmup=False)
    assert buf.reward[ids[:-1]].tolist() == [-1, -1, 0]


def test_the_rollout_records_the_progress_at_every_state_of_an_episode():
    actor, *_ = actor_of()
    collected, stats = RR.collect_round(FakeEnv([MAX_STEPS + 5, 6, MAX_STEPS + 5, 6], progress_rate=0.03), actor, mode="vla", seed=0, round_id=0, replan=REPLAN)
    for c in collected:
        p = c.episode.progress
        assert p.shape == (c.episode.plans + 1,) and p[0] == 0.0 and (np.diff(p) >= 0).all()
        assert p[-1] == pytest.approx(min(1.0, 0.03 * c.steps))                           # the last value is the progress after the last step of that episode
    assert [c.episode.success for c in collected] == [False, True, False, True]
    assert all(c.episode.progress[-1] == pytest.approx(0.03 * c.steps) for c in collected)


def test_without_progress_from_the_server_the_episode_has_none():
    actor, *_ = actor_of()
    collected, _ = RR.collect_round(FakeEnv([MAX_STEPS + 5, 6]), actor, mode="vla", seed=0, round_id=0, replan=REPLAN)
    assert all(c.episode.progress is None for c in collected)


def test_the_progress_comes_back_from_the_episode_file(tmp_path):
    run, _ = make_run(tmp_path)
    collected, _ = RUN.collect_round(FakeEnv([10, MAX_STEPS + 5, 8, 3], progress_rate=0.04), run.actor, mode="vla", seed=1, round_id=0, replan=run.replan)
    RUN.save_episodes(tmp_path / "x.npz", collected)
    back = RUN.load_episodes(tmp_path / "x.npz")
    assert len(back) == 4
    for a, b in zip(collected, back):
        assert a.episode.progress is not None and np.array_equal(a.episode.progress, b.episode.progress)
    RUN.save_episodes(tmp_path / "y.npz", RUN.collect_round(FakeEnv([10, MAX_STEPS + 5]), run.actor, mode="vla", seed=1, round_id=0, replan=run.replan)[0])
    assert all(c.episode.progress is None for c in RUN.load_episodes(tmp_path / "y.npz"))
