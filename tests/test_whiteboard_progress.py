"""The whiteboard's continuous signal (agreed with the group on 17 Dec. 2026): the episode does not stop at the success threshold (`end_on_success: false`), the server sends the share erased at every step
(`StepResult.progress`), and the RL's `progress` reward mode is the gain of that share over a plan. The simulator is a fake; no GPU."""
import numpy as np
import pytest

from fakes import FakeSim
from src.envs import protocol as P
from src.envs.episode_manager import VectorEnvManager
from src.envs.episode_tracker import EpisodeTracker


# -- the tracker: the success only sets a flag ------------------------------------------------------------------------------------------------------
def test_by_default_the_success_ends_the_episode_and_complete_is_ignored():
    tr = EpisodeTracker(2, max_steps=5)
    f = tr.update([True, False], complete=[False, True])
    assert f.terminated.tolist() == [True, False] and f.success.tolist() == [True, False] and tr.end_on_success


def test_without_end_on_success_reaching_the_threshold_sets_the_flag_and_the_episode_goes_on():
    tr = EpisodeTracker(2, max_steps=4, end_on_success=False)
    f = tr.update([True, False])
    assert f.success.tolist() == [True, False] and not f.terminated.any() and not f.truncated.any() and f.acting.all()
    f = tr.update([False, False])                                    # `success` is cumulative: "the threshold was reached at some step"
    assert f.success.tolist() == [True, False] and not f.all_done


def test_without_end_on_success_the_episode_ends_terminated_when_the_task_is_complete_or_by_timeout():
    tr = EpisodeTracker(3, max_steps=3, end_on_success=False)
    tr.update([True, True, False], complete=[False, False, False])
    f = tr.update([True, True, False], complete=[False, True, False])
    assert f.terminated.tolist() == [False, True, False] and f.success.tolist() == [True, True, False]
    f = tr.update([True, True, False], complete=[False, True, False])      # env 1 is frozen: its flags do not change; env 0 times out WITH its success, env 2 without
    assert f.truncated.tolist() == [True, False, True] and f.success.tolist() == [True, True, False] and f.all_done and f.t.tolist() == [3, 2, 3]


def test_a_complete_task_is_a_success_even_if_the_hold_was_not_reached():
    tr = EpisodeTracker(1, max_steps=5, success_hold_steps=3, end_on_success=False)
    f = tr.update([True], complete=[True])
    assert f.terminated.tolist() == [True] and f.success.tolist() == [True]


# -- the manager: what the simulator says goes out with every answer ---------------------------------------------------------------------------------
class ProgressSim(FakeSim):
    """The fake simulator with the whiteboard's three reads: success from 0.9 (the threshold), complete at 1.0, progress = the first joint's target, clipped to [0, 1]."""

    def inserted(self):
        return self.q0 >= 0.9

    def progress(self):
        return np.clip(self.q0, 0, 1).astype(np.float32)

    def complete(self):
        return self.q0 >= 1.0


def acting(values):
    a = np.zeros((len(values), P.ACTION_DIM), np.float32)
    a[:, 0] = values
    return a


def test_every_answer_carries_the_progress_and_the_episode_goes_on_past_the_threshold():
    mgr = VectorEnvManager(ProgressSim(3), max_steps=4, auto_reset=False, end_on_success=False)
    res = P.StepResult.from_wire(mgr.reset(seed=1))
    assert res.progress is not None and res.progress.shape == (3,) and res.progress.dtype == np.float32
    res = P.StepResult.from_wire(mgr.step(acting([0.95, 1.0, 0.5])))
    assert res.progress.tolist() == pytest.approx([0.95, 1.0, 0.5])
    assert res.success.tolist() == [True, True, False] and res.terminated.tolist() == [False, True, False]      # env 0 passed the threshold and goes on; env 1 is clean: terminal
    res = P.StepResult.from_wire(mgr.step(acting([1.0, 0.0, 0.5])))                                          # env 1's row is held: the manager repeats ITS last action, the action given is ignored
    assert res.acting.tolist() == [True, False, True] and res.terminated.tolist() == [True, False, False]
    assert res.progress[1] == pytest.approx(1.0) and res.progress[0] == pytest.approx(1.0)
    res = P.StepResult.from_wire(mgr.step(acting([1.0, 1.0, 0.7])))
    res = P.StepResult.from_wire(mgr.step(acting([1.0, 1.0, 0.7])))
    assert res.truncated.tolist() == [False, False, True] and res.all_done and res.success.tolist() == [True, True, False]


def test_a_simulator_without_progress_says_nothing_and_the_old_rules_hold():
    mgr = VectorEnvManager(FakeSim(2), max_steps=3, auto_reset=False)
    assert "progress" not in mgr.reset(seed=0)
    res = mgr.step(acting([1.0, 0.0]))
    assert "progress" not in res and res["terminated"].tolist() == [True, False]


def test_the_progress_crosses_the_wire_and_several_servers_are_stacked():
    mgr = VectorEnvManager(ProgressSim(2), max_steps=3, auto_reset=False, end_on_success=False)
    mgr.reset(seed=0)
    a = P.StepResult.from_wire(mgr.step(acting([0.2, 0.4])))
    b = P.StepResult.from_wire(mgr.step(acting([0.3, 0.5])))
    both = P.concat_results([a, b], [2, 2])
    assert both.progress.tolist() == pytest.approx([0.2, 0.4, 0.3, 0.5])
    plain = P.StepResult.from_wire({**mgr.step(acting([0.3, 0.5])), "progress": None})
    assert plain.progress is None and P.concat_results([a, plain], [2, 2]).progress is None


# -- the ink model: a clean board ---------------------------------------------------------------------------------------------------------------------
def test_the_board_is_clean_only_when_the_last_cell_of_ink_is_gone():
    from src.envs.whiteboard.ink import InkBoard
    board = InkBoard(2)
    board.reset(3)
    assert not board.clean().any() and (board.erased_fraction() == 0).all()
    board.ink[0] = False
    board.ink[1, board.ink[1].nonzero()[0][0], board.ink[1].nonzero()[1][0]] = False        # one cell of ink fewer, not all
    assert board.clean().tolist() == [True, False] and board.erased_fraction()[0] == 1.0 and 0 < board.erased_fraction()[1] < 1
