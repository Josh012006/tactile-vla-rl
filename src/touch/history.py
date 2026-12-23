"""The last few steps of the touch signals, for the features that need more than the current reading (src/touch/extract.py). numpy only.

A window is `length` frames, oldest first, the LAST one being the current step. At the first steps of an episode there are fewer than `length` real frames: the FIRST observation
is repeated to fill the window (so a contrast or a difference is 0 at step 0, as in arXiv 2610.10510, and a window statistic is computed on what exists). Three places build windows and
they MUST agree, which is what tests/test_touch_history.py checks:

    the training set     `window_rows`: the rows of the previous steps of the same demonstration, clamped at its first step (src/algos/demos.py, DemoSet.sample);
    the rollouts         `TouchHistory`: a buffer kept by the loop, updated after EVERY environment step, not only when the model plans (src/eval/rollout.py, src/algos/rl_rollout.py);
    the statistics       `episode_window_index`: the same clamp over one episode (src/touch/feature_stats.py).

The signals that go in a window are the ones the policy is given: with `--touch-perturb` (src/touch/perturb.py) the taxels are altered BEFORE they enter the buffer, at every step, with the
same (episode, step) keys as in the training set.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np

from src.envs import protocol as P

SIGNAL_KEYS = {P.TACTILE: P.TOUCH_WINDOW_TACTILE, P.FT_FORCE: P.TOUCH_WINDOW_FORCE}      # observation key -> key of its window


def episode_window_index(steps: int, length: int) -> np.ndarray:
    """(steps, length): for each step t of ONE episode, the steps t-length+1 .. t, clamped at 0 (the first frame repeated)."""
    if steps < 1 or length < 1:
        raise ValueError(f"steps and length must be >= 1, got {steps}, {length}")
    t = np.arange(steps)[:, None]
    back = np.arange(length - 1, -1, -1)[None, :]
    return t - np.minimum(back, t)


def window_rows(rows, step_of, length: int) -> np.ndarray:
    """(B, length): for each row of a DemoSet, the rows of its window (the previous steps of the SAME episode, clamped at its first step), oldest first, the row itself last.
    `step_of[r]`: the step of row r inside its own episode (DemoSet.step_of)."""
    rows = np.asarray(rows, dtype=np.int64)
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    back = np.arange(length - 1, -1, -1)[None, :]
    return rows[:, None] - np.minimum(back, np.asarray(step_of, dtype=np.int64)[rows][:, None])


class TouchHistory:
    """The window of every environment of a rollout. `push` after the reset and after every step; `window()` is added to the observation the policy is given."""

    def __init__(self, num_envs: int, length: int):
        if num_envs < 1 or length < 2:
            raise ValueError(f"a history needs >= 1 environment and a window of >= 2 steps, got {num_envs} and {length}")
        self.n, self.length = int(num_envs), int(length)
        self.buffers: Dict[str, np.ndarray] = {}

    def push(self, obs: Mapping[str, np.ndarray], first: Optional[np.ndarray] = None) -> None:
        """The current observation of the N environments (the signals it holds: taxels, wrist force). `first[e]` True: environment e is at its first step, its window is filled with this frame
        (default: none is, except the very first call, which is the reset)."""
        present = [k for k in SIGNAL_KEYS if k in obs]
        if not present:
            raise KeyError(f"the observation holds no touch signal ({list(SIGNAL_KEYS)}): a policy that reads extracted features needs the taxels and / or the wrist force")
        fresh = not self.buffers
        first = np.ones(self.n, bool) if (first is None and fresh) else (np.zeros(self.n, bool) if first is None else np.asarray(first, bool))
        if first.shape != (self.n,):
            raise ValueError(f"`first` must have one entry per environment ({self.n}), got {first.shape}")
        for key in present:
            frame = np.array(obs[key], dtype=np.float32, copy=True)                    # the client's arrays are reused by the next step
            if frame.shape[0] != self.n:
                raise ValueError(f"{key}: {frame.shape[0]} environments, expected {self.n}")
            if key not in self.buffers:
                self.buffers[key] = np.repeat(frame[:, None], self.length, axis=1)
                continue
            buffer = self.buffers[key]
            buffer[:, :-1] = buffer[:, 1:].copy()
            buffer[:, -1] = frame
            if first.any():
                buffer[first] = frame[first][:, None]

    def window(self) -> Dict[str, np.ndarray]:
        """{window key: (N, length, ...)} of the signals pushed so far (copies)."""
        if not self.buffers:
            raise RuntimeError("TouchHistory.window() before any push")
        return {SIGNAL_KEYS[k]: v.copy() for k, v in self.buffers.items()}


def with_touch_window(obs: Mapping[str, np.ndarray], history: Optional[TouchHistory]) -> Dict[str, np.ndarray]:
    """`obs` + the windows of `history` (nothing added when there is none)."""
    return dict(obs) if history is None else {**obs, **history.window()}
