"""The scripted wipe: where the eraser must go and how hard it must press, step by step (numpy only, no Isaac).

Validated by the twelfth probe (18 Dec. 2026, scripts/probe_whiteboard.py, 12/12 checks): two environments, the writing erased to 100 % in 359 control steps.

- Path: `plan_sweep(box, yaw)` per environment (the rows run across the wide side of the pad, whose yaw differs from one environment to the next).
- Pursuit: the aimed point is `path[min(idx + look, last)]`; `idx` moves on only when the eraser is within `tol` of the point it aims at. Tied to the clock the eraser,
  slowed down by friction, fell far behind the path and cut across the rows (probe 9).
- Pressure: the arm's PD turns an offset BELOW the fingertip into a force (about 1.45 N per mm at rest, 0.44 N per mm while sliding), so the offset is INTEGRATED:
  it keeps growing until the smoothed force reaches `target_force` (probe 11: a proportional law settled at 1 N for 6 N aimed).

`SweepController.delta(pos, force)` returns the (N, 3) move of the fingertip (m) for this step; the caller turns it into joint targets with the server's IK.
"""
from __future__ import annotations

import numpy as np

from src.envs.whiteboard.sweep import plan_sweep

MAX_LATERAL = 0.04        # m, largest lateral move asked per step (the arm follows ~36 % of it)
ZOFF_RANGE = (-0.02, 0.004)   # m, the vertical offset's limits (below the fingertip = pressing)
PRESS_GAIN = 0.0004       # m per N of force error and per step
FORCE_SMOOTHING = 0.5     # f_s = 0.5 * f_s + 0.5 * f


class SweepController:
    def __init__(self, box, yaws, *, target_force: float = 5.0, tol: float = 0.025, look: int = 4):
        self.target_force, self.tol, self.look = float(target_force), float(tol), int(look)
        plans = [plan_sweep(tuple(box), float(y)) for y in np.asarray(yaws, dtype=np.float64).reshape(-1)]
        self.paths = [p[0] for p in plans]
        self.rows_along = [p[1] for p in plans]
        self.pitches = [p[2] for p in plans]
        self.n = len(self.paths)
        self.last = np.array([len(p) - 1 for p in self.paths])
        self.idx = np.zeros(self.n, dtype=int)
        self.zoff = np.zeros(self.n)
        self.f_s = np.zeros(self.n)
        self.aim = np.zeros((self.n, 2))

    @property
    def done(self) -> bool:
        """The eraser reached the point it aimed at, at the end of every path."""
        return bool((self.idx >= self.last).all())

    @property
    def progress(self) -> np.ndarray:
        """(N,) share of the path done."""
        return self.idx / np.maximum(self.last, 1)

    def delta(self, pos, force) -> np.ndarray:
        """pos (N, 2) m: eraser in the board frame. force (N,) N: normal force of the last step. Returns (N, 3) m."""
        pos = np.asarray(pos, dtype=np.float64).reshape(self.n, 2)
        force = np.asarray(force, dtype=np.float64).reshape(self.n)
        for i in range(self.n):
            while self.idx[i] < self.last[i] and np.linalg.norm(self.paths[i][min(self.idx[i] + self.look, self.last[i])] - pos[i]) < self.tol:
                self.idx[i] += 1
        self.aim = np.array([self.paths[i][min(self.idx[i] + self.look, self.last[i])] for i in range(self.n)])
        out = np.zeros((self.n, 3))
        out[:, :2] = np.clip(self.aim - pos, -MAX_LATERAL, MAX_LATERAL)
        self.f_s = FORCE_SMOOTHING * self.f_s + (1.0 - FORCE_SMOOTHING) * force
        self.zoff = np.clip(self.zoff - PRESS_GAIN * (self.target_force - self.f_s), *ZOFF_RANGE)
        out[:, 2] = self.zoff
        return out
