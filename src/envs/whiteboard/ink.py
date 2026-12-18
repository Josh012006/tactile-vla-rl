"""The writing on the board and its erasure (numpy only: no Isaac Sim, tested on the CPU).

Version A of the task: the eraser is already held by the closed gripper at the start of the episode. What the simulator has to give this module, at every control step and
for every environment, is where the eraser touches the board and how hard it presses. Everything else is here, so the success rule is the same in the tests and on the cluster.

Board frame (metres): origin at the centre of the board, x to the right, y up, the board normal is z. Rows of the ink grid run along y (row 0 at the bottom), columns along x.

The writing is a set of pen strokes drawn on a regular grid (`cell_m` per cell) at the reset, seeded per (seed, environment): the same seed gives the same writing. A cell is ERASED when the
footprint of the eraser (a rectangle, turned by `yaw`) covers it while the eraser presses with at least `min_force` newtons. The eraser moves several centimetres per control step, so the
cells between the previous and the current position are covered too (the footprint is swept along the segment, in sub-steps shorter than half a cell): a fast wipe does not leave holes.

The measure of success is the erased fraction: 1 - (ink cells left) / (ink cells at the start). It is a number in [0, 1] that never decreases during an episode.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class InkBoard:
    def __init__(self, num_envs: int, board_size: Tuple[float, float] = (0.60, 0.40), cell_m: float = 0.005,
                 writing_box: Tuple[float, float, float, float] = (-0.18, 0.18, -0.10, 0.10), pen_width_m: float = 0.012,
                 strokes: Tuple[int, int] = (4, 7), eraser_half_size: Tuple[float, float] = (0.03, 0.015), min_force: float = 5.0):
        """board_size (width, height) m; writing_box (x0, x1, y0, y1) m where the strokes are drawn (inside the board); eraser_half_size (hx, hy) m of the footprint along
        the eraser's own axes; min_force N below which the eraser does not erase."""
        self.n = int(num_envs)
        self.board_size = (float(board_size[0]), float(board_size[1]))
        self.cell_m = float(cell_m)
        self.cols, self.rows = int(round(self.board_size[0] / self.cell_m)), int(round(self.board_size[1] / self.cell_m))
        x0, x1, y0, y1 = writing_box
        if not (-self.board_size[0] / 2 <= x0 < x1 <= self.board_size[0] / 2 and -self.board_size[1] / 2 <= y0 < y1 <= self.board_size[1] / 2):
            raise ValueError(f"writing_box {writing_box} is not inside the board {self.board_size}")
        self.writing_box = (float(x0), float(x1), float(y0), float(y1))
        self.pen_width_m, self.strokes = float(pen_width_m), (int(strokes[0]), int(strokes[1]))
        self.eraser_half_size = (float(eraser_half_size[0]), float(eraser_half_size[1]))
        self.min_force = float(min_force)
        # centres of the cells, board frame: (rows, cols)
        xs = (np.arange(self.cols) + 0.5) * self.cell_m - self.board_size[0] / 2
        ys = (np.arange(self.rows) + 0.5) * self.cell_m - self.board_size[1] / 2
        self.cell_x, self.cell_y = np.meshgrid(xs, ys)
        self.ink = np.zeros((self.n, self.rows, self.cols), dtype=bool)
        self.initial_cells = np.zeros(self.n, dtype=np.int64)
        self._prev_pos = np.zeros((self.n, 2))
        self._prev_active = np.zeros(self.n, dtype=bool)

    # -- the writing ---------------------------------------------------------------------------------------------------
    def _draw_strokes(self, rng: np.random.Generator) -> np.ndarray:
        x0, x1, y0, y1 = self.writing_box
        grid = np.zeros((self.rows, self.cols), dtype=bool)
        half = self.pen_width_m / 2
        for _ in range(int(rng.integers(self.strokes[0], self.strokes[1] + 1))):
            points = [np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])]
            for _ in range(int(rng.integers(2, 5))):                                  # 2 to 4 more points: a polyline
                step = rng.normal(0.0, 0.07, size=2)
                points.append(np.clip(points[-1] + step, [x0, y0], [x1, y1]))
            for a, b in zip(points[:-1], points[1:]):
                ab = b - a
                length2 = float(ab @ ab)
                px, py = self.cell_x - a[0], self.cell_y - a[1]
                t = np.zeros_like(px) if length2 == 0.0 else np.clip((px * ab[0] + py * ab[1]) / length2, 0.0, 1.0)
                grid |= np.hypot(px - t * ab[0], py - t * ab[1]) <= half
        return grid

    def reset(self, seed: int, env_ids: Optional[np.ndarray] = None) -> np.ndarray:
        """New writing for the environments `env_ids` (default all), drawn from (seed, environment index): the same seed gives the same writing. Returns the number of ink cells (N,)."""
        ids = np.arange(self.n) if env_ids is None else np.asarray(env_ids, dtype=np.int64)
        for i in ids:
            self.ink[i] = self._draw_strokes(np.random.default_rng([int(seed), int(i)]))
            self.initial_cells[i] = int(self.ink[i].sum())
            if self.initial_cells[i] == 0:
                raise RuntimeError(f"seed {seed}, environment {i}: the writing has no cell (pen {self.pen_width_m} m, cell {self.cell_m} m)")
        self._prev_active[ids] = False
        return self.initial_cells.copy()

    # -- the erasure -----------------------------------------------------------------------------------------------------
    def erase(self, pos: np.ndarray, yaw: np.ndarray, force: np.ndarray, acting: Optional[np.ndarray] = None) -> None:
        """One control step. pos (N, 2) m: where the eraser touches the board, board frame; yaw (N,) rad: its turn about the board normal; force (N,) N: the normal force on the board
        (0 when it does not touch); acting (N,) bool: the environments that run (an environment held in place after its episode ended must not erase)."""
        pos, yaw, force = np.asarray(pos, dtype=np.float64), np.asarray(yaw, dtype=np.float64), np.asarray(force, dtype=np.float64)
        active = force >= self.min_force
        if acting is not None:
            active &= np.asarray(acting, dtype=bool)
        start = np.where((active & self._prev_active)[:, None], self._prev_pos, pos)      # a first contact has no segment to sweep
        dist = np.linalg.norm(pos - start, axis=1)
        k = int(np.ceil(dist.max() / (self.cell_m / 2))) + 1 if active.any() else 1
        t = np.linspace(0.0, 1.0, k)
        samples = start[:, None, :] + t[None, :, None] * (pos - start)[:, None, :]       # (N, K, 2)
        c, s = np.cos(yaw)[:, None, None, None], np.sin(yaw)[:, None, None, None]
        dx = self.cell_x[None, None] - samples[:, :, 0][:, :, None, None]                # (N, K, rows, cols)
        dy = self.cell_y[None, None] - samples[:, :, 1][:, :, None, None]
        u, v = c * dx + s * dy, -s * dx + c * dy                                         # the cell in the eraser's own axes
        inside = (np.abs(u) <= self.eraser_half_size[0]) & (np.abs(v) <= self.eraser_half_size[1])
        covered = inside.any(axis=1) & active[:, None, None]
        self.ink &= ~covered
        self._prev_pos, self._prev_active = pos.copy(), active.copy()

    # -- what the task reads ---------------------------------------------------------------------------------------------
    def erased_fraction(self) -> np.ndarray:
        """(N,) in [0, 1]: 1 - ink cells left / ink cells at the start. Never decreases between two resets."""
        return 1.0 - self.ink.reshape(self.n, -1).sum(axis=1) / np.maximum(self.initial_cells, 1)

    def clean(self) -> np.ndarray:
        """(N,) bool: no ink left (the erased fraction is exactly 1)."""
        return ~self.ink.reshape(self.n, -1).any(axis=1)

    def success(self, threshold: float) -> np.ndarray:
        """(N,) bool: the erased fraction reached `threshold` (the criterion of the group; the value is set in the task YAML)."""
        return self.erased_fraction() >= float(threshold)

    def image(self) -> np.ndarray:
        """(N, rows, cols) uint8 for a texture: 255 clean board, 30 ink. Row 0 is the bottom of the board (flip it for an image with the top first)."""
        return np.where(self.ink, 30, 255).astype(np.uint8)
