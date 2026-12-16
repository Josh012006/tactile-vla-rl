"""The path of the scripted wipe: a boustrophedon (back and forth rows) over the writing, in the board frame (numpy only)."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def row_pitch(eraser_half_height: float, overlap: float = 0.2) -> float:
    """Distance between two rows that leaves no gap: the footprint is 2 * eraser_half_height wide across the sweep, and neighbouring rows overlap by `overlap` of it."""
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap {overlap}: in [0, 1)")
    return 2.0 * float(eraser_half_height) * (1.0 - overlap)


def boustrophedon(box: Tuple[float, float, float, float], pitch: float, margin: float = 0.0) -> np.ndarray:
    """Corner waypoints (M, 2) m of rows along x, from the bottom row to the top row, each row in the other direction. `box` (x0, x1, y0, y1); `margin` widens it on all sides so the
    eraser's edge passes beyond the writing. The last row is placed on the top edge so nothing is left above it."""
    x0, x1, y0, y1 = box
    x0, x1, y0, y1 = x0 - margin, x1 + margin, y0 - margin, y1 + margin
    if pitch <= 0.0:
        raise ValueError(f"pitch {pitch}: must be positive")
    n_rows = int(np.ceil((y1 - y0) / pitch)) + 1
    ys = np.linspace(y0, y1, max(n_rows, 2))
    points = []
    for i, y in enumerate(ys):
        a, b = (x0, x1) if i % 2 == 0 else (x1, x0)
        points += [(a, y), (b, y)]
    return np.asarray(points, dtype=np.float64)


def densify(waypoints: np.ndarray, step: float) -> np.ndarray:
    """The polyline through `waypoints` (M, d) as points at most `step` apart (the corners are kept): one point per control step when `step` is the speed per step."""
    waypoints = np.asarray(waypoints, dtype=np.float64)
    if step <= 0.0:
        raise ValueError(f"step {step}: must be positive")
    out = [waypoints[0]]
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        out.extend(a + (b - a) * (j / n) for j in range(1, n + 1))
    return np.asarray(out)
