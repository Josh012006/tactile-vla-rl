"""The picture of the whiteboard of an evaluation episode (whiteboard task only): the writing at the start and at the end of the episode, side by side, with a text bar.
numpy + Pillow, no simulator: the images are the server's `ink_image` (N, rows, cols) uint8, 255 clean / 30 ink, row 0 = the bottom of the board (src/envs/isaaclab/forge_backend.py).

Used by src/eval/episodes.py (`run_batch`, option `boards`): one PNG per filmed episode, in <output-dir>/boards/<step>/ep_<episode>_seed<seed>.png (scripts/eval_sft.py --save-boards).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np

SCALE = 4                   # one ink cell (5 mm) is drawn as 4 x 4 pixels: a 120 x 80 board is 480 x 320
GAP = 16                    # pixels between the two pictures
BAR = 28                    # text bar under the pictures
BORDER = 2                  # frame around each picture (grey)


def _panel(image: np.ndarray) -> np.ndarray:
    """One board as an (H, W, 3) uint8 picture: row 0 of the grid is the bottom of the board, so it is flipped; enlarged SCALE times; framed."""
    grid = np.asarray(image, dtype=np.uint8)
    if grid.ndim != 2:
        raise ValueError(f"a board image is (rows, cols), got shape {grid.shape}")
    big = np.repeat(np.repeat(grid[::-1], SCALE, axis=0), SCALE, axis=1)
    rgb = np.repeat(big[:, :, None], 3, axis=2)
    out = np.full((rgb.shape[0] + 2 * BORDER, rgb.shape[1] + 2 * BORDER, 3), 128, np.uint8)
    out[BORDER:-BORDER, BORDER:-BORDER] = rgb
    return out


def board_picture(start: np.ndarray, end: np.ndarray, erased_fraction: Optional[float] = None, success: Optional[bool] = None, label: str = "") -> np.ndarray:
    """start | end, with a text bar: the label, the share of the writing erased and whether the episode succeeded. (H, W, 3) uint8."""
    from PIL import Image, ImageDraw, ImageFont

    a, b = _panel(start), _panel(end)
    if a.shape != b.shape:
        raise ValueError(f"start and end boards differ: {a.shape} and {b.shape}")
    body = np.concatenate([a, np.full((a.shape[0], GAP, 3), 255, np.uint8), b], axis=1)
    frame = np.full((body.shape[0] + BAR, body.shape[1], 3), 255, np.uint8)
    frame[:body.shape[0]] = body
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=16)                    # Pillow >= 10.1; older versions only have the small bitmap font
    except TypeError:
        font = ImageFont.load_default()
    parts = [label] if label else []
    parts.append("start | end")
    if erased_fraction is not None:
        parts.append(f"{100 * float(erased_fraction):.1f} % erased")
    if success is not None:
        parts.append("success" if success else "failure")
    d.text((6, body.shape[0] + 5), "   ".join(parts), fill=(0, 0, 0), font=font)
    return np.asarray(im)


def write_board(path: Path, start: np.ndarray, end: np.ndarray, erased_fraction: Optional[float] = None, success: Optional[bool] = None, label: str = "") -> str:
    """Write `board_picture` as a PNG (to a temporary file, then renamed: a reader never sees half a file). Returns the file's name."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    Image.fromarray(board_picture(start, end, erased_fraction, success, label)).save(tmp, format="PNG")
    os.replace(tmp, path)
    return path.name
