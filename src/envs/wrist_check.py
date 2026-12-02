"""Is the wrist image really a view from the hand? (numpy only: no Isaac Sim, usable on the cluster and on the demo files)

Why: in the Robotiq setups the wrist camera is rigidly mounted on the hand, so the gripper's fingers sit on the SAME pixels of every wrist image, whatever
the task or the scene. Sometimes (seen on the cluster: gear_mesh pilot 2, seed 101, the 300 frames of one episode; the teleop client on nut_thread and
gear_mesh) the wrist camera renders a completely different view for a whole episode (no fingers, a dark slab with a white cross turning with the hand), while
the exterior camera and the physics are fine. Such images silently end up in the demonstrations; this module detects them.

How: the image is reduced to 56 x 56 grey levels (block mean) and compared with a reference, on the pixels that never change in a good run:
    score = mean |image - reference| over `mask`        (grey levels, 0..255)
`assets/wrist_reference_robotiq.npz` was made from the 4231 wrist frames of 14 good pilot episodes (nut and gear, Robotiq, 224 x 224): `reference` = per-pixel
median, `mask` = pixels whose median absolute deviation over those frames is below 3 grey levels (62 % of the image). Measured:
    good frames, reference built WITHOUT the episode they come from (leave-one-episode-out): 0.9 to 13.4
    glitched frames (the 300 frames of the gear episode, and the client's screenshot):       49.3 to 62.7
so the default threshold 30 leaves a margin of more than 2x on both sides. Only valid for the Robotiq wrist camera (robots.py ROBOTIQ_WRIST).
"""
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

REFERENCE_PATH = Path(__file__).resolve().parent / "assets" / "wrist_reference_robotiq.npz"
SMALL = 56                       # side of the reduced image
DEFAULT_THRESHOLD = 30.0         # grey levels: above this a wrist image is not a view from the hand


def load_reference(path: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(reference (56, 56) float32, mask (56, 56) bool)."""
    data = np.load(path or REFERENCE_PATH)
    return data["reference"].astype(np.float32), data["mask"].astype(bool)


def reduce_images(images: np.ndarray) -> np.ndarray:
    """(N, H, W, 3) uint8 (or (H, W, 3)) -> (N, 56, 56) float32 grey levels: block mean when H and W are multiples of 56, else nearest-pixel sampling."""
    images = np.asarray(images)
    if images.ndim == 3:
        images = images[None]
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected images of shape (N, H, W, 3), got {images.shape}")
    n, h, w, _ = images.shape
    grey = images.astype(np.float32).mean(axis=-1)
    if h % SMALL == 0 and w % SMALL == 0:
        return grey.reshape(n, SMALL, h // SMALL, SMALL, w // SMALL).mean(axis=(2, 4))
    rows = (np.arange(SMALL) * h // SMALL).astype(int)
    cols = (np.arange(SMALL) * w // SMALL).astype(int)
    return grey[:, rows][:, :, cols]


def wrist_scores(images: np.ndarray, reference: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
    """(N,) float: how far each wrist image is from the reference (grey levels, on the pixels the gripper always covers)."""
    ref, mask = reference if reference is not None else load_reference()
    small = reduce_images(images)
    return np.abs(small - ref[None])[:, mask].mean(axis=1)


def wrist_glitches(images: np.ndarray, threshold: float = DEFAULT_THRESHOLD, reference: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
    """(N,) bool: True where the image is not a view from the hand."""
    return wrist_scores(images, reference) > float(threshold)
