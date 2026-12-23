"""Extracted touch features: what the model is given INSTEAD of the raw taxels and force when `features: extracted` (docs/touch/features.md). numpy only.

The input is a WINDOW of the last `WINDOW` (8) raw readings, oldest first, the last one being the current step:

    tactile   (N, L, 2, 7, 4)   N    net contact force of each taxel zone, [finger, row, column]; row 0 = fingertip           (extra/tactile)
    force     (N, L, 3)         N    wrist force sensor, in the sensor's frame (already smoothed by the environment)          (extra/ft_force)

The gripper effort has no feature: it is constant in every task (standard deviation 0 over the demonstrations).

The features, in the order of the vector (`layout`): [force features | taxel features | the two taxel images]. Each one is a function of the window and of nothing else.

    name             size   what it is                                                                                          scaling
    force_vec          3    the wrist force, signed-log                                                                           z-score
    force_norm         1    |F|, log                                                                                             z-score
    force_lat_ratio    1    |F lateral| / (|F normal| + 1 N), at most 3, divided by 3: a friction / jam ratio                    none (in [0, 1])
    force_delta        3    F(t) - F(t-1), signed-log: a shock, a release                                                         z-score
    win_force_mean     1    mean of |F| over the window, log                                                                      z-score
    win_force_std      1    standard deviation of |F| over the window, log: is the force steady or moving                          z-score
    taxel_total        2    sum of the 28 taxels of each finger, log                                                              z-score
    taxel_asym         1    (left - right) / (left + right): which finger carries the load (0 without contact)                    none (in [-1, 1])
    taxel_cop          4    centre of pressure of each finger, (row, column) in [-1, 1] (0 without contact)                       none
    taxel_area         2    share of the 28 taxels above the contact floor, per finger                                            none (in [0, 1])
    win_taxel_mean     1    mean over the window of the total taxel force (both fingers), log                                     z-score
    win_taxel_std      1    standard deviation of it over the window, log                                                         z-score
    taxel_force       56    the (2, 7, 4) taxel image: log of the force of each taxel                                             z-score per taxel
    taxel_contrast    56    (r(t) - r(t-1)) / (r(t) + r(t-1) + floor) per taxel, 0 under the floor (arXiv 2610.10510, "C")        none (in (-1, 1))

The two images are the last 112 entries of the vector, as a (4, 7, 4) array: channels [taxel_force finger 0, finger 1, taxel_contrast finger 0, finger 1]. The convolutional encoder
reads them as a 7 x 4 image of 4 channels (src/models/touch_encoder.py). With only the force switched on there is no image.

"z-score": (x - mean) / std with the mean and the std of that feature over the demonstrations of the run (src/touch/feature_stats.py), a channel that never moves (std < 1e-6) is 0, and
the result is clipped to +-10. The mean and the std are computed with THIS code on every step of the demonstrations, the first steps of an episode padded like the rollouts pad them
(the first observation repeated), so that training and acting see the same numbers. The `normal` axis of force_lat_ratio is the axis of the wrist force with the largest |mean| over
the demonstrations (also in the statistics file).
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

WINDOW = 8                      # steps: 8 / 15 Hz = 0.53 s
CONTACT_FLOOR_N = 0.1           # a taxel below this reads "no contact"; also the epsilon of the contrast
LATERAL_REG_N = 1.0             # added to |F normal| in force_lat_ratio so that the ratio stays finite without contact
RATIO_MAX = 3.0
STD_MIN = 1e-6                  # a feature channel whose std over the demonstrations is below this is a constant: 0
Z_CLIP = 10.0
N_FINGERS, ROWS, COLS = 2, 7, 4
CELLS = ROWS * COLS             # 28 taxels per finger
TAXEL_SHAPE = (N_FINGERS, ROWS, COLS)
GRID_CHANNELS = 4               # taxel_force (2) + taxel_contrast (2)
GRID_DIM = GRID_CHANNELS * CELLS      # 112
CONSTANTS = {"window": WINDOW, "contact_floor_n": CONTACT_FLOOR_N, "lateral_reg_n": LATERAL_REG_N, "ratio_max": RATIO_MAX}


@dataclasses.dataclass(frozen=True)
class Feature:
    name: str
    family: str          # "force" | "taxel"
    size: int
    norm: str            # "z" | "none"
    grid: bool           # one of the two taxel images
    doc: str


FEATURES: Tuple[Feature, ...] = (
    Feature("force_vec", "force", 3, "z", False, "the wrist force (signed log)"),
    Feature("force_norm", "force", 1, "z", False, "norm of the wrist force"),
    Feature("force_lat_ratio", "force", 1, "none", False, "lateral / normal force: friction or jam"),
    Feature("force_delta", "force", 3, "z", False, "change of the wrist force since the last step"),
    Feature("win_force_mean", "force", 1, "z", False, "mean |F| over the window"),
    Feature("win_force_std", "force", 1, "z", False, "std of |F| over the window"),
    Feature("taxel_total", "taxel", 2, "z", False, "total taxel force per finger"),
    Feature("taxel_asym", "taxel", 1, "none", False, "left / right load asymmetry"),
    Feature("taxel_cop", "taxel", 4, "none", False, "centre of pressure per finger"),
    Feature("taxel_area", "taxel", 2, "none", False, "share of taxels in contact per finger"),
    Feature("win_taxel_mean", "taxel", 1, "z", False, "mean total taxel force over the window"),
    Feature("win_taxel_std", "taxel", 1, "z", False, "std of the total taxel force over the window"),
    Feature("taxel_force", "taxel", 2 * CELLS, "z", True, "the taxel image"),
    Feature("taxel_contrast", "taxel", 2 * CELLS, "none", True, "temporal contrast of each taxel"),
)
BY_NAME: Dict[str, Feature] = {f.name: f for f in FEATURES}
NAMES: Tuple[str, ...] = tuple(f.name for f in FEATURES)


def layout(use_force: bool, use_tactile: bool) -> Tuple[Feature, ...]:
    """The features of a vector, in order: the force ones, the taxel ones that are not images, then the two images (always the last 112 entries)."""
    return tuple(f for f in FEATURES if (f.family == "force" and use_force) or (f.family == "taxel" and use_tactile))


def vector_dim(use_force: bool, use_tactile: bool) -> int:
    """Entries of the vector before the images (what the convolutional encoder calls `force_dim`)."""
    return sum(f.size for f in layout(use_force, use_tactile) if not f.grid)


def dim(use_force: bool, use_tactile: bool) -> int:
    return sum(f.size for f in layout(use_force, use_tactile))


def grid_dim(use_tactile: bool) -> int:
    return GRID_DIM if use_tactile else 0


def slog(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _check_window(name: str, value: np.ndarray, tail: Tuple[int, ...]) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 + len(tail) or value.shape[2:] != tail or value.shape[1] < 2:
        raise ValueError(f"{name}: a window (N, L >= 2, {', '.join(str(t) for t in tail)}) is expected, got shape {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name}: non-finite value in the touch window")
    return value


def compute(tactile: Optional[np.ndarray] = None, force: Optional[np.ndarray] = None, *, normal_axis: int = 2) -> Dict[str, np.ndarray]:
    """The features of the windows, BEFORE the z-score: {name: (N, size) float64}. `tactile` (N, L, 2, 7, 4) and/or `force` (N, L, 3), oldest frame first, the last one is now."""
    if tactile is None and force is None:
        raise ValueError("no signal given")
    if not 0 <= int(normal_axis) < 3:
        raise ValueError(f"normal_axis must be 0, 1 or 2, got {normal_axis!r}")
    out: Dict[str, np.ndarray] = {}
    if force is not None:
        w = _check_window("force", force, (3,))
        now, before = w[:, -1], w[:, -2]
        magnitude = np.linalg.norm(w, axis=-1)                                                   # (N, L)
        axis = int(normal_axis)
        lateral = np.linalg.norm(np.delete(now, axis, axis=1), axis=1)
        ratio = np.minimum(lateral / (np.abs(now[:, axis]) + LATERAL_REG_N), RATIO_MAX) / RATIO_MAX
        out["force_vec"] = slog(now)
        out["force_norm"] = np.log1p(magnitude[:, -1:])
        out["force_lat_ratio"] = ratio[:, None]
        out["force_delta"] = slog(now - before)
        out["win_force_mean"] = np.log1p(magnitude.mean(axis=1, keepdims=True))
        out["win_force_std"] = np.log1p(magnitude.std(axis=1, keepdims=True))
    if tactile is not None:
        t = _check_window("tactile", tactile, TAXEL_SHAPE)
        if np.any(t < 0):
            raise ValueError("tactile: negative taxel force (the taxels are the norm of a contact force)")
        now, before = t[:, -1], t[:, -2]                                                         # (N, 2, 7, 4)
        total = t.sum(axis=(3, 4))                                                               # (N, L, 2)
        left, right = total[:, -1, 0], total[:, -1, 1]
        loaded = (left + right) > CONTACT_FLOOR_N
        rows = (np.arange(ROWS) - (ROWS - 1) / 2) / ((ROWS - 1) / 2)                              # [-1, 1]
        cols = (np.arange(COLS) - (COLS - 1) / 2) / ((COLS - 1) / 2)
        cop = np.zeros((len(t), N_FINGERS, 2))
        for f in range(N_FINGERS):
            tot = total[:, -1, f]
            ok = tot > CONTACT_FLOOR_N
            safe = np.where(ok, tot, 1.0)
            cop[:, f, 0] = np.where(ok, (now[:, f] * rows[None, :, None]).sum(axis=(1, 2)) / safe, 0.0)
            cop[:, f, 1] = np.where(ok, (now[:, f] * cols[None, None, :]).sum(axis=(1, 2)) / safe, 0.0)
        both = total.sum(axis=2)                                                                 # (N, L)
        out["taxel_total"] = np.log1p(total[:, -1])
        out["taxel_asym"] = np.where(loaded, (left - right) / (left + right + 1e-9), 0.0)[:, None]
        out["taxel_cop"] = cop.reshape(len(t), -1)
        out["taxel_area"] = (now > CONTACT_FLOOR_N).mean(axis=(2, 3))
        out["win_taxel_mean"] = np.log1p(both.mean(axis=1, keepdims=True))
        out["win_taxel_std"] = np.log1p(both.std(axis=1, keepdims=True))
        out["taxel_force"] = np.log1p(now).reshape(len(t), -1)
        contrast = (now - before) / (now + before + CONTACT_FLOOR_N)
        contrast = np.where(np.maximum(now, before) < CONTACT_FLOOR_N, 0.0, contrast)
        out["taxel_contrast"] = contrast.reshape(len(t), -1)
    return out


def normalise(raw: Mapping[str, np.ndarray], mean: Mapping[str, np.ndarray], std: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """The z-score of the features that have one (the others pass as they are). A channel with std < STD_MIN is 0; the result is clipped to +-Z_CLIP."""
    out = {}
    for name, value in raw.items():
        if BY_NAME[name].norm != "z":
            out[name] = value
            continue
        s = np.asarray(std[name], dtype=np.float64)
        z = np.where(s > STD_MIN, (value - np.asarray(mean[name], dtype=np.float64)) / np.where(s > STD_MIN, s, 1.0), 0.0)
        out[name] = np.clip(z, -Z_CLIP, Z_CLIP)
    return out


def assemble(features: Mapping[str, np.ndarray], use_force: bool, use_tactile: bool) -> np.ndarray:
    """(N, dim) float32 in the order of `layout`."""
    parts: List[np.ndarray] = [np.asarray(features[f.name]).reshape(len(features[f.name]), -1) for f in layout(use_force, use_tactile)]
    if not parts:
        raise ValueError("no feature selected")
    out = np.concatenate(parts, axis=1).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite extracted feature")
    return out


def extract(tactile: Optional[np.ndarray], force: Optional[np.ndarray], stats, use_force: bool, use_tactile: bool) -> np.ndarray:
    """The vector the model reads: windows -> features -> z-scores (`stats`: src/touch/feature_stats.py `FeatureStats`) -> (N, dim) float32."""
    raw = compute(tactile if use_tactile else None, force if use_force else None, normal_axis=stats.normal_axis)
    return assemble(normalise(raw, stats.mean, stats.std), use_force, use_tactile)
