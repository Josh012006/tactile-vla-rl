"""Per-channel statistics of the touch signals of a set of demonstrations. numpy only.

Two things need them, and nothing else does (the real signals, `zeros` and `shuffled` use none):

    input: constant     the vector the model is given instead of the signals: the MEAN of each channel over the demonstrations, in the space the model reads
                        (after sign(x) * log1p(|x|)). A signal that is there, in the range of the real ones, and carries no information about the episode.
    perturbations       the noise of src/touch/perturb.py is a multiple of the standard deviation of each channel over the demonstrations, in raw units (N, N.m).

The file is written by `python -m scripts.demos.compute_touch_stats` from the .npz files of a demonstration folder, one per demonstration set (not per model: nothing here depends on
the chunk length), at `assets/touch_stats/<task>/<set>.json`:

    {"version": 1, "source": "demos/isaaclab/ForgePegInsert_Robotiq_teleop", "episodes": 50, "steps": 7500,
     "signals": {"wrist_force": {"raw_mean": [3], "raw_std": [3], "log_mean": [3], "log_std": [3]},
                 "grip_effort": {... [1]},
                 "taxels":      {... [56], the (2, 7, 4) array flattened in C order, as in the vector of src/touch/features.py}}}

Every step of every episode counts once (the demonstrations are played at the same rate: a longer episode weighs more, as it does in the training set).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

VERSION = 1
SIGNALS = ("wrist_force", "grip_effort", "taxels")                                  # the order of the vector: force part, then taxels
SIGNAL_SIZES = {"wrist_force": 3, "grip_effort": 1, "taxels": 56}
FIELDS = ("raw_mean", "raw_std", "log_mean", "log_std")
ROOT = Path(__file__).resolve().parents[2]


def log_map(raw: np.ndarray) -> np.ndarray:
    """The scaling of every touch signal (src/touch/features.py): sign(x) * log1p(|x|)."""
    raw = np.asarray(raw, dtype=np.float64)
    return np.sign(raw) * np.log1p(np.abs(raw))


class TouchStats:
    """The statistics of one demonstration set (see the module docstring)."""

    def __init__(self, signals: Mapping[str, Mapping[str, np.ndarray]], source: str = "", episodes: int = 0, steps: int = 0):
        self.signals: Dict[str, Dict[str, np.ndarray]] = {}
        for name, block in signals.items():
            if name not in SIGNAL_SIZES:
                raise ValueError(f"touch statistics: unknown signal {name!r} (known: {list(SIGNALS)})")
            missing = [f for f in FIELDS if f not in block]
            if missing:
                raise ValueError(f"touch statistics: signal {name!r} lacks {missing}")
            out = {f: np.asarray(block[f], dtype=np.float64).reshape(-1) for f in FIELDS}
            bad = [f for f, v in out.items() if v.shape != (SIGNAL_SIZES[name],) or not np.all(np.isfinite(v))]
            if bad:
                raise ValueError(f"touch statistics: {name}.{bad} must be {SIGNAL_SIZES[name]} finite values")
            self.signals[name] = out
        self.source, self.episodes, self.steps = source, int(episodes), int(steps)

    # -- building --------------------------------------------------------------------------------------------------------------------
    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray], source: str = "", episodes: int = 0) -> "TouchStats":
        """`arrays`: signal name -> (steps, ...) raw readings of ALL the steps of the set: wrist_force (T, 3), grip_effort (T,) or (T, 1), taxels (T, 2, 7, 4) or (T, 56)."""
        if not arrays:
            raise ValueError("touch statistics: no signal given")
        signals, steps = {}, 0
        for name, values in arrays.items():
            if name not in SIGNAL_SIZES:
                raise ValueError(f"touch statistics: unknown signal {name!r} (known: {list(SIGNALS)})")
            raw = np.asarray(values, dtype=np.float64)
            raw = raw.reshape(len(raw), -1)
            if raw.shape[1] != SIGNAL_SIZES[name] or len(raw) < 1:
                raise ValueError(f"touch statistics: {name} must be (steps, {SIGNAL_SIZES[name]}) after flattening, got {np.asarray(values).shape}")
            if not np.all(np.isfinite(raw)):
                raise ValueError(f"touch statistics: non-finite value in {name}")
            logged = log_map(raw)
            signals[name] = {"raw_mean": raw.mean(0), "raw_std": raw.std(0), "log_mean": logged.mean(0), "log_std": logged.std(0)}
            steps = max(steps, len(raw))
        return cls(signals, source, episodes, steps)

    # -- what the callers need ---------------------------------------------------------------------------------------------------------
    def has(self, *names: str) -> bool:
        return all(n in self.signals for n in names)

    def require(self, names: Tuple[str, ...], where: str) -> None:
        missing = [n for n in names if n not in self.signals]
        if missing:
            raise ValueError(f"{where}: the touch statistics ({self.source or 'file'}) have no {missing}: they were computed from demonstrations recorded without them")

    def constant_vector(self, names: Tuple[str, ...], where: str = "touch") -> np.ndarray:
        """The vector of the `constant` control for the signals `names` (in the order of the vector: wrist_force, grip_effort, taxels): the mean of each channel in log space."""
        self.require(names, where)
        return np.concatenate([self.signals[n]["log_mean"] for n in names]).astype(np.float32)

    def raw_std(self, name: str, where: str = "touch") -> np.ndarray:
        self.require((name,), where)
        return self.signals[name]["raw_std"].astype(np.float32)

    # -- file ------------------------------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": VERSION, "source": self.source, "episodes": self.episodes, "steps": self.steps,
                "signals": {n: {f: [float(x) for x in self.signals[n][f]] for f in FIELDS} for n in SIGNALS if n in self.signals}}

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        return path

    @classmethod
    def from_dict(cls, raw: Mapping, where: str = "touch statistics") -> "TouchStats":
        if not isinstance(raw, Mapping) or raw.get("version") != VERSION or not isinstance(raw.get("signals"), Mapping):
            raise ValueError(f"{where}: not a touch statistics file of version {VERSION} (written by python -m scripts.demos.compute_touch_stats)")
        return cls(raw["signals"], str(raw.get("source", "")), int(raw.get("episodes", 0)), int(raw.get("steps", 0)))


def resolve(path) -> Path:
    """`path` as given, or relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


_CACHE: Dict[Tuple[str, int, int], TouchStats] = {}


def load(path, where: str = "touch_stats") -> TouchStats:
    """The statistics in `path` (a file of this repository's, relative to its root, or absolute). Read once per file version."""
    full = resolve(path)
    if not full.is_file():
        raise FileNotFoundError(f"{where}: no touch statistics file {full}. Write it with python -m scripts.demos.compute_touch_stats (docs/touch/touch.md)")
    info = full.stat()
    key = (str(full), info.st_mtime_ns, info.st_size)
    if key not in _CACHE:
        _CACHE[key] = TouchStats.from_dict(json.loads(full.read_text()), f"{where} ({full})")
    return _CACHE[key]


def episode_arrays(folder, max_episodes: int = 0) -> Tuple[Dict[str, np.ndarray], int]:
    """({signal: all the steps of the first `max_episodes` episodes (0 = all) of a demonstration folder}, number of episodes), reading only the touch arrays of the .npz files
    (not the images). A signal that no episode has is left out; one that only some have is an error (the set would be a mix, as src/algos/demos.py refuses)."""
    files = sorted(Path(folder).glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"no ep_*.npz in {folder}")
    if max_episodes:
        files = files[:max_episodes]
    names = {"wrist_force": "ft_force", "grip_effort": "gripper_effort", "taxels": "tactile"}
    columns: Dict[str, list] = {n: [] for n in names}
    for f in files:
        with np.load(f) as z:
            for signal, key in names.items():
                if key in z.files:
                    columns[signal].append(np.asarray(z[key], dtype=np.float64))
    out: Dict[str, np.ndarray] = {}
    for signal, parts in columns.items():
        if not parts:
            continue
        if len(parts) != len(files):
            raise ValueError(f"{folder}: only {len(parts)} of the {len(files)} episodes hold {names[signal]!r}: do not mix demonstrations recorded with and without it")
        out[signal] = np.concatenate([p.reshape(len(p), -1) for p in parts])
    return out, len(files)


def compute_for_folder(folder, max_episodes: int = 0, source: Optional[str] = None) -> TouchStats:
    arrays, episodes = episode_arrays(folder, max_episodes)
    if not arrays:
        raise ValueError(f"{folder}: no episode holds ft_force, gripper_effort or tactile")
    return TouchStats.from_arrays(arrays, source if source is not None else str(folder), episodes)
