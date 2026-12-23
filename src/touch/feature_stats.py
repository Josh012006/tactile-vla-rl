"""Statistics of the EXTRACTED touch features over a set of demonstrations (src/touch/extract.py). numpy only.

What needs them: the z-score of the features that have one, and the normal axis of the wrist force (the axis with the largest |mean|), which the lateral / normal ratio uses. One file
per task and demonstration set, `assets/touch_features/<task>/<set>.json`, written by `python -m scripts.demos.compute_touch_features`:

    {"version": 1, "source": "demos/isaaclab/Whiteboard_Robotiq_teleop", "episodes": 100, "steps": 28679,
     "constants": {"window": 8, "contact_floor_n": 0.1, "lateral_reg_n": 1.0, "ratio_max": 3.0},
     "normal_axis": 2, "wrist_force_raw_mean": [3],
     "features": {"force_vec": {"mean": [3], "std": [3]}, "taxel_force": {"mean": [56], "std": [56]}, ...}}      # the z-scored features only

Every step of every episode counts once, with the window built the way the training set and the rollouts build it (src/touch/history.py). A file written with other constants than the
code's is refused (the numbers would not mean what the code computes): write it again.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from src.touch import extract as X
from src.touch.history import episode_window_index

VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
CHUNK = 4096                       # steps whose windows are built at once


class FeatureStats:
    def __init__(self, mean: Mapping[str, np.ndarray], std: Mapping[str, np.ndarray], normal_axis: int, force_raw_mean: Optional[np.ndarray] = None, *, source: str = "",
                 episodes: int = 0, steps: int = 0, constants: Optional[Mapping[str, float]] = None):
        self.constants = dict(constants if constants is not None else X.CONSTANTS)
        if self.constants != X.CONSTANTS:
            raise ValueError(f"feature statistics ({source or 'file'}) were computed with {self.constants}, the code uses {X.CONSTANTS}: write them again "
                             f"(python -m scripts.demos.compute_touch_features)")
        if not 0 <= int(normal_axis) < 3:
            raise ValueError(f"normal_axis must be 0, 1 or 2, got {normal_axis!r}")
        self.mean: Dict[str, np.ndarray] = {}
        self.std: Dict[str, np.ndarray] = {}
        for name in set(mean) | set(std):
            if name not in X.BY_NAME or X.BY_NAME[name].norm != "z":
                raise ValueError(f"feature statistics: {name!r} is not a z-scored feature (those are {[f.name for f in X.FEATURES if f.norm == 'z']})")
            m, s = np.asarray(mean[name], dtype=np.float64).reshape(-1), np.asarray(std[name], dtype=np.float64).reshape(-1)
            size = X.BY_NAME[name].size
            if m.shape != (size,) or s.shape != (size,) or not np.all(np.isfinite(m)) or not np.all(np.isfinite(s)) or np.any(s < 0):
                raise ValueError(f"feature statistics: {name} needs {size} finite means and non-negative stds")
            self.mean[name], self.std[name] = m, s
        self.normal_axis = int(normal_axis)
        self.force_raw_mean = None if force_raw_mean is None else np.asarray(force_raw_mean, dtype=np.float64).reshape(3)
        self.source, self.episodes, self.steps = source, int(episodes), int(steps)

    def has_family(self, family: str) -> bool:
        return any(f.family == family and f.name in self.mean for f in X.FEATURES if f.norm == "z")

    def require(self, use_force: bool, use_tactile: bool, where: str) -> None:
        """Raise unless the statistics hold every z-scored feature of the selected families (they were computed from demonstrations that had the signals)."""
        missing = [f.name for f in X.layout(use_force, use_tactile) if f.norm == "z" and f.name not in self.mean]
        if missing:
            raise ValueError(f"{where}: the feature statistics ({self.source or 'file'}) have no {missing}: they were computed from demonstrations recorded without those signals")

    # -- file ---------------------------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": VERSION, "source": self.source, "episodes": self.episodes, "steps": self.steps, "constants": self.constants, "normal_axis": self.normal_axis,
                "wrist_force_raw_mean": None if self.force_raw_mean is None else [float(x) for x in self.force_raw_mean],
                "features": {n: {"mean": [float(x) for x in self.mean[n]], "std": [float(x) for x in self.std[n]]} for n in X.NAMES if n in self.mean}}

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        return path

    @classmethod
    def from_dict(cls, raw: Mapping, where: str = "feature statistics") -> "FeatureStats":
        if not isinstance(raw, Mapping) or raw.get("version") != VERSION or not isinstance(raw.get("features"), Mapping):
            raise ValueError(f"{where}: not a feature statistics file of version {VERSION} (written by python -m scripts.demos.compute_touch_features)")
        feats = raw["features"]
        return cls({n: v["mean"] for n, v in feats.items()}, {n: v["std"] for n, v in feats.items()}, int(raw["normal_axis"]), raw.get("wrist_force_raw_mean"),
                   source=str(raw.get("source", "")), episodes=int(raw.get("episodes", 0)), steps=int(raw.get("steps", 0)), constants=raw.get("constants"))


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


_CACHE: Dict[Tuple[str, int, int], FeatureStats] = {}


def load(path, where: str = "feature_stats") -> FeatureStats:
    """The statistics in `path` (repository-relative or absolute). Read once per file version."""
    full = resolve(path)
    if not full.is_file():
        raise FileNotFoundError(f"{where}: no feature statistics file {full}. Write it with python -m scripts.demos.compute_touch_features (docs/touch/features.md)")
    info = full.stat()
    key = (str(full), info.st_mtime_ns, info.st_size)
    if key not in _CACHE:
        _CACHE[key] = FeatureStats.from_dict(json.loads(full.read_text()), f"{where} ({full})")
    return _CACHE[key]


# -- computing -----------------------------------------------------------------------------------------------------------------------
def episode_signals(folder, max_episodes: int = 0) -> Tuple[list, int]:
    """([(tactile (T, 2, 7, 4) or None, force (T, 3) or None) per episode], number of episodes) of the first `max_episodes` (0 = all) ep_*.npz of a folder; reads the touch arrays only, not the images.
    A signal that only some episodes hold is an error (the set would be a mix)."""
    files = sorted(Path(folder).glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"no ep_*.npz in {folder}")
    if max_episodes:
        files = files[:max_episodes]
    episodes = []
    for f in files:
        with np.load(f) as z:
            tactile = np.asarray(z["tactile"], dtype=np.float64) if "tactile" in z.files else None
            force = np.asarray(z["ft_force"], dtype=np.float64) if "ft_force" in z.files else None
        episodes.append((tactile, force))
    for i, name in enumerate(("tactile", "ft_force")):
        have = sum(e[i] is not None for e in episodes)
        if have not in (0, len(episodes)):
            raise ValueError(f"{folder}: only {have} of the {len(episodes)} episodes hold {name!r}: do not mix demonstrations recorded with and without it")
    return episodes, len(files)


def windows_of(episode: np.ndarray, length: int, rows: slice) -> np.ndarray:
    """The windows (n, length, ...) of the steps `rows` of one episode array (T, ...)."""
    index = episode_window_index(len(episode), length)[rows]
    return episode[index]


def compute_features(episodes, normal_axis: int, length: int = X.WINDOW):
    """Yield, per chunk of steps of every episode, ({name: (n, size) raw features}, phase (n,) in [0, 1] = step / (T - 1)). The windows are those of the training set."""
    for tactile, force in episodes:
        steps = len(tactile if tactile is not None else force)
        for start in range(0, steps, CHUNK):
            rows = slice(start, min(start + CHUNK, steps))
            tw = windows_of(tactile, length, rows) if tactile is not None else None
            fw = windows_of(force, length, rows) if force is not None else None
            feats = X.compute(tw, fw, normal_axis=normal_axis)
            phase = np.arange(rows.start, rows.stop) / max(steps - 1, 1)
            yield feats, phase


def compute_for_folder(folder, max_episodes: int = 0, source: Optional[str] = None, survey_bins: int = 0):
    """(FeatureStats, survey or None). `survey_bins` > 0: also the mean of every feature channel in that many bins of the episode's progress (step / (T - 1)), and the share of the variance
    of each feature that the bin explains (eta squared), the numbers of docs/touch/features.md's survey."""
    episodes, n = episode_signals(folder, max_episodes)
    if all(e[0] is None and e[1] is None for e in episodes):
        raise ValueError(f"{folder}: no episode holds tactile or ft_force")
    steps = sum(len(e[0] if e[0] is not None else e[1]) for e in episodes)
    force_mean = None
    axis = 2
    if episodes[0][1] is not None:
        force_mean = np.concatenate([e[1] for e in episodes]).mean(axis=0)
        axis = int(np.argmax(np.abs(force_mean)))
    count = {}
    total, total2 = {}, {}
    bins = {}
    for feats, phase in compute_features(episodes, axis):
        for name, v in feats.items():
            count[name] = count.get(name, 0) + len(v)
            total[name] = total.get(name, 0.0) + v.sum(axis=0)
            total2[name] = total2.get(name, 0.0) + (v ** 2).sum(axis=0)
            if survey_bins:
                b = np.minimum((phase * survey_bins).astype(int), survey_bins - 1)
                acc = bins.setdefault(name, {"n": np.zeros(survey_bins), "sum": np.zeros((survey_bins, v.shape[1])), "sum2": np.zeros((survey_bins, v.shape[1]))})
                for k in range(survey_bins):
                    sel = v[b == k]
                    acc["n"][k] += len(sel)
                    acc["sum"][k] += sel.sum(axis=0)
                    acc["sum2"][k] += (sel ** 2).sum(axis=0)
    mean = {n: total[n] / count[n] for n in total}
    std = {n: np.sqrt(np.maximum(total2[n] / count[n] - mean[n] ** 2, 0.0)) for n in total}
    stats = FeatureStats({n: mean[n] for n in mean if X.BY_NAME[n].norm == "z"}, {n: std[n] for n in std if X.BY_NAME[n].norm == "z"}, axis, force_mean,
                         source=source if source is not None else str(folder), episodes=n, steps=steps)
    survey = None
    if survey_bins:
        survey = {}
        for name, acc in bins.items():
            cnt = np.maximum(acc["n"], 1)[:, None]
            bin_mean = acc["sum"] / cnt
            grand = total[name] / count[name]
            within = (acc["sum2"] - cnt * bin_mean ** 2).sum(axis=0)
            overall = total2[name] - count[name] * grand ** 2
            eta2 = np.where(overall > 1e-12, 1.0 - within / np.where(overall > 1e-12, overall, 1.0), 0.0)
            survey[name] = {"bin_mean": bin_mean, "overall_mean": grand, "overall_std": std[name], "eta2": np.clip(eta2, 0.0, 1.0)}
    return stats, survey
