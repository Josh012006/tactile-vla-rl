"""Small alterations of the taxels that a real sensor has: noise, a gain that differs from pad to pad, pads that do not work, a finger that is off. numpy only.

The question (docs/studies/touch_experiments.md): does a policy that reads the taxels stay good when the sensor is a little different from the one it was trained with? The
alterations are made on the RAW taxel readings (N, before the sign(x) * log1p(|x|) map of src/touch/features.py), because that is where a sensor is wrong, and only on the taxels
(the force signals stay as they are). Four kinds, each with a level:

    noise        an additive gaussian noise on every taxel, every step, of standard deviation `noise` times the standard deviation of that taxel over the demonstrations
                 (src/touch/stats.py, `raw_std`).
    gain         each taxel reads `gain_i` times what it should, `gain_i` drawn ONCE per episode in [1 - gain, 1 + gain] (calibration, manufacturing differences).
    dead         a fraction `dead` of the taxels that DO read something (those with a standard deviation > 0 over the demonstrations: 16 of the 56 in PegInsert and GearMesh, all
                 the 56 in NutThread) reads 0 for the WHOLE episode (worn or broken pads): `round(dead * number of active taxels)` of them, always that number. A taxel that never
                 moves cannot be made worse, so killing one would not alter anything and the same level would mean different things in different tasks.
    finger_off   all the 28 taxels of one of the two fingers read 0 for the whole episode (a finger without active taxel is never the one chosen if the other has some).

Coherence inside an episode is the point: a pad that is dead at the first step is dead at the last one, a gain does not drift, the noise level is fixed (its values are new at every
step, as noise is). Everything is a function of (seed, draw, episode key, step): no state, the same inputs give the same readings, whatever the batch or the order.
    episode key   evaluation: the seed of the episode (so every model sees the same sensor failures on the same episode); training: the index of the episode in the training set.
    draw          training only: the epoch, so that an episode has another failure pattern in the next epoch; 0 in the evaluation.
The levels are NESTED for one (seed, draw, key): `dead` 0.25 kills the pads of `dead` 0.10 and more, `gain` 0.30 is three times the deviation of `gain` 0.10 in the same direction,
`noise` 0.3 is three times the noise of `noise` 0.1 (same normal draws). The curves of success against the level compare the same sensor getting worse.

The named conditions of the evaluation are PRESETS. Training with alterations (`touch_perturb` of the SFT, docs/algos/sft.md) draws a condition at random per (episode, epoch):
`RandomPerturbation`. What this does not imitate: a change of the physics of the contact itself (another pad material, another friction), and drift inside an episode.
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Dict, Mapping, Optional, Sequence, Union

import numpy as np

from src.envs import protocol as P
from src.touch import stats as touch_stats

N_TAXELS = 56                                                         # 2 fingers x 7 x 4, flattened in C order: the first 28 are the first finger
TAXELS_PER_FINGER = 28


@dataclasses.dataclass(frozen=True)
class Perturbation:
    """ONE condition: how the sensor of an episode is wrong. All zero (and no finger off) = the sensor as it is."""

    noise: float = 0.0                 # additive noise, in standard deviations of each taxel over the demonstrations
    gain: float = 0.0                  # each taxel's gain is drawn in [1 - gain, 1 + gain] once per episode
    dead: float = 0.0                  # fraction of the ACTIVE taxels (standard deviation > 0) that read 0 for the whole episode
    finger_off: bool = False           # one finger (28 taxels, chosen per episode) reads 0 for the whole episode

    def __post_init__(self):
        for name in ("noise", "gain", "dead"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"perturbation {name} must be a number, got {value!r}")
        if self.noise < 0:
            raise ValueError(f"perturbation noise must be >= 0, got {self.noise}")
        if not 0 <= self.gain < 1:
            raise ValueError(f"perturbation gain must be in [0, 1) (a gain of 1 would allow a negative one), got {self.gain}")
        if not 0 <= self.dead <= 1:
            raise ValueError(f"perturbation dead (a fraction of the taxels) must be in [0, 1], got {self.dead}")
        if not isinstance(self.finger_off, bool):
            raise ValueError(f"perturbation finger_off must be true or false, got {self.finger_off!r}")

    @property
    def clean(self) -> bool:
        return not (self.noise or self.gain or self.dead or self.finger_off)

    def describe(self) -> str:
        if self.clean:
            return "clean"
        parts = ([f"noise {self.noise:g} sd"] if self.noise else []) + ([f"gain +-{100 * self.gain:g} %"] if self.gain else []) + \
                ([f"{100 * self.dead:g} % of the active taxels dead"] if self.dead else []) + (["one finger off"] if self.finger_off else [])
        return ", ".join(parts)


# The conditions of the evaluation (docs/studies/touch_experiments.md): a mild and a moderate level of each kind, and one finger off. `clean` is the unaltered sensor.
PRESETS: Dict[str, Perturbation] = {
    "clean": Perturbation(),
    "noise_0.1": Perturbation(noise=0.1), "noise_0.3": Perturbation(noise=0.3),
    "gain_10": Perturbation(gain=0.10), "gain_30": Perturbation(gain=0.30),
    "dead_10": Perturbation(dead=0.10), "dead_25": Perturbation(dead=0.25),
    "finger_off": Perturbation(finger_off=True),
}


def preset(name: str) -> Perturbation:
    if name not in PRESETS:
        raise ValueError(f"unknown touch perturbation {name!r}; the conditions are {list(PRESETS)}")
    return PRESETS[name]


@dataclasses.dataclass(frozen=True)
class RandomPerturbation:
    """The training augmentation: a condition drawn per (episode, epoch). With probability `p_clean` the sensor is left as it is; with `p_finger_off` (of the rest) a finger is off;
    otherwise each of noise, gain and dead pads is switched on with probability `p_each` (at least one is), at a level drawn uniformly in [0, max_*]."""

    max_noise: float = 0.3
    max_gain: float = 0.3
    max_dead: float = 0.25
    p_finger_off: float = 0.1
    p_clean: float = 0.2
    p_each: float = 0.5

    def __post_init__(self):
        Perturbation(noise=self.max_noise, gain=self.max_gain, dead=self.max_dead)               # the same range checks
        for name in ("p_finger_off", "p_clean", "p_each"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"touch_perturb.{name} must be a probability in [0, 1], got {value!r}")
        if self.p_each == 0 and self.p_clean < 1 and self.p_finger_off < 1:
            raise ValueError("touch_perturb.p_each is 0: no kind of alteration could ever be drawn")

    def draw(self, rng: np.random.Generator) -> Perturbation:
        if rng.random() < self.p_clean:
            return Perturbation()
        if rng.random() < self.p_finger_off:
            return Perturbation(finger_off=True)
        while True:
            on = rng.random(3) < self.p_each
            if on.any():
                break
        level = rng.random(3) * np.array([self.max_noise, self.max_gain, self.max_dead])
        return Perturbation(noise=float(level[0]) if on[0] else 0.0, gain=float(level[1]) if on[1] else 0.0, dead=float(level[2]) if on[2] else 0.0)

    def describe(self) -> str:
        return (f"random per episode and epoch: clean {100 * self.p_clean:g} %, a finger off {100 * self.p_finger_off:g} % of the rest, otherwise noise (up to {self.max_noise:g} sd), "
                f"gain (up to +-{100 * self.max_gain:g} %) and dead pads (up to {100 * self.max_dead:g} %) each with probability {self.p_each:g}")


class TactilePerturber:
    """Applies a `Perturbation` (the same for every episode: the evaluation) or a `RandomPerturbation` (a condition per episode and draw: the training) to raw taxel readings."""

    def __init__(self, condition: Union[Perturbation, RandomPerturbation], std: np.ndarray, seed: int = 0, source: str = ""):
        std = np.asarray(std, dtype=np.float32).reshape(-1)
        if std.shape != (N_TAXELS,) or not np.all(np.isfinite(std)) or np.any(std < 0):
            raise ValueError(f"the standard deviation of the taxels must be {N_TAXELS} finite values >= 0, got shape {std.shape}")
        self.condition, self.std, self.seed, self.source = condition, std, int(seed), source
        self._finger_active = [bool((std[f * TAXELS_PER_FINGER:(f + 1) * TAXELS_PER_FINGER] > 0).any()) for f in range(2)]

    @classmethod
    def from_stats(cls, condition: Union[Perturbation, RandomPerturbation], stats_path, seed: int = 0) -> "TactilePerturber":
        stats = touch_stats.load(stats_path, "touch perturbation statistics")
        return cls(condition, stats.raw_std("taxels", "touch perturbation statistics"), seed, str(stats_path))

    def describe(self) -> str:
        return f"{self.condition.describe()} (seed {self.seed}, statistics {self.source or 'given'})"

    def _episode(self, key: int, draw: int):
        """(condition, gain (56,), alive (56,)) of one episode: draws made in a fixed order so that the levels are nested (see the module docstring)."""
        rng = np.random.default_rng([self.seed, int(draw), int(key), 0])
        deviation = rng.uniform(-1.0, 1.0, N_TAXELS)
        order = rng.permutation(N_TAXELS)
        finger = int(rng.integers(2))
        if not self._finger_active[finger] and self._finger_active[1 - finger]:                    # a finger that never reads anything is not worth switching off
            finger = 1 - finger
        if isinstance(self.condition, RandomPerturbation):
            condition = self.condition.draw(np.random.default_rng([self.seed, int(draw), int(key), 2]))
        else:
            condition = self.condition
        gain = 1.0 + condition.gain * deviation
        alive = np.ones(N_TAXELS)
        if condition.finger_off:
            alive[finger * TAXELS_PER_FINGER:(finger + 1) * TAXELS_PER_FINGER] = 0.0
        elif condition.dead:
            candidates = order[self.std[order] > 0]                                                # the active taxels, in the order of the permutation: the levels stay nested
            alive[candidates[:int(round(condition.dead * len(candidates)))]] = 0.0
        return condition, gain, alive

    def apply(self, tactile, episode_keys: Sequence[int], step_keys: Sequence[int], draw: int = 0) -> np.ndarray:
        """`tactile` (B, ...56 values per row...) raw readings, one row per (episode key, step key): a copy with the alterations. Rows of the same episode key get the same dead
        pads and gains whatever the batch they are in; the noise of a row is a function of its (episode key, step key) only."""
        x = np.asarray(tactile, dtype=np.float32)
        flat = x.reshape(len(x), -1).copy()
        if flat.shape[1] != N_TAXELS:
            raise ValueError(f"the taxels must have {N_TAXELS} values per row, got shape {x.shape}")
        keys, steps = np.asarray(episode_keys, dtype=np.int64), np.asarray(step_keys, dtype=np.int64)
        if keys.shape != (len(x),) or steps.shape != (len(x),):
            raise ValueError(f"one episode key and one step key per row: {len(x)} rows, got {keys.shape} and {steps.shape}")
        cache: Dict[int, tuple] = {}
        for i in range(len(flat)):
            key = int(keys[i])
            if key not in cache:
                cache[key] = self._episode(key, draw)
            condition, gain, alive = cache[key]
            if condition.clean:
                continue
            row = flat[i].astype(np.float64) * gain
            if condition.noise:
                noise = np.random.default_rng([self.seed, int(draw), key, int(steps[i]) + 1, 1]).standard_normal(N_TAXELS)
                row = row + condition.noise * self.std * noise
            flat[i] = (row * alive).astype(np.float32)
        return flat.reshape(x.shape)

    def episode_filter(self, seeds: Mapping[int, int]) -> "EpisodeFilter":
        return EpisodeFilter(self, seeds)


class EpisodeFilter:
    """What the evaluation puts between the environment and the policy (src/eval/rollout.py, `obs_filter`): the observation of N environments with the taxels of the playing
    ones altered. `seeds`: environment index -> the seed of the episode it plays (the episode key). `steps_done[e]`: the steps environment e has taken (the step key)."""

    def __init__(self, perturber: TactilePerturber, seeds: Mapping[int, int]):
        self.perturber = perturber
        self.seeds = {int(e): int(s) for e, s in seeds.items()}

    def __call__(self, obs: Mapping[str, np.ndarray], steps_done: Sequence[int]) -> Dict[str, np.ndarray]:
        if P.TACTILE not in obs:
            raise KeyError(f"the touch perturbation needs the observation key {P.TACTILE!r}: the environment is not a robotiq_2f85_tsf one")
        envs = sorted(self.seeds)
        taxels = np.array(obs[P.TACTILE], dtype=np.float32, copy=True)
        taxels[envs] = self.perturber.apply(taxels[envs], [self.seeds[e] for e in envs], [int(steps_done[e]) for e in envs])
        return {**obs, P.TACTILE: taxels}


# -- from the YAML / the command line -------------------------------------------------------------------------------------------------------
RANDOM_KEYS = ("max_noise", "max_gain", "max_dead", "p_finger_off", "p_clean", "p_each")
CONFIG_KEYS = ("stats",) + RANDOM_KEYS


def check_config(block: Optional[Mapping]) -> Optional[dict]:
    """The `touch_perturb` block of the SFT config (docs/algos/sft.md): `stats` (the touch statistics file whose standard deviations scale the noise) and, optionally, the
    keys of `RandomPerturbation`. None = no alteration. Raises ValueError for anything else."""
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise ValueError(f"touch_perturb must be a mapping with the keys {list(CONFIG_KEYS)} or absent, got {block!r}")
    unknown = sorted(set(block) - set(CONFIG_KEYS))
    if unknown:
        raise ValueError(f"touch_perturb: unknown keys {unknown} (expected {list(CONFIG_KEYS)})")
    if not isinstance(block.get("stats"), str) or not block["stats"]:
        raise ValueError("touch_perturb.stats is required: the path of a touch statistics file (python -m scripts.demos.compute_touch_stats)")
    RandomPerturbation(**{k: v for k, v in block.items() if k != "stats"})                      # the checks of the values
    return dict(block)


def training_perturber(block: Optional[Mapping], seed: int) -> Optional[TactilePerturber]:
    """The perturber of an SFT run from its `touch_perturb` block (None without one). Reads the statistics file."""
    block = check_config(block)
    if block is None:
        return None
    condition = RandomPerturbation(**{k: v for k, v in block.items() if k != "stats"})
    return TactilePerturber.from_stats(condition, block["stats"], seed)
