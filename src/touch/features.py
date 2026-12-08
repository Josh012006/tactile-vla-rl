"""Which touch signals a component of the system sees, and the vector built from them. numpy only.

The same switches, in the YAML block of every component that may use touch (configs/model/<model>.yaml: `vlm`, `action_head`;
the algorithm configs, later: `residual`, `critic`):

    use_tactile    bool                            the taxels
    use_force      bool                            the force signals
    force_mode     "measured" | "proxy"            where the force comes from (only meaningful with use_force)
    force_signals  [wrist_force, grip_effort]      which of the two measured force signals (only with use_force and "measured"; default both)
    input          "real" | "zeros" | "shuffled" | "constant"   a control: what the component is actually given (default real, see below)
    touch_stats    path of a touch statistics file     only with input: constant (src/touch/stats.py): the constant is the mean of each channel over the demonstrations

All off (the default) = the task alone: nothing here is built, stored or fed to anything. Every component has its own switches, so that
ablations can give touch to the action head only, to the residual and the critic only, to several, or to none, and a signal can be
switched on alone.

The signals, with the name they have in this repository (docs/touch/touch.md says what each one physically is):

    taxels         extra/tactile          (2, 7, 4)  net contact force of each taxel zone, N (robot "robotiq_2f85_tsf" only)       use_tactile
    wrist_force    extra/ft_force         (3,)       force of the wrist force sensor, N                                            use_force, force_signals
    grip_effort    extra/gripper_effort   scalar     PD torque demanded of the Robotiq finger joint, N.m (Robotiq robots only)     use_force, force_signals
    joint_residual client/previous_joint_target - observation/joint_position (7,)  force ESTIMATED from the encoders (the proxy)  use_force, force_mode: proxy

    The proxy is the principle of arXiv 2610.23849 (blind proprioceptive assembly): "a force applied anywhere on a robot's body travels through its links
    to the joints, which then move differently from what their commands alone would produce. The encoders record that difference, so the joints double as
    contact sensors". It is that difference, the tracking residual of the joint position controller,
        e = (previous joint target - measured joint position) / 0.02 rad          (7 values; 0 at the first step of an episode)
    0.02 rad is the action scale of the paper's peg-insertion policy (Table 1): e is the residual in units of one full policy step. What the paper
    does NOT give, and is therefore not done here: a force or wrench estimate (the paper's policy receives none), a history (the paper feeds the
    policy 30 steps = 0.6 s; here the critic sees one residual per state), the velocity term of the impedance law (kp*e - kd*qdot: it needs the
    gains of OUR controller and the joint velocities, which the observation does not carry). The residual is in joint space, in radians, not a
    wrench in newtons.

Layout of the vector, only the enabled parts present, in this order:
    [force part | taxels flattened in C order (56)]
    with the force part = [wrist_force (3) if selected | grip_effort (1) if selected]    ("measured": 4 values with both, the default)
                       or [joint_residual (7)]                                         ("proxy")
    dim = force part + 56 * use_tactile.   The order inside the force part is always wrist_force, grip_effort, whatever the order of `force_signals`.

Scaling: a single parameter-free map applied to every entry, sign(x) * log1p(|x|): it compresses the large forces of a hard
contact without a clip or a hand-tuned scale, keeps the sign and maps 0 to 0. (For the proxy it is applied to e, already divided by 0.02 rad.)

Controls (`input`), for ablations in which the component keeps exactly the same architecture and only the information changes:
    real       the signals (default).
    zeros      a vector of zeros of the same size: the module is there, trained and evaluated, and has nothing to read. Separates what the extra
               parameters and tokens bring by themselves from what the signals bring. The observation does not need to carry the signals.
    shuffled   the real signals, but each training row gets the vector of ANOTHER row of its batch (src/models/openpi_policy.py, `training_batch`): the
               values keep their distribution and lose their link to the demonstration. Training only: when the policy acts, it is given the real signals.
    constant   the same vector for every row, in training AND when the policy acts: the mean of each channel over the demonstrations, in the space the model reads (after the
               map above), from the file `touch_stats` names (src/touch/stats.py, written by scripts/demos/compute_touch_stats.py). Like `zeros`, the module is there with the
               same size and has nothing to learn from, but the vector is a plausible one: a vector of zeros is also what a sensor whose pads are all dead gives, which
               confuses the control with the perturbations of src/touch/perturb.py. Needs `touch_stats`; not defined for the force proxy (it has no statistics). It asks for no signal.

A missing key raises: a zero vector would be a silent, wrong "no contact". The ways to get here without the signals are a robot
without taxels / gripper effort (the server only sends `extra/tactile` for `robotiq_2f85_tsf` and `extra/gripper_effort` for Robotiq
robots), demonstrations recorded without them, and, for the proxy, a rollout loop that does not add `client/previous_joint_target` (a policy
that needs it says so with `uses_previous_target`, src/eval/rollout.py and src/algos/rl_rollout.py add it for such a policy).
The `zeros` and `constant` controls are the deliberate exceptions: they ask for no signal.

What a component does with the vector (the injection) is not decided here: src/touch/injection/.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.envs import protocol as P

FT_FORCE_SHAPE = (3,)
GRIPPER_EFFORT_SHAPE = (1,)
TACTILE_SHAPE = (2, 7, 4)
WRIST_FORCE_DIM = int(np.prod(FT_FORCE_SHAPE))                                     # 3
GRIP_EFFORT_DIM = int(np.prod(GRIPPER_EFFORT_SHAPE))                               # 1
FORCE_DIM = WRIST_FORCE_DIM + GRIP_EFFORT_DIM                                      # 3 + 1
PROXY_DIM = 7                                                                      # the tracking residual of the 7 arm joints
PROXY_SCALE_RAD = 0.02                                                             # arXiv 2610.23849, Table 1 (peg insertion): the action scale, rad
TACTILE_DIM = int(np.prod(TACTILE_SHAPE))                                          # 2 * 7 * 4

FORCE_MODES = ("measured", "proxy")
IMPLEMENTED_FORCE_MODES = ("measured", "proxy")
FORCE_SIGNALS = ("wrist_force", "grip_effort")                                     # the measured force signals, in the order of the vector
INPUT_MODES = ("real", "zeros", "shuffled", "constant")
NO_SIGNAL_MODES = ("zeros", "constant")                                            # the controls that are given no signal from the observation
FIELDS = ("use_tactile", "use_force", "force_mode", "force_signals", "input", "touch_stats")      # the keys of a component's YAML block


def _signals(value, where: str) -> Tuple[str, ...]:
    """`force_signals` as a tuple in the canonical order (the layout of the vector does not depend on how the YAML lists them)."""
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"{where}.force_signals must be a list drawn from {list(FORCE_SIGNALS)}, got {value!r}")
    unknown = [v for v in value if v not in FORCE_SIGNALS]
    if unknown or len(set(value)) != len(value) or len(value) == 0:
        raise ValueError(f"{where}.force_signals must be a non-empty list without repeats drawn from {list(FORCE_SIGNALS)}, got {list(value)!r}")
    return tuple(s for s in FORCE_SIGNALS if s in value)


@dataclasses.dataclass(frozen=True)
class TouchSpec:
    """Which touch signals one component sees. Immutable and hashable."""

    use_tactile: bool = False
    use_force: bool = False
    force_mode: str = "measured"
    force_signals: Tuple[str, ...] = FORCE_SIGNALS
    input: str = "real"
    touch_stats: Optional[str] = None       # input: constant only: the touch statistics file (src/touch/stats.py), repository-relative or absolute
    where: str = "touch"                    # the YAML path, for error messages (not part of the comparison)

    def __post_init__(self):
        for name in ("use_tactile", "use_force"):
            if not isinstance(getattr(self, name), bool):
                # a YAML string such as "false" would be truthy: refuse instead of silently turning a signal on
                raise ValueError(f"{self.where}.{name} must be true or false, got {getattr(self, name)!r}")
        if self.force_mode not in FORCE_MODES:
            raise ValueError(f"{self.where}.force_mode must be one of {FORCE_MODES}, got {self.force_mode!r}")
        if not self.use_force and self.force_mode != "measured":
            raise ValueError(f"{self.where}.force_mode: {self.force_mode!r} has no effect while use_force is false: set use_force: true, or remove it")
        if self.use_force and self.force_mode not in IMPLEMENTED_FORCE_MODES:
            raise NotImplementedError(f"{self.where}.force_mode: {self.force_mode!r} is not implemented. Implemented: {IMPLEMENTED_FORCE_MODES}.")
        object.__setattr__(self, "force_signals", _signals(self.force_signals, self.where))
        if self.force_signals != FORCE_SIGNALS and not (self.use_force and self.force_mode == "measured"):
            raise ValueError(f"{self.where}.force_signals has no effect without use_force: true and force_mode: measured: remove it")
        if self.input not in INPUT_MODES:
            raise ValueError(f"{self.where}.input must be one of {INPUT_MODES}, got {self.input!r}")
        if self.input != "real" and not (self.use_tactile or self.use_force):
            raise ValueError(f"{self.where}.input: {self.input!r} has no effect while no signal is switched on: switch one on, or remove it")
        if self.input == "constant":
            if not isinstance(self.touch_stats, str) or not self.touch_stats:
                raise ValueError(f"{self.where}.input: constant needs `touch_stats`, the path of a touch statistics file (python -m scripts.demos.compute_touch_stats)")
            if self.use_force and self.force_mode == "proxy":
                raise ValueError(f"{self.where}.input: constant is not defined for the force proxy (it has no statistics file entry); use force_mode: measured")
        elif self.touch_stats is not None:
            raise ValueError(f"{self.where}.touch_stats has no effect unless input is constant: remove it")

    def _key(self):
        return (self.use_tactile, self.use_force, self.force_mode, self.force_signals, self.input, self.touch_stats)

    def __eq__(self, other):
        return isinstance(other, TouchSpec) and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    @classmethod
    def from_mapping(cls, block: Optional[Mapping], where: str) -> "TouchSpec":
        """From the touch keys of a YAML block (absent = off). `where` names the block in errors: "action_head", "residual", ..."""
        block = block or {}
        return cls(use_tactile=block.get("use_tactile", False), use_force=block.get("use_force", False),
                   force_mode=block.get("force_mode", "measured"), force_signals=block.get("force_signals", FORCE_SIGNALS),
                   input=block.get("input", "real"), touch_stats=block.get("touch_stats"), where=where)

    # -- description --------------------------------------------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self.use_tactile or self.use_force

    @property
    def needs_previous_target(self) -> bool:
        """The force is the proxy: `build_batch` needs `client/previous_joint_target` in the observation (the rollout loop adds it, see the module docstring)."""
        return self.use_force and self.force_mode == "proxy" and self.input not in NO_SIGNAL_MODES

    @property
    def force_dim(self) -> int:
        if not self.use_force:
            return 0
        if self.force_mode == "proxy":
            return PROXY_DIM
        return (WRIST_FORCE_DIM if "wrist_force" in self.force_signals else 0) + (GRIP_EFFORT_DIM if "grip_effort" in self.force_signals else 0)

    @property
    def dim(self) -> int:
        return self.force_dim + (TACTILE_DIM if self.use_tactile else 0)

    @property
    def keys(self) -> Tuple[str, ...]:
        """Observation keys that `build_batch` reads, in layout order (the joint positions, always in the observation, are read too for the proxy).
        Nothing for the `zeros` and `constant` controls: they need no signal."""
        if self.input in NO_SIGNAL_MODES:
            return ()
        if not self.use_force:
            force: Tuple[str, ...] = ()
        elif self.force_mode == "proxy":
            force = (P.PREVIOUS_TARGET,)
        else:
            force = tuple(key for name, key in (("wrist_force", P.FT_FORCE), ("grip_effort", P.GRIPPER_EFFORT)) if name in self.force_signals)
        return force + ((P.TACTILE,) if self.use_tactile else ())

    @property
    def signals(self) -> Tuple[str, ...]:
        """The signals of the vector, in order, by the names of this repository: taxels, wrist_force, grip_effort, joint_residual."""
        force = () if not self.use_force else (("joint_residual",) if self.force_mode == "proxy" else self.force_signals)
        return force + (("taxels",) if self.use_tactile else ())

    def describe(self) -> str:
        if not self.enabled:
            return "none (task only)"
        parts = []
        if self.use_force:
            if self.force_mode == "proxy":
                parts.append("joint_residual (force proxy, 7)")
            elif self.force_signals == FORCE_SIGNALS:
                parts.append("force[measured] (ft_force 3 + gripper_effort 1)")
            else:
                parts.append("force[measured] (" + " + ".join(f"{n} {d}" for n, d in (("wrist_force", WRIST_FORCE_DIM), ("grip_effort", GRIP_EFFORT_DIM)) if n in self.force_signals) + ")")
        if self.use_tactile:
            parts.append("tactile (2x7x4)")
        text = " + ".join(parts) + f" = {self.dim} values"
        return text if self.input == "real" else f"{text}, input: {self.input}"

    def constant_vector(self) -> np.ndarray:
        """The vector of the `constant` control, (dim,) float32: the mean of each channel over the demonstrations of the `touch_stats` file, in the layout of the vector
        (selected force signals, then taxels)."""
        if self.input != "constant":
            raise RuntimeError(f"{self.where}: constant_vector asked of a spec whose input is {self.input!r}")
        from src.touch import stats as touch_stats
        names = (self.force_signals if self.use_force else ()) + (("taxels",) if self.use_tactile else ())
        vector = touch_stats.load(self.touch_stats, f"{self.where}.touch_stats").constant_vector(names, f"{self.where}.touch_stats")
        if vector.shape != (self.dim,):
            raise ValueError(f"{self.where}.touch_stats: the constant has {vector.shape[0]} values, the vector of {self.describe()} has {self.dim}")
        return vector

    # -- data -----------------------------------------------------------------------------------------------------------------
    def build_batch(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """The env observation (N environments) -> (N, dim) float32, see the module docstring."""
        if not self.enabled:
            raise RuntimeError(f"{self.where}: build called while use_tactile and use_force are both false")
        n = int(np.asarray(obs[P.JOINT_POSITION]).shape[0])
        if self.input == "zeros":
            return np.zeros((n, self.dim), np.float32)
        if self.input == "constant":
            return np.tile(self.constant_vector()[None, :], (n, 1))
        missing = [k for k in self.keys if k not in obs]
        if missing:
            raise KeyError(f"{self.where}: {self.describe()} is enabled but the observation has no {missing}. Robot 'robotiq_2f85_tsf' is "
                           f"required for extra/tactile and a Robotiq robot for extra/gripper_effort; demonstrations must have been "
                           f"recorded with them. {P.PREVIOUS_TARGET} (force proxy) is added by the rollout loop for a policy with "
                           f"`uses_previous_target`.")
        parts = []
        if self.use_force and self.force_mode == "proxy":
            previous = np.asarray(obs[P.PREVIOUS_TARGET], dtype=np.float32)
            joints = np.asarray(obs[P.JOINT_POSITION], dtype=np.float32)[:, :PROXY_DIM]
            _check(P.PREVIOUS_TARGET, previous, (n, PROXY_DIM))
            parts.append((previous - joints) / np.float32(PROXY_SCALE_RAD))
        elif self.use_force:
            if "wrist_force" in self.force_signals:
                force = np.asarray(obs[P.FT_FORCE], dtype=np.float32)
                _check(P.FT_FORCE, force, (n,) + FT_FORCE_SHAPE)
                parts.append(force)
            if "grip_effort" in self.force_signals:
                effort = np.asarray(obs[P.GRIPPER_EFFORT], dtype=np.float32).reshape(n, -1)
                _check(P.GRIPPER_EFFORT, effort, (n,) + GRIPPER_EFFORT_SHAPE)
                parts.append(effort)
        if self.use_tactile:
            tactile = np.asarray(obs[P.TACTILE], dtype=np.float32)
            _check(P.TACTILE, tactile, (n,) + TACTILE_SHAPE)
            parts.append(tactile.reshape(n, -1))
        raw = np.concatenate(parts, axis=1)
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"{self.where}: non-finite value in the tactile / force observation")
        return (np.sign(raw) * np.log1p(np.abs(raw))).astype(np.float32)


def _check(name: str, value: np.ndarray, shape: Tuple[int, ...]) -> None:
    if value.shape != shape:
        raise ValueError(f"{name} has shape {value.shape}, expected {shape}")


def required_keys(specs: Mapping[str, TouchSpec]) -> Tuple[str, ...]:
    """Observation keys needed by all the specs (each once, in order): what a data collector or a replay buffer must store."""
    out = []
    for spec in specs.values():
        out += [k for k in spec.keys if k not in out]
    return tuple(out)
