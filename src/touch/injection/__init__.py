"""Where and how touch enters a component: one entry per component, registered here. numpy only (the JAX modules are src/models/touch_models.py).

A component whose YAML block says `use_tactile: true` / `use_force: true` (configs/model/<model>.yaml: `vlm`, `action_head`) gets its touch
vector (src/touch/features.py) with every observation row (src/models/interface.py, `rows_of`, key `touch/<component>`). What the component does with
it is decided here. One injection is written, the one for `action_head`:

    action_head   `num_tokens` soft tokens (default 1), made from the touch vector by a small encoder, placed at the START OF THE PART THAT PRODUCES THE
                  ACTIONS, so that only the action decoding reads them, not the perception of the images and the prompt:
                    pi0.5 / pi0   in the suffix of the action expert, in front of the action tokens (like pi0's own state token);
                    pi0-FAST      in the sequence, between the text of the prompt (state included) and the "Action:" tokens, where the attention is causal.
                  Nothing before that point (images, prompt) can attend to them. docs/touch/touch.md gives the reasons and the mechanics.

    The encoder (YAML keys of the component block):
        encoder       "mlp" (default) | "linear" | "cnn"   linear -> swish -> linear, one linear map, or a small CNN over the taxels (needs use_tactile)
        hidden        256                          width of the hidden layer of the "mlp" and of the "cnn"
        num_tokens    1                            how many tokens the encoder writes
        cnn_channels  [16, 32]                     "cnn" only: the output channels of its convolutions, one entry per layer
        cnn_kernel    3                            "cnn" only: the (square) kernel of its convolutions, "same" padding
    The "cnn" reads the 56 taxels as a 7 x 4 image with one channel per finger, adds the force part to the flattened features and ends like the "mlp"
    (src/models/touch_encoder.py). The default stays "mlp": a YAML without these keys builds the encoder every earlier run was trained with.
    Its output layer starts at zero: at initialisation the tokens are zero vectors and the first updates grow them from there.

`vlm` has no injection (touch tokens in front of the images and the prompt, read by the whole model, are not written): a model that asks for touch on
it stops with an error that says so (`build_injection`), instead of silently ignoring the switch.

To add a method: write it, register it in INJECTIONS under the component's name, make the model apply it (src/models/touch_models.py,
src/models/openpi_policy.py).
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

from src.touch.features import TACTILE_DIM, TACTILE_SHAPE, TouchSpec

ENCODERS = ("mlp", "linear", "cnn")
FIELDS = ("encoder", "hidden", "num_tokens", "cnn_channels", "cnn_kernel")           # the keys of a component's YAML block that describe the injection
DEFAULT_ENCODER, DEFAULT_HIDDEN, DEFAULT_NUM_TOKENS = "mlp", 256, 1
DEFAULT_CNN_CHANNELS, DEFAULT_CNN_KERNEL = (16, 32), 3                                # src/models/touch_encoder.py has the same defaults (checked by the tests)


def _positive(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where} must be a positive integer, got {value!r}")
    return value


def _channels(value) -> Tuple[int, ...]:
    """`cnn_channels` as a tuple: a non-empty list of positive integers."""
    if isinstance(value, str) or not isinstance(value, Sequence) or len(value) == 0:
        raise ValueError(f"cnn_channels must be a non-empty list of positive integers, got {value!r}")
    return tuple(_positive(c, "cnn_channels") for c in value)


@dataclasses.dataclass(frozen=True)
class InjectionSettings:
    """How a component's touch vector becomes tokens: the keys above. The two `cnn_*` keys describe the "cnn" encoder and are refused with another one."""

    encoder: str = DEFAULT_ENCODER
    hidden: int = DEFAULT_HIDDEN
    num_tokens: int = DEFAULT_NUM_TOKENS
    cnn_channels: Tuple[int, ...] = DEFAULT_CNN_CHANNELS
    cnn_kernel: int = DEFAULT_CNN_KERNEL

    def __post_init__(self):
        if self.encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}, got {self.encoder!r}")
        _positive(self.hidden, "hidden")
        _positive(self.num_tokens, "num_tokens")
        object.__setattr__(self, "cnn_channels", _channels(self.cnn_channels))
        _positive(self.cnn_kernel, "cnn_kernel")
        if self.encoder != "cnn" and (self.cnn_channels != DEFAULT_CNN_CHANNELS or self.cnn_kernel != DEFAULT_CNN_KERNEL):
            raise ValueError(f"cnn_channels / cnn_kernel have no effect unless encoder is cnn (it is {self.encoder!r}): remove them or set encoder: cnn")

    @classmethod
    def from_mapping(cls, block: Optional[Mapping], where: str) -> "InjectionSettings":
        block = block or {}
        try:
            return cls(encoder=block.get("encoder", DEFAULT_ENCODER), hidden=block.get("hidden", DEFAULT_HIDDEN),
                       num_tokens=block.get("num_tokens", DEFAULT_NUM_TOKENS), cnn_channels=block.get("cnn_channels", DEFAULT_CNN_CHANNELS),
                       cnn_kernel=block.get("cnn_kernel", DEFAULT_CNN_KERNEL))
        except ValueError as error:
            raise ValueError(f"{where}.{error}") from None


@dataclasses.dataclass(frozen=True)
class TokenInjection:
    """What `build_injection` returns for `action_head`: the touch spec of the component and the shape of its encoder."""

    component: str
    spec: TouchSpec
    settings: InjectionSettings

    @property
    def row_key(self) -> str:
        """The key under which a model row carries the component's touch vector (src/models/interface.py, TOUCH_ROW_PREFIX)."""
        return f"touch/{self.component}"

    @property
    def in_dim(self) -> int:
        return self.spec.dim

    @property
    def force_dim(self) -> int:
        """The entries of the vector before the taxel images (the force part: 4 measured, 7 proxy, 0 without force; 21 / 11 / 10 for the extracted features); the images are the last `spec.grid_dim` entries."""
        return self.in_dim - self.spec.grid_dim

    @property
    def grid_channels(self) -> int:
        """Channels of the taxel image the cnn reads: 2 (the raw taxels) or 4 (extracted: force and contrast per finger); 2 without taxels (unused)."""
        return self.spec.grid_channels or TACTILE_SHAPE[0]

    def n_params(self, width: int) -> int:
        """Parameters of the encoder for tokens of `width` (the width of the model that reads them), weights and biases."""
        s = self.settings
        out = s.num_tokens * width
        if s.encoder == "linear":
            return self.in_dim * out + out
        features = self.in_dim
        conv = 0
        if s.encoder == "cnn":
            previous = self.grid_channels
            for c in s.cnn_channels:
                conv += s.cnn_kernel * s.cnn_kernel * previous * c + c
                previous = c
            features = TACTILE_SHAPE[1] * TACTILE_SHAPE[2] * previous + self.force_dim
        return conv + features * s.hidden + s.hidden + s.hidden * out + out

    def describe(self) -> str:
        s = self.settings
        if s.encoder == "linear":
            shape = "linear"
        elif s.encoder == "cnn":
            shape = f"cnn (taxels as a 7x4 image, {s.cnn_kernel}x{s.cnn_kernel} convolutions of {'-'.join(str(c) for c in s.cnn_channels)} channels, then mlp of hidden {s.hidden})"
        else:
            shape = f"mlp (hidden {s.hidden})"
        return f"{self.component}: {self.spec.describe()} -> {shape} -> {s.num_tokens} token(s) at the start of the action decoding"


def build_action_head(spec: TouchSpec, settings: Optional[InjectionSettings] = None) -> TokenInjection:
    settings = settings or InjectionSettings()
    if settings.encoder == "cnn" and not spec.use_tactile:
        raise ValueError(f"action_head.encoder: cnn convolves the taxels and {spec.describe()} has none: set use_tactile: true, or use encoder: mlp / linear")
    return TokenInjection("action_head", spec, settings)


INJECTIONS: Dict[str, Callable[..., TokenInjection]] = {"action_head": build_action_head}          # component name -> factory(spec, settings)


def build_injection(component: str, spec: TouchSpec, settings: Optional[InjectionSettings] = None) -> Optional[TokenInjection]:
    """None when the component does not use touch; otherwise the injection registered for it."""
    if not spec.enabled:
        return None
    factory = INJECTIONS.get(component)
    if factory is None:
        raise NotImplementedError(
            f"{component}: touch is switched on ({spec.describe()}) but no injection is written for this component "
            f"(src/touch/injection/__init__.py: INJECTIONS has {sorted(INJECTIONS)}). The switches are parsed and the features are built; "
            f"set use_tactile / use_force to false for it, or register an injection.")
    return factory(spec, settings)
