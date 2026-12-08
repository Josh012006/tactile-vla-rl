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
        encoder     "mlp" (default) | "linear"     one linear map, or linear -> swish -> linear
        hidden      256                            width of the hidden layer of the "mlp"
        num_tokens  1                              how many tokens the encoder writes
    Its output layer starts at zero: at initialisation the tokens are zero vectors and the first updates grow them from there.

`vlm` has no injection (touch tokens in front of the images and the prompt, read by the whole model, are not written): a model that asks for touch on
it stops with an error that says so (`build_injection`), instead of silently ignoring the switch.

To add a method: write it, register it in INJECTIONS under the component's name, make the model apply it (src/models/touch_models.py,
src/models/openpi_policy.py).
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Dict, Mapping, Optional

from src.touch.features import TouchSpec

ENCODERS = ("mlp", "linear")
FIELDS = ("encoder", "hidden", "num_tokens")           # the keys of a component's YAML block that describe the injection
DEFAULT_ENCODER, DEFAULT_HIDDEN, DEFAULT_NUM_TOKENS = "mlp", 256, 1


def _positive(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where} must be a positive integer, got {value!r}")
    return value


@dataclasses.dataclass(frozen=True)
class InjectionSettings:
    """How a component's touch vector becomes tokens: the three keys above."""

    encoder: str = DEFAULT_ENCODER
    hidden: int = DEFAULT_HIDDEN
    num_tokens: int = DEFAULT_NUM_TOKENS

    def __post_init__(self):
        if self.encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}, got {self.encoder!r}")
        _positive(self.hidden, "hidden")
        _positive(self.num_tokens, "num_tokens")

    @classmethod
    def from_mapping(cls, block: Optional[Mapping], where: str) -> "InjectionSettings":
        block = block or {}
        try:
            return cls(encoder=block.get("encoder", DEFAULT_ENCODER), hidden=block.get("hidden", DEFAULT_HIDDEN),
                       num_tokens=block.get("num_tokens", DEFAULT_NUM_TOKENS))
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

    def n_params(self, width: int) -> int:
        """Parameters of the encoder for tokens of `width` (the width of the model that reads them), weights and biases."""
        s = self.settings
        out = s.num_tokens * width
        if s.encoder == "linear":
            return self.in_dim * out + out
        return self.in_dim * s.hidden + s.hidden + s.hidden * out + out

    def describe(self) -> str:
        s = self.settings
        shape = "linear" if s.encoder == "linear" else f"mlp (hidden {s.hidden})"
        return f"{self.component}: {self.spec.describe()} -> {shape} -> {s.num_tokens} token(s) at the start of the action decoding"


def build_action_head(spec: TouchSpec, settings: Optional[InjectionSettings] = None) -> TokenInjection:
    return TokenInjection("action_head", spec, settings or InjectionSettings())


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
