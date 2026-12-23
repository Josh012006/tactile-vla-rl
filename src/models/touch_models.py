"""pi0.5 / pi0 and pi0-FAST with touch tokens at the start of the action decoding (docs/touch/touch.md). Needs the `vla` dependency group (jax, openpi).

The fork of openpi is NOT modified (as for the LoRA ranks, src/models/openpi_config.py): the models here are subclasses of its own, built from a
subclass of its config (`touch_config`), and the one function of the fork that would drop the touch vector on its way to the model,
`preprocess_observation`, is wrapped once per process (`install_touch_preprocess`), unchanged for an observation without touch.

What is added, for a component `action_head` with touch switched on (src/touch/injection):

    encoder   `TouchEncoder` (src/models/touch_encoder.py): the touch vector (B, touch_dim) -> `num_tokens` tokens of the width of the model that reads them, by one
              linear map, by linear -> swish -> linear, or by a small CNN over the taxels (`encoder: cnn`). The output layer starts at zero (tokens of zeros at the start), the parameters live under
              `touch_encoder/...` in the model: trained with everything openpi leaves trainable (its freeze filter only freezes `.*llm.*`), absent
              from the base checkpoints (`touch_weight_loader`, `src/models/loading.py`).

    pi0.5 / pi0   `TouchPi0.embed_suffix`: the tokens are put in front of the suffix of the action expert (state token of pi0 and action tokens
                  after them), each attending the prefix and the touch tokens before it. The prefix cannot attend to them (it is the way openpi's own
                  state token of pi0 is, and the mask comes from the same `ar_mask` rule). Positions of the action tokens move by `num_tokens`.
    pi0-FAST      `TouchPi0FAST`: the tokens are inserted in the token sequence between the text of the prompt (task and discretised state) and the
                  "Action:" tokens, that is where openpi's `token_ar_mask` turns from bidirectional (0) to causal (1), at inference after the whole prompt
                  (there are no action tokens yet). The images and the prompt cannot attend to them, the "Action:" and FAST tokens can. The loss is the
                  same cross entropy on the same targets: the sequence is extended with `num_tokens` slots (a dummy id, mask, causal, no loss) and the
                  embeddings of the slots are replaced by the encoder's tokens; nothing else of openpi's `compute_loss` / `sample_actions` is copied.
"""
from __future__ import annotations

import dataclasses
import functools

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from typing_extensions import override

import openpi.models.model as _model
from openpi.models import pi0 as _pi0
from openpi.models import pi0_config as _pi0_config
from openpi.models import pi0_fast as _pi0_fast
from openpi.shared import array_typing as at

from src.models.touch_encoder import DEFAULT_CNN_CHANNELS, DEFAULT_CNN_KERNEL, TouchEncoder  # noqa: F401  (TouchEncoder is re-exported: tm.TouchEncoder)

ArrayT = _model.ArrayT
TOUCH_PARAM_REGEX = ".*(lora|touch).*"       # parameters a base checkpoint does not hold and the model initialises itself: the LoRA ones and the touch encoder's
SLOT_TOKEN_ID = 0                            # pi0-FAST: the id the slots of the touch tokens hold in the token sequence (their embedding is replaced)


# -- the observation -----------------------------------------------------------------------------------------------------------------
@at.typecheck
@struct.dataclass
class TouchObservation(_model.Observation[ArrayT]):
    """openpi's Observation plus the touch vector (B, touch_dim), and, for pi0-FAST once the token sequence has been extended, the mask of the touch slots."""

    touch: at.Float[ArrayT, "*b t"] | None = None
    touch_slot: at.Bool[ArrayT, "*b l"] | None = None

    @classmethod
    def from_dict(cls, data: at.PyTree[ArrayT]) -> "TouchObservation[ArrayT]":
        base = _model.Observation.from_dict(data)
        return cls.like(base, data.get("touch"))

    @classmethod
    def like(cls, observation: _model.Observation, touch, touch_slot=None) -> "TouchObservation":
        return cls(**{f.name: getattr(observation, f.name) for f in dataclasses.fields(_model.Observation)}, touch=touch, touch_slot=touch_slot)


def install_touch_preprocess() -> None:
    """Make `openpi.models.model.preprocess_observation` keep the touch fields of a TouchObservation (idempotent). The models call it through the module
    (`_model.preprocess_observation`), so the wrapper is what they get; for an observation without touch it returns exactly what the original does."""
    real = _model.preprocess_observation
    if getattr(real, "_keeps_touch", False):
        return

    @functools.wraps(real)
    def preprocess_observation(rng, observation, **kwargs):
        out = real(rng, observation, **kwargs)
        if isinstance(observation, TouchObservation):
            return TouchObservation.like(out, observation.touch, observation.touch_slot)
        return out

    preprocess_observation._keeps_touch = True            # noqa: SLF001
    _model.preprocess_observation = preprocess_observation


install_touch_preprocess()


# -- the encoder: src/models/touch_encoder.py (imported above; the class needs jax and flax only) -------------------------------------------------


def _require_touch(observation) -> None:
    if getattr(observation, "touch", None) is None:
        raise ValueError("this model has touch switched on (action_head.use_tactile / use_force) but the observation carries no touch vector: "
                         "build it with OpenPIPolicy.training_batch / plan, whose rows hold `touch/action_head`")


# -- pi0.5 / pi0 ------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class TouchPi0Config(_pi0_config.Pi0Config):
    touch_dim: int = 0
    touch_encoder: str = "mlp"
    touch_hidden: int = 256
    touch_num_tokens: int = 1
    touch_force_dim: int = 0                                   # cnn only: the entries of the touch vector before the taxels
    touch_cnn_channels: tuple = DEFAULT_CNN_CHANNELS           # cnn only
    touch_cnn_kernel: int = DEFAULT_CNN_KERNEL                 # cnn only
    touch_grid_channels: int = 2                               # cnn only: channels of the taxel image (2 raw; 4 with the extracted features)

    @override
    def create(self, rng: at.KeyArrayLike) -> "TouchPi0":
        return TouchPi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1):
        observation_spec, action_spec = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            observation_spec = TouchObservation.like(observation_spec, jax.ShapeDtypeStruct([batch_size, self.touch_dim], jnp.float32))
        return observation_spec, action_spec


class TouchPi0(_pi0.Pi0):
    def __init__(self, config: TouchPi0Config, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        self.touch_encoder = TouchEncoder(config.touch_dim, self.action_in_proj.out_features, encoder=config.touch_encoder,
                                          hidden=config.touch_hidden, num_tokens=config.touch_num_tokens, rngs=rngs,
                                          force_dim=config.touch_force_dim, cnn_channels=config.touch_cnn_channels, cnn_kernel=config.touch_cnn_kernel,
                                          grid_channels=config.touch_grid_channels)

    @override
    def embed_suffix(self, obs, noisy_actions, timestep):
        tokens, input_mask, ar_mask, adarms_cond = super().embed_suffix(obs, noisy_actions, timestep)
        _require_touch(obs)
        touch_tokens = self.touch_encoder(obs.touch).astype(tokens.dtype)                      # (b, n, width)
        n = touch_tokens.shape[1]
        tokens = jnp.concatenate([touch_tokens, tokens], axis=1)
        input_mask = jnp.concatenate([jnp.ones((tokens.shape[0], n), dtype=jnp.bool_), input_mask], axis=1)
        ar_mask = jnp.concatenate([jnp.ones((n,), dtype=jnp.bool_), ar_mask])                    # causal: the prefix does not attend to them
        return tokens, input_mask, ar_mask, adarms_cond


# -- pi0-FAST ---------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class TouchPi0FASTConfig(_pi0_fast.Pi0FASTConfig):
    touch_dim: int = 0
    touch_encoder: str = "mlp"
    touch_hidden: int = 256
    touch_num_tokens: int = 1
    touch_force_dim: int = 0                                   # cnn only: the entries of the touch vector before the taxels
    touch_cnn_channels: tuple = DEFAULT_CNN_CHANNELS           # cnn only
    touch_cnn_kernel: int = DEFAULT_CNN_KERNEL                 # cnn only
    touch_grid_channels: int = 2                               # cnn only: channels of the taxel image (2 raw; 4 with the extracted features)

    @override
    def create(self, rng: at.KeyArrayLike) -> "TouchPi0FAST":
        return TouchPi0FAST(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1):
        observation_spec, action_spec = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            observation_spec = TouchObservation.like(observation_spec, jax.ShapeDtypeStruct([batch_size, self.touch_dim], jnp.float32))
        return observation_spec, action_spec


def extend_with_touch_slots(observation: TouchObservation, num_tokens: int) -> TouchObservation:
    """The token sequence of a pi0-FAST observation with `num_tokens` slots inserted per row where the prompt ends and the action tokens begin.

    openpi's `token_ar_mask` is 0 on the prompt and 1 on "Action:" + the FAST tokens (+ the end token): the slots go before the first 1, or after the last
    valid token when there is none (inference). Slots hold SLOT_TOKEN_ID, are valid, causal (1) and outside the loss; everything after them moves by
    `num_tokens` and the sequence is `num_tokens` longer, so that the next-token targets and the loss mask of openpi's `compute_loss` stay aligned."""
    tokens, mask, ar, loss = observation.tokenized_prompt, observation.tokenized_prompt_mask, observation.token_ar_mask, observation.token_loss_mask
    if tokens is None or mask is None or ar is None:
        raise ValueError("pi0-FAST needs tokenized_prompt, tokenized_prompt_mask and token_ar_mask")
    length = tokens.shape[1]
    here = jnp.arange(length)[None, :]
    first_action = jnp.min(jnp.where(mask & (ar > 0), here, length), axis=1)                    # (b,) first "Action:" token, `length` when there is none
    k = jnp.minimum(first_action, jnp.sum(mask, axis=1))                                         # (b,) where the prompt ends
    new = jnp.arange(length + num_tokens)[None, :]
    slot = (new >= k[:, None]) & (new < k[:, None] + num_tokens)
    source = jnp.clip(jnp.where(new < k[:, None], new, new - num_tokens), 0, length - 1)

    def put(x, fill):
        return None if x is None else jnp.where(slot, jnp.asarray(fill, x.dtype), jnp.take_along_axis(x, source, axis=1))

    return dataclasses.replace(observation, tokenized_prompt=put(tokens, SLOT_TOKEN_ID), tokenized_prompt_mask=put(mask, True), token_ar_mask=put(ar, 1),
                               token_loss_mask=put(loss, False), touch_slot=slot)


class TouchPi0FAST(_pi0_fast.Pi0FAST):
    def __init__(self, config: TouchPi0FASTConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        import openpi.models.gemma_fast as _gemma
        self.touch_num_tokens = config.touch_num_tokens
        self.touch_encoder = TouchEncoder(config.touch_dim, _gemma.get_config(config.paligemma_variant).width, encoder=config.touch_encoder,
                                          hidden=config.touch_hidden, num_tokens=config.touch_num_tokens, rngs=rngs,
                                          force_dim=config.touch_force_dim, cnn_channels=config.touch_cnn_channels, cnn_kernel=config.touch_cnn_kernel,
                                          grid_channels=config.touch_grid_channels)

    def _extended(self, observation):
        _require_touch(observation)
        return observation if observation.touch_slot is not None else extend_with_touch_slots(observation, self.touch_num_tokens)

    @override
    def embed_inputs(self, obs):
        embeddings, input_mask, ar_mask = super().embed_inputs(obs)
        if obs.touch_slot is None:
            raise ValueError("pi0-FAST with touch: the token sequence must be extended first (extend_with_touch_slots); compute_loss and sample_actions do it")
        slot = obs.touch_slot
        length = slot.shape[1]
        head, text = embeddings[:, :-length], embeddings[:, -length:]                           # the image tokens, then the (extended) prompt tokens
        touch_tokens = self.touch_encoder(obs.touch).astype(text.dtype)                         # (b, n, emb)
        which = jnp.clip(jnp.cumsum(slot, axis=1) - 1, 0, touch_tokens.shape[1] - 1)             # (b, length): index of the token a slot takes
        picked = jnp.take_along_axis(touch_tokens, which[..., None], axis=1)
        text = jnp.where(slot[..., None], picked, text)
        return jnp.concatenate([head, text], axis=1), input_mask, ar_mask

    @override
    def compute_loss(self, rng, observation, actions, *, train: bool = False):
        return super().compute_loss(rng, self._extended(observation), actions, train=train)

    @override
    def sample_actions(self, rng, observation, **kwargs):
        return super().sample_actions(rng, self._extended(observation), **kwargs)


# -- from a model config -------------------------------------------------------------------------------------------------------------------
def touch_config(model_cfg, injection):
    """`model_cfg` (openpi's Pi0Config / Pi0FASTConfig) as the touch config of the same model, with the encoder of `injection` (src/touch/injection TokenInjection)."""
    fields = {f.name: getattr(model_cfg, f.name) for f in dataclasses.fields(model_cfg) if f.init}
    s = injection.settings
    touch = dict(touch_dim=injection.in_dim, touch_encoder=s.encoder, touch_hidden=s.hidden, touch_num_tokens=s.num_tokens,
                 touch_force_dim=injection.force_dim, touch_cnn_channels=tuple(s.cnn_channels), touch_cnn_kernel=s.cnn_kernel,
                 touch_grid_channels=injection.grid_channels)
    if isinstance(model_cfg, _pi0_fast.Pi0FASTConfig):
        return TouchPi0FASTConfig(**fields, **touch)
    if isinstance(model_cfg, _pi0_config.Pi0Config):
        return TouchPi0Config(**fields, **touch)
    raise TypeError(f"no touch version of {type(model_cfg).__name__}")


def has_touch(model_cfg) -> bool:
    return isinstance(model_cfg, (TouchPi0Config, TouchPi0FASTConfig))


# -- loading ---------------------------------------------------------------------------------------------------------------------------
_LOADER = None


def touch_weight_loader(params_path: str):
    """openpi's CheckpointWeightLoader, which also takes the touch encoder's parameters (absent from a base checkpoint) from the model's own initialisation,
    as it does for the LoRA ones (src/models/loading.py: `build_params_like_expo_ft` then initialises them)."""
    global _LOADER
    if _LOADER is None:
        import openpi.shared.download as download
        import openpi.training.weight_loaders as weight_loaders

        @dataclasses.dataclass(frozen=True)
        class TouchCheckpointWeightLoader(weight_loaders.CheckpointWeightLoader):
            def load(self, params):
                loaded = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
                return weight_loaders._merge_params(loaded, params, missing_regex=TOUCH_PARAM_REGEX)       # noqa: SLF001

        _LOADER = TouchCheckpointWeightLoader
    return _LOADER(params_path)
