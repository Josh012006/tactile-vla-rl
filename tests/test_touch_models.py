"""src/models/touch_models.py, pi0.5 / pi0 side, on CPU with a tiny model (gemma `dummy` variants; the SigLIP tower is openpi's own, which is why the pi0-FAST tests
are in another file: one process does not hold both models in memory). What is checked: where the touch tokens are, who can attend to them, that the parameters
are where the loader and the optimiser expect them, and that an observation without touch goes through openpi's code exactly as before."""
import dataclasses
import gc
import re

import pytest

pytest.importorskip("jax")
pytest.importorskip("flax")
pytest.importorskip("openpi")

import flax.nnx as nnx  # noqa: E402
import flax.traverse_util as tu  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.models import pi0_config  # noqa: E402
from openpi.models.pi0 import make_attn_mask  # noqa: E402

from src.models import touch_models as tm  # noqa: E402
from src.touch.features import TouchSpec  # noqa: E402
from src.touch.injection import InjectionSettings, TokenInjection  # noqa: E402

B, H, TOUCH_DIM, N_TOKENS = 2, 4, 3, 2                    # the touch vector: the wrist force alone, 3 values


def injection(encoder="mlp"):
    return TokenInjection("action_head", TouchSpec(use_force=True, force_signals=("wrist_force",)), InjectionSettings(encoder, 8, N_TOKENS))


def cnn_injection():
    """The taxels and the wrist force (3 + 56 = 59 values) through the cnn encoder: two convolutions of 4 and 6 channels."""
    return TokenInjection("action_head", TouchSpec(use_tactile=True, use_force=True, force_signals=("wrist_force",)), InjectionSettings("cnn", 8, N_TOKENS, (4, 6), 3))


def awake(model, kernels=lambda path: False, scale=0.1):
    """The model with random values where `kernels(path)` says so (pi0.5's adaptive norms and the encoder's output layer start at zero: their effect would be invisible)."""
    graphdef, state = nnx.split(model)
    flat = tu.flatten_dict(state.to_pure_dict())
    for i, (path, value) in enumerate(sorted(flat.items(), key=str)):
        if kernels(path):
            flat[path] = scale * jax.random.normal(jax.random.key(i), value.shape)
    state.replace_by_pure_dict(tu.unflatten_dict(flat))
    return nnx.merge(graphdef, state)


def loud(path):
    return path[-1] == "kernel" and (any("norm_1" in str(p) for p in path) or path[:2] == ("touch_encoder", "out"))


@pytest.fixture(scope="module")
def pi05():
    base = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=H, action_dim=8)
    cfg = tm.touch_config(base, injection())
    yield cfg, awake(cfg.create(jax.random.key(0)), loud, 0.3)
    gc.collect()
    jax.clear_caches()


def encoder_grads(model, loss_fn):
    """The gradient of `loss_fn(model)` with respect to the touch encoder only (the rest of the model, SigLIP included, is not differentiated: it would not fit in memory here)."""
    return nnx.grad(loss_fn, argnums=nnx.DiffState(0, nnx.All(nnx.Param, nnx.PathContains("touch_encoder"))))(model)


def observation(cfg, touch_value, batch=B):
    obs, act = cfg.fake_obs(batch), cfg.fake_act(batch)
    return tm.TouchObservation.like(obs, jnp.full((batch, TOUCH_DIM), touch_value, jnp.float32)), act


# -- config ----------------------------------------------------------------------------------------------------------------------------
def test_touch_config_is_the_same_model_config_plus_the_encoder_and_refuses_other_models(pi05):
    cfg, _ = pi05
    assert isinstance(cfg, pi0_config.Pi0Config) and cfg.pi05 and (cfg.touch_dim, cfg.touch_num_tokens, cfg.touch_encoder, cfg.touch_hidden) == (TOUCH_DIM, N_TOKENS, "mlp", 8)
    assert tm.has_touch(cfg) and not tm.has_touch(pi0_config.Pi0Config())
    with pytest.raises(TypeError):
        tm.touch_config(object(), injection())


def test_the_parameters_of_the_encoder_are_under_touch_encoder_and_the_output_layer_starts_at_zero():
    base = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=H, action_dim=8)
    model = tm.touch_config(base, injection()).create(jax.random.key(0))
    flat = tu.flatten_dict(nnx.state(model, nnx.Param).to_pure_dict())
    mine = {"/".join(map(str, k)): v for k, v in flat.items() if k[0] == "touch_encoder"}
    assert set(mine) == {"touch_encoder/hidden/kernel", "touch_encoder/hidden/bias", "touch_encoder/out/kernel", "touch_encoder/out/bias"}
    assert mine["touch_encoder/out/kernel"].shape == (8, N_TOKENS * 64) and not np.asarray(mine["touch_encoder/out/kernel"]).any()
    assert not np.asarray(model.touch_encoder(jnp.ones((B, TOUCH_DIM)))).any()                      # tokens of zeros at the start
    n = sum(int(np.prod(v.shape)) for v in mine.values())
    assert n == injection().n_params(64)
    linear = tm.touch_config(base, injection("linear")).create(jax.random.key(0))
    assert linear.touch_encoder.hidden is None and linear.touch_encoder(jnp.ones((B, TOUCH_DIM))).shape == (B, N_TOKENS, 64)


def test_the_cnn_config_carries_the_layout_and_the_default_stays_the_mlp():
    base = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=H, action_dim=8)
    cfg = tm.touch_config(base, cnn_injection())
    assert (cfg.touch_encoder, cfg.touch_dim, cfg.touch_force_dim, cfg.touch_cnn_channels, cfg.touch_cnn_kernel) == ("cnn", 59, 3, (4, 6), 3)
    default = tm.touch_config(base, injection())
    assert (default.touch_encoder, default.touch_cnn_channels, default.touch_cnn_kernel) == ("mlp", (16, 32), 3)
    assert tm.touch_config(base, injection("linear")).touch_encoder == "linear"
    model = nnx.eval_shape(cfg.create, jax.random.key(0))                                             # shapes only: the SigLIP tower is not allocated
    flat = tu.flatten_dict(nnx.state(model, nnx.Param).to_pure_dict())
    mine = {"/".join(map(str, k)): v for k, v in flat.items() if k[0] == "touch_encoder"}
    assert set(mine) == {f"touch_encoder/{layer}/{p}" for layer in ("conv_0", "conv_1", "hidden", "out") for p in ("kernel", "bias")}
    assert mine["touch_encoder/conv_0/kernel"].shape == (3, 3, 2, 4) and mine["touch_encoder/hidden/kernel"].shape == (7 * 4 * 6 + 3, 8)
    assert sum(int(np.prod(v.shape)) for v in mine.values()) == cnn_injection().n_params(64)
    trainable = nnx.state(model, nnx.All(nnx.Param, nnx.Not(dataclasses.replace(cfg, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora").get_freeze_filter())))
    assert {"touch_encoder/conv_0/kernel", "touch_encoder/out/kernel"} <= {"/".join(map(str, k)) for k in tu.flatten_dict(trainable.to_pure_dict())}      # the freeze filter leaves the convolutions trainable
    assert re.fullmatch(tm.TOUCH_PARAM_REGEX, "touch_encoder/conv_0/kernel")                                            # and the base checkpoint's loader initialises them itself


def test_the_freeze_filter_of_openpi_leaves_the_encoder_trainable():
    base = pi0_config.Pi0Config(pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora", action_horizon=H, action_dim=8)
    cfg = tm.touch_config(base, injection())
    model = nnx.eval_shape(cfg.create, jax.random.key(0))
    trainable = nnx.state(model, nnx.All(nnx.Param, nnx.Not(cfg.get_freeze_filter())))
    names = {"/".join(map(str, k)) for k in tu.flatten_dict(trainable.to_pure_dict())}
    assert {"touch_encoder/out/kernel", "touch_encoder/hidden/kernel"} <= names


# -- pi0.5 / pi0 ---------------------------------------------------------------------------------------------------------------------
def test_pi05_the_touch_tokens_open_the_suffix_and_only_the_suffix_reads_them(pi05):
    cfg, model = pi05
    obs, _ = observation(cfg, 1.0)
    prefix, prefix_mask, prefix_ar = model.embed_prefix(obs)
    tokens, mask, ar, _ = model.embed_suffix(obs, jnp.zeros((B, H, 8)), jnp.full((B,), 0.5))
    assert tokens.shape[1] == N_TOKENS + H and bool(mask.all())
    assert list(map(int, ar[:N_TOKENS + 1])) == [1] * (N_TOKENS + 1) and not bool(ar[N_TOKENS + 1:].any())             # touch tokens, then openpi's first action token (causal), then the rest
    attn = np.asarray(make_attn_mask(jnp.concatenate([prefix_mask, mask], 1), jnp.concatenate([prefix_ar, ar])))
    n = prefix.shape[1]
    assert not attn[:, :n, n:].any()                                                       # images and prompt do not see the suffix, touch included
    assert attn[:, n + N_TOKENS:, n:n + N_TOKENS].all()                                    # every action token reads the touch tokens
    assert attn[:, n, :n + 1].all() and not attn[:, n, n + 1:].any() and attn[:, n:, :n].all()      # the first touch token sees the prefix and itself, not what comes after


def test_pi05_touch_changes_the_loss_and_the_samples_and_reaches_the_encoder(pi05):
    cfg, model = pi05
    (obs1, act), (obs2, _) = observation(cfg, 1.0), observation(cfg, 3.0)
    key = jax.random.key(1)
    l1, l2 = model.compute_loss(key, obs1, act), model.compute_loss(key, obs2, act)
    assert l1.shape == (B, H) and bool(jnp.isfinite(l1).all()) and float(jnp.abs(l1 - l2).max()) > 1e-5
    s1, s2 = model.sample_actions(key, obs1, num_steps=2), model.sample_actions(key, obs2, num_steps=2)
    assert s1.shape == (B, H, 8) and float(jnp.abs(s1 - s2).max()) > 1e-5
    grads = encoder_grads(model, lambda m: jnp.mean(m.compute_loss(key, obs1, act)))
    flat = {"/".join(map(str, k)): np.asarray(v) for k, v in tu.flatten_dict(grads.to_pure_dict()).items()}
    assert np.abs(flat["touch_encoder/out/kernel"]).max() > 0 and np.abs(flat["touch_encoder/hidden/kernel"]).max() > 0


def test_pi05_without_the_touch_vector_stops_with_a_clear_message(pi05):
    cfg, model = pi05
    obs, act = cfg.fake_obs(B), cfg.fake_act(B)
    plain = _model.Observation(**{f.name: getattr(obs, f.name) for f in dataclasses.fields(_model.Observation)})
    with pytest.raises(ValueError, match="no touch vector"):
        model.compute_loss(jax.random.key(0), plain, act)


def test_pi05_with_the_cnn_encoder_starts_as_without_touch_and_then_reads_the_taxels():
    base = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=H, action_dim=8)
    cfg = tm.touch_config(base, cnn_injection())
    model = cfg.create(jax.random.key(0))
    obs, act = cfg.fake_obs(B), cfg.fake_act(B)
    taxels = jax.random.normal(jax.random.key(3), (B, 59))
    key = jax.random.key(1)
    seen = [tm.TouchObservation.like(obs, t) for t in (taxels, taxels * 3.0)]
    assert not np.asarray(model.touch_encoder(taxels)).any()                                              # tokens of zeros: the model starts as the no-touch one
    awake_model = awake(model, lambda path: path[-1] == "kernel" and (any("norm_1" in str(p) for p in path) or path[0] == "touch_encoder"), 0.3)      # every layer of the encoder and pi0.5's adaptive norms awake (both start at zero)
    l1, l2 = (awake_model.compute_loss(key, o, act) for o in seen)
    assert l1.shape == (B, H) and bool(jnp.isfinite(l1).all()) and float(jnp.abs(l1 - l2).max()) > 1e-5       # the taxels reach the action tokens
    grads = encoder_grads(awake_model, lambda m: jnp.mean(m.compute_loss(key, seen[0], act)))
    flat = {"/".join(map(str, k)): np.asarray(v) for k, v in tu.flatten_dict(grads.to_pure_dict()).items()}
    assert all(np.abs(flat[f"touch_encoder/{layer}/kernel"]).max() > 0 for layer in ("conv_0", "conv_1", "hidden", "out"))
    del model, awake_model, grads
    gc.collect()
    jax.clear_caches()


# -- the observation and openpi's preprocessing ----------------------------------------------------------------------------------------
def test_preprocessing_keeps_the_touch_fields_and_leaves_a_plain_observation_alone():
    cfg = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=H, action_dim=8)
    plain = cfg.fake_obs(B)
    touched = tm.TouchObservation.like(plain, jnp.ones((B, TOUCH_DIM)), jnp.zeros((B, 3), bool))
    out = _model.preprocess_observation(None, touched, train=False)
    assert isinstance(out, tm.TouchObservation) and out.touch.shape == (B, TOUCH_DIM) and out.touch_slot.shape == (B, 3)
    out_plain = _model.preprocess_observation(None, plain, train=False)
    assert type(out_plain) is _model.Observation
    tm.install_touch_preprocess()                                                          # idempotent: not wrapped twice
    assert _model.preprocess_observation.__wrapped__.__name__ == "preprocess_observation" and not hasattr(_model.preprocess_observation.__wrapped__, "_keeps_touch")
    assert isinstance(tm.TouchObservation.from_dict({**plain.to_dict(), "touch": np.ones((B, TOUCH_DIM), np.float32)}), tm.TouchObservation)
    assert tm.TouchObservation.from_dict(plain.to_dict()).touch is None


# -- loading ---------------------------------------------------------------------------------------------------------------------------
def test_the_weight_loader_takes_the_touch_parameters_from_the_models_own_initialisation():
    import re

    from openpi.training import weight_loaders
    shape = jax.ShapeDtypeStruct((2, 2), jnp.float32)
    params = {"llm": {"w": shape, "lora_a": shape}, "touch_encoder": {"out": {"kernel": shape}}}
    loaded = {"llm": {"w": np.ones((2, 2), np.float32)}}
    merged = weight_loaders._merge_params(loaded, params, missing_regex=tm.TOUCH_PARAM_REGEX)           # noqa: SLF001
    assert isinstance(merged["touch_encoder"]["out"]["kernel"], jax.ShapeDtypeStruct) and isinstance(merged["llm"]["lora_a"], jax.ShapeDtypeStruct)
    assert np.array_equal(merged["llm"]["w"], loaded["llm"]["w"])
    assert "w" in merged["llm"] and set(weight_loaders._merge_params({}, {"llm": {"w": shape}}, missing_regex=tm.TOUCH_PARAM_REGEX)) == set()      # noqa: SLF001  any other weight must come from the checkpoint
    assert re.fullmatch(tm.TOUCH_PARAM_REGEX, "touch_encoder/out/kernel") and re.fullmatch(tm.TOUCH_PARAM_REGEX, "PaliGemma/llm/layers/attn/q_einsum/lora_a")
    assert not re.fullmatch(tm.TOUCH_PARAM_REGEX, "action_in_proj/kernel")


def test_the_init_of_the_missing_parameters_includes_the_touch_encoder():
    from src.models.loading import init_lora_params
    base = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=H, action_dim=8)
    got = init_lora_params(tm.touch_config(base, injection()), jax.random.key(0), jnp.float32)
    assert {k[0] for k in got} == {"touch_encoder"} and len(got) == 4
    assert init_lora_params(base, jax.random.key(0), jnp.float32) == {}                       # no LoRA, no touch: nothing is missing
