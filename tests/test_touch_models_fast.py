"""src/models/touch_models.py, pi0-FAST side, on CPU with a tiny Gemma installed in place of openpi's variants for the test (the SigLIP tower is openpi's own).
What is checked: the slots in the token sequence (where, row by row, and that the sequence stays aligned with the loss), who can attend to them, that the
embeddings of the slots are the encoder's tokens, that the prompt and the images are computed without the touch, and that the loss and the sampling run."""
import dataclasses
import gc

import pytest

pytest.importorskip("jax")
pytest.importorskip("flax")
pytest.importorskip("openpi")

import flax.nnx as nnx  # noqa: E402
import flax.traverse_util as tu  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import ml_collections  # noqa: E402
import numpy as np  # noqa: E402
from openpi.models import pi0_fast  # noqa: E402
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


def awake(model, kernels, scale):
    """The model with random values where `kernels(path)` says so (the token embeddings and the encoder's output layer start at zero: their effect would be invisible)."""
    graphdef, state = nnx.split(model)
    flat = tu.flatten_dict(state.to_pure_dict())
    for i, (path, value) in enumerate(sorted(flat.items(), key=str)):
        if kernels(path):
            flat[path] = scale * jax.random.normal(jax.random.key(i), value.shape)
    state.replace_by_pure_dict(tu.unflatten_dict(flat))
    return nnx.merge(graphdef, state)


def encoder_grads(model, loss_fn):
    """The gradient of `loss_fn(model)` with respect to the touch encoder only (the rest of the model, SigLIP included, is not differentiated: it would not fit in memory here)."""
    return nnx.grad(loss_fn, argnums=nnx.DiffState(0, nnx.All(nnx.Param, nnx.PathContains("touch_encoder"))))(model)


# -- pi0-FAST ---------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fast():
    import openpi.models.gemma_fast as gemma_fast
    real = gemma_fast.get_config

    def get_config(variant):
        if variant == "dummy":
            return ml_collections.ConfigDict({"variant": "gemma_2b", "width": 32, "depth": 2, "mlp_dim": 64, "num_heads": 2, "num_kv_heads": 1, "head_dim": 16,
                                              "norm_eps": 1e-6, "vocab_size": 257_152, "scan": True, "remat_policy": "nothing_saveable", "lora_configs": {}})
        return real(variant)

    gemma_fast.get_config = get_config
    try:
        base = pi0_fast.Pi0FASTConfig(paligemma_variant="dummy", action_dim=8, action_horizon=H, max_token_len=12)
        cfg = tm.touch_config(base, injection())
        model = awake(cfg.create(jax.random.key(0)), lambda path: path[:2] == ("touch_encoder", "out") or path[-1] == "input_embedding", 0.5)
        yield cfg, model
    finally:
        gemma_fast.get_config = real
        gc.collect()
        jax.clear_caches()


@pytest.fixture
def fast_cnn():
    """The same tiny pi0-FAST with the cnn encoder (function scope: it is built, used by one test and freed)."""
    import openpi.models.gemma_fast as gemma_fast
    real = gemma_fast.get_config

    def get_config(variant):
        if variant == "dummy":
            return ml_collections.ConfigDict({"variant": "gemma_2b", "width": 32, "depth": 2, "mlp_dim": 64, "num_heads": 2, "num_kv_heads": 1, "head_dim": 16,
                                              "norm_eps": 1e-6, "vocab_size": 257_152, "scan": True, "remat_policy": "nothing_saveable", "lora_configs": {}})
        return real(variant)

    gemma_fast.get_config = get_config
    try:
        base = pi0_fast.Pi0FASTConfig(paligemma_variant="dummy", action_dim=8, action_horizon=H, max_token_len=12)
        cfg = tm.touch_config(base, cnn_injection())
        yield cfg, cfg.create(jax.random.key(0))
    finally:
        gemma_fast.get_config = real
        gc.collect()
        jax.clear_caches()


def tokens_of(cfg, valid, first_action, touch_dim=TOUCH_DIM):
    """A pi0-FAST observation whose row r has `valid[r]` valid tokens, the causal (action) part starting at `first_action[r]` (None: no action tokens yet, inference)."""
    obs = cfg.fake_obs(len(valid))
    length = cfg.max_token_len
    ids = np.tile(np.arange(1, length + 1, dtype=np.int32), (len(valid), 1))
    mask = np.zeros((len(valid), length), bool)
    ar = np.zeros((len(valid), length), np.int32)
    loss = np.zeros((len(valid), length), bool)
    for r, (v, a) in enumerate(zip(valid, first_action)):
        mask[r, :v] = True
        if a is not None:
            ar[r, a:v] = 1
            loss[r, a:v] = True
    obs = dataclasses.replace(obs, tokenized_prompt=jnp.asarray(ids), tokenized_prompt_mask=jnp.asarray(mask), token_ar_mask=jnp.asarray(ar), token_loss_mask=jnp.asarray(loss))
    return tm.TouchObservation.like(obs, jnp.ones((len(valid), touch_dim), jnp.float32))


def test_pi0_fast_slots_go_between_the_prompt_and_the_action_tokens_row_by_row(fast):
    cfg, _ = fast
    obs = tokens_of(cfg, valid=[9, 7], first_action=[5, 4])
    ext = tm.extend_with_touch_slots(obs, N_TOKENS)
    assert ext.tokenized_prompt.shape[1] == cfg.max_token_len + N_TOKENS
    slot = np.asarray(ext.touch_slot)
    assert [list(np.flatnonzero(r)) for r in slot] == [[5, 6], [4, 5]]
    for r in range(2):                                                                      # taking the slots out gives back the original arrays
        keep = ~slot[r]
        for name in ("tokenized_prompt", "tokenized_prompt_mask", "token_ar_mask", "token_loss_mask"):
            assert np.array_equal(np.asarray(getattr(ext, name))[r][keep], np.asarray(getattr(obs, name))[r]), name
        assert np.asarray(ext.tokenized_prompt_mask)[r][slot[r]].all() and (np.asarray(ext.token_ar_mask)[r][slot[r]] == 1).all() and not np.asarray(ext.token_loss_mask)[r][slot[r]].any()
        assert (np.asarray(ext.tokenized_prompt)[r][slot[r]] == tm.SLOT_TOKEN_ID).all()


def test_pi0_fast_at_inference_the_slots_come_after_the_whole_prompt(fast):
    cfg, _ = fast
    obs = tokens_of(cfg, valid=[5, 8], first_action=[None, None])
    slot = np.asarray(tm.extend_with_touch_slots(obs, N_TOKENS).touch_slot)
    assert [list(np.flatnonzero(r)) for r in slot] == [[5, 6], [8, 9]]


def test_pi0_fast_the_prompt_and_the_images_cannot_attend_to_the_slots_but_the_action_tokens_can(fast):
    cfg, model = fast
    obs = tm.extend_with_touch_slots(tokens_of(cfg, valid=[9, 9], first_action=[5, 5]), N_TOKENS)
    embeddings, input_mask, ar_mask = model.embed_inputs(obs)
    attn = np.asarray(make_attn_mask(input_mask, ar_mask))
    length = obs.tokenized_prompt.shape[1]
    start = embeddings.shape[1] - length                                                    # where the text begins (after the image tokens)
    slots = start + np.flatnonzero(np.asarray(obs.touch_slot)[0])
    assert not attn[:, :slots[0], slots].any()                                              # images + prompt: no
    assert attn[:, slots[-1] + 1:slots[-1] + 3, slots[0]:slots[-1] + 1].all()               # "Action:" and the FAST tokens: yes
    assert attn[:, slots[0], :slots[0]].all()                                               # a slot reads the whole prompt and the images


def test_pi0_fast_the_embeddings_of_the_slots_are_the_encoders_tokens_and_the_rest_is_unchanged(fast):
    cfg, model = fast
    obs = tm.extend_with_touch_slots(tokens_of(cfg, valid=[9, 7], first_action=[5, 4]), N_TOKENS)
    embeddings, _, _ = model.embed_inputs(obs)
    expected = np.asarray(model.touch_encoder(obs.touch))
    slot = np.asarray(obs.touch_slot)
    length = slot.shape[1]
    text = np.asarray(embeddings)[:, -length:]
    for r in range(2):
        assert np.allclose(text[r][slot[r]], expected[r], rtol=2e-2, atol=2e-2)                 # the model computes in bfloat16
    changed = model.touch_encoder(obs.touch * 2)
    assert float(jnp.abs(changed - model.touch_encoder(obs.touch)).max()) > 1e-6


def test_pi0_fast_loss_and_sampling_run_react_to_touch_and_the_encoder_gets_a_gradient(fast):
    cfg, model = fast
    obs = tokens_of(cfg, valid=[9, 7], first_action=[5, 4])
    act = cfg.fake_act(B)
    loss = model.compute_loss(jax.random.key(1), obs, act)
    assert loss.shape == (B,) and bool(jnp.isfinite(loss).all())
    other = dataclasses.replace(obs, touch=obs.touch * 4.0)
    assert float(jnp.abs(model.compute_loss(jax.random.key(1), other, act) - loss).max()) > 1e-6
    grads = encoder_grads(model, lambda m: jnp.mean(m.compute_loss(jax.random.key(1), obs, act)))
    flat = {"/".join(map(str, k)): np.asarray(v) for k, v in tu.flatten_dict(grads.to_pure_dict()).items()}
    assert np.abs(flat["touch_encoder/out/kernel"]).max() > 0
    inference = tokens_of(cfg, valid=[5, 5], first_action=[None, None])
    out = model.sample_actions(jax.random.key(2), inference, max_decoding_steps=4)
    assert out.shape == (B, 4) and bool(jnp.isfinite(out.astype(jnp.float32)).all())


def test_pi0_fast_the_prompt_part_of_the_computation_does_not_depend_on_touch(fast):
    """What is before the slots (images and prompt) is computed without the touch vector: its pre-logits are the same whatever the touch."""
    cfg, model = fast
    obs = tm.extend_with_touch_slots(tokens_of(cfg, valid=[9, 9], first_action=[5, 5]), N_TOKENS)

    def prelogits(o):
        emb, mask, ar = model.embed_inputs(o)
        pre, _, _ = model.PaliGemma.llm(embedded_prefix=emb, mask=make_attn_mask(mask, ar), return_prelogits=True)
        return np.asarray(pre)

    a, b = prelogits(obs), prelogits(dataclasses.replace(obs, touch=obs.touch * 5.0))
    start = a.shape[1] - obs.tokenized_prompt.shape[1]
    first_slot = start + 5
    assert np.allclose(a[:, :first_slot], b[:, :first_slot], atol=1e-6)
    assert np.abs(a[:, first_slot:] - b[:, first_slot:]).max() > 1e-6


def test_pi0_fast_with_the_cnn_encoder_starts_as_without_touch_and_then_reads_the_taxels(fast_cnn):
    cfg, model = fast_cnn
    assert (cfg.touch_encoder, cfg.touch_dim, cfg.touch_force_dim, cfg.touch_cnn_channels) == ("cnn", 59, 3, (4, 6))
    obs = tokens_of(cfg, valid=[9, 7], first_action=[5, 4], touch_dim=59)
    obs = dataclasses.replace(obs, touch=jax.random.normal(jax.random.key(3), (B, 59)))
    act = cfg.fake_act(B)
    assert not np.asarray(model.touch_encoder(obs.touch)).any()                                         # tokens of zeros at the start
    model = awake(model, lambda path: path[:1] == ("touch_encoder",) and path[-1] == "kernel" or path[-1] == "input_embedding", 0.5)          # the encoder's layers and the embeddings awake
    key = jax.random.key(1)
    loss = model.compute_loss(key, obs, act)
    other = dataclasses.replace(obs, touch=obs.touch * 3.0)
    assert loss.shape == (B,) and bool(jnp.isfinite(loss).all()) and float(jnp.abs(model.compute_loss(key, other, act) - loss).max()) > 1e-6
    grads = encoder_grads(model, lambda m: jnp.mean(m.compute_loss(key, obs, act)))
    flat = {"/".join(map(str, k)): np.asarray(v) for k, v in tu.flatten_dict(grads.to_pure_dict()).items()}
    assert all(np.abs(flat[f"touch_encoder/{layer}/kernel"]).max() > 0 for layer in ("conv_0", "conv_1", "hidden", "out"))
    ext = tm.extend_with_touch_slots(obs, N_TOKENS)
    embeddings, _, _ = model.embed_inputs(ext)
    slot, expected = np.asarray(ext.touch_slot), np.asarray(model.touch_encoder(obs.touch))
    text = np.asarray(embeddings)[:, -slot.shape[1]:]
    for r in range(2):
        assert np.allclose(text[r][slot[r]], expected[r], rtol=2e-2, atol=2e-2)                             # the slots hold the cnn's tokens
    inference = tokens_of(cfg, valid=[5, 5], first_action=[None, None], touch_dim=59)
    assert model.sample_actions(jax.random.key(2), inference, max_decoding_steps=4).shape == (B, 4)
