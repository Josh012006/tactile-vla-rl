"""src/models/touch_encoder.py on CPU: the three encoders ("linear", "mlp", "cnn") of the touch tokens. Needs jax and flax, not openpi. What is checked: the shapes, that every
encoder starts with tokens of zeros, the parameters' names (the loader and the optimiser find them by `touch`), that the cnn reads the taxels as a (7, 4, 2) image from the LAST
56 entries and the force part separately, that the mlp and the linear are what they were before the cnn existed, and that the defaults of the YAML side agree with the model side."""
import pytest

pytest.importorskip("jax")
pytest.importorskip("flax")

import flax.nnx as nnx  # noqa: E402
import flax.traverse_util as tu  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from src.models import touch_encoder as te  # noqa: E402
from src.touch import injection as inj  # noqa: E402
from src.touch.features import TACTILE_DIM, TACTILE_SHAPE  # noqa: E402

B, WIDTH, N_TOKENS, FORCE = 3, 12, 2, 4
IN_DIM = FORCE + TACTILE_DIM                                    # the taxels and the measured force: 60


def make(encoder="cnn", in_dim=IN_DIM, force_dim=FORCE, **kwargs):
    return te.TouchEncoder(in_dim, WIDTH, encoder=encoder, hidden=8, num_tokens=N_TOKENS, rngs=nnx.Rngs(0), force_dim=force_dim, **kwargs)


def names(model):
    return {"/".join(map(str, k)): v for k, v in tu.flatten_dict(nnx.state(model, nnx.Param).to_pure_dict()).items()}


def awake(model, scale=0.3):
    """The model with a random output layer (it starts at zero and would hide everything)."""
    graphdef, state = nnx.split(model)
    flat = tu.flatten_dict(state.to_pure_dict())
    for i, (path, value) in enumerate(sorted(flat.items(), key=str)):
        if path[0] == "out":
            flat[path] = scale * jax.random.normal(jax.random.key(100 + i), value.shape)
    state.replace_by_pure_dict(tu.unflatten_dict(flat))
    return nnx.merge(graphdef, state)


def touch(seed=0, rows=B, dim=IN_DIM):
    return jax.random.normal(jax.random.key(seed), (rows, dim))


# -- shapes, the zero start, the names ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("encoder", ["linear", "mlp", "cnn"])
def test_every_encoder_writes_the_tokens_and_starts_at_zero(encoder):
    model = make(encoder)
    out = model(touch())
    assert out.shape == (B, N_TOKENS, WIDTH) and not np.asarray(out).any()
    assert not np.asarray(names(model)["out/kernel"]).any() and not np.asarray(names(model)["out/bias"]).any()
    assert awake(model)(touch()).shape == (B, N_TOKENS, WIDTH) and np.abs(np.asarray(awake(model)(touch()))).max() > 0


def test_the_parameter_names_are_those_the_loader_and_the_tests_of_the_models_expect():
    assert set(names(make("linear"))) == {"out/kernel", "out/bias"}
    assert set(names(make("mlp"))) == {"hidden/kernel", "hidden/bias", "out/kernel", "out/bias"}
    cnn = names(make("cnn", cnn_channels=(4, 6, 8)))
    assert set(cnn) == {"conv_0/kernel", "conv_0/bias", "conv_1/kernel", "conv_1/bias", "conv_2/kernel", "conv_2/bias", "hidden/kernel", "hidden/bias", "out/kernel", "out/bias"}
    assert cnn["conv_0/kernel"].shape == (3, 3, 2, 4) and cnn["conv_2/kernel"].shape == (3, 3, 6, 8)             # 2 fingers in
    assert cnn["hidden/kernel"].shape == (7 * 4 * 8 + FORCE, 8) and cnn["out/kernel"].shape == (8, N_TOKENS * WIDTH)


def test_the_number_of_parameters_is_what_the_injection_counts():
    for kwargs in ({}, {"cnn_channels": (4,), "cnn_kernel": 1}, {"cnn_channels": (4, 6, 8), "cnn_kernel": 5}):
        model = make("cnn", **kwargs)
        settings = inj.InjectionSettings("cnn", 8, N_TOKENS, kwargs.get("cnn_channels", te.DEFAULT_CNN_CHANNELS), kwargs.get("cnn_kernel", te.DEFAULT_CNN_KERNEL))
        spec = inj.TouchSpec(use_tactile=True, use_force=True)
        assert sum(v.size for v in names(model).values()) == inj.build_injection("action_head", spec, settings).n_params(WIDTH)
    assert sum(v.size for v in names(make("mlp")).values()) == inj.build_injection("action_head", inj.TouchSpec(use_tactile=True, use_force=True), inj.InjectionSettings("mlp", 8, N_TOKENS)).n_params(WIDTH)


def test_the_defaults_of_the_yaml_side_and_of_the_model_side_are_the_same():
    assert (inj.DEFAULT_CNN_CHANNELS, inj.DEFAULT_CNN_KERNEL) == (te.DEFAULT_CNN_CHANNELS, te.DEFAULT_CNN_KERNEL)
    assert inj.ENCODERS and set(inj.ENCODERS) == set(te.ENCODERS) and te.TACTILE_SHAPE == TACTILE_SHAPE and te.TACTILE_DIM == TACTILE_DIM


# -- the layout: the taxels are the last 56 entries, read as (7, 4, 2) ------------------------------------------------------------------------------
def test_the_taxel_image_is_the_last_56_entries_as_7_by_4_with_a_channel_per_finger():
    x = np.arange(B * IN_DIM, dtype=np.float32).reshape(B, IN_DIM)
    image = np.asarray(te.taxel_image(jnp.asarray(x), FORCE))
    assert image.shape == (B, 7, 4, 2)
    for finger in range(2):
        for row in range(7):
            for column in range(4):
                assert image[1, row, column, finger] == x[1, FORCE + finger * 28 + row * 4 + column]            # C order of (2, 7, 4)
    assert te.taxel_image(jnp.asarray(x[:, FORCE:]), 0).shape == (B, 7, 4, 2)                                 # the taxels alone
    with pytest.raises(ValueError, match="left for the taxel image"):
        te.taxel_image(jnp.asarray(x), 0)


def test_the_force_part_is_read_by_the_hidden_layer_and_the_taxels_by_the_convolutions():
    model = awake(make("cnn"))
    x = touch()
    base = np.asarray(model(x))
    force_changed = np.asarray(model(x.at[:, 0].add(1.0)))                       # the wrist force, x entry: not convolved, it enters the hidden layer
    taxel_changed = np.asarray(model(x.at[:, FORCE + 5].add(1.0)))               # a taxel of the first finger
    assert np.abs(force_changed - base).max() > 1e-6 and np.abs(taxel_changed - base).max() > 1e-6
    features = model._features(x)                                                # noqa: SLF001   (B, 7 * 4 * 32 + 4): the conv features, then the force part, as they are given
    assert features.shape == (B, 7 * 4 * te.DEFAULT_CNN_CHANNELS[-1] + FORCE) and np.allclose(np.asarray(features[:, -FORCE:]), np.asarray(x[:, :FORCE]))
    assert np.allclose(np.asarray(model._features(x.at[:, :FORCE].set(0.0))[:, :-FORCE]), np.asarray(features[:, :-FORCE]))        # noqa: SLF001   the conv part ignores the force part


def test_a_taxel_changes_only_the_zones_the_receptive_field_reaches():
    model = awake(make("cnn", cnn_channels=(4,), cnn_kernel=3))                  # one 3 x 3 convolution: a taxel reaches its 3 x 3 neighbours on the image
    x = touch()
    conv = nnx.Sequential(model.conv_0) if hasattr(nnx, "Sequential") else None
    if conv is None:
        pytest.skip("nnx.Sequential is not there")
    before = np.asarray(conv(te.taxel_image(x, FORCE)))
    after = np.asarray(conv(te.taxel_image(x.at[:, FORCE + 2 * 4 + 1].add(1.0), FORCE)))          # finger 0, row 2, column 1
    changed = np.abs(after - before).max(axis=(0, 3)) > 1e-6                    # (7, 4)
    expected = np.zeros((7, 4), bool)
    expected[1:4, 0:3] = True
    assert (changed == expected).all()


def test_the_taxels_alone_and_other_force_sizes_work():
    taxels = make("cnn", in_dim=TACTILE_DIM, force_dim=0)
    assert awake(taxels)(touch(dim=TACTILE_DIM)).shape == (B, N_TOKENS, WIDTH) and taxels.hidden.in_features == 7 * 4 * 32
    proxy = make("cnn", in_dim=7 + TACTILE_DIM, force_dim=7)                      # the force proxy: 7 values
    assert awake(proxy)(touch(dim=7 + TACTILE_DIM)).shape == (B, N_TOKENS, WIDTH) and proxy.hidden.in_features == 7 * 4 * 32 + 7


def test_leading_dimensions_are_kept_and_batch_rows_are_independent():
    model = awake(make("cnn"))
    x = touch(rows=6)
    whole = np.asarray(model(x))
    assert np.allclose(np.asarray(model(x.reshape(2, 3, IN_DIM))).reshape(6, N_TOKENS, WIDTH), whole, atol=1e-5)
    assert np.allclose(np.asarray(model(x[:1]))[0], whole[0], atol=1e-5)


# -- the other encoders are what they were ------------------------------------------------------------------------------------------------------------------
def test_mlp_and_linear_do_not_depend_on_the_new_arguments():
    for encoder in ("mlp", "linear"):
        a = awake(te.TouchEncoder(IN_DIM, WIDTH, encoder=encoder, hidden=8, num_tokens=N_TOKENS, rngs=nnx.Rngs(0)))
        b = awake(make(encoder, force_dim=0, cnn_channels=(4,), cnn_kernel=5))
        x = touch()
        assert np.allclose(np.asarray(a(x)), np.asarray(b(x)))
        assert set(names(a)) == set(names(b))
    mlp = awake(te.TouchEncoder(IN_DIM, WIDTH, encoder="mlp", hidden=8, num_tokens=N_TOKENS, rngs=nnx.Rngs(0)))
    x = touch()
    k = names(mlp)                                                                # what it was: linear -> swish -> linear
    expected = jax.nn.swish(x @ k["hidden/kernel"] + k["hidden/bias"]) @ k["out/kernel"] + k["out/bias"]
    assert np.allclose(np.asarray(mlp(x)).reshape(B, -1), np.asarray(expected), atol=1e-5)


@pytest.mark.parametrize("kwargs,match", [
    ({"encoder": "transformer"}, "encoder must be one of"),
    ({"encoder": "cnn", "force_dim": 0}, "do not leave exactly 56"),                        # 60 entries, no force part declared
    ({"encoder": "cnn", "in_dim": 4, "force_dim": 4}, "do not leave exactly 56"),            # the force alone: nothing to convolve
    ({"encoder": "cnn", "cnn_channels": ()}, "non-empty"),
    ({"encoder": "cnn", "cnn_channels": (4, 0)}, "positive"),
    ({"encoder": "cnn", "cnn_kernel": 0}, "positive"),
])
def test_bad_encoders_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make(**kwargs)


def test_the_gradient_reaches_every_layer_once_the_output_is_not_zero():
    model = awake(make("cnn"))
    x = touch()

    def loss(m):
        return (m(x) ** 2).sum()

    grads = nnx.grad(loss)(model)
    flat = {"/".join(map(str, k)): np.asarray(v) for k, v in tu.flatten_dict(grads.to_pure_dict() if hasattr(grads, "to_pure_dict") else nnx.state(grads).to_pure_dict()).items()}
    assert {"conv_0/kernel", "conv_1/kernel", "hidden/kernel", "out/kernel"} <= set(flat)
    assert all(np.abs(flat[k]).max() > 0 for k in ("conv_0/kernel", "conv_1/kernel", "hidden/kernel", "out/kernel"))
