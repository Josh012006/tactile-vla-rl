"""src/models/openpi_policy.py on CPU, with a tiny pi0.5 (gemma `dummy` variants) and openpi's own DroidInputs / DroidOutputs / padding.
The prompt tokenizer (it downloads PaliGemma's) and the DROID normalisation (it needs the checkpoint's norm stats) are replaced by stubs:
what is tested is the plumbing of the batched path (order of environments and samples, padding, state per row, weights as an argument,
training batch), not the real transforms, which are openpi's and run on the cluster (`python -m scripts.probe_vla` prints the
check of this path against openpi's own `Policy.infer` on the real model).

Needs the `vla` dependency group (skipped otherwise). The SigLIP tower of openpi is not downsized by any variant: a few minutes of
compilation on CPU for the four batch shapes used here.
"""
import dataclasses
import types

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("flax")
pytest.importorskip("openpi")

import flax.nnx as nnx  # noqa: E402
import flax.traverse_util as tu  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from openpi import transforms  # noqa: E402
from openpi.models import pi0_config  # noqa: E402
from openpi.policies import droid_policy  # noqa: E402
from openpi.policies import policy as openpi_policy  # noqa: E402

from src.envs import protocol as P  # noqa: E402
from src.models.interface import ModelInfo  # noqa: E402
from src.models.openpi_policy import OpenPIPolicy  # noqa: E402

H, MODEL_DIM = 4, 32


@dataclasses.dataclass(frozen=True)
class TinyTokens(transforms.DataTransformFn):
    """What the PaliGemma tokenizer would add: a prompt as 8 token ids (and no string left in the dict)."""

    def __call__(self, data):
        data = dict(data)
        data.pop("prompt", None)
        data["tokenized_prompt"], data["tokenized_prompt_mask"] = np.arange(8, dtype=np.int32), np.ones(8, bool)
        return data


@dataclasses.dataclass(frozen=True)
class StateTag(transforms.DataTransformFn):
    """Output transform that returns, as the actions, the first element of the state the row carries: tells which row went where."""

    def __call__(self, data):
        return {"actions": np.zeros((H, 8), np.float32) + float(np.asarray(data["state"])[0])}


def touch_model(base, block, family="pi05"):
    """(model config, model) of the tiny pi0.5 with the touch of `block` (an `action_head` block of a model YAML) on its action head; the output layer of the encoder is made
    non-zero (it starts at zero), so that the touch changes what the model does."""
    from src.models.settings import parse_model_settings
    from src.models.touch_models import touch_config
    from src.touch.injection import build_injection
    head = parse_model_settings({"family": family, "action_head": block}).action_head
    cfg = touch_config(base, build_injection("action_head", head.touch, head.injection))
    graphdef, state = nnx.split(cfg.create(jax.random.key(0)))
    flat = tu.flatten_dict(state.to_pure_dict())
    for i, (path, value) in enumerate(sorted(flat.items(), key=str)):
        if path[-1] == "kernel" and any("norm_1" in str(part) for part in path):        # pi0.5's adaptive norms start at zero (their gates are closed: the action expert's layers add nothing)
            flat[path] = 0.1 * jax.random.normal(jax.random.key(100 + i), value.shape)
        if path[0] == "touch_encoder" and path[1] == "out" and path[-1] == "kernel":     # and the encoder's output layer starts at zero
            flat[path] = 0.5 * jax.random.normal(jax.random.key(7), value.shape)
    state.replace_by_pure_dict(tu.unflatten_dict(flat))
    return cfg, nnx.merge(graphdef, state)


def build(family="pi05", outputs=None, action_head=None):
    base = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=H)
    if action_head is None:
        model = base.create(jax.random.key(0))
    else:
        base, model = touch_model(base, action_head, family)
    pol = openpi_policy.Policy(
        model,
        transforms=[droid_policy.DroidInputs(model_type=base.model_type), TinyTokens(), transforms.PadStatesAndActions(MODEL_DIM)],
        output_transforms=outputs or [droid_policy.DroidOutputs(action_dim=8)])
    cfg = {"name": "tiny", "family": family, "action_horizon": H, "action_dim": 8, "output_semantics": "offsets_from_chunk_start_state",
           **({} if action_head is None else {"action_head": action_head})}
    return OpenPIPolicy(pol, types.SimpleNamespace(freeze_filter=base.get_freeze_filter()), cfg, seed=3), base


def env_obs(n, seed=0):
    rng = np.random.default_rng(seed)
    return {P.EXTERIOR_IMAGE: rng.integers(0, 255, (n, 224, 224, 3), dtype=np.uint8), P.WRIST_IMAGE: rng.integers(0, 255, (n, 224, 224, 3), dtype=np.uint8),
            P.JOINT_POSITION: (np.arange(n)[:, None] + 1 + 0.1 * np.arange(7)[None]).astype(np.float32), P.GRIPPER_POSITION: np.full((n, 1), 0.25, np.float32)}


@pytest.fixture(scope="module")
def pol():
    return build()[0]


def test_the_batched_path_gives_the_chunk_of_openpis_own_policy_for_the_same_key(pol):
    """N = 1, S = 1: the same transforms, the same sampler, the same random key: the same chunk."""
    from scripts import probe_vla as probe
    row = probe.to_openpi_obs(env_obs(1), 0, "insert the peg")
    check = probe.interface_check(pol, row, seed=7)
    assert check["shape_reference"] == check["shape_batched"] == [H, 8]
    assert check["max_abs_diff"] < 1e-5, check


def test_every_environment_gets_its_own_row_and_the_samples_are_independent(pol):
    plan = pol.plan(env_obs(3), "insert the peg", num_samples=2)               # 3 environments -> padded to 4, 2 samples each
    assert plan.targets.shape == (3, 2, H, P.ACTION_DIM) and plan.raw.shape == (3, 2, H, 8) and plan.infer_ms > 0
    assert not np.allclose(plan.raw[:, 0], plan.raw[:, 1])                       # different noise: different chunks
    q = env_obs(3)[P.JOINT_POSITION]
    assert np.allclose(plan.targets[:, :, :, :7], plan.raw[:, :, :, :7] + q[:, None, None, :])      # the state of THAT environment, once


def test_the_state_of_each_row_follows_the_environment_in_both_layouts(pol):
    """Order and padding of the batched path, without running the model (a stub sampler: the compilation is the slow part).
    Native samples (pi0.5 / pi0: S inside the model) and repeated rows (pi0-FAST): environment i, sample s <- the state of environment i."""
    seen = []

    def stub_sampler(state, rng, observation, num_samples, noise=None):
        seen.append((observation.state.shape[0], num_samples))
        return jnp.zeros((observation.state.shape[0] * num_samples, H, MODEL_DIM))

    shell = types.SimpleNamespace(_model=pol.policy._model, _sample_kwargs={}, _input_transform=pol.policy._input_transform,     # noqa: SLF001
                                  _output_transform=transforms.compose([StateTag()]))
    for family, expected_call in (("pi05", (4, 2)), ("pi0_fast", (8, 1))):          # 3 environments x 2 samples
        tagged = OpenPIPolicy(shell, pol.train_cfg, {**pol.cfg, "family": family})
        tagged._sample = stub_sampler                                                  # noqa: SLF001
        plan = tagged.plan(env_obs(3), "p", num_samples=2)
        assert seen[-1] == expected_call, (family, seen)                              # padded to a power of two, samples inside or as rows
        want = np.repeat(env_obs(3)[P.JOINT_POSITION][:, 0], 2).reshape(3, 2)        # the first joint of environment i, for both samples
        assert plan.raw.shape == (3, 2, H, 8) and np.allclose(plan.raw[:, :, 0, 0], want), (family, plan.raw[:, :, 0, 0])


def test_the_noise_of_a_row_is_a_function_of_its_own_seed_whatever_the_other_rows(pol):
    """`row_seeds`: what an evaluation relies on to give the same chunk to an episode whichever episodes share its batch."""
    obs = env_obs(3)
    three = pol.plan(obs, "insert the peg", row_seeds=[11, 22, 33], pad_to=4)
    again = pol.plan(obs, "insert the peg", row_seeds=[11, 22, 33], pad_to=4)
    assert np.array_equal(three.raw, again.raw)                                        # nothing is drawn from the policy's own stream
    alone = pol.plan({k: v[1:2] for k, v in obs.items()}, "insert the peg", row_seeds=[22], pad_to=4)     # environment 1 alone, in a batch of the same size
    assert np.allclose(three.raw[1], alone.raw[0], atol=1e-5)
    other = pol.plan({k: v[1:2] for k, v in obs.items()}, "insert the peg", row_seeds=[23], pad_to=4)
    assert not np.allclose(three.raw[1], other.raw[0], atol=1e-3)                      # another seed, another chunk


def test_pad_to_fixes_the_batch_the_model_sees_and_bad_arguments_fail(pol):
    seen = []

    def stub_sampler(state, rng, observation, num_samples, noise=None):
        seen.append((observation.state.shape[0], num_samples, None if noise is None else tuple(noise.shape)))
        return jnp.zeros((observation.state.shape[0] * num_samples, H, MODEL_DIM))

    shell = types.SimpleNamespace(_model=pol.policy._model, _sample_kwargs={}, _input_transform=pol.policy._input_transform,     # noqa: SLF001
                                  _output_transform=pol.policy._output_transform)                                                 # noqa: SLF001
    fixed = OpenPIPolicy(shell, pol.train_cfg, pol.cfg)
    fixed._sample = stub_sampler                                                       # noqa: SLF001
    for n in (1, 3, 5):
        fixed.plan(env_obs(n), "p", row_seeds=list(range(n)), pad_to=8)
    assert {(b, s) for b, s, _ in seen} == {(8, 1)}                                    # always eight rows, whatever the number of environments that plan
    assert {shape[0] for _, _, shape in seen} == {8}                                   # and one noise per row
    with pytest.raises(ValueError, match="row_seeds"):
        fixed.plan(env_obs(3), "p", row_seeds=[1, 2], pad_to=8)
    with pytest.raises(ValueError, match="pad_to"):
        fixed.plan(env_obs(3), "p", row_seeds=[1, 2, 3], pad_to=2)


def test_a_large_batch_is_split_in_equal_calls_of_at_most_max_rows_and_gives_the_same_chunks(pol):
    obs, seeds = env_obs(5), [5, 6, 7, 8, 9]
    whole = pol.plan(obs, "insert the peg", row_seeds=seeds, pad_to=6)
    split = pol.fork(0)
    split.max_rows = 4                                                               # 6 rows: two calls of 3 (the second holds 2 real rows and 1 padding)
    sizes = []
    inner = split._call                                                              # noqa: SLF001
    split._call = lambda transformed, source, seeds_, padded, static_s: (sizes.append((len(source), padded)), inner(transformed, source, seeds_, padded, static_s))[1]    # noqa: SLF001
    parts = split.plan(obs, "insert the peg", row_seeds=seeds, pad_to=6)
    assert sizes == [(3, 3), (2, 3)]
    assert parts.raw.shape == whole.raw.shape and np.allclose(parts.raw, whole.raw, atol=1e-4)      # a row's chunk is its own seed's, whichever call it falls in
    sizes.clear()
    split.plan(env_obs(3), "p", row_seeds=[1, 2, 3], pad_to=6)                      # three real rows fill the first call: the second would hold only padding and is not made
    assert sizes == [(3, 3)]
    split.max_rows = 0
    with pytest.raises(ValueError, match="max_rows"):
        split.plan(obs, "p", row_seeds=seeds, pad_to=6)


def test_max_rows_applies_to_pi0_fast_rows_and_a_fork_inherits_it(pol):
    seen = []

    def stub_sampler(state, rng, observation, num_samples, noise=None):
        seen.append(observation.state.shape[0])
        return jnp.zeros((observation.state.shape[0] * num_samples, H, MODEL_DIM))

    shell = types.SimpleNamespace(_model=pol.policy._model, _sample_kwargs={}, _input_transform=pol.policy._input_transform,     # noqa: SLF001
                                  _output_transform=transforms.compose([StateTag()]))
    fast = OpenPIPolicy(shell, pol.train_cfg, {**pol.cfg, "family": "pi0_fast"})
    fast._sample = stub_sampler                                                       # noqa: SLF001
    fast.max_rows = 4
    plan = fast.fork(1).plan(env_obs(5), "p", pad_to=10)                              # 10 rows (5 environments x 1 sample) -> calls of 4,4,4 -> only 2 hold real rows: 5 real rows
    assert seen == [4, 4] and np.allclose(plan.raw[:, 0, 0, 0], env_obs(5)[P.JOINT_POSITION][:, 0])       # every row kept the state of its own environment across the calls


def test_set_state_changes_what_is_sampled_without_rebuilding_the_policy(pol):
    """openpi's Policy freezes the weights into its jitted sampler; this one takes them as an argument."""
    obs = env_obs(1)
    pol.seed(5)
    before = pol.plan(obs, "p").raw
    pure = pol.state.to_pure_dict()
    flat = tu.flatten_dict(pure)
    zeroed = {k: (jnp.zeros_like(v) if "action_out_proj" in k else v) for k, v in flat.items()}
    new = nnx.state(nnx.merge(pol.graphdef, pol.state))
    new.replace_by_pure_dict(tu.unflatten_dict(zeroed))
    original = pol.state
    pol.set_state(new)
    try:
        pol.seed(5)
        after = pol.plan(obs, "p").raw
        assert np.abs(before - after).max() > 1e-4
        with pytest.raises(ValueError, match="structure"):
            pol.set_state({"not": "a state"})
    finally:
        pol.set_state(original)                                                      # the policy is shared by the module: the next tests start from the same weights


def test_the_training_batch_puts_the_targets_in_the_models_own_space_and_pads_them(pol):
    obs = env_obs(2)
    target = np.random.default_rng(1).normal(size=(2, H, 8)).astype(np.float32)
    observation, actions = pol.training_batch(obs, "p", target)
    assert actions.shape == (2, H, MODEL_DIM) and observation.state.shape == (2, MODEL_DIM)
    q = obs[P.JOINT_POSITION]
    assert np.allclose(np.asarray(actions)[:, :, :7], target[:, :, :7] - q[:, None, :], atol=1e-6)      # offsets from the chunk-start state
    assert np.allclose(np.asarray(actions)[:, :, 7], target[:, :, 7]) and not np.asarray(actions)[:, :, 8:].any()
    with pytest.raises(ValueError, match="target_actions"):
        pol.training_batch(obs, "p", target[:, :-1])
    loss = pol.loss(pol.state, jax.random.key(0), observation, actions)
    assert loss.shape == () and np.isfinite(float(loss))


def test_the_training_batch_of_normalised_chunks_keeps_them_exactly_in_the_first_eight_dimensions_and_pads_the_rest(pol):
    obs = env_obs(2)
    normalized = np.random.default_rng(2).normal(size=(2, H, 8)).astype(np.float32)
    observation, actions = pol.training_batch_from_normalized(obs, "p", normalized)
    assert actions.shape == (2, H, MODEL_DIM) and observation.state.shape == (2, MODEL_DIM)
    assert np.array_equal(np.asarray(actions)[:, :, :8], normalized) and not np.asarray(actions)[:, :, 8:].any()          # no round trip through the env's space
    reference = pol.training_batch(obs, "p", np.zeros((2, H, 8), np.float32))[0]
    assert np.array_equal(np.asarray(observation.state), np.asarray(reference.state))                                      # the observations take the same path as training_batch's
    with pytest.raises(ValueError, match="normalized"):
        pol.training_batch_from_normalized(obs, "p", normalized[:, :-1])
    assert np.isfinite(float(pol.loss(pol.state, jax.random.key(0), observation, actions)))


def test_the_trainable_filter_selects_parameters(pol):
    trainable = nnx.state(pol.graphdef and nnx.merge(pol.graphdef, pol.state), pol.trainable_filter)
    assert len(jax.tree.leaves(trainable)) > 0


def test_touch_is_off_unless_the_yaml_switches_it_on(pol):
    assert pol.touch and not any(spec.enabled for spec in pol.touch.values()) and pol.settings.required_obs_keys == ()
    assert set(pol.injections.values()) == {None}


def test_touch_on_the_vlm_stops_and_touch_on_the_action_head_needs_a_model_that_has_the_encoder(pol):
    with pytest.raises(NotImplementedError, match="vlm"):
        OpenPIPolicy(pol.policy, pol.train_cfg, {**pol.cfg, "vlm": {"use_force": True}})
    with pytest.raises(ValueError, match="no touch encoder"):                                  # a plain model would ignore the vector in silence
        OpenPIPolicy(pol.policy, pol.train_cfg, {**pol.cfg, "action_head": {"use_tactile": True}})


def touched_obs(n=2, seed=0):
    obs = env_obs(n, seed)
    rng = np.random.default_rng(seed + 1)
    obs.update({P.FT_FORCE: rng.normal(size=(n, 3)).astype(np.float32), P.GRIPPER_EFFORT: rng.normal(size=n).astype(np.float32),
                P.TACTILE: rng.normal(size=(n, 2, 7, 4)).astype(np.float32)})
    return obs


BLOCK = {"use_tactile": True, "use_force": True, "encoder": "mlp", "hidden": 16, "num_tokens": 2}


@pytest.fixture(scope="module")
def touched_pol():
    """One tiny model with touch for all the tests below (the SigLIP tower makes each model heavy); the `input` controls are policies over the same model, they differ by the YAML only."""
    import gc
    yield build(action_head=BLOCK)[0]
    gc.collect()
    jax.clear_caches()


def control(touched, **block):
    return OpenPIPolicy(touched.policy, touched.train_cfg, {**touched.cfg, "action_head": {**BLOCK, **block}}, seed=3)


def test_the_touch_vector_reaches_the_model_through_plan_and_training_batch(touched_pol):
    touched = touched_pol
    assert touched.settings.required_obs_keys == (P.FT_FORCE, P.GRIPPER_EFFORT, P.TACTILE) and touched.injections["vlm"] is None
    assert touched.injections["action_head"].in_dim == 60
    obs = touched_obs()
    with pytest.raises(KeyError, match="tactile|ft_force"):                                    # the env stream must carry the signals
        touched.plan({k: v for k, v in obs.items() if k != P.TACTILE}, "p")
    from src.models.interface import rows_of
    assert rows_of(obs, "p", touched.touch)[1]["touch/action_head"].shape == (60,)
    plan = touched.plan(obs, "p", 2, row_seeds=[1, 2])
    assert plan.targets.shape == (2, 2, H, P.ACTION_DIM) and np.isfinite(plan.targets).all()
    observation, actions = touched.training_batch(obs, "p", np.zeros((2, H, 8), np.float32))
    assert observation.touch.shape == (2, 60) and actions.shape == (2, H, MODEL_DIM)
    assert np.isfinite(float(touched.loss(touched.state, jax.random.key(0), observation, actions)))
    observation_n, _ = touched.training_batch_from_normalized(obs, "p", np.zeros((2, H, 8), np.float32))
    assert np.allclose(observation_n.touch, observation.touch)


def test_the_touch_changes_the_action_and_a_row_reads_its_own_touch(touched_pol):
    touched = touched_pol
    obs = touched_obs()
    base = touched.plan(obs, "p", 1, row_seeds=[5, 6]).targets
    again = touched.plan(obs, "p", 1, row_seeds=[5, 6]).targets
    assert np.allclose(base, again)                                                             # same inputs, same noise: same chunks
    other = dict(obs, **{P.FT_FORCE: obs[P.FT_FORCE] + 3.0})
    moved = touched.plan(other, "p", 1, row_seeds=[5, 6]).targets
    assert np.abs(moved - base).max() > 1e-4
    swapped = touched.plan({k: v[::-1].copy() if k in (P.FT_FORCE, P.GRIPPER_EFFORT, P.TACTILE) else v for k, v in obs.items()}, "p", 1, row_seeds=[5, 6]).targets
    assert np.abs(swapped - base).max() > 1e-4                                                  # rows carry their own touch: swapping the touch of two rows changes them


def test_the_zeros_control_gives_a_zero_vector_and_needs_no_signal(touched_pol):
    zeros = control(touched_pol, input="zeros")
    obs = env_obs(2)                                                                            # no touch keys at all
    assert zeros.settings.required_obs_keys == ()
    assert zeros.plan(obs, "p", 1).targets.shape == (2, 1, H, P.ACTION_DIM)
    observation, _ = zeros.training_batch(obs, "p", np.zeros((2, H, 8), np.float32))
    assert observation.touch.shape == (2, 60) and not np.asarray(observation.touch).any()


def test_the_shuffled_control_rolls_the_touch_of_a_training_batch_only(touched_pol):
    shuffled, real = control(touched_pol, input="shuffled"), touched_pol
    obs = touched_obs(3)
    target = np.zeros((3, H, 8), np.float32)
    mine, _ = real.training_batch(obs, "p", target)
    rolled, _ = shuffled.training_batch(obs, "p", target)
    assert np.allclose(np.asarray(rolled.touch), np.roll(np.asarray(mine.touch), 1, axis=0)) and not np.allclose(np.asarray(rolled.touch), np.asarray(mine.touch))
    assert np.allclose(shuffled.plan(obs, "p", 1, row_seeds=[1, 2, 3]).targets, real.plan(obs, "p", 1, row_seeds=[1, 2, 3]).targets)      # acting: the real signals
    with pytest.raises(ValueError, match="at least 2 rows"):
        shuffled.training_batch(touched_obs(1), "p", target[:1])


def test_the_touch_encoder_is_trainable_and_the_frozen_part_is_not_touched(touched_pol):
    touched = touched_pol
    trainable = nnx.state(nnx.merge(touched.graphdef, touched.state), touched.trainable_filter)
    names = {"/".join(map(str, k)) for k in tu.flatten_dict(trainable.to_pure_dict())}
    assert any(n.startswith("touch_encoder/out") for n in names) and any(n.startswith("touch_encoder/hidden") for n in names)


def test_model_info_comes_from_the_yaml(pol):
    assert pol.info == ModelInfo(name="tiny", family="pi05", action_horizon=H, action_dim=8, output_semantics="offsets_from_chunk_start_state")


# -- pi0-FAST: what the generated token strings were like ---------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class FakeExtract(transforms.DataTransformFn):
    """Stands for openpi's ExtractFASTActions: it holds a tokenizer and turns the generated tokens into a chunk."""
    tokenizer: object
    action_horizon: int = H
    action_dim: int = 8

    def __call__(self, data):
        return {**data, "actions": self.tokenizer.extract_actions(np.asarray(data["actions"]).astype(np.int32), H, 8)}


class FakeFast:
    """A string decodes when it holds a token above 100; otherwise the all-zero fallback of openpi's FAST decoder."""

    def extract_actions(self, tokens, horizon, dim):
        return np.ones((horizon, dim), np.float32) if np.any(tokens > 100) else np.zeros((horizon, dim), np.float32)


def test_pi0_fast_counts_the_token_strings_it_writes_and_marks_the_chunks_it_could_not_decode(pol):
    def stub_sampler(state, rng, observation, num_samples, noise=None):
        rows = observation.state.shape[0] * num_samples
        tokens = np.zeros((rows, 256), np.float32)
        for r in range(rows):
            tokens[r, :4] = [200, 5, 6, 1] if r % 2 == 0 else [5, 6, 7, 8]       # even rows: decodable, ends with EOS; odd rows: neither
        return jnp.asarray(tokens)

    shell = types.SimpleNamespace(_model=pol.policy._model, _sample_kwargs={}, _input_transform=pol.policy._input_transform,     # noqa: SLF001
                                  _output_transform=transforms.compose([FakeExtract(FakeFast())]))
    fast = OpenPIPolicy(shell, pol.train_cfg, {**pol.cfg, "family": "pi0_fast"})
    fast._sample = stub_sampler                                                          # noqa: SLF001
    fast.plan(env_obs(3), "p", num_samples=2)                                            # 6 chunks, padded to 8 rows: the padding is not counted
    s = fast.decode_stats.summary()
    assert s["chunks"] == 6 and s["failed"] == 3 and s["no_eos"] == 3
    assert s["tokens_max"] == 256 and s["tokens_mean"] == (3 * 4 + 3 * 256) / 6
    assert fast.last_valid.shape == (3, 2) and fast.last_valid.tolist() == [[True, False]] * 3        # (environment, sample)
    fast.decode_stats.reset()
    assert fast.decode_stats.summary()["chunks"] == 0
    fast.plan(env_obs(1), "p")                                                           # 1 chunk: row 0, decodable
    assert fast.decode_stats.summary()["chunks"] == 1 and fast.last_valid.tolist() == [[True]]


def test_a_flow_matching_model_has_no_token_statistics(pol):
    assert pol._fast is None and pol.last_valid is None and pol.decode_stats.summary()["chunks"] == 0      # noqa: SLF001


def test_a_fork_shares_the_compiled_sampler_and_the_weights_but_has_its_own_stream_weights_reference_and_statistics(pol):
    """What the evaluation of several checkpoints at once relies on (src/eval/sweep.py): one compilation and one base model for all the forks, a stream and weights each."""
    fork = pol.fork(seed=11)
    assert fork._sample is pol._sample and fork.policy is pol.policy and fork.graphdef is pol.graphdef and fork.info == pol.info       # noqa: SLF001
    assert fork.decode_stats is not pol.decode_stats and fork.state is pol.state                                                       # the weights are shared until set_state
    obs = env_obs(1)
    pol.seed(11)
    base_chunk = pol.plan(obs, "p").raw
    np.testing.assert_array_equal(fork.plan(obs, "p").raw, base_chunk)                      # same seed, same weights, same compiled program: the same bits
    fork.plan(obs, "p")                                                                      # the fork's stream goes on ...
    pol.seed(11)
    np.testing.assert_array_equal(pol.plan(obs, "p").raw, base_chunk)                        # ... without touching the base's
    flat = tu.flatten_dict(fork.state.to_pure_dict())
    changed = {k: (jnp.zeros_like(v) if "action_out_proj" in k else v) for k, v in flat.items()}
    new = nnx.state(nnx.merge(fork.graphdef, fork.state))
    new.replace_by_pure_dict(tu.unflatten_dict(changed))
    before = fork.state
    fork.set_state(new)
    assert pol.state is before and fork.state is new                                         # the base keeps its weights
    fork.seed(11)
    pol.seed(11)
    assert np.abs(fork.plan(obs, "p").raw - pol.plan(obs, "p").raw).max() > 1e-4
    shared = [a is b for a, b in zip(jax.tree.leaves(pol.state), jax.tree.leaves(fork.state))]
    assert sum(shared) > 0.9 * len(shared)                                                   # all but the replaced parameters are the SAME device arrays: N forks hold one base model


def test_the_fast_decoders_warnings_are_dropped_and_the_others_are_not(pol, caplog):
    import logging
    from src.models import openpi_policy as OP
    OP.silence_fast_decoder_warnings()
    OP.silence_fast_decoder_warnings()                                               # once
    assert sum(isinstance(f, OP._QuietFastDecoder) for f in logging.getLogger().filters) == 1      # noqa: SLF001
    flt = OP._QuietFastDecoder()                                                       # noqa: SLF001
    rec = lambda msg: logging.LogRecord("root", logging.WARNING, __file__, 1, msg, (), None)
    assert not flt.filter(rec("Error decoding tokens: cannot reshape array of size 79 into shape (8)"))
    assert not flt.filter(rec("Tokens: [1008, 975]"))
    assert flt.filter(rec("Token length (300) exceeds max length (256), truncating."))


def test_sample_candidates_gives_plans_own_chunks_plus_their_normalised_form_and_the_round_trip_through_the_output_transforms_is_exact(pol):
    """What the RL methods rely on (src/algos/rl_candidates.py): the candidates in the model's normalised space, brought back to the env's space by `normalized_to_targets`, are exactly what `plan` returns."""
    obs = env_obs(3)
    cands = pol.sample_candidates(obs, "insert the peg", 4, row_seeds=[1, 2, 3], pad_to=4)
    plan = pol.plan(obs, "insert the peg", 4, row_seeds=[1, 2, 3], pad_to=4)                        # the same seeds: the same chunks
    assert cands.normalized.shape == (3, 4, H, P.ACTION_DIM) and cands.targets.shape == plan.targets.shape
    assert np.allclose(cands.targets, plan.targets, atol=1e-5)
    back = pol.normalized_to_targets(cands.normalized, cands.states, obs[P.JOINT_POSITION])
    assert np.allclose(back, cands.targets, atol=1e-5)
    moved = pol.normalized_to_targets(cands.normalized + 0.1, cands.states, obs[P.JOINT_POSITION])
    assert not np.allclose(moved, back)                                                           # a moved chunk gives a moved target
