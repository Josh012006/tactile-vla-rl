"""src/touch/features.py and src/touch/injection: the touch switches, the vector built from the observation, the refusals. numpy only."""
import numpy as np
import pytest

from src.envs import protocol as P
from src.touch.features import FORCE_DIM, PROXY_DIM, PROXY_SCALE_RAD, TACTILE_DIM, TouchSpec, required_keys
from src.touch.injection import INJECTIONS, InjectionSettings, build_injection


def obs_of(n=3, with_touch=True):
    rng = np.random.default_rng(0)
    o = {P.JOINT_POSITION: np.zeros((n, 7), np.float32)}
    if with_touch:
        o[P.FT_FORCE] = rng.normal(size=(n, 3)).astype(np.float32)
        o[P.GRIPPER_EFFORT] = rng.normal(size=(n,)).astype(np.float32)
        o[P.TACTILE] = np.abs(rng.normal(size=(n, 2, 7, 4))).astype(np.float32)
    return o


# -- the switches ------------------------------------------------------------------------------------------------------------------
def test_everything_is_off_by_default():
    spec = TouchSpec()
    assert not spec.enabled and spec.dim == 0 and spec.keys == () and spec.describe() == "none (task only)"
    assert TouchSpec.from_mapping(None, "vlm") == spec == TouchSpec.from_mapping({}, "vlm")
    assert required_keys({"vlm": spec}) == ()


def test_dimensions_and_keys_follow_the_switches():
    assert (FORCE_DIM, TACTILE_DIM) == (4, 56)
    force, tactile = TouchSpec(use_force=True), TouchSpec(use_tactile=True)
    both = TouchSpec(use_tactile=True, use_force=True)
    assert (force.dim, tactile.dim, both.dim) == (4, 56, 60)
    assert force.keys == (P.FT_FORCE, P.GRIPPER_EFFORT) and tactile.keys == (P.TACTILE,) and both.keys == (P.FT_FORCE, P.GRIPPER_EFFORT, P.TACTILE)
    assert required_keys({"vlm": force, "action_head": both}) == (P.FT_FORCE, P.GRIPPER_EFFORT, P.TACTILE)      # each key once


def test_the_comparison_ignores_the_yaml_path():
    assert TouchSpec(use_tactile=True, where="vlm") == TouchSpec(use_tactile=True, where="residual")
    assert len({TouchSpec(use_tactile=True, where="a"), TouchSpec(use_tactile=True, where="b")}) == 1


@pytest.mark.parametrize("block", [{"use_tactile": "false"}, {"use_force": 1}, {"use_tactile": None}])
def test_a_switch_must_be_a_real_boolean(block):
    with pytest.raises(ValueError, match="true or false"):                 # the string "false" would be truthy
        TouchSpec.from_mapping(block, "action_head")


def test_force_mode_is_validated():
    with pytest.raises(ValueError, match="force_mode"):
        TouchSpec.from_mapping({"use_force": True, "force_mode": "guess"}, "vlm")
    with pytest.raises(ValueError, match="no effect"):
        TouchSpec.from_mapping({"force_mode": "proxy"}, "vlm")


def test_the_proxy_replaces_the_measured_force_in_the_dimensions_and_the_keys():
    assert PROXY_DIM == 7
    proxy = TouchSpec(use_force=True, force_mode="proxy")
    both = TouchSpec(use_force=True, use_tactile=True, force_mode="proxy")
    assert (proxy.dim, both.dim, proxy.force_dim, TouchSpec(use_force=True).force_dim) == (7, 63, 7, 4)
    assert proxy.needs_previous_target and not TouchSpec(use_force=True).needs_previous_target and not TouchSpec(use_tactile=True).needs_previous_target
    assert proxy.keys == (P.PREVIOUS_TARGET,) and both.keys == (P.PREVIOUS_TARGET, P.TACTILE)
    assert proxy != TouchSpec(use_force=True) and "proxy" in proxy.describe() and "7" in proxy.describe()


def test_errors_name_the_yaml_block():
    with pytest.raises(ValueError, match=r"action_head\.use_tactile"):
        TouchSpec.from_mapping({"use_tactile": "yes"}, "action_head")


# -- the vector -------------------------------------------------------------------------------------------------------------------
def test_the_vector_has_the_documented_layout_and_scaling():
    o = obs_of(3)
    got = TouchSpec(use_tactile=True, use_force=True).build_batch(o)
    assert got.shape == (3, 60) and got.dtype == np.float32
    raw = np.concatenate([o[P.FT_FORCE], o[P.GRIPPER_EFFORT].reshape(3, 1), o[P.TACTILE].reshape(3, 56)], axis=1)
    assert np.allclose(got, np.sign(raw) * np.log1p(np.abs(raw)), atol=1e-6)            # [ft_force | gripper_effort | tactile], sign * log1p
    assert np.allclose(TouchSpec(use_tactile=True).build_batch(o), got[:, 4:])
    assert np.allclose(TouchSpec(use_force=True).build_batch(o), got[:, :4])


def test_the_scaling_keeps_the_sign_and_zero():
    o = obs_of(1)
    o[P.FT_FORCE] = np.array([[-3.0, 0.0, 100.0]], np.float32)
    got = TouchSpec(use_force=True).build_batch(o)
    assert got[0, 0] < 0 and got[0, 1] == 0 and got[0, 2] == pytest.approx(np.log1p(100.0), rel=1e-6)


def test_the_proxy_is_the_tracking_residual_of_the_joints_in_units_of_the_action_scale():
    n = 3
    o = obs_of(n)
    q = np.random.default_rng(1).normal(size=(n, 7)).astype(np.float32)
    target = q + np.array([0.02, -0.04, 0.0, 0.002, 0.0, 1.0, -0.01], np.float32)         # the arm lags behind its last command by this much
    o[P.JOINT_POSITION], o[P.PREVIOUS_TARGET] = q, target
    got = TouchSpec(use_force=True, force_mode="proxy").build_batch(o)
    expected = (target - q) / PROXY_SCALE_RAD
    assert PROXY_SCALE_RAD == 0.02 and got.shape == (n, 7) and got.dtype == np.float32
    assert np.allclose(got, np.sign(expected) * np.log1p(np.abs(expected)), atol=1e-5)
    assert got[0, 0] == pytest.approx(np.log1p(1.0), abs=1e-5) and got[0, 1] == pytest.approx(-np.log1p(2.0), abs=1e-5) and abs(got[0, 2]) < 1e-5     # 1 and -2 steps, none
    assert np.allclose(TouchSpec(use_force=True, use_tactile=True, force_mode="proxy").build_batch(o)[:, 7:], TouchSpec(use_tactile=True).build_batch(o))      # [proxy | tactile]
    o[P.PREVIOUS_TARGET] = q                                                              # exactly where it was told to be: no contact signal
    assert not np.any(TouchSpec(use_force=True, force_mode="proxy").build_batch(o))


def test_the_proxy_does_not_read_the_force_sensor_and_the_measured_force_does_not_read_the_previous_target():
    o = obs_of(2, with_touch=False)
    o[P.PREVIOUS_TARGET] = np.ones((2, 7), np.float32)
    assert TouchSpec(use_force=True, force_mode="proxy").build_batch(o).shape == (2, 7)         # no ft_force, no gripper_effort needed
    with pytest.raises(KeyError, match="ft_force"):
        TouchSpec(use_force=True).build_batch(o)
    with pytest.raises(KeyError, match="previous_joint_target"):
        TouchSpec(use_force=True, force_mode="proxy").build_batch(obs_of(2))                    # the rollout loop did not add it: an error, not a zero residual
    o[P.PREVIOUS_TARGET] = np.ones((2, 6), np.float32)
    with pytest.raises(ValueError, match="shape"):
        TouchSpec(use_force=True, force_mode="proxy").build_batch(o)


def test_a_missing_signal_raises_instead_of_giving_a_silent_zero():
    with pytest.raises(KeyError, match="robotiq_2f85_tsf"):
        TouchSpec(use_tactile=True).build_batch(obs_of(2, with_touch=False))
    o = obs_of(2)
    del o[P.GRIPPER_EFFORT]
    with pytest.raises(KeyError, match="gripper_effort"):
        TouchSpec(use_force=True).build_batch(o)


def test_a_wrong_shape_or_a_non_finite_value_raises():
    o = obs_of(2)
    o[P.TACTILE] = o[P.TACTILE][:, :1]
    with pytest.raises(ValueError, match="shape"):
        TouchSpec(use_tactile=True).build_batch(o)
    o = obs_of(2)
    o[P.FT_FORCE][0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        TouchSpec(use_force=True).build_batch(o)


def test_building_a_disabled_spec_is_a_bug():
    with pytest.raises(RuntimeError):
        TouchSpec().build_batch(obs_of(1))


# -- the injection ----------------------------------------------------------------------------------------------------------------
def test_no_injection_is_needed_while_touch_is_off():
    assert build_injection("vlm", TouchSpec()) is None


def test_a_component_without_an_injection_stops_with_an_error_that_says_so(monkeypatch):
    with pytest.raises(NotImplementedError, match="no injection"):
        build_injection("vlm", TouchSpec(use_force=True))
    monkeypatch.setitem(INJECTIONS, "vlm", lambda spec, settings=None: ("injection", spec.dim))        # what registering a method looks like
    assert build_injection("vlm", TouchSpec(use_tactile=True)) == ("injection", 56)


def test_the_action_head_injection_describes_itself_and_counts_its_parameters():
    injection = build_injection("action_head", TouchSpec(use_tactile=True, use_force=True), InjectionSettings(encoder="mlp", hidden=8, num_tokens=2))
    assert injection.row_key == "touch/action_head" and injection.in_dim == 60
    assert injection.n_params(16) == 60 * 8 + 8 + 8 * 32 + 32
    assert build_injection("action_head", TouchSpec(use_tactile=True), InjectionSettings(encoder="linear")).n_params(16) == 56 * 16 + 16
    assert "2 token(s)" in injection.describe()


@pytest.mark.parametrize("kwargs", [{"encoder": "transformer"}, {"hidden": 0}, {"num_tokens": 0}, {"hidden": True}, {"num_tokens": 1.5},
                                    {"encoder": "cnn", "cnn_channels": []}, {"encoder": "cnn", "cnn_channels": [16, 0]}, {"encoder": "cnn", "cnn_channels": "16"},
                                    {"encoder": "cnn", "cnn_channels": [16.0]}, {"encoder": "cnn", "cnn_kernel": 0}, {"encoder": "cnn", "cnn_kernel": True},
                                    {"cnn_kernel": 5}, {"encoder": "linear", "cnn_channels": [8]}])           # the last two: cnn keys without the cnn encoder
def test_injection_settings_are_validated(kwargs):
    with pytest.raises(ValueError):
        InjectionSettings(**kwargs)


def test_the_cnn_encoder_has_defaults_and_counts_its_parameters():
    cnn = InjectionSettings(encoder="cnn")
    assert (cnn.cnn_channels, cnn.cnn_kernel) == ((16, 32), 3)
    assert InjectionSettings.from_mapping({"encoder": "cnn", "cnn_channels": [4, 8], "cnn_kernel": 1}, "action_head") == InjectionSettings("cnn", 256, 1, (4, 8), 1)
    assert InjectionSettings() == InjectionSettings("mlp", 256, 1)                 # without the new keys: the encoder every earlier run was trained with
    injection = build_injection("action_head", TouchSpec(use_tactile=True, use_force=True), InjectionSettings("cnn", 8, 2, (4, 6), 3))
    assert injection.in_dim == 60 and injection.force_dim == 4
    convs = (3 * 3 * 2 * 4 + 4) + (3 * 3 * 4 * 6 + 6)
    features = 7 * 4 * 6 + 4
    assert injection.n_params(16) == convs + features * 8 + 8 + 8 * 32 + 32
    taxels = build_injection("action_head", TouchSpec(use_tactile=True), InjectionSettings("cnn", 8, 1, (4,), 3))
    assert taxels.force_dim == 0 and taxels.n_params(16) == (3 * 3 * 2 * 4 + 4) + (7 * 4 * 4) * 8 + 8 + 8 * 16 + 16
    assert "cnn" in injection.describe() and "mlp" in build_injection("action_head", TouchSpec(use_force=True)).describe()


def test_the_cnn_encoder_needs_the_taxels():
    with pytest.raises(ValueError, match="use_tactile"):
        build_injection("action_head", TouchSpec(use_force=True), InjectionSettings(encoder="cnn"))


def test_force_signals_select_the_force_part_in_a_fixed_order():
    obs = {"observation/joint_position": np.zeros((1, 7), np.float32), "extra/ft_force": np.array([[1.0, 2.0, 3.0]], np.float32),
           "extra/gripper_effort": np.array([[4.0]], np.float32)}
    both = TouchSpec(use_force=True)
    wrist = TouchSpec(use_force=True, force_signals=("wrist_force",))
    grip = TouchSpec(use_force=True, force_signals=("grip_effort",))
    assert (both.dim, wrist.dim, grip.dim) == (4, 3, 1)
    assert wrist.keys == ("extra/ft_force",) and grip.keys == ("extra/gripper_effort",)
    f = both.build_batch(obs)
    assert np.allclose(wrist.build_batch(obs), f[:, :3]) and np.allclose(grip.build_batch(obs), f[:, 3:])
    assert TouchSpec(use_force=True, force_signals=("grip_effort", "wrist_force")) == both        # the order of the YAML list does not matter


@pytest.mark.parametrize("kwargs", [
    {"force_signals": ("wrist_force",)},                                              # force off
    {"use_force": True, "force_mode": "proxy", "force_signals": ("wrist_force",)},     # the proxy has no such signals
    {"use_force": True, "force_signals": ("torque",)},
    {"use_force": True, "force_signals": ()},
    {"input": "zeros"},                                                               # a control needs a signal to stand for
    {"use_tactile": True, "input": "noise"},
])
def test_incoherent_signal_and_control_choices_are_refused(kwargs):
    with pytest.raises(ValueError):
        TouchSpec(**kwargs)


def test_the_zeros_control_has_the_size_of_the_real_vector_and_asks_for_no_signal():
    spec = TouchSpec(use_tactile=True, use_force=True, input="zeros")
    assert spec.dim == 60 and spec.keys == () and not spec.needs_previous_target
    out = spec.build_batch({"observation/joint_position": np.zeros((3, 7), np.float32)})
    assert out.shape == (3, 60) and not out.any()


def test_the_shuffled_control_needs_the_real_signals_and_builds_them_unchanged():
    obs = {"observation/joint_position": np.zeros((2, 7), np.float32), "extra/ft_force": np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], np.float32),
           "extra/gripper_effort": np.array([[4.0], [0.0]], np.float32)}
    real, shuffled = TouchSpec(use_force=True), TouchSpec(use_force=True, input="shuffled")
    assert shuffled.keys == real.keys and np.allclose(shuffled.build_batch(obs), real.build_batch(obs))
