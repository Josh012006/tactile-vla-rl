"""src/envs/isaaclab/gear_lowering.py: which starts are lowered and by how much (pure arithmetic)."""
import pytest

from src.envs.isaaclab.gear_lowering import plan_lowering


def test_good_starts_are_left_alone():
    for grasp in (-15.0, -15.24, -17.2, -24.1, -45.2):                   # held 15 mm or more below the fingertip, whatever below that
        assert plan_lowering(grasp, 15.0, 16.5, 20.0) == (0.0, True)


def test_a_high_gear_goes_down_to_the_target():
    d, ok = plan_lowering(-12.5, 15.0, 16.5, 20.0)
    assert d == pytest.approx(4.0) and ok
    d, ok = plan_lowering(-3.02, 15.0, 16.5, 20.0)                      # seed 2061
    assert d == pytest.approx(13.48) and ok
    d, ok = plan_lowering(+0.32, 15.0, 16.5, 20.0)                      # seed 2024: the origin is above the fingertip
    assert d == pytest.approx(16.82) and ok


def test_what_cannot_be_done_is_reported_not_done():
    d, ok = plan_lowering(+8.0, 15.0, 16.5, 20.0)
    assert d == pytest.approx(24.5) and not ok


def test_off_when_the_threshold_is_zero():
    assert plan_lowering(-3.0, 0.0, 16.5, 20.0) == (0.0, True)


def test_the_threshold_is_the_edge():
    assert plan_lowering(-14.99, 15.0, 16.5, 20.0)[0] == pytest.approx(1.51)
    assert plan_lowering(-15.0, 15.0, 16.5, 20.0) == (0.0, True)
