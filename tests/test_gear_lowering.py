"""src/envs/isaaclab/gear_lowering.py: which starts are lowered and by how much (pure arithmetic)."""
import numpy as np
import pytest

from src.envs.isaaclab.gear_lowering import MAX_HELD_MM, MIN_FINGERS_MM, MIN_HELD_MM, held_ok, plan_lowering, start_report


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


def test_start_report_calls_a_gear_held_less_than_15_mm_below_the_fingertip_invalid():
    # measured on the teleoperation seeds (4 Dec. 2026): grasp in mm; 2011, 2012, 2013, 2061, 2024 were skipped; 2062 (the gear escaped from the hand while the fingers closed, -45 mm) is NOT a high gear
    grasp = [-7.99, -11.74, -13.41, -3.02, +0.32, -14.52, -15.0, -15.24, -24.08, -45.24]
    r = start_report(grasp)
    assert r["start_valid"].tolist() == [False, False, False, False, False, False, True, True, True, False]      # -45.24 (the escaped gear of seed 2062) was valid by the height alone; since 7 Dec. 2026 the window ends at -30 mm
    assert r["start_valid"].dtype == bool and r["start_grasp_mm"].dtype == np.float32 and r["start_grasp_mm"].shape == (10,)
    assert r["start_grasp_mm"].tolist() == pytest.approx(grasp, abs=1e-5)
    assert MIN_HELD_MM == 15.0


def test_start_report_takes_a_single_value_or_a_column():
    assert start_report(-20.0)["start_valid"].tolist() == [True]
    assert start_report(np.array([[-20.0], [-3.0]]))["start_valid"].tolist() == [True, False]


# -- the gear must be IN the hand (7 Dec. 2026): height window and finger distance ---------------------------------------------------------------

def test_a_gear_that_slipped_out_or_a_hand_closed_on_nothing_is_not_valid():
    # the 9 escaped starts of the 500 (closing_trace, hold 99): ep 16, 123, 199, 497 and a held one
    grasp = [-43.74, -35.77, -16.53, -30.20, -17.0, -30.0, -15.0, -14.9]
    fingers = [20.4, 54.4, 20.4, 50.2, 66.4, 66.4, 66.4, 66.4]
    assert held_ok(grasp, fingers).tolist() == [False, False, False, False, True, True, True, False]
    assert MAX_HELD_MM == 30.0 and MIN_FINGERS_MM == 60.0 and MIN_HELD_MM == 15.0


def test_without_the_finger_distance_only_the_window_of_heights_is_checked():
    assert held_ok([-20.0, -3.0, -50.0]).tolist() == [True, False, False]
    assert "start_fingers_mm" not in start_report([-20.0])


def test_the_report_carries_the_finger_distance_it_judged():
    r = start_report([-17.0, -17.0], [66.0, 20.4])
    assert r["start_valid"].tolist() == [True, False] and r["start_fingers_mm"].dtype == np.float32
    assert r["start_fingers_mm"].tolist() == pytest.approx([66.0, 20.4], abs=1e-5)
