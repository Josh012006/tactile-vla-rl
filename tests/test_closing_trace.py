"""scripts/demos/closing_trace.py: the reading of a reset trace (synthetic traces: no simulator)."""
import numpy as np
import pytest

from scripts.demos.closing_trace import FINGERTIP, LEFT, RIGHT, analyze, axis_z, last_pass, per_env, summarize

NAMES = ["panda_hand", FINGERTIP, LEFT, RIGHT]


def make_trace(k=6, closing=8, before=5, rise=None):
    """Two passes. The last one: `before` records with the gear far away (z 0.3 m above the fingertip), then `closing` records with the gear in the hand at -17 mm below the fingertip; `rise[e]` is
    how many mm env e's gear has risen by the last record (linear). Fingers close from 40 mm to 25 mm apart. Quaternions x y z w."""
    rise = np.zeros(k) if rise is None else np.asarray(rise, dtype=float)
    phases = ["left by the previous episode", "pass 1: randomize_initial_state", "pass 1: close_gripper_in_place"]
    phases += ["pass 2: randomize_initial_state"] * (before + closing) + ["after the hold step that ends reset_lockstep"]
    t = len(phases)
    link = np.zeros((t, k, len(NAMES), 7))
    link[..., 3:7] = [0, 0, 0, 1]
    link[:, :, 1, 2] = 0.5                                                      # fingertip at z 0.5 m
    held = np.zeros((t, k, 7))
    held[..., 3:7] = [0, 0, 0, 1]
    fixed = held.copy()
    first = 3 + before
    for i in range(t):
        if i < first:
            held[i, :, 2] = 0.5 + 0.3                                          # far (not in hand)
        else:
            frac = min(1.0, (i - first) / max(closing - 1, 1))
            held[i, :, 2] = 0.5 - 0.017 + rise * 1e-3 * frac
        width = 0.040 - 0.015 * min(1.0, max(0.0, (i - first) / max(closing - 1, 1)))
        link[i, :, 2, 1], link[i, :, 3, 1] = -width / 2, width / 2
    return {"phases": phases, "body_names": NAMES, "link_pose": link, "held_pose": held, "fixed_pose": fixed}


def test_last_pass_is_the_last_pass_only():
    tr = make_trace()
    idx = last_pass(tr["phases"])
    assert idx[0] == 3 and all(tr["phases"][i].startswith("pass 2") for i in idx)


def test_the_closing_starts_after_the_write_of_the_gear_into_the_hand():
    a = analyze(make_trace(before=5, closing=8))
    assert a["first"] == 5 and a["grasp_mm"].shape == (8, 6)           # the record after the 5 with the gear far away; the record after the hold step is not of the pass
    assert a["grasp_mm"][0] == pytest.approx(np.full(6, -17.0))


def test_the_rise_of_each_gear_is_read_from_its_own_series():
    rise = [0, 0, 5, 0, 20, 0]
    a = analyze(make_trace(rise=rise))
    p = per_env(a["grasp_mm"])
    assert p["rise_mm"] == pytest.approx(rise, abs=1e-6)
    assert p["final_mm"] == pytest.approx(np.array(rise) - 17.0, abs=1e-6)
    assert p["invalid_final"].tolist() == [False, False, True, False, True, False]     # -17 + 5 = -12 mm and -17 + 20 = +3 mm are above -15
    assert p["cross_step"][4] >= 0 and p["cross_step"][0] == -1


def test_a_rise_of_1_9_mm_is_still_valid_5_is_not():
    p = per_env(analyze(make_trace(k=2, rise=[1.9, 5.0]))["grasp_mm"])
    assert p["invalid_final"].tolist() == [False, True]                          # -15.1 mm is valid, -12 mm is not


def test_the_fingers_are_measured_between_the_two_finger_bodies():
    a = analyze(make_trace())
    assert a["fingers_mm"][0, 0] == pytest.approx(40.0) and a["fingers_mm"][-1, 0] == pytest.approx(25.0)


def test_a_vertical_gear_is_not_tilted_and_a_turned_one_is():
    assert axis_z([0, 0, 0, 1]) == pytest.approx([0, 0, 1])
    tr = make_trace(k=2)
    s = np.sin(np.deg2rad(10) / 2)
    tr["held_pose"][5:, 1, 3:7] = [s, 0, 0, np.cos(np.deg2rad(10) / 2)]           # turned by 10 deg about x
    a = analyze(tr)
    assert a["tilt_deg"][-1].tolist() == pytest.approx([0.0, 10.0], abs=1e-6)


def test_the_summary_counts_and_the_placement_check():
    k = 6
    a = analyze(make_trace(k=k, rise=[0, 0, 0, 0, 20, 8]))
    s = summarize(a["grasp_mm"], a["fingers_mm"], "x")
    assert s["n"] == 6 and s["n_invalid_final"] == 2 and s["n_ever_above_limit"] == 2
    assert s["n_outside_placement_at_first_step"] == 0                            # all written at -17 mm, inside FORGE's -19.5 ... -16.5
    assert s["invalid"]["median_rise_mm"] == pytest.approx(14.0) and s["valid"]["median_rise_mm"] == 0.0
    assert s["invalid"]["median_finger_first_mm"] == pytest.approx(40.0)


def test_a_trace_without_a_write_into_the_hand_is_refused():
    tr = make_trace(before=0, closing=8)
    tr["held_pose"][:, :, 2] = 0.8                                                # never in the hand
    with pytest.raises(ValueError, match="cannot find where the gear is written"):
        analyze(tr)


def test_a_missing_body_is_refused():
    tr = make_trace()
    tr["body_names"] = ["panda_hand", FINGERTIP, LEFT, "other"]
    with pytest.raises(ValueError, match="no body"):
        analyze(tr)
