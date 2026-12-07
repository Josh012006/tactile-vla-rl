"""scripts/demos/closing_trace.py: the reading of a reset trace (synthetic traces: no simulator)."""
import numpy as np
import pytest

from scripts.demos.closing_trace import FINGERTIP, LEFT, RIGHT, analyze, axis_z, escapes, last_pass, per_env, summarize, to_frame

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


# -- the lateral displacement and the escapes ------------------------------------------------------------------------------------------------------

def test_a_vector_is_written_in_the_frame_of_a_turned_body():
    s = np.sin(np.deg2rad(90) / 2)
    q = [0, 0, s, np.cos(np.deg2rad(90) / 2)]                                     # the body is turned by 90 deg about z: its x is the world's y
    assert to_frame(q, [0, 1, 0]) == pytest.approx([1, 0, 0], abs=1e-12)          # the world's y is the body's x
    assert to_frame(q, [1, 0, 0]) == pytest.approx([0, -1, 0], abs=1e-12)
    assert to_frame([0, 0, 0, 1], [1, 2, 3]) == pytest.approx([1, 2, 3])


def test_the_gear_and_the_fingers_are_read_in_the_fingertips_frame():
    tr = make_trace(k=2)
    tr["held_pose"][5:, 1, 0] = 0.004                                            # env 1: the gear sits 4 mm to the side (world x) of the fingertip
    a = analyze(tr)
    assert a["rel_mm"].shape == (8, 2, 3) and a["finger_y_mm"].shape == (8, 2, 2)
    assert a["rel_mm"][:, 1, 0] == pytest.approx(np.full(8, 4.0)) and a["rel_mm"][:, 0, 0] == pytest.approx(np.zeros(8))
    assert a["rel_mm"][0, 0, 2] == pytest.approx(-17.0)
    assert a["finger_y_mm"][0, 0] == pytest.approx([-20.0, 20.0]) and a["finger_y_mm"][-1, 0] == pytest.approx([-12.5, 12.5])      # 40 -> 25 mm apart, each side moves half
    tr["link_pose"][:, :, 1, 3:7] = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]                                              # the fingertip turned by 90 deg about z
    b = analyze(tr)
    assert b["rel_mm"][0, 1, :2] == pytest.approx([0.0, -4.0], abs=1e-9)         # the world's x is now the fingertip's -y


def test_the_escaped_starts_are_the_low_ones_and_the_ones_closed_on_nothing():
    s, e = 6, 5
    grasp = np.full((s, e), -17.0)
    fing = np.full((s, e), 65.0)
    rel = np.zeros((s, e, 3))
    fy = np.zeros((s, e, 2))
    grasp[3:, 1] = -45.0                                                          # env 1: slipped down from record 3 on
    fing[-1, 2] = 20.4                                                            # env 2: the fingers met without the gear (grasp fine)
    rel[:, 1, 0] = np.linspace(0, 6, s)                                           # env 1: pushed out sideways by 6 mm
    rel[:, 0, 1] = 1.0                                                            # env 0: off-centre by 1 mm all along, but held
    out = escapes(grasp, fing, rel, fy)
    assert out["n_escaped"] == 2 and [r["col"] for r in out["rows"]] == [1, 2]
    r1, r2 = out["rows"]
    assert r1["below_at"] == 3 and r1["lat_first"] == 0.0 and r1["lat_max"] == pytest.approx(6.0) and r1["lat_at_below"] == pytest.approx(3.6)
    assert r2["below_at"] == -1 and np.isnan(r2["lat_at_below"])
    assert out["escaped"]["n"] == 2 and out["others"]["n"] == 3 and out["others"]["lat_max_max"] == pytest.approx(1.0)
    assert out["n_fingers_final_below_60"] == 1


def test_no_escape_at_all_is_a_result_not_an_error():
    s, e = 4, 3
    out = escapes(np.full((s, e), -17.0), np.full((s, e), 65.0), np.zeros((s, e, 3)), np.zeros((s, e, 2)))
    assert out["n_escaped"] == 0 and out["escaped"] == {"n": 0} and out["rows"] == []
