"""scripts/demos/closing_compare.py: the comparison of the series with and without reset_grasp_hold (synthetic series)."""
import numpy as np
import pytest

from scripts.demos.closing_compare import compare, load, main, render


def series(finals, peaks=None, s=10, tilt=1.0):
    """(s, E) grasp series: linear from -18 to the final grasp, with a peak (the highest value over the closing) when given."""
    finals = np.asarray(finals, dtype=float)
    g = -18.0 + (finals + 18.0)[None, :] * np.linspace(0.0, 1.0, s)[:, None]
    if peaks is not None:
        g[s // 2] = np.maximum(g[s // 2], np.asarray(peaks, dtype=float))
    return {"grasp_mm": g, "fingers_mm": np.full_like(g, 66.4), "tilt_deg": np.full_like(g, tilt)}


def test_the_hold_acts_only_on_the_starts_that_rose_above_the_ceiling():
    base = series([-17.5, -17.0, -13.0, -9.0, -15.8])                      # 2 and 3 end invalid; 4 rose above -16.5 but ends valid
    hold = series([-17.5, -17.0, -16.5, -16.5, -16.5])
    # starts 0 and 1 never go above -16.5 in the base: identical
    r = compare(base, hold)
    assert r["n"] == 5
    assert r["invalid_final"] == {"without_hold": 2, "with_hold": 0}
    assert r["never_above_ceiling_without_hold"]["n"] == 2 and r["never_above_ceiling_without_hold"]["ending_identically"] == 2
    assert r["above_ceiling_without_hold"]["n"] == 3 and r["above_ceiling_without_hold"]["of_them_valid_without_hold"] == 1
    assert r["above_ceiling_without_hold"]["change_of_final_mm_with_hold"]["min"] == pytest.approx(-7.5)
    assert r["above_ceiling_without_hold"]["change_of_final_mm_valid_without_hold"]["median"] == pytest.approx(-0.7)
    assert r["above_ceiling_without_hold"]["ending_higher_with_hold"] == 0
    assert r["ending_at_the_ceiling_with_hold"] == 3


def test_a_start_the_hold_should_not_touch_but_changed_is_reported():
    base = series([-17.5, -17.0])
    hold = series([-17.5, -16.2])
    r = compare(base, hold)
    assert r["never_above_ceiling_without_hold"]["ending_identically"] == 1
    assert r["never_above_ceiling_without_hold"]["largest_difference_mm"] == pytest.approx(0.8)


def test_a_gear_that_ends_higher_with_the_hold_is_counted():
    base = series([-13.0])
    hold = series([-12.0])
    assert compare(base, hold)["above_ceiling_without_hold"]["ending_higher_with_hold"] == 1


def test_slipped_gears_and_tilt():
    base = series([-17.0, -40.0]); hold = series([-17.0, -41.0], tilt=1.0)
    base["tilt_deg"][3, 0] = 7.0                                            # one start tilts by 7 deg without the hold
    r = compare(base, hold)
    assert r["slipped_below_30_mm"] == {"without_hold": 1, "with_hold": 1}
    assert r["tilt_deg"]["starts_with_tilt_over_5_deg"] == {"without_hold": 1, "with_hold": 0}


def test_the_reset_report_is_compared_when_it_is_there():
    base, hold = series([-13.0, -17.0]), series([-16.5, -17.0])
    base["start_grasp_mm"], hold["start_grasp_mm"] = np.array([-12.0, -17.0]), np.array([-16.0, -17.0])
    q = compare(base, hold)["reset_report"]
    assert q["invalid_without_hold"] == 1 and q["invalid_with_hold"] == 0 and q["starts_changed"] == 1
    assert q["largest_report_minus_closing_end_mm"]["without_hold"] == pytest.approx(1.0)


def test_different_numbers_of_starts_are_refused():
    with pytest.raises(ValueError, match="not of the same starts"):
        compare(series([-17.0, -17.0]), series([-17.0]))


def test_command_line_on_an_npz(tmp_path, capsys):
    b, h = series([-17.5, -13.0, -9.0]), series([-17.5, -16.5, -16.5])
    np.savez(tmp_path / "t.npz", grasp_mm_hold0=b["grasp_mm"], fingers_mm_hold0=b["fingers_mm"], tilt_deg_hold0=b["tilt_deg"],
             grasp_mm_hold99=h["grasp_mm"], fingers_mm_hold99=h["fingers_mm"], tilt_deg_hold99=h["tilt_deg"])
    assert main(["--npz", str(tmp_path / "t.npz"), "--out", str(tmp_path / "o.json")]) == 0
    out = capsys.readouterr().out
    assert "invalid at the end of the closing: 2 without the hold, 0 with it" in out and (tmp_path / "o.json").exists()
    with pytest.raises(SystemExit, match="no series for reset_grasp_hold 7"):
        main(["--npz", str(tmp_path / "t.npz"), "--hold", "7"])
    assert render(compare(b, h))


def test_load_reads_the_report_only_when_present(tmp_path):
    g = series([-17.0])
    np.savez(tmp_path / "a.npz", grasp_mm_hold0=g["grasp_mm"], fingers_mm_hold0=g["fingers_mm"], tilt_deg_hold0=g["tilt_deg"], start_grasp_mm_hold0=np.array([-17.0]))
    z = np.load(tmp_path / "a.npz")
    assert "start_grasp_mm" in load(z, 0)
