"""`YawRock` of the scripted GearMesh demos (scripts/demos/collect_waypoint_demos.py): the schedule of the back and forth of the gear's yaw at a stall. Pure logic, no simulator."""
import numpy as np

from scripts.demos import collect_waypoint_demos as collect

YawRock = collect.YawRock


def run_legs(rock, n_legs, follow=True, start=0.0):
    """Drives `rock` with a gear that follows its target perfectly (1 deg per step); returns the targets of the first n_legs legs, signed."""
    yaw, targets = start, []
    while len(targets) < n_legs:
        targets.append(rock.dir * rock.amplitude())
        for _ in range(500):
            yaw += float(np.clip(rock.target - yaw, -1.0, 1.0)) if follow else 0.0
            if rock.update(yaw) is not None:
                break
    return targets


def test_default_schedule_goes_left_first_and_is_as_wide_on_both_sides():
    rock = YawRock(0.0, amplitudes=collect.ROCK_AMPLITUDES_DEG, max_ccw_deg=collect.ROCK_MAX_CCW_DEG, max_cw_deg=collect.ROCK_MAX_CW_DEG)
    legs = run_legs(rock, 8)
    assert legs == [1.5, -1.5, 9.0, -9.0, 18.0, -18.0, 27.0, -27.0]          # the neighbouring windows (9 deg apart) on both sides, counter-clockwise first
    assert rock.round_done and rock.legs_per_round == 8


def path(legs):                                                              # degrees the gear travels over these legs, starting from the anchor
    pos, total = 0.0, 0.0
    for t in legs:
        total, pos = total + abs(t - pos), t
    return total


def test_default_schedule_covers_27_deg_each_way_in_less_path_than_the_old_one_covered_13_5():
    new = run_legs(YawRock(0.0, amplitudes=collect.ROCK_AMPLITUDES_DEG, max_ccw_deg=27.0, max_cw_deg=27.0), 8)
    old = run_legs(YawRock(0.0, grow_deg=1.5, max_deg=13.5), 18)             # legacy: 1.5, -1.5, 3, -3 ... 13.5, -13.5
    assert path(new) < path(old) < 260                                       # 195 deg for +/-27 against 256 deg for +/-13.5


def test_legacy_schedule_is_unchanged():
    rock = YawRock(10.0, grow_deg=1.5, max_deg=6.0)
    assert run_legs(rock, 8) == [1.5, -1.5, 3.0, -3.0, 4.5, -4.5, 6.0, -6.0]
    assert rock.round_done and rock.legs_per_round == 8


def test_first_direction_clockwise():
    rock = YawRock(0.0, amplitudes=(2.0, 4.0), first_dir=-1.0)
    assert run_legs(rock, 4) == [-2.0, 2.0, -4.0, 4.0]


def test_caps_limit_each_side_and_never_shorten_a_leg():
    rock = YawRock(0.0, amplitudes=(5.0, 10.0, 20.0), max_ccw_deg=12.0, max_cw_deg=7.0)
    legs = run_legs(rock, 6)
    assert legs == [5.0, -5.0, 10.0, -7.0, 12.0, -7.0]
    for side in (1.0, -1.0):                                                 # on each side the next target is never nearer than the last
        on_side = [abs(t) for t in legs if t * side > 0]
        assert on_side == sorted(on_side)


def test_blocked_leg_turns_around_and_keeps_the_amplitude_growing():
    rock = YawRock(0.0, amplitudes=(3.0, 6.0))
    why = None
    for _ in range(30):                                                      # the gear does not move at all: blocked after the grace steps
        why = rock.update(0.0)
        if why:
            break
    assert why == "blocked" and rock.dir == -1.0 and rock.leg == 1
    assert rock.amplitude() == 3.0                                           # second leg of pass 1: -3
    assert rock.reach[1.0] == 0.0 and rock.reach[-1.0] == 0.0


def test_restart_runs_the_schedule_again_from_the_small_amplitudes():
    rock = YawRock(0.0, amplitudes=(1.0, 2.0))
    run_legs(rock, 4)
    assert rock.round_done
    rock.restart(0.5)
    assert rock.leg == 0 and not rock.round_done and rock.rounds == 1 and rock.dir * rock.amplitude() == 1.0


def test_close_adds_the_totals_of_the_rock():
    rock = YawRock(0.0, amplitudes=(2.0, 4.0))
    run_legs(rock, 4)
    stats, log = {"legs": 0, "blocked": 0, "reach_cw": 0.0, "reach_ccw": 0.0, "rounds": 0}, []
    rock.close(stats, log)
    assert stats["legs"] == 4 and stats["blocked"] == 0 and stats["rounds"] == 1
    assert stats["reach_ccw"] >= 4.0 - 0.2 and stats["reach_cw"] >= 4.0 - 0.2 and len(log) == 4


def test_free_gears_line_reads_height_yaw_and_place_in_the_base_frame():
    def quat(deg):
        a = np.deg2rad(deg) / 2
        return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])
    flank = {"small": {"pos": np.array([0.6, 0.0, 0.0664]), "quat": quat(32.63)}, "large": {"pos": np.array([0.5, 0.05, 0.0656]), "quat": quat(30.0)}}
    grasp = {"held_pos": np.array([0.5, 0.0, 0.2])}
    line = collect.free_gears_line(lambda kind: flank, 30.0, grasp)           # base yaw 30 deg
    assert "small z 66.40 yaw +2.63" in line and "large z 65.60 yaw +0.00" in line
    assert "small z 66.40 yaw +2.63 at (+86.6, -50.0)" in line                # (100, 0) mm in the world = (86.6, -50.0) in a base turned by 30 deg
    assert "free gears" in collect.free_gears_line(lambda kind: {}, 0.0)
    def broken(kind):
        raise RuntimeError("no op")
    assert "unreadable" in collect.free_gears_line(broken, 0.0)
