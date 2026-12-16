"""The writing and its erasure (src/envs/whiteboard): numpy only, no Isaac Sim."""
import numpy as np
import pytest

from src.envs.whiteboard.ink import InkBoard
from src.envs.whiteboard.sweep import boustrophedon, densify, row_pitch

PRESS = 10.0     # N, above the default minimum


def board(n=2, **kw):
    b = InkBoard(n, **kw)
    b.reset(seed=7)
    return b


def on_ink(b, env=0):
    """The centre of an ink cell of the environment (so that a press there certainly erases something), (2,)."""
    i = np.flatnonzero(b.ink[env].ravel())[0]
    return np.array([b.cell_x.ravel()[i], b.cell_y.ravel()[i]])


def run_path(b, path, force=PRESS, yaw=0.0):
    """Press along `path` (T, 2) in every environment."""
    fractions = []
    for p in path:
        b.erase(np.tile(p, (b.n, 1)), np.full(b.n, yaw), np.full(b.n, force))
        fractions.append(b.erased_fraction().copy())
    return np.asarray(fractions)


def test_the_same_seed_gives_the_same_writing_and_other_seeds_other_writings():
    a, b, c = InkBoard(3), InkBoard(3), InkBoard(3)
    a.reset(5), b.reset(5), c.reset(6)
    assert (a.ink == b.ink).all() and (a.initial_cells == b.initial_cells).all()
    assert not (a.ink == c.ink).all()
    assert not (a.ink[0] == a.ink[1]).all()            # two environments of one round do not write the same thing


def test_the_writing_stays_inside_its_box_and_has_cells():
    b = board(4)
    x0, x1, y0, y1 = b.writing_box
    half = b.pen_width_m / 2 + b.cell_m
    assert (b.initial_cells > 0).all() and (b.erased_fraction() == 0).all()
    for i in range(b.n):
        xs, ys = b.cell_x[b.ink[i]], b.cell_y[b.ink[i]]
        assert xs.min() >= x0 - half and xs.max() <= x1 + half and ys.min() >= y0 - half and ys.max() <= y1 + half


def test_a_writing_box_outside_the_board_is_refused():
    with pytest.raises(ValueError):
        InkBoard(1, writing_box=(-0.5, 0.5, -0.1, 0.1))


def test_below_the_minimum_force_nothing_is_erased():
    b = board()
    run_path(b, densify(boustrophedon(b.writing_box, 0.02), 0.01), force=b.min_force - 0.1)
    assert (b.erased_fraction() == 0).all()


def test_one_press_erases_only_under_the_footprint():
    b = board(1)
    before = b.ink.copy()
    centre = on_ink(b)
    b.erase(centre[None], np.zeros(1), np.full(1, PRESS))
    hx, hy = b.eraser_half_size
    removed = before & ~b.ink
    assert removed.any()
    assert (np.abs(b.cell_x[removed[0]] - centre[0]) <= hx + 1e-9).all() and (np.abs(b.cell_y[removed[0]] - centre[1]) <= hy + 1e-9).all()
    outside = (np.abs(b.cell_x - centre[0]) > hx) | (np.abs(b.cell_y - centre[1]) > hy)
    assert (b.ink[0][outside] == before[0][outside]).all()


def test_the_footprint_turns_with_the_yaw():
    b = board(1)
    before = b.ink.copy()
    centre = on_ink(b)
    b.erase(centre[None], np.full(1, np.pi / 2), np.full(1, PRESS))
    hx, hy = b.eraser_half_size
    removed = before & ~b.ink
    assert removed.any()
    assert (np.abs(b.cell_x[removed[0]] - centre[0]) <= hy + 1e-9).all() and (np.abs(b.cell_y[removed[0]] - centre[1]) <= hx + 1e-9).all()    # swapped: the long side is now along y


def test_the_scripted_sweep_clears_the_writing_and_the_fraction_never_decreases():
    b = board(3)
    path = densify(boustrophedon(b.writing_box, row_pitch(b.eraser_half_size[1]), margin=b.pen_width_m), 0.02)
    fractions = run_path(b, path)
    assert (np.diff(fractions, axis=0) >= -1e-12).all()
    assert (fractions[-1] >= 0.999).all()
    assert b.success(0.95).all() and not b.success(1.01).any()


def test_rows_too_far_apart_leave_gaps():
    b = board(1)
    far = 6.0 * b.eraser_half_size[1]
    run_path(b, densify(boustrophedon(b.writing_box, far), 0.02))
    assert b.erased_fraction()[0] < 0.9


def test_a_fast_move_erases_the_whole_band_it_crosses():
    b = board(1)
    b.erase(np.array([[-0.25, 0.0]]), np.zeros(1), np.full(1, PRESS))
    b.erase(np.array([[0.25, 0.0]]), np.zeros(1), np.full(1, PRESS))          # 0.5 m in ONE control step
    hx, hy = b.eraser_half_size
    band = (np.abs(b.cell_x) <= 0.25 + hx - 2 * b.cell_m) & (np.abs(b.cell_y) <= hy - b.cell_m)
    assert not b.ink[0][band].any()


def test_a_contact_after_a_lift_does_not_sweep_from_the_old_place():
    b = board(1)
    b.erase(np.array([[-0.25, 0.0]]), np.zeros(1), np.full(1, PRESS))
    b.erase(np.array([[0.0, 0.0]]), np.zeros(1), np.zeros(1))                   # lifted
    before = b.ink.copy()
    b.erase(np.array([[0.25, 0.0]]), np.zeros(1), np.full(1, PRESS))            # lands far away: no band between
    middle = np.abs(b.cell_x) < 0.1
    assert (b.ink[0][middle] == before[0][middle]).all()


def test_an_environment_held_after_its_episode_does_not_erase():
    b = board(2)
    pos, yaw, force = np.stack([on_ink(b, 0), on_ink(b, 1)]), np.zeros(2), np.full(2, PRESS)
    b.erase(pos, yaw, force, acting=np.array([True, False]))
    frac = b.erased_fraction()
    assert frac[0] > 0 and frac[1] == 0


def test_a_reset_of_some_environments_leaves_the_others():
    b = board(3)
    run_path(b, densify(boustrophedon(b.writing_box, 0.02), 0.02))
    keep = b.ink[0].copy()
    b.reset(seed=9, env_ids=np.array([1, 2]))
    assert (b.ink[0] == keep).all() and b.erased_fraction()[0] > 0.9
    assert (b.erased_fraction()[1:] == 0).all()


def test_the_image_has_ink_where_the_writing_is():
    b = board(1)
    img = b.image()
    assert img.dtype == np.uint8 and (img[0][b.ink[0]] == 30).all() and (img[0][~b.ink[0]] == 255).all()
