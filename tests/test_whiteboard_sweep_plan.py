import numpy as np

from src.envs.whiteboard.ink import InkBoard
from src.envs.whiteboard.sweep import plan_sweep

BOX = (-0.18, 0.18, -0.10, 0.10)


def covered(yaw):
    path, axis, pitch = plan_sweep(BOX, yaw)
    board = InkBoard(1, (0.60, 0.40), 0.005, BOX, 0.01, (4, 7), (0.03, 0.015), 0.0)
    board.ink[:] = False
    board.ink[0][(board.cell_x >= BOX[0]) & (board.cell_x <= BOX[1]) & (board.cell_y >= BOX[2]) & (board.cell_y <= BOX[3])] = True
    board.initial_cells[:] = int(board.ink[0].sum())
    for p in path:
        board.erase(p[None, :], np.array([yaw]), np.array([99.0]))
    return board.erased_fraction()[0], len(path), axis


def test_the_plan_covers_the_whole_box_for_any_pad_orientation():
    for deg in (0, 20, 39, 90, 141, 173, -141, -173):
        fraction, _, _ = covered(np.radians(deg))
        assert fraction > 0.99, (deg, fraction)


def test_the_rows_run_across_the_wide_side_of_the_pad():
    assert plan_sweep(BOX, np.radians(0))[1] == "y"        # long side along x: rows along y wipe 6 cm wide
    assert plan_sweep(BOX, np.radians(90))[1] == "x"


def test_the_plan_is_not_longer_than_the_other_direction():
    for deg in (0, 45, 90, 141, 173):
        _, n, _ = covered(np.radians(deg))
        assert n < 520, (deg, n)
