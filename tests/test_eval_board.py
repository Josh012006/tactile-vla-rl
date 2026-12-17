"""The whiteboard side of the evaluation: the share of the writing erased, read on the step each episode ends and recorded per episode, its mean in the summary of a checkpoint, and the
picture of the board (src/eval/board.py, `run_batch(whiteboard=..., boards=...)`). The simulator is the fake one; a thin wrapper gives it the two debug ops of the whiteboard server."""
import numpy as np
import pytest

from src.envs.client import VectorEnvClient
from src.eval import board
from src.eval import episodes as E
from test_client_server import servers  # noqa: F401  (the `servers` fixture)
from test_eval_episodes import FakePolicy, record

ROWS, COLS = 8, 12


class WhiteboardEnv:
    """The client of the fake simulator + the debug ops `erased_fraction` and `ink_image` of the whiteboard server. The share erased of every environment is 0.01 times the number of steps taken
    since the reset (so a record tells at which step it was read), the picture of environment e is a grid whose every cell is 10 * (e + 1) at the start and 200 - 10 * (e + 1) after the first step."""

    def __init__(self, env):
        self._env, self.steps = env, 0

    def __getattr__(self, name):                       # num_envs, spec, ...
        return getattr(self._env, name)

    def reset(self, **kw):
        self.steps = 0
        return self._env.reset(**kw)

    def step(self, actions, auto_reset=None):
        self.steps += 1
        return self._env.step(actions, auto_reset)

    def debug(self, kind, **kw):
        n = self._env.num_envs
        if kind == "erased_fraction":
            return [{"erased_fraction": np.full(n, 0.01 * self.steps), "normal_force": None}]
        if kind == "ink_image":
            level = (10 * (np.arange(n) + 1)) if self.steps == 0 else (200 - 10 * (np.arange(n) + 1))
            return [np.broadcast_to(level[:, None, None], (n, ROWS, COLS)).astype(np.uint8).copy()]
        raise AssertionError(f"unexpected debug op {kind}")


def play_board(server, tmp_path, boards=None, whiteboard=True, episodes=None):
    records = []
    with VectorEnvClient([server.endpoint]) as client:
        env = WhiteboardEnv(client)
        eps = episodes if episodes is not None else {e: (e, 100 + e) for e in range(env.num_envs)}
        info = E.run_batch(env, FakePolicy(), eps, master_seed=5, batch=0, replan=4, max_steps=20, on_episode=records.append, whiteboard=whiteboard, boards=boards)
    return records, info


def test_the_share_erased_is_read_on_the_step_each_episode_ends(servers, tmp_path):  # noqa: F811
    recs, _ = play_board(servers(num_envs=6, max_steps=20), tmp_path)
    assert len(recs) == 6 and len({r["steps"] for r in recs}) > 1                      # the episodes end at different steps: the reading must follow each of them
    for r in recs:
        assert r["erased_fraction"] == pytest.approx(0.01 * r["steps"]) and r["board"] is None


def test_without_the_whiteboard_flag_the_records_are_what_they_were(servers, tmp_path):  # noqa: F811
    recs, _ = play_board(servers(num_envs=4, max_steps=20), tmp_path, whiteboard=False)
    assert all("erased_fraction" not in r and "board" not in r for r in recs)


def test_the_board_of_the_chosen_episodes_is_drawn_start_and_end_side_by_side(servers, tmp_path):  # noqa: F811
    from PIL import Image
    boards = {1: tmp_path / "b" / "ep_0001.png", 3: tmp_path / "b" / "ep_0003.png"}
    recs, _ = play_board(servers(num_envs=5, max_steps=20), tmp_path, boards=boards)
    by_env = {r["env"]: r for r in recs}
    assert by_env[1]["board"] == "ep_0001.png" and by_env[3]["board"] == "ep_0003.png"
    assert all(by_env[e]["board"] is None for e in (0, 2, 4))
    assert sorted(p.name for p in (tmp_path / "b").iterdir()) == ["ep_0001.png", "ep_0003.png"]        # no temporary file left behind
    im = np.asarray(Image.open(tmp_path / "b" / "ep_0001.png"))
    panel = ROWS * board.SCALE + 2 * board.BORDER
    assert im.shape == (panel + board.BAR, 2 * (COLS * board.SCALE + 2 * board.BORDER) + board.GAP, 3)
    left, right = im[board.BORDER + 2, board.BORDER + 2, 0], im[board.BORDER + 2, -board.BORDER - 3, 0]
    assert (left, right) == (20, 180)                                                                   # environment 1: 10 * 2 at the start, 200 - 10 * 2 at the end


def test_a_board_is_not_drawn_when_the_flag_is_off_even_if_asked(servers, tmp_path):  # noqa: F811
    recs, _ = play_board(servers(num_envs=3, max_steps=20), tmp_path, boards={0: tmp_path / "x.png"}, whiteboard=False)
    assert not (tmp_path / "x.png").exists() and all("board" not in r for r in recs)


def test_the_picture_is_flipped_so_that_the_bottom_row_is_at_the_bottom_and_refuses_two_sizes():
    start = np.zeros((3, 4), np.uint8)
    start[0] = 255                                                                      # row 0 = the bottom of the board
    pic = board.board_picture(start, start)
    b = board.BORDER
    assert pic[b, b, 0] == 0 and pic[b + 3 * board.SCALE - 1, b, 0] == 255             # top of the picture dark, bottom light
    with pytest.raises(ValueError, match="differ"):
        board.board_picture(np.zeros((3, 4), np.uint8), np.zeros((4, 4), np.uint8))
    with pytest.raises(ValueError, match="rows, cols"):
        board.board_picture(np.zeros((2, 3, 4), np.uint8), np.zeros((2, 3, 4), np.uint8))


def test_the_summary_has_the_mean_share_erased_only_when_the_records_have_it():
    seeds = [100 + i for i in range(4)]
    plain = E.summarize("400", 400, {i: record(i) for i in range(4)}, seeds)
    assert not any(k.startswith("erased_fraction") for k in plain) and all("erased_fraction" not in e for e in plain["episodes"])
    shares = [0.0, 0.5, 0.9, 1.0]
    s = E.summarize("400", 400, {i: record(i, erased_fraction=shares[i]) for i in range(4)}, seeds)
    assert s["erased_fraction_mean"] == pytest.approx(0.6) and s["erased_fraction_median"] == pytest.approx(0.7) and s["erased_fraction_n"] == 4
    assert s["erased_fraction_se"] == pytest.approx(np.std(shares, ddof=1) / 2)
    assert [e["erased_fraction"] for e in s["episodes"]] == shares
    assert s["success_rate"] == plain["success_rate"] and s["eval_sha"] == plain["eval_sha"]           # nothing else moves


def test_the_curve_entries_carry_the_share_erased_when_the_results_have_it(tmp_path):
    from src.eval.curve import load_entries
    seeds = [100 + i for i in range(2)]
    for step, extra in ((0, {}), (400, {"erased_fraction": 0.5})):
        s = E.summarize(str(step), step, {i: record(i, **extra) for i in range(2)}, seeds)
        E.atomic_write_json(tmp_path / f"{step}.json", s)
    entries = load_entries(tmp_path)
    assert "erased_fraction_mean" not in entries[0] and entries[1]["erased_fraction_mean"] == pytest.approx(0.5)
