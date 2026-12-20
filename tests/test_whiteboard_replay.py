"""scripts/demos/replay_whiteboard_demos.py with a fake env: the record an evaluation would give (success, share erased), the board picture, the report, the tool of jobs/job_demos.sh."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.demos import replay_whiteboard_demos as R

ROOT = Path(__file__).resolve().parents[1]


class FakeEnv:
    """The five calls the replay makes. The board starts with 100 cells of ink; step t erases `per_step` of them; success from `threshold`."""

    def __init__(self, per_step=10, threshold=0.9, done_at=None):
        self.per_step, self.threshold, self.done_at = per_step, threshold, done_at
        self.erased, self.t = 0, 0

    def reset(self, seed):
        self.erased, self.t = 0, 0
        return self.observation()

    def observation(self):
        return {"observation/joint_position": np.zeros(7, np.float32) + 0.1}

    def step(self, action):
        self.t += 1
        self.erased = min(100, self.erased + self.per_step)

    def status(self):
        success = self.erased / 100.0 >= self.threshold
        done = self.erased >= 100 or (self.done_at is not None and self.t >= self.done_at)
        return SimpleNamespace(done=done, success=success, inserted=success, terminated=self.erased >= 100, truncated=False, t=self.t)

    def debug(self, kind):
        if kind == "ink_image":
            grid = np.full((8, 12), 255, np.uint8)
            grid.reshape(-1)[: 100 - self.erased] = 30
            return grid
        if kind == "eraser_state":
            return {"pos": np.array([0.55, 0.01]), "normal_force": np.float64(5.0), "erased_fraction": np.float64(self.erased / 100.0)}
        raise AssertionError(kind)


def _demo(path, steps, seed=7, recorded=0.8):
    np.savez(path, seed=seed, actions=np.zeros((steps, 8), np.float32), joint_position=np.full((steps, 7), 0.1, np.float32),
             erased_fraction=np.linspace(0.0, recorded, steps))


def test_replay_one_gives_success_the_share_erased_and_the_board_picture(tmp_path):
    _demo(tmp_path / "ep_0000_seed7.npz", steps=10, recorded=0.9)
    r = R.replay_one(FakeEnv(), tmp_path / "ep_0000_seed7.npz", None, tmp_path / "ep_0000_seed7_board.png")
    assert r["success"] and r["erased_fraction"] == pytest.approx(1.0) and r["steps"] == 10 and not r["ended_early"]
    assert r["first_success_step"] == 9 and r["recorded_erased_fraction"] == pytest.approx(0.9) and r["replayed_minus_recorded"] == pytest.approx(0.1)
    assert r["reset_joint_dev_rad"] == pytest.approx(0.0, abs=1e-6) and r["board"] == "ep_0000_seed7_board.png" and r["video"] is None
    from PIL import Image
    assert Image.open(tmp_path / "ep_0000_seed7_board.png").size[0] > 100


def test_a_demo_that_stops_short_is_a_failure_with_its_share_erased(tmp_path):
    _demo(tmp_path / "ep_0001_seed8.npz", steps=5)
    r = R.replay_one(FakeEnv(), tmp_path / "ep_0001_seed8.npz")
    assert not r["success"] and r["erased_fraction"] == pytest.approx(0.5) and r["first_success_step"] is None and r["board"] is None


def test_a_server_that_ends_the_episode_early_is_reported(tmp_path):
    _demo(tmp_path / "ep_0002_seed9.npz", steps=20)
    r = R.replay_one(FakeEnv(per_step=2, done_at=4), tmp_path / "ep_0002_seed9.npz")
    assert r["ended_early"] and r["steps"] == 4 and r["demo_steps"] == 20


def test_main_writes_the_report_and_the_pictures_in_the_out_dir(tmp_path, monkeypatch, capsys):
    for i in range(3):
        _demo(tmp_path / f"ep_{i:04d}_seed{i}.npz", steps=10)
    monkeypatch.setattr(R, "SingleEnv", lambda *a, **k: FakeEnv())
    R.main(["--demos-dir", str(tmp_path), "--limit", "2", "--out-dir", str(tmp_path / "videos"), "--no-video"])
    report = json.loads((tmp_path / "videos" / "replay_report.json").read_text())
    assert [d["file"] for d in report["demos"]] == ["ep_0000_seed0.npz", "ep_0001_seed1.npz"]
    assert report["summary"]["n_success"] == 2 and report["summary"]["erased_fraction_mean"] == pytest.approx(1.0)
    assert sorted(p.name for p in (tmp_path / "videos").glob("*_board.png")) == ["ep_0000_seed0_board.png", "ep_0001_seed1_board.png"]
    assert "success 2/2" in capsys.readouterr().out


def test_the_job_has_the_tool_with_the_whiteboard_server():
    text = (ROOT / "jobs" / "job_demos.sh").read_text()
    line = next(l for l in text.splitlines() if l.strip().startswith("replay_whiteboard)"))
    assert "MODULE=replay_whiteboard_demos" in line and "configs/task/whiteboard_wipe.yaml" in line
    assert re.search(r"success_hold_steps=1\b", line) and "num_envs=1" in line and "gripper_can_open=false" in line
