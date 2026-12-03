"""Are the camera images alive after the reset of one seed? (needs Isaac Lab + GPU)    TEMP-FROZEN: investigation, to be deleted.

    NutThread teleop, seed 1003: the numbers of the client move (xy, z, force) but both images stay still. Only that seed does it (it did before `camera_check`).
    This run resets each seed of FROZEN_SEEDS (round 0, so the start is the same as in the teleop), takes a few hold steps, then steps with joint 0 moving by
    FROZEN_MOVE_RAD per step, and after every step measures how much each image changed (mean absolute difference with the previous image, 0-255) and how
    much the arm moved. Images that do not change while the joints move = frozen.
        FROZEN_SEEDS=1002,1003,1004 sbatch --export=ALL jobs/job_isaac_tests.sh tests/test_isaac_frozen_images.py --isaac-config configs/task/nut_thread_forge.yaml
    Output: the table in logs/slurm/isaac_tests_<jobid>.out, the first and last images of each seed in reports/frozen_images_<seed>.png.
"""
import os

import numpy as np
import pytest

pytestmark = pytest.mark.isaac

SEEDS = [int(s) for s in os.environ.get("FROZEN_SEEDS", "1002,1003,1004").split(",") if s]
HOLD_STEPS = int(os.environ.get("FROZEN_HOLD_STEPS", "5"))
MOVE_STEPS = int(os.environ.get("FROZEN_MOVE_STEPS", "20"))
MOVE_RAD = float(os.environ.get("FROZEN_MOVE_RAD", "0.02"))

EXTERIOR = "observation/exterior_image_1_left"      # src/envs/protocol.py EXTERIOR_IMAGE
WRIST = "observation/wrist_image_left"              # src/envs/protocol.py WRIST_IMAGE
JOINTS = "observation/joint_position"               # src/envs/protocol.py JOINT_POSITION


def _images(obs):
    return np.asarray(obs[EXTERIOR][0], dtype=np.float32), np.asarray(obs[WRIST][0], dtype=np.float32)


def _save(path, frames):
    from PIL import Image
    Image.fromarray(np.concatenate([np.concatenate(f, axis=1) for f in frames], axis=0).astype(np.uint8)).save(path)


def test_images_follow_the_scene(isaac_pool, reports_dir):
    srv = isaac_pool.get(1, fresh=True)
    verdicts = {}
    with srv.client() as env:
        for seed in SEEDS:
            env.reset(seed=seed, round=0)
            hold = env.hold_actions()
            moved = np.array(hold, copy=True)
            obs = env.observe()
            first = _images(obs)
            prev, prev_q = first, np.asarray(obs[JOINTS][0], dtype=np.float64)
            rows = []
            for k in range(HOLD_STEPS + MOVE_STEPS):
                if k >= HOLD_STEPS:
                    moved[:, 0] += MOVE_RAD if (k - HOLD_STEPS) % 8 < 4 else -MOVE_RAD       # to and fro, stays near the start pose
                env.step(hold if k < HOLD_STEPS else moved, auto_reset=False)
                obs = env.observe()
                cur, q = _images(obs), np.asarray(obs[JOINTS][0], dtype=np.float64)
                rows.append((k, "hold" if k < HOLD_STEPS else "move", float(np.abs(cur[0] - prev[0]).mean()), float(np.abs(cur[1] - prev[1]).mean()),
                             float(np.abs(q - prev_q).max()), float(np.abs(cur[0] - first[0]).mean()), float(np.abs(cur[1] - first[1]).mean())))
                prev, prev_q = cur, q
            print(f"\nseed {seed}: change of each image against the previous step (mean abs, 0-255), against the first image, and the largest joint change (rad)", flush=True)
            print("  step phase  ext_prev wrist_prev  joint_rad  ext_first wrist_first", flush=True)
            for k, phase, e, w, dq, ef, wf in rows:
                print(f"  {k:4d} {phase:5s} {e:8.3f} {w:10.3f} {dq:10.4f} {ef:10.3f} {wf:11.3f}", flush=True)
            move = [r for r in rows if r[1] == "move"]
            moved_arm = max(r[4] for r in move) > 0.005
            ext_alive = max(r[2] for r in move) > 0.05
            wrist_alive = max(r[3] for r in move) > 0.05
            verdicts[seed] = (moved_arm, ext_alive, wrist_alive)
            _save(reports_dir / f"frozen_images_{seed}.png", [first, prev])
    print("\nVERDICT per seed (arm moved / exterior image changes / wrist image changes while the arm moves):", flush=True)
    for seed, (arm, ext, wrist) in verdicts.items():
        print(f"  seed {seed}: arm moved {arm}, exterior alive {ext}, wrist alive {wrist}" + ("   <-- FROZEN" if arm and not (ext and wrist) else ""), flush=True)
