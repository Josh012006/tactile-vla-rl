"""How often does the wrist camera show a wrong view after a reset, and does it last? (needs Isaac Lab + GPU)

    sbatch jobs/job_isaac_tests.sh tests/test_isaac_wrist_camera.py --isaac-config configs/task/gear_mesh_forge.yaml --isaac-set wrist_check=0                    # the raw rate (default setup)
    sbatch jobs/job_isaac_tests.sh tests/test_isaac_wrist_camera.py --isaac-config configs/task/gear_mesh_forge.yaml --isaac-set wrist_check=0 --isaac-set reset_rebuild=0   # without the PhysX rebuild
    sbatch jobs/job_isaac_tests.sh tests/test_isaac_wrist_camera.py --isaac-config configs/task/gear_mesh_forge.yaml --isaac-set wrist_check=3                    # with the check and the redone resets
    WRIST_NUM_ENVS=1 WRIST_RESETS=60 WRIST_STEPS=12 WRIST_TAG=rb2 ...                                                                                          # the defaults (1 env, like the teleop server)

Why: a whole episode with a wrong wrist view (no fingers; a dark slab with a white cross, turning with the hand) was seen in the gear_mesh pilot videos (seed 101, 300 frames, pilot 2;
the same seed was fine in pilot 1) and in the teleop client on nut_thread and gear_mesh, never on PegInsert before `reset_rebuild` existed (docs/envs/isaaclab_env.md N7).
What this measures, on ONE fresh server, WRIST_RESETS rounds: reset(seed=i, round=i), then WRIST_STEPS hold steps; after the reset and after every step the wrist image is scored against the
reference view of the hand (src/envs/wrist_check.py, wrong above 30) and the camera pose Isaac Lab reads from the camera prim is compared with the pose the physics gives it (link + offset).
Reported (JSON in reports/wrist_camera_<tag>.json): how many rounds were wrong right after the reset, whether a wrong round stayed wrong for all its steps (a whole episode) or came back
to normal (a delay), the round numbers (is it the first rounds, or later?), the pose error in wrong and in good rounds (does the camera prim's pose show it?), and the checker's counters.
Compare the three runs above: the raw rate with and without the rebuild tells whether the rebuild is the cause; the third shows whether redoing the reset removes it.
"""
import json
import os

import numpy as np
import pytest

pytestmark = pytest.mark.isaac

N = int(os.environ.get("WRIST_NUM_ENVS", "1"))
RESETS = int(os.environ.get("WRIST_RESETS", "60"))
STEPS = int(os.environ.get("WRIST_STEPS", "12"))
LIMIT = 30.0


def test_wrist_camera_after_resets(isaac_pool, reports_dir):
    srv = isaac_pool.get(N, fresh=True)
    rounds = []
    with srv.client() as env:
        action = env.hold_actions()
        for i in range(RESETS):
            env.reset(seed=i, round=i)
            info = env.debug("wrist_check")[0]
            scores = [np.asarray(info["scores"], dtype=np.float64)]
            err = _pose_error_mm(info)
            recovered = None
            if (scores[0] > LIMIT).any():                       # TEMP-WRIST: what brings the right view back, tried in this order, stops at the first that works
                recovered = _try_recoveries(env, action)
            for _ in range(STEPS):
                env.step(action, auto_reset=False)
                scores.append(np.asarray(env.debug("wrist_check")[0]["scores"], dtype=np.float64))
            scores = np.stack(scores)                                # (STEPS + 1, N): row 0 = right after the reset
            rounds.append({"round": i, "after_reset": scores[0].tolist(), "worst_after_steps": scores[1:].max(axis=0).tolist(),
                           "wrong_after_reset": bool((scores[0] > LIMIT).any()), "wrong_all_steps": bool((scores > LIMIT).all(axis=0).any()),
                           "wrong_at_the_end": bool((scores[-1] > LIMIT).any()), "pose_error_mm": err, "first_recovery_that_worked": recovered,
                           "render_products": info.get("render_products")})
            if rounds[-1]["wrong_after_reset"] or rounds[-1]["wrong_at_the_end"]:
                print(f"  round {i:3d}: scores after reset {np.round(scores[0], 1).tolist()}, after the last step {np.round(scores[-1], 1).tolist()}, pose error {err}", flush=True)
        final = env.debug("wrist_check")[0]
    wrong = [r for r in rounds if r["wrong_after_reset"] or r["wrong_at_the_end"]]
    pose_wrong = [r["pose_error_mm"] for r in wrong if r["pose_error_mm"] is not None]
    pose_good = [r["pose_error_mm"] for r in rounds if r not in wrong and r["pose_error_mm"] is not None]
    result = {"num_envs": N, "rounds": RESETS, "steps_per_round": STEPS, "rounds_wrong": len(wrong), "round_numbers_wrong": [r["round"] for r in wrong],
              "wrong_for_every_step": sum(r["wrong_all_steps"] for r in rounds), "wrong_after_reset_only_then_fine": sum(r["wrong_after_reset"] and not r["wrong_at_the_end"] for r in rounds),
              "fine_after_reset_then_wrong": sum((not r["wrong_after_reset"]) and r["wrong_at_the_end"] for r in rounds),
              "pose_error_mm_wrong_rounds": pose_wrong, "pose_error_mm_good_rounds_max": max(pose_good) if pose_good else None,
              "recoveries_that_worked": _count([r["first_recovery_that_worked"] for r in wrong]), "render_products_first_and_last_round": [rounds[0]["render_products"], rounds[-1]["render_products"]],
              "checker_counts": final["counts"], "checker_retries": final["retries"], "wrist_sensor_prims": final["sensor_prims"], "wrist_annotators": final["annotators"],
              "rounds_detail": rounds}
    print(f"\nN={N}, {RESETS} rounds x {STEPS} steps: wrong wrist view in {len(wrong)} rounds {result['round_numbers_wrong']}; "
          f"wrong at every step of its round: {result['wrong_for_every_step']}; wrong after the reset then fine: {result['wrong_after_reset_only_then_fine']}; "
          f"fine after the reset then wrong: {result['fine_after_reset_then_wrong']}\n"
          f"camera prim pose error vs physics (mm): wrong rounds {np.round(pose_wrong, 1).tolist()}, good rounds max {result['pose_error_mm_good_rounds_max']}\n"
          f"checker counters {final['counts']} (retries allowed {final['retries']}); wrist camera: {final['sensor_prims']} sensor prims, {final['annotators']} annotators", flush=True)
    (reports_dir / f"wrist_camera_{os.environ.get('WRIST_TAG', 'last')}.json").write_text(json.dumps(result, indent=2))
    if final["retries"] > 0:                       # with the check on, no round may end wrong (the server would have stopped)
        assert not [r for r in rounds if r["wrong_at_the_end"]], "a wrong wrist view reached the client although wrist_check is on"


def _count(items):
    return {str(k): items.count(k) for k in set(items)}


def _try_recoveries(env, action):
    """TEMP-WRIST: after a wrong view right after a reset, tries (1) one more hold step, (2) 3 renders, (3) sim.forward() + 3 renders; returns the name of the first that brings the
    score under the limit, else None. WARNING: it changes the state of the round after the reset (one step), so a round that needed a step has one step more than the others."""
    env.step(action, auto_reset=False)
    if (np.asarray(env.debug("wrist_check")[0]["scores"]) <= LIMIT).all():
        return "one_more_step"
    for mode in ("render", "forward_render"):
        if (np.asarray(env.debug("wrist_recover", mode=mode, n=3)[0]["scores"]) <= LIMIT).all():
            return mode
    return None


def _pose_error_mm(info):
    """Distance (mm) between the camera position Isaac Lab reads from the prim and the one the physics gives, worst env; None if the link was not found."""
    expected = info.get("wrist_pos_expected")
    if expected is None:
        return None
    return float(np.linalg.norm(np.asarray(info["wrist_pos_w"], dtype=np.float64) - np.asarray(expected, dtype=np.float64), axis=-1).max() * 1000.0)
