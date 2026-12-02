"""How often does the wrist camera show a wrong view after a reset, what is wrong with the camera prim, and does it last? (needs Isaac Lab + GPU)    TEMP-WRIST: investigation, to be deleted.

    WRIST_TAG=usd_rb2 sbatch --export=ALL jobs/job_isaac_tests.sh tests/test_isaac_wrist_camera.py --isaac-config configs/task/gear_mesh_forge.yaml --isaac-set wrist_check=0
    WRIST_TAG=usd_rb0 sbatch --export=ALL jobs/job_isaac_tests.sh tests/test_isaac_wrist_camera.py --isaac-config configs/task/gear_mesh_forge.yaml --isaac-set wrist_check=0 --isaac-set reset_rebuild=0
    WRIST_NUM_ENVS=1 WRIST_RESETS=100 WRIST_STEPS=12 WRIST_MOVE_STEPS=10 WRIST_MOVE_RAD=0.15 WRIST_TAG=...      # the defaults (1 env, like the teleop server)

Already measured (reports/wrist_camera_raw_rb2.json, raw_rb0.json, 100 resets of GearMesh each): without the PhysX rebuild (`reset_rebuild: 0`) 0 wrong views, with it (`2`) 10, in streaks
(rounds 16-18, 33-34, 67-68); every wrong round is wrong for all its steps; the camera prim pose Isaac Lab reads is the SAME 644.873 mm away from the physics in all of them; one more step,
renders, sim.forward() do not bring the view back; the wrist camera is created again at every rebuild (201 sensor prims after 100 resets x 2 passes, 1 without the rebuild).
Isaac Lab 2.3.2 reads the pose of a new camera view for the first time when the camera is created, inside sim.reset() (TiledCamera._create_buffers -> _update_poses), and the first Fabric read
of a view copies the USD pose of the prim into Fabric (XformPrimView._sync_fabric_from_usd_once).

What this run adds, per round, on ONE fresh server: after the reset, after STEPS real hold steps (the arm is held where the reset left it), and after MOVE_STEPS steps with joint 0 moved by
MOVE_RAD, the camera prim pose as Fabric holds it (what the renderer draws), as USD holds it, and the pose of its mount link from the physics (debug op `wrist_check`). Then, for each sample:
  - fab_vs_physics_mm / usd_vs_physics_mm: distance of the prim from where link + mounting offset put it. Fabric wrong and USD right = Fabric is not following (Isaac Lab / Fabric);
    both wrong = USD itself is stale.
  - fab_vs_spawn_pose_mm: distance from where the camera would be if it stayed where the robot spawned (link pose before the first reset + offset). ~0 in wrong rounds = frozen at the spawn pose.
  - fab_dist_from_origin_mm: distance of the prim from the world origin (the link's pose being ignored would put it near the offset only).
  - motion: after the arm moves, how much the camera pose IN THE LINK FRAME changed (rel_pos_change_mm, rel_rot_change_deg), against how much the hand moved (hand_moved_mm).
    ~0 change with a wrong offset = the camera follows the hand but with a wrong local pose; change ~ the hand's move = the camera stays where it is in the world.
Result: JSON in reports/wrist_camera_<tag>.json.
"""
import json
import os

import numpy as np
import pytest

pytestmark = pytest.mark.isaac

N = int(os.environ.get("WRIST_NUM_ENVS", "1"))
RESETS = int(os.environ.get("WRIST_RESETS", "100"))
STEPS = int(os.environ.get("WRIST_STEPS", "12"))
MOVE_STEPS = int(os.environ.get("WRIST_MOVE_STEPS", "10"))
MOVE_RAD = float(os.environ.get("WRIST_MOVE_RAD", "0.15"))
LIMIT = 30.0


def test_wrist_camera_after_resets(isaac_pool, reports_dir):
    srv = isaac_pool.get(N, fresh=True)
    rounds = []
    with srv.client() as env:
        for i in range(RESETS):
            env.reset(seed=i, round=i)
            info = env.debug("wrist_check")[0]
            hold = env.hold_actions()                              # the arm where the reset left it
            scores = [np.asarray(info["scores"], dtype=np.float64)]
            after_reset = _sample(info)
            for _ in range(STEPS):
                env.step(hold, auto_reset=False)
                info_end = env.debug("wrist_check")[0]
                scores.append(np.asarray(info_end["scores"], dtype=np.float64))
            scores = np.stack(scores)                                # (STEPS + 1, N): row 0 = right after the reset
            moved = np.array(hold, copy=True)
            moved[:, 0] += MOVE_RAD
            for _ in range(MOVE_STEPS):
                env.step(moved, auto_reset=False)
            info_move = env.debug("wrist_check")[0]
            rounds.append({"round": i, "after_reset_scores": scores[0].tolist(), "worst_after_steps": scores[1:].max(axis=0).tolist(),
                           "wrong_after_reset": bool((scores[0] > LIMIT).any()), "wrong_all_steps": bool((scores > LIMIT).all(axis=0).any()),
                           "wrong_at_the_end": bool((scores[-1] > LIMIT).any()), "render_products": info.get("render_products"),
                           "reset": after_reset, "end": _sample(info_end), "moved": _sample(info_move), "motion": _motion(info_end, info_move),
                           "view_sync_done": info.get("view_sync_done")})
            if rounds[-1]["wrong_after_reset"] or rounds[-1]["wrong_at_the_end"]:
                r = rounds[-1]
                print(f"  round {i:3d}: scores after reset {np.round(scores[0], 1).tolist()}, after the last step {np.round(scores[-1], 1).tolist()}; "
                      f"fabric vs physics {_r(r['end'].get('fab_vs_physics_mm'))} mm, usd vs physics {_r(r['end'].get('usd_vs_physics_mm'))} mm, "
                      f"vs spawn pose {_r(r['end'].get('fab_vs_spawn_pose_mm'))} mm; after the move: camera pose in the link frame changed {_r(r['motion'].get('rel_pos_change_mm'))} mm / "
                      f"{_r(r['motion'].get('rel_rot_change_deg'))} deg, hand moved {_r(r['motion'].get('hand_moved_mm'))} mm", flush=True)
        final = env.debug("wrist_check")[0]
    wrong = [r for r in rounds if r["wrong_after_reset"] or r["wrong_at_the_end"]]
    good = [r for r in rounds if r not in wrong]
    columns = {"reset.fab_vs_physics_mm": lambda r: r["reset"].get("fab_vs_physics_mm"), "end.fab_vs_physics_mm": lambda r: r["end"].get("fab_vs_physics_mm"),
               "end.usd_vs_physics_mm": lambda r: r["end"].get("usd_vs_physics_mm"), "end.fab_vs_usd_mm": lambda r: r["end"].get("fab_vs_usd_mm"),
               "end.fab_vs_spawn_pose_mm": lambda r: r["end"].get("fab_vs_spawn_pose_mm"), "end.fab_dist_from_origin_mm": lambda r: r["end"].get("fab_dist_from_origin_mm"),
               "motion.rel_pos_change_mm": lambda r: r["motion"].get("rel_pos_change_mm"), "motion.rel_rot_change_deg": lambda r: r["motion"].get("rel_rot_change_deg"),
               "motion.hand_moved_mm": lambda r: r["motion"].get("hand_moved_mm")}
    summary = {name: {"wrong_rounds": [_r(f(r)) for r in wrong], "good_rounds_min_max": _range([f(r) for r in good])} for name, f in columns.items()}
    result = {"num_envs": N, "rounds": RESETS, "steps_per_round": STEPS, "move_steps": MOVE_STEPS, "move_rad": MOVE_RAD,
              "rounds_wrong": len(wrong), "round_numbers_wrong": [r["round"] for r in wrong],
              "wrong_for_every_step": sum(r["wrong_all_steps"] for r in rounds), "wrong_after_reset_only_then_fine": sum(r["wrong_after_reset"] and not r["wrong_at_the_end"] for r in rounds),
              "fine_after_reset_then_wrong": sum((not r["wrong_after_reset"]) and r["wrong_at_the_end"] for r in rounds),
              "summary": summary, "render_products_first_and_last_round": [rounds[0]["render_products"], rounds[-1]["render_products"]],
              "checker_counts": final["counts"], "checker_retries": final["retries"], "wrist_sensor_prims": final["sensor_prims"], "wrist_annotators": final["annotators"],
              "rounds_detail": rounds}
    print(f"\nN={N}, {RESETS} rounds x {STEPS} hold steps + {MOVE_STEPS} steps with joint 0 moved by {MOVE_RAD} rad: wrong wrist view in {len(wrong)} rounds {result['round_numbers_wrong']}; "
          f"wrong at every step of its round: {result['wrong_for_every_step']}; wrong after the reset then fine: {result['wrong_after_reset_only_then_fine']}; "
          f"fine after the reset then wrong: {result['fine_after_reset_then_wrong']}", flush=True)
    for name, s in summary.items():
        print(f"  {name:28s} wrong rounds {s['wrong_rounds']}   good rounds (min, max) {s['good_rounds_min_max']}", flush=True)
    print(f"checker counters {final['counts']} (retries allowed {final['retries']}); wrist camera: {final['sensor_prims']} sensor prims, {final['annotators']} annotators", flush=True)
    (reports_dir / f"wrist_camera_{os.environ.get('WRIST_TAG', 'last')}.json").write_text(json.dumps(result, indent=2))
    if final["retries"] > 0:                       # with the check on, no round may end wrong (the server would have stopped)
        assert not [r for r in rounds if r["wrong_at_the_end"]], "a wrong wrist view reached the client although wrist_check is on"


# -- quaternions (w, x, y, z) -----------------------------------------------------------------------------------------------
def _conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def _rotate(q, v):
    return _mul(_mul(q, np.concatenate([[0.0], v])), _conj(q))[1:]


def _env0(info, key):
    v = info.get(key)
    return None if v is None else np.asarray(v, dtype=np.float64)[0]


def _poses(info):
    """(camera in Fabric, camera in USD, link, expected camera position, link before the first reset) of env 0; each None if missing."""
    return (_env0(info, "cam_fabric_pos"), _env0(info, "cam_fabric_quat"), _env0(info, "cam_usd_pos"), _env0(info, "cam_usd_quat"),
            _env0(info, "link_pos"), _env0(info, "link_quat"), _env0(info, "wrist_pos_expected"), _env0(info, "link_pos_init"), _env0(info, "link_quat_init"))


def _sample(info):
    """The camera prim of env 0 against the physics (mm, deg); plain floats / lists for JSON; the keys that cannot be computed are left out."""
    fab_p, fab_q, usd_p, usd_q, link_p, link_q, exp_p, link_p0, link_q0 = _poses(info)
    out = {"scores": [float(x) for x in np.asarray(info["scores"]).ravel()], "view_sync_done": info.get("view_sync_done")}
    if info.get("error"):
        out["error"] = info["error"]
    mm = lambda a, b: float(np.linalg.norm(a - b) * 1000.0)
    if fab_p is not None:
        out["fab_pos_m"] = fab_p.tolist()
        out["fab_dist_from_origin_mm"] = float(np.linalg.norm(fab_p) * 1000.0)
    if usd_p is not None:
        out["usd_pos_m"] = usd_p.tolist()
    if link_p is not None:
        out["link_pos_m"] = link_p.tolist()
    if exp_p is not None and fab_p is not None:
        out["fab_vs_physics_mm"] = mm(fab_p, exp_p)
    if exp_p is not None and usd_p is not None:
        out["usd_vs_physics_mm"] = mm(usd_p, exp_p)
    if fab_p is not None and usd_p is not None:
        out["fab_vs_usd_mm"] = mm(fab_p, usd_p)
    if fab_p is not None and link_p is not None and link_q is not None:
        out["fab_rel_pos_mm"] = (_rotate(_conj(link_q), fab_p - link_p) * 1000.0).tolist()           # the camera in the link frame
        if fab_q is not None:
            out["fab_rel_quat"] = _mul(_conj(link_q), fab_q).tolist()
    if exp_p is not None and link_p is not None and link_q is not None and link_p0 is not None and link_q0 is not None and fab_p is not None:
        offset = _rotate(_conj(link_q), exp_p - link_p)                                                  # the mounting offset, link frame
        out["fab_vs_spawn_pose_mm"] = mm(fab_p, link_p0 + _rotate(link_q0, offset))                      # where the camera is if it stayed where the robot spawned
    return out


def _motion(before, after):
    """How much the camera pose in the link frame changed between two samples, and how much the hand moved (env 0)."""
    a, b = _sample(before), _sample(after)
    out = {}
    if "fab_rel_pos_mm" in a and "fab_rel_pos_mm" in b:
        out["rel_pos_change_mm"] = float(np.linalg.norm(np.asarray(a["fab_rel_pos_mm"]) - np.asarray(b["fab_rel_pos_mm"])))
    if "fab_rel_quat" in a and "fab_rel_quat" in b:
        dq = _mul(_conj(np.asarray(a["fab_rel_quat"])), np.asarray(b["fab_rel_quat"]))
        out["rel_rot_change_deg"] = float(np.degrees(2.0 * np.arccos(np.clip(abs(dq[0]), 0.0, 1.0))))
    if "link_pos_m" in a and "link_pos_m" in b:
        out["hand_moved_mm"] = float(np.linalg.norm(np.asarray(a["link_pos_m"]) - np.asarray(b["link_pos_m"])) * 1000.0)
    return out


def _r(x):
    return None if x is None else round(float(x), 3)


def _range(values):
    values = [v for v in values if v is not None]
    return [round(min(values), 3), round(max(values), 3)] if values else None
