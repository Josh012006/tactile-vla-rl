"""Which repair puts the wrist camera back where the physics says it is, and does it hold? (needs Isaac Lab + GPU)    TEMP-WRIST: investigation, to be deleted.

    Validation of the server setting `camera_check` (YAML default 1: pose of every camera against the physics after each reset, set again when off; the log says CAMERA CHECK when it did):
        WRIST_STRATEGIES=none WRIST_TAG=fixed sbatch --export=ALL jobs/job_isaac_tests.sh tests/test_isaac_wrist_camera.py --isaac-config configs/task/gear_mesh_forge.yaml
        ... --isaac-set camera_check=0 WRIST_TAG=raw      the same without the check: the raw rate of each camera (camera_error_mm per round, exterior image against the median image)
    With the check on, every camera it sets again is listed with its image before and after (scores in the log, pictures `reports/camera_images_<tag>_wrist.png` and `_exterior.png`).

    WRIST_TAG=repair sbatch --export=ALL jobs/job_isaac_tests.sh tests/test_isaac_wrist_camera.py --isaac-config configs/task/gear_mesh_forge.yaml --isaac-set camera_check=1
    WRIST_NUM_ENVS=1 WRIST_RESETS=200 WRIST_STEPS=12 WRIST_MOVE_STEPS=10 WRIST_MOVE_RAD=0.15 WRIST_STRATEGIES=set_world,fabric_local_from_usd,usd_local_rewrite WRIST_TAG=...   # the defaults
    WRIST_STRATEGIES=none ...                                                                                                                                         # no repair: the raw rate again

Measured so far (reports/wrist_camera_raw_rb2.json, raw_rb0.json, usd_rb2.json; 100 resets of GearMesh each): without the PhysX rebuild (`reset_rebuild: 0`) 0 wrong wrist views, with it 10 and 7.
In the wrong rounds the camera prim keeps a wrong pose for the whole episode. Mostly (6 of 7) it still follows its link, with the same wrong LOCAL pose every time (471.77, -0.02, -359.78 mm,
90 degrees about Y, against the mounting offset (-0.72, 29.44, 78.04) mm); once it did not follow at all. The USD pose of the prim is stale (the robot's spawn pose) in ALL rounds, good ones too,
so the staleness is the background, not what tells a wrong round from a good one (docs/envs/isaaclab_env.md N7).

What this run does, on ONE fresh server, WRIST_RESETS rounds of: reset(seed=i), the camera prim against the physics; if the camera is more than POSE_LIMIT_MM off (the physics, not the image),
ONE repair strategy from WRIST_STRATEGIES (debug op `wrist_repair`; the wrong rounds take them in turn, so each is tried on different wrong rounds, none after another); then STEPS hold steps,
then MOVE_STEPS steps with joint 0 moved by MOVE_RAD. After each: the camera prim and the image score. A repair holds when the camera is where the physics says it is after the hold steps
AND after the move (so it follows its link again, it was not only put there once). The strategy to keep is the one that holds in every round it was tried.
Result: JSON in reports/wrist_camera_<tag>.json; a table per strategy at the end of the log.
"""
import json
import os

import numpy as np
import pytest

pytestmark = pytest.mark.isaac

N = int(os.environ.get("WRIST_NUM_ENVS", "1"))
RESETS = int(os.environ.get("WRIST_RESETS", "200"))
STEPS = int(os.environ.get("WRIST_STEPS", "12"))
MOVE_STEPS = int(os.environ.get("WRIST_MOVE_STEPS", "10"))
MOVE_RAD = float(os.environ.get("WRIST_MOVE_RAD", "0.15"))
STRATEGIES = [s for s in os.environ.get("WRIST_STRATEGIES", "set_world,fabric_local_from_usd,usd_local_rewrite").split(",") if s and s != "none"]
POSE_LIMIT_MM = 5.0          # good rounds measure 0.074 mm, wrong ones 435 mm and more


def test_wrist_camera_repairs(isaac_pool, reports_dir):
    srv = isaac_pool.get(N, fresh=True)
    rounds, cases, wrong_seen = [], [], 0
    with srv.client() as env:
        for i in range(RESETS):
            env.reset(seed=i, round=i)
            info = env.debug("camera_check")[0]
            obs = env.observe()
            ext_reset = _small(obs[EXTERIOR][0])
            for cam in (info.get("last_repair") or {}).get("cameras", []):          # the check set this camera's pose again: the image before and after
                rep = info["last_repair"]
                cases.append({"round": i, "camera": cam, "error_before_mm": float(rep["error_mm"][cam]), "error_after_mm": float(rep["error_after_mm"][cam]),
                              "before": np.asarray(rep["images"][cam])[0], "after": np.asarray(obs[EXTERIOR if cam == "exterior" else WRIST][0])})
            hold = env.hold_actions()                              # the arm where the reset left it
            after_reset = _sample(info)
            bad = (after_reset.get("fab_vs_physics_mm") or 0.0) > POSE_LIMIT_MM
            strategy, repair, after_repair = None, None, None
            if bad and STRATEGIES:
                strategy = STRATEGIES[wrong_seen % len(STRATEGIES)]
                repair = env.debug("wrist_repair", strategy=strategy)[0]
                after_repair = _sample(repair)
            wrong_seen += bool(bad)
            for _ in range(STEPS):
                env.step(hold, auto_reset=False)
            info_hold = env.debug("camera_check")[0]
            ext_hold = _small(env.observe()[EXTERIOR][0])
            moved = np.array(hold, copy=True)
            moved[:, 0] += MOVE_RAD
            for _ in range(MOVE_STEPS):
                env.step(moved, auto_reset=False)
            info_move = env.debug("camera_check")[0]
            after_hold, after_move = _sample(info_hold), _sample(info_move)
            rounds.append({"round": i, "bad_after_reset": bool(bad), "strategy": strategy, "apply_error": None if repair is None else repair.get("apply_error"),
                           "camera_error_mm": {"reset": _errs(info), "hold": _errs(info_hold), "move": _errs(info_move)}, "_ext": [ext_reset, ext_hold],
                           "reset": after_reset, "repair": after_repair, "hold": after_hold, "moved": after_move, "motion": _motion(info_hold, info_move),
                           "ok_after_repair": None if after_repair is None else _ok(after_repair), "ok_after_hold": _ok(after_hold), "ok_after_move": _ok(after_move)})
            if bad or not (rounds[-1]["ok_after_hold"] and rounds[-1]["ok_after_move"]):
                r = rounds[-1]
                print(f"  round {i:3d} {'WRONG after reset' if bad else 'good after reset'}: strategy {strategy}, apply error {r['apply_error']}; camera vs physics (mm): reset {_r(after_reset.get('fab_vs_physics_mm'))}"
                      f" -> repair {_r((after_repair or {}).get('fab_vs_physics_mm'))} -> hold steps {_r(after_hold.get('fab_vs_physics_mm'))} -> after the move {_r(after_move.get('fab_vs_physics_mm'))}; "
                      f"image scores {_r(after_reset['scores'][0])} -> {_r(((after_repair or {}).get('scores') or [None])[0])} -> {_r(after_hold['scores'][0])} -> {_r(after_move['scores'][0])}", flush=True)
        final = env.debug("camera_check")[0]
    ext = _exterior_scores(rounds)
    repairs = _repair_report(cases, ext["median_image"], reports_dir)
    ext.pop("median_image")
    bad_rounds = [r for r in rounds if r["bad_after_reset"]]
    good_rounds = [r for r in rounds if not r["bad_after_reset"]]
    table = {}
    for name in STRATEGIES:
        tried = [r for r in bad_rounds if r["strategy"] == name]
        table[name] = {"rounds_tried": [r["round"] for r in tried], "apply_errors": [r["apply_error"] for r in tried if r["apply_error"]],
                       "right_after_repair": sum(bool(r["ok_after_repair"]) for r in tried), "right_after_hold_steps": sum(r["ok_after_hold"] for r in tried),
                       "right_after_move": sum(r["ok_after_move"] for r in tried)}
    result = {"num_envs": N, "rounds": RESETS, "steps_per_round": STEPS, "move_steps": MOVE_STEPS, "move_rad": MOVE_RAD, "strategies": STRATEGIES, "pose_limit_mm": POSE_LIMIT_MM,
              "rounds_wrong_after_reset": [r["round"] for r in bad_rounds],
              "good_rounds": len(good_rounds), "good_rounds_wrong_later": [r["round"] for r in good_rounds if not (r["ok_after_hold"] and r["ok_after_move"])],
              "camera_check_counts": final["counts"], "repairs": repairs, "exterior_image_vs_median": ext, "per_strategy": table, "wrist_sensor_prims": final["sensor_prims"], "wrist_annotators": final["annotators"], "rounds_detail": rounds}
    print(f"\nN={N}, {RESETS} rounds: camera more than {POSE_LIMIT_MM} mm off after the reset in {len(bad_rounds)} rounds {result['rounds_wrong_after_reset']}; "
          f"good rounds that went wrong later: {result['good_rounds_wrong_later']}", flush=True)
    errs = {cam: [e for r in rounds for e in (r["camera_error_mm"]["reset"].get(cam), r["camera_error_mm"]["hold"].get(cam), r["camera_error_mm"]["move"].get(cam)) if e is not None]
            for cam in ("wrist", "exterior")}
    print(f"camera check (setting {final.get('camera_check')}): resets {final['counts']['resets']}, cameras set again: wrist {final['counts']['wrist']}, exterior {final['counts']['exterior']}; "
          f"camera vs physics after reset/hold/move, over all rounds (mm): wrist {_range(errs['wrist'])}, exterior {_range(errs['exterior'])}; "
          f"exterior image against the median image, mean abs difference (0-255): after reset {_range(ext['reset'])}, after hold {_range(ext['hold'])}, median {ext['median_reset']}", flush=True)
    for line in _repair_lines(repairs):
        print(line, flush=True)
    for name, t in table.items():
        print(f"  {name:24s} tried on {len(t['rounds_tried'])} rounds {t['rounds_tried']}: right at once {t['right_after_repair']}, after {STEPS} hold steps {t['right_after_hold_steps']}, "
              f"after the move {t['right_after_move']}; apply errors {t['apply_errors']}", flush=True)
    if not STRATEGIES:
        print(f"  no repair: right after the hold steps {sum(r['ok_after_hold'] for r in bad_rounds)} of {len(bad_rounds)} wrong rounds", flush=True)
    (reports_dir / f"wrist_camera_{os.environ.get('WRIST_TAG', 'last')}.json").write_text(json.dumps(result, indent=2))


EXTERIOR = "observation/exterior_image_1_left"      # src/envs/protocol.py EXTERIOR_IMAGE
WRIST = "observation/wrist_image_left"              # src/envs/protocol.py WRIST_IMAGE


def _small(image):
    """The exterior image of env 0, grey, every 4th pixel: enough to tell a view from elsewhere."""
    return np.asarray(image, dtype=np.float32).mean(axis=-1)[::4, ::4]


def _errs(info):
    """{camera: mm from where the physics puts it} of env 0."""
    return {k: float(np.asarray(v).ravel()[0]) for k, v in (info.get("camera_error_mm") or {}).items()}


def _exterior_scores(rounds):
    """Mean absolute grey difference of each round's exterior image to the median image of all rounds (the camera does not move, so only the scene changes between rounds;
    a camera in the wrong place gives a far larger value than the spread of the others). Removes the images from `rounds`."""
    stack = np.stack([r.pop("_ext") for r in rounds])                   # (rounds, 2, h, w)
    med = np.median(stack[:, 0], axis=0)
    diff = np.abs(stack - med).mean(axis=(2, 3))                         # (rounds, 2)
    for r, d in zip(rounds, diff):
        r["exterior_vs_median"] = {"reset": float(d[0]), "hold": float(d[1])}
    return {"reset": [float(x) for x in diff[:, 0]], "hold": [float(x) for x in diff[:, 1]], "median_reset": round(float(np.median(diff[:, 0])), 3), "median_image": med}


def _repair_report(cases, median, reports_dir):
    """One entry per camera the check set again: the score of its image before and after (wrist: distance to the reference view of the hand, good < 30; exterior: mean abs grey
    difference to the median image of all rounds), the pose error before and after. Writes one picture per camera, `camera_images_<tag>_<camera>.png`: for each case the image
    before | after (every cell labelled), the exterior one starts with the median image. Removes the images from `cases`."""
    from src.envs.wrist_check import wrist_scores
    out = []
    for c in cases:
        if c["camera"] == "wrist":
            before, after = (float(wrist_scores(np.asarray(c[k])[None])[0]) for k in ("before", "after"))
        else:
            before, after = (float(np.abs(_small(c[k]) - median).mean()) for k in ("before", "after"))
        c["score_before"], c["score_after"] = before, after
        out.append({k: c[k] for k in ("round", "camera", "error_before_mm", "error_after_mm", "score_before", "score_after")})
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("  (no PIL: the before/after pictures are not written)", flush=True)
        return out
    tag = os.environ.get("WRIST_TAG", "last")
    for cam in ("wrist", "exterior"):
        mine = [c for c in cases if c["camera"] == cam]
        if not mine:
            continue
        cell, band, cols = 168, 14, 2                                          # a pair = before | after, each 168 px square
        cells = ([("median image of all rounds", np.kron(median, np.ones((4, 4)))[..., None].repeat(3, axis=-1), None)] if cam == "exterior" else [])
        rows = (len(mine) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 2 * cell, rows * (cell + band) + (band + cell if cells else 0)), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        top = 0
        if cells:
            draw.text((2, 1), cells[0][0], fill=(0, 0, 0))
            sheet.paste(Image.fromarray(cells[0][1].astype(np.uint8)).resize((cell, cell)), (0, band))
            top = band + cell
        for k, c in enumerate(mine):
            x, y = (k % cols) * 2 * cell, top + (k // cols) * (cell + band)
            draw.text((x + 2, y + 1), f"round {c['round']}: pose {c['error_before_mm']:.0f}->{c['error_after_mm']:.0f} mm, score {c['score_before']:.1f}->{c['score_after']:.1f}   (before | after)", fill=(0, 0, 0))
            for j, key in enumerate(("before", "after")):
                sheet.paste(Image.fromarray(np.asarray(c[key], dtype=np.uint8)).resize((cell, cell)), (x + j * cell, y + band))
        sheet.save(reports_dir / f"camera_images_{tag}_{cam}.png")
    return out


def _repair_lines(repairs):
    lines = []
    for cam, unit in (("wrist", "distance to the reference view (good < 30)"), ("exterior", "difference to the median image (rounds without repair: 6-18)")):
        mine = [r for r in repairs if r["camera"] == cam]
        if not mine:
            continue
        worse = [r["round"] for r in mine if r["score_after"] > r["score_before"] + (3.0 if cam == "wrist" else 3.0)]
        still = [r["round"] for r in mine if r["error_after_mm"] > POSE_LIMIT_MM]
        lines.append(f"{cam} camera set again in {len(mine)} rounds; image {unit}: before {_range([r['score_before'] for r in mine])}, after {_range([r['score_after'] for r in mine])}; "
                     f"image worse after by more than 3: {worse}; pose still read off after the repair: {still}")
        lines += [f"    round {r['round']:3d}: pose {r['error_before_mm']:.1f} -> {r['error_after_mm']:.1f} mm, image score {r['score_before']:.1f} -> {r['score_after']:.1f}" for r in mine]
    return lines


def _ok(sample):
    """The camera prim is where the physics says it is (the good rounds measure 0.074 mm)."""
    err = sample.get("fab_vs_physics_mm")
    return err is not None and err < 1.0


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
