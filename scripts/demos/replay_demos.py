"""Replay recorded demos (.npz of collect_waypoint_demos.py / teleop_client.py) in the simulation, to check them.

Runs in .venv (client side, like collect_waypoint_demos.py), AFTER the env server is up, started like for the collection
(jobs/env_server.sh --set num_envs=1 --set success_hold_steps=5 --set gripper_can_open=false, same robot and settings as the demos
were recorded with; SingleEnv checks it and exits with the fix otherwise):

    python -m scripts.demos.replay_demos --demos-dir demos/isaaclab/ForgePegInsert_Robotiq_teleop

For every ep_*.npz: reset with the demo's seed, send its 8-value actions one by one (open loop: nothing is corrected),
and look at what FORGE says. The recorded frame t is the observation BEFORE action t, so the offset peg -> hole after
action t must be the recorded offset of frame t + 1. What is checked:

    reset     the observation after reset(seed) is the first recorded frame (joint angles within 1e-4 rad):
              the same seed gives the same start state
    success   FORGE says "inserted" for HOLD_AFTER_SUCCESS steps in a row at the end of the replay (that is how the demo
              was ended when it was recorded)
    drift     largest distance (mm) between the replayed and the recorded offset peg -> hole over the whole demo:
              ~0 = the simulation reproduces the demo, large = the physics (contacts) is not repeatable

OK = replayed with success. WARN = success but the replay drifted more than --drift-warn-mm from the recording. FAIL = no
success. A FAIL does NOT necessarily mean a bad demo: the replay needs a repeatable simulation, the policy does not. Look
at `drift` and at where it starts (printed: first step beyond the threshold) before throwing a demo away.
The report is also written to <demos-dir>/replay_report.json.

Videos (to show the demos to someone): add --save-videos [--video-first 20]. One mp4 per replayed demo in
<demos-dir>/replay_videos/ (--video-dir to change), 448 x 496: exterior + wrist camera side by side, below them the taxels of the
two fingers with their readings (a placeholder when the server's robot has no taxels), and the same banner as the
evaluation videos (step, peg -> hole offset, closest approach, "inserted" flag, contact force, command gap, verdict).
The look is defined once in src/eval/video_panels.py:

    python -m scripts.demos.replay_demos --demos-dir demos/isaaclab/ForgePegInsert_Robotiq_teleop --save-videos --video-first 20

Grasp trace (what the hand, the held object and the fixed object do, step by step): add --save-trace. The server's `grasp_trace` op is read after the reset and after every
step (one more round trip each), the arrays are written to <demos-dir>/replay_traces/<demo>_trace.npz (--trace-dir to change it), a summary goes in the report, and the video
banner gets a fourth line. In mm and degrees, frame 0 = after the reset, hand z and the yaws since the reset:

    hand z          fingertip height (mm): does the hand stop when the object stops going down?
    nut in hand     the held object's origin relative to the fingertip: dz (mm, it grows if it slides in the pads), xy slip (mm), and its yaw relative to the hand (degrees: ~0 if it
                    turns with the hand, it follows the hand by less if it turns in the pads, e.g. because a thread makes it)
    pad above head  height of the lowest finger link above the top of the fixed object's base (the bolt head for NutThread; its origin when it has no base): ~0 = the fingers touch it
    nut above head  the held object's origin above that top (mm)
    forge yaw       the hand yaw FORGE tests for NutThread (degrees)
    tactile         force (N) of the fingertip row (row 0) of both fingers, and the lowest row in contact
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.demos.single_env import SingleEnv
from src.eval.video_panels import BANNER_H, compose_frame, panel_kwargs, text_banner

HOLD_AFTER_SUCCESS = 5    # same as the collectors: success = "inserted" this many steps in a row


def _frame(obs):
    """Exterior | wrist on top, taxel panel below (uint8, 448 x 448 x 3 for 224 px cameras), or None without images."""
    ext = obs.get("observation/exterior_image_1_left")
    wrist = obs.get("observation/wrist_image_left")
    if ext is None or wrist is None:
        return None
    return compose_frame(ext, wrist, **panel_kwargs(obs))


def _banner(info, verdict, width, extra_line=None):
    """Three text lines under a video frame (same content as the evaluation videos)."""
    mm = info["offset_mm"]
    xy = float(np.hypot(mm[0], mm[1]))
    force, gap = info["force_n"], info["gap_mrad"]
    line1 = f"t={info['step']:3d}  xy={xy:6.2f} mm  z={mm[2]:+6.1f} mm   x={mm[0]:+6.2f} y={mm[1]:+6.2f}"
    line2 = (f"closest xy {info['closest_xy_mm']:5.2f} mm @t={info['closest_step']:<3d} | "
             f"{'INSERTED' if info['flag'] else '-':8s} | replay: {verdict}")
    line3 = (f"force {'-' if force is None else f'{force:5.2f} N'}  |  "
             f"cmd gap {'-' if gap is None else f'{gap:5.1f} mrad'}")
    lines = [(line1, (255, 255, 255)),
             (line2, (90, 220, 120) if (info["flag"] or verdict == "SUCCESS") else (200, 200, 200)),
             (line3, (120, 180, 255))]
    if extra_line is not None:                                              # --save-trace: a fourth line, a taller banner
        lines.append((extra_line, (255, 200, 120)))
    return text_banner(lines, width, BANNER_H + (12 if extra_line is not None else 0))


def _write_video(path, frames, infos, verdict, fps, series=None):
    import imageio.v3 as iio
    out = []
    for frame, info in zip(frames, infos):
        banner = _banner(info, verdict, frame.shape[1], None if series is None else _trace_line(series, info["step"]))
        out.append(frame if banner is None else np.concatenate([frame, banner], axis=0))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, out, fps=fps, codec="libx264")


def _euler_yaw(q):
    """Yaw (rad, in [0, 2 pi)) of quaternions (..., 4) (w, x, y, z): torch_utils.get_euler_xyz's, the angle FORGE tests for NutThread."""
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), w * w + x * x - y * y - z * z) % (2.0 * np.pi)


def _turned_deg(yaw):
    """Degrees turned since the first sample, unwrapped (counter-clockwise positive)."""
    unwrapped = np.unwrap(np.asarray(yaw, dtype=np.float64))
    return np.rad2deg(unwrapped - unwrapped[0])


def grasp_series(trace, tactile=None):
    """The series described in the docstring, from a stacked trace {name: array with one row per frame} (the `grasp_trace` op's arrays, `body_names`, `geometry`).

    Returns {name: (frames,) array} and, in `lowest_body`, the name of the finger link that is lowest at its lowest."""
    geometry = trace["geometry"]
    fz, hz = np.asarray(trace["fingertip_pos"], dtype=np.float64), np.asarray(trace["held_pos"], dtype=np.float64)
    fixed = np.asarray(trace["fixed_pos"], dtype=np.float64)
    names = [str(n) for n in trace["body_names"]]
    fingers = [i for i, n in enumerate(names) if "finger" in n.lower() or "pad" in n.lower()] or list(range(len(names)))
    head_top = fixed[:, 2] + float(geometry.get("fixed_base_height", 0.0))                  # the top of the base: where the fingers would touch
    body_z = np.asarray(trace["body_pos"], dtype=np.float64)[:, fingers, 2]                  # (frames, fingers)
    hand_yaw, held_yaw = _euler_yaw(trace["fingertip_quat"]), _euler_yaw(trace["held_quat"])
    rel = _turned_deg(np.unwrap(held_yaw) - np.unwrap(hand_yaw))                              # the held object's yaw relative to the hand, since the reset
    rel_pos = hz - fz
    out = {
        "hand_z_mm": 1000.0 * (fz[:, 2] - fz[0, 2]),
        "hand_turned_deg": _turned_deg(hand_yaw),
        "forge_yaw_deg": np.rad2deg(np.where(hand_yaw > np.deg2rad(235.0), hand_yaw - 2.0 * np.pi, hand_yaw)),
        "nut_in_hand_dz_mm": 1000.0 * (rel_pos[:, 2] - rel_pos[0, 2]),
        "nut_in_hand_xy_slip_mm": 1000.0 * np.linalg.norm(rel_pos[:, :2] - rel_pos[0, :2], axis=1),
        "nut_in_hand_yaw_deg": rel,
        "pad_above_head_mm": 1000.0 * (body_z.min(axis=1) - head_top),
        "nut_above_head_mm": 1000.0 * (hz[:, 2] - head_top),
    }
    out["lowest_body"] = names[fingers[int(np.argmin(body_z.min(axis=0)))]]
    if tactile is not None:
        grid = np.asarray(tactile, dtype=np.float64).reshape(len(fz), 2, 7, 4)
        row_force = grid.sum(axis=3)                                                          # (frames, finger, row)
        out["tactile_tip_row_n"] = row_force[:, :, 0].sum(axis=1)
        touching = row_force > 0.1
        out["tactile_lowest_row"] = np.where(touching.any(axis=(1, 2)), np.where(touching, np.arange(7), 99).min(axis=(1, 2)), -1)    # 0 = the fingertip row; -1 = no contact
    return out


def trace_summary(series, offset_mm=None):
    """A few numbers per demo for the report: where it started, where it ended, the extreme of each series."""
    s = lambda k: np.asarray(series[k], dtype=np.float64)
    summary = {"hand_z_mm_end": round(float(s("hand_z_mm")[-1]), 2), "hand_z_mm_min": round(float(s("hand_z_mm").min()), 2),
               "forge_yaw_deg_start": round(float(s("forge_yaw_deg")[0]), 1), "forge_yaw_deg_end": round(float(s("forge_yaw_deg")[-1]), 1),
               "nut_in_hand_dz_mm_max_abs": round(float(np.abs(s("nut_in_hand_dz_mm")).max()), 2),
               "nut_in_hand_xy_slip_mm_max": round(float(s("nut_in_hand_xy_slip_mm").max()), 2),
               "nut_in_hand_yaw_deg_end": round(float(s("nut_in_hand_yaw_deg")[-1]), 1),
               "hand_turned_deg_end": round(float(s("hand_turned_deg")[-1]), 1),
               "pad_above_head_mm_min": round(float(s("pad_above_head_mm").min()), 2), "pad_above_head_mm_end": round(float(s("pad_above_head_mm")[-1]), 2),
               "nut_above_head_mm_end": round(float(s("nut_above_head_mm")[-1]), 2), "lowest_body": series["lowest_body"]}
    if offset_mm is not None:                          # where the hand stopped when the object's z stopped: z of the offset (mm) at the end and its range over the last 30 frames
        z = np.asarray(offset_mm, dtype=np.float64)[:, 2]
        summary["offset_z_mm_end"] = round(float(z[-1]), 2)
        summary["offset_z_mm_last30_range"] = round(float(z[-30:].max() - z[-30:].min()), 2)
        summary["hand_z_mm_last30_range"] = round(float(s("hand_z_mm")[-30:].max() - s("hand_z_mm")[-30:].min()), 2)
    if "tactile_tip_row_n" in series:
        summary["tactile_tip_row_n_max"] = round(float(s("tactile_tip_row_n").max()), 2)
        summary["tactile_tip_row_n_end"] = round(float(s("tactile_tip_row_n")[-1]), 2)
    return summary


def _trace_line(series, step):
    """The fourth banner line at frame `step` (the trace has one sample per frame)."""
    k = min(step, len(series["hand_z_mm"]) - 1)
    return (f"hand z {series['hand_z_mm'][k]:+6.1f}  nut in hand dz {series['nut_in_hand_dz_mm'][k]:+5.2f} yaw {series['nut_in_hand_yaw_deg'][k]:+6.1f}  "
            f"pad/head {series['pad_above_head_mm'][k]:+5.1f}  forge yaw {series['forge_yaw_deg'][k]:+6.1f}")


def replay_one(env, path, drift_warn_mm, video_path=None, fps=10, trace_path=None):
    z = np.load(path)
    seed = int(z["seed"])
    actions = np.asarray(z["actions"], dtype=np.float32)
    recorded = np.asarray(z["peg_socket_offset"], dtype=np.float64)          # (T, 3), m: frame t = before action t
    joints0 = np.asarray(z["joint_position"][0], dtype=np.float64)
    steps = len(actions)

    obs = env.reset(seed)
    reset_dev = float(np.abs(np.asarray(obs["observation/joint_position"], dtype=np.float64) - joints0).max())

    in_a_row, best_run, first_success, ended_early = 0, 0, None, False
    drift = []                                                               # mm, replayed vs recorded, frames 1 .. T-1
    final_offset = None
    frames, infos = [], []                                                   # video: one frame per observation
    closest = (float("inf"), 0)                                              # (xy in mm, step) of the closest approach

    def record(o, step, flag, gap):
        nonlocal closest
        if video_path is None:                                               # no video asked: no frame to compose
            return
        fr = _frame(o)
        if fr is None:
            return
        off = 1000.0 * np.asarray(o["extra/peg_socket_offset"], dtype=np.float64)
        xy = float(np.hypot(off[0], off[1]))
        if xy < closest[0]:
            closest = (xy, step)
        force = o.get("extra/ft_force")
        frames.append(fr)
        infos.append({"step": step, "offset_mm": off.tolist(), "closest_xy_mm": closest[0], "closest_step": closest[1],
                      "flag": bool(flag), "gap_mrad": gap,
                      "force_n": None if force is None else float(np.linalg.norm(np.asarray(force, dtype=np.float64).reshape(-1)[:3]))})

    samples, tactile, offsets = [], [], []                                   # --save-trace: the server's grasp_trace after the reset and after every step

    def sample(o):
        if trace_path is not None:
            samples.append(env.debug("grasp_trace"))
            offsets.append(1000.0 * np.asarray(o["extra/peg_socket_offset"], dtype=np.float64))
            tac = o.get("extra/tactile")
            tactile.append(np.zeros((2, 7, 4)) if tac is None else np.asarray(tac, dtype=np.float64))

    record(obs, 0, False, None)
    sample(obs)
    for t in range(steps):
        q_before = np.asarray(obs["observation/joint_position"], dtype=np.float64)[:7]
        gap = 1000.0 * float(np.max(np.abs(actions[t][:7].astype(np.float64) - q_before)))
        env.step(actions[t])
        obs = env.observation()
        status = env.status()
        inserted = status.inserted
        if status.truncated:                                                 # timeout: the episode ended without success
            ended_early = True
            break
        record(obs, t + 1, inserted, gap)
        sample(obs)
        offset = np.asarray(obs["extra/peg_socket_offset"], dtype=np.float64)
        final_offset = offset
        if t + 1 < steps:
            drift.append(float(np.linalg.norm(offset - recorded[t + 1]) * 1000.0))
        in_a_row = in_a_row + 1 if inserted else 0
        best_run = max(best_run, in_a_row)
        if inserted and first_success is None:
            first_success = t
        if status.terminated:                                                # the server's success_hold_steps = HOLD_AFTER_SUCCESS: success, done
            break
    success = best_run >= HOLD_AFTER_SUCCESS and not ended_early
    drift_max = max(drift) if drift else 0.0
    beyond = next((i + 1 for i, d in enumerate(drift) if d > drift_warn_mm), None)
    verdict = ("WARN" if drift_max > drift_warn_mm else "OK") if success else "FAIL"
    series = trace = None
    if trace_path is not None and samples:
        trace = {k: np.stack([np.asarray(s[k]) for s in samples]) for k in ("fingertip_pos", "fingertip_quat", "held_pos", "held_quat", "fixed_pos", "fixed_quat", "body_pos")}
        trace["body_names"], trace["geometry"] = samples[0]["body_names"], samples[0]["geometry"]
        series = grasp_series(trace, np.stack(tactile))
        Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(trace_path, **{k: v for k, v in trace.items() if k not in ("body_names", "geometry")}, body_names=np.array(trace["body_names"]),
                            geometry=np.array(json.dumps(trace["geometry"])), tactile=np.stack(tactile), actions=actions, offset_mm_recorded=1000.0 * recorded,
                            **{f"series_{k}": v for k, v in series.items() if k != "lowest_body"})
    if video_path is not None and frames:
        _write_video(video_path, frames, infos, "SUCCESS" if success else "fail", fps, series)
    result = {
        "file": Path(path).name, "seed": seed, "steps": steps, "verdict": verdict, "success": bool(success),
        "longest_success_run": int(best_run), "first_success_step": first_success, "ended_early": ended_early,
        "reset_joint_dev_rad": reset_dev, "drift_max_mm": round(drift_max, 3),
        "drift_mean_mm": round(float(np.mean(drift)), 3) if drift else 0.0,
        "first_step_beyond_threshold": beyond,
        "final_offset_mm": None if final_offset is None else [round(float(v) * 1000.0, 2) for v in final_offset],
    }
    if series is not None:
        result["trace"] = trace_summary(series, np.stack(offsets))
        result["trace_file"] = str(trace_path)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="Replay recorded demos in the simulation and check that they succeed.")
    p.add_argument("--host", default="localhost", help="Env server (see the top of the file).")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--demos-dir", default="demos/isaaclab/ForgePegInsert_Robotiq_teleop", help="Folder with ep_*.npz.")
    p.add_argument("--limit", type=int, default=0, help="Replay only the first N demos (0 = all).")
    p.add_argument("--drift-warn-mm", type=float, default=2.0,
                   help="WARN when the replayed offset peg -> hole differs from the recorded one by more than this.")
    p.add_argument("--save-videos", action="store_true", help="Write one mp4 per replayed demo (see the docstring).")
    p.add_argument("--video-first", type=int, default=0, help="With --save-videos: only the first N replayed demos (0 = all).")
    p.add_argument("--video-dir", default=None, help="Where the videos go (default <demos-dir>/replay_videos).")
    p.add_argument("--fps", type=int, default=10, help="Video frame rate (the demos run at 15 Hz: 10 is a bit slower).")
    p.add_argument("--report", default=None, help="Where to write the JSON report (default <demos-dir>/replay_report.json).")
    p.add_argument("--save-trace", action="store_true",
                   help="Record the hand / held object / fixed object poses at every step (the server's grasp_trace op, one more round trip per step): "
                        "<trace-dir>/<demo>_trace.npz, a summary in the report and a fourth line in the videos (see the docstring).")
    p.add_argument("--trace-dir", default=None, help="Where the traces go (default <demos-dir>/replay_traces).")
    args = p.parse_args(argv)

    files = sorted(Path(args.demos_dir).glob("ep_*.npz"))
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"no ep_*.npz in {args.demos_dir}")

    env = SingleEnv(args.host, args.port, hold_steps=HOLD_AFTER_SUCCESS, gripper_can_open=False)
    print(f"replaying {len(files)} demos from {args.demos_dir}  (open loop, success = {HOLD_AFTER_SUCCESS} 'inserted' "
          f"steps in a row, WARN beyond {args.drift_warn_mm:g} mm of drift)\n")
    print(f"{'file':28s} {'seed':>5s} {'steps':>5s}  {'verdict':7s} {'run':>3s}  {'drift max/mean (mm)':>20s}  "
          f"{'reset dev':>9s}  final offset (mm)")
    results = []
    t0 = time.time()
    for i, path in enumerate(files):
        want_video = args.save_videos and (args.video_first <= 0 or i < args.video_first)
        video_path = str(Path(args.video_dir or Path(args.demos_dir) / "replay_videos") / (Path(path).stem + ".mp4")) \
            if want_video else None
        trace_path = str(Path(args.trace_dir or Path(args.demos_dir) / "replay_traces") / (Path(path).stem + "_trace.npz")) if args.save_trace else None
        r = replay_one(env, path, args.drift_warn_mm, video_path, args.fps, trace_path)
        results.append(r)
        extra = f"   drift > {args.drift_warn_mm:g} mm from step {r['first_step_beyond_threshold']}" \
            if r["first_step_beyond_threshold"] else ""
        print(f"{r['file']:28s} {r['seed']:5d} {r['steps']:5d}  {r['verdict']:7s} {r['longest_success_run']:3d}  "
              f"{r['drift_max_mm']:9.2f} / {r['drift_mean_mm']:<8.2f}  {r['reset_joint_dev_rad']:9.1e}  "
              f"{r['final_offset_mm']}{extra}", flush=True)
        if "trace" in r:
            print("    trace: " + "  ".join(f"{k}={v}" for k, v in r["trace"].items()), flush=True)

    counts = {v: sum(r["verdict"] == v for r in results) for v in ("OK", "WARN", "FAIL")}
    print(f"\n{len(results)} demos replayed in {time.time() - t0:.0f} s:  OK {counts['OK']}   WARN {counts['WARN']}   "
          f"FAIL {counts['FAIL']}    (success {counts['OK'] + counts['WARN']}/{len(results)})")
    worst_reset = max(r["reset_joint_dev_rad"] for r in results)
    print(f"reset reproducibility: worst joint deviation after reset(seed) = {worst_reset:.1e} rad "
          f"({'identical start state' if worst_reset < 1e-4 else 'START STATE DIFFERS: is the server started from the same YAML and settings / CUBLAS_WORKSPACE_CONFIG=:4096:8 ?'})")
    failed = [r["file"] for r in results if r["verdict"] == "FAIL"]
    if failed:
        print("failed: " + ", ".join(failed))
    report = Path(args.report) if args.report else Path(args.demos_dir) / "replay_report.json"
    report.write_text(json.dumps({"counts": counts, "demos": results}, indent=1))
    print(f"report: {report}")


if __name__ == "__main__":
    main()
