"""Scripted demos of the whiteboard task: the arm holds the eraser and wipes the writing row by row.

Same output as collect_waypoint_demos.py (ep_NNNN_seedS[_noisy].npz + index.jsonl), so convert_waypoint_demos_to_lerobot.py, compute_demo_norm_stats.py and
the SFT configs work on these folders unchanged. Each .npz also holds, per step, `eraser_pos` (T, 2) m in the board frame, `normal_force` (T,) N and
`erased_fraction` (T,) (taken before the action, like the images): not read by the SFT, useful to look at a demo.

The controller is src/envs/whiteboard/controller.py (validated by scripts/probe_whiteboard.py): the eraser goes down until it presses (>= min_force), then follows
the boustrophedon of plan_sweep with an integral pressure loop. The label of a step is the 7 absolute joint targets that the IK gave for it.

Noise injection (--noise-fraction > 0, as in collect_waypoint_demos): in a noisy demo, short bursts of random joint noise are SENT on top of the clean target
(kept within MAX_JOINT_STEP of the measured angles); the recorded label stays the clean target, so the demo shows the policy how to come back to the path. The bursts
are counted from the START OF THE SWEEP (never in the descent) and repeat through the whole wipe: --noise-bursts of --noise-burst-len steps, a gap of --noise-burst-gap
clean steps between two (defaults: 8 bursts of 5 steps at 0.03 rad, a gap of 25, so about 250 of the ~360 steps of the sweep are covered; the first version had 3 short bursts of
0.01 rad, most of them early, and nothing could be seen in the videos). Calibrate --action-noise-sigma in mm with a pilot: `peak_dev_mm` of index.jsonl is the largest
distance between the eraser and the point it aimed at, once the eraser is on the path (after the first corner); the peak is dominated by the lag at the row turns (~31 mm
with or without noise), so judge the noise by `mean_dev_noise_mm` (mean distance from the eraser to its path, i.e. the cross-track error, during a burst and the 6 steps after it)
against `mean_dev_quiet_mm` (outside the bursts): the difference is what the noise adds.

The server must run ONE environment of the whiteboard task:
    sbatch --time=02:00:00 jobs/job_demos.sh collect_whiteboard --out demos/isaaclab/Whiteboard_Robotiq_scripted --num-episodes 50
(jobs/job_demos.sh starts the server itself, from configs/task/whiteboard_wipe.yaml). By hand, with the server already running:
    python -m scripts.demos.collect_whiteboard_demos --out demos/isaaclab/Whiteboard_Robotiq_scripted --num-episodes 50
    python -m scripts.demos.collect_whiteboard_demos --out demos/isaaclab/Whiteboard_Robotiq_noisy --num-episodes 50 --noise-fraction 0.35
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.demos.collect_waypoint_demos import (GRIPPER_CLOSED, GRIPPER_TOL, MAX_JOINT_STEP, NOISE_STREAM, RECORDED, RECORDED_OPTIONAL,
                                                  burst_steps, unit_ball, video_frame, write_video)
from scripts.demos.single_env import SingleEnv
from src.envs.whiteboard.controller import SweepController

DESCEND_STEP = 0.004      # m per step while the eraser goes down to the board (the probe's value)
NOISE_SIGMA = 0.03        # rad per step, 7 joints: the default of --action-noise-sigma. 0.01 did not show in the videos; 0.04 (pilot of 18 Dec. 2026, 5 attempts) left 2 of 5 demos under 95 % erased (0.945, 0.934) and pushed the force to 36 N; 0.03 is a little lower
NOISE_AFTER = 6           # steps after a burst that still count as "noise" in mean_dev_noise_mm (the eraser needs a few steps to come back)
DESCEND_MAX_STEPS = 40    # an eraser that does not press after this many steps: the attempt fails
HOLD_AFTER_DONE = 5       # steps recorded once the path is done (the board is normally clean before)
PREFIX = "Whiteboard"


def run_episode(env, seed, args, noisy):
    """One scripted wipe. Returns (arrays, info, video)."""
    debug = env.debug
    noise_rng = np.random.default_rng([seed, NOISE_STREAM])
    bursts = (burst_steps(noise_rng, args.noise_bursts, args.noise_burst_len, args.noise_burst_gap, args.noise_start_max) if noisy else set())      # counted from the start of the sweep
    near_burst = {b + k for b in bursts for k in range(NOISE_AFTER + 1)}
    obs = env.reset(seed)
    width0 = float(debug("finger_width"))
    state = debug("eraser_state")
    box, min_force = state["writing_box"], float(state["min_force"])
    ctrl = SweepController(box, [float(state["yaw"])], target_force=args.target_force, tol=args.tol, look=args.look)
    recorded = {**RECORDED, **{k: v for k, v in RECORDED_OPTIONAL.items() if k in obs}}
    frames = {name: [] for name in recorded.values()}
    actions, extras, noise_log, video = [], [], [], []
    clipped, noise_steps, max_drift, peak_dev, pressed, sweep_start = 0, 0, 0.0, 0.0, 0, None
    dev_noise, dev_quiet = [], []              # distance (m) from the eraser to the nearest point of its path (the cross-track error: the lag along the path does not count), in / outside the bursts
    descending, descend_steps, quat = True, 0, None
    gripper_moved = False
    after_done = 0
    for t in range(args.max_steps):
        state = debug("eraser_state")
        pos, force = np.asarray(state["pos"], np.float64), float(state["normal_force"])
        if descending:
            if force >= min_force or descend_steps >= DESCEND_MAX_STEPS:
                descending = False
                sweep_start = t
                quat = np.asarray(debug("fingertip_pose")["quat"], np.float64)
            else:
                descend_steps += 1
        if descending:
            delta = np.array([0.0, 0.0, -DESCEND_STEP])
            target_quat = np.asarray(debug("fingertip_pose")["quat"], np.float64)
            phase = "descend"
        else:
            delta = ctrl.delta(pos[None], np.array([force]))[0]
            target_quat, phase = quat, "sweep"
            dev = float(np.linalg.norm(ctrl.aim[0] - pos))
            if ctrl.idx[0] > 0:
                peak_dev = max(peak_dev, dev)
                (dev_noise if (t - sweep_start) in near_burst else dev_quiet).append(float(np.min(np.linalg.norm(ctrl.paths[0] - pos, axis=1))))
            pressed += int(force >= min_force)
        q_meas = np.asarray(obs["observation/joint_position"], np.float64)
        q_target = np.asarray(debug("ik_joint_target", delta_pos=delta, target_quat=target_quat)["q_target"], np.float64)
        action = np.concatenate([q_target, [GRIPPER_CLOSED]]).astype(np.float32)
        if not np.isfinite(action).all():
            raise RuntimeError(f"non-finite action at step {t} (seed {seed}): {action}")
        clipped += int(np.abs(q_target - q_meas).max() > MAX_JOINT_STEP)
        sent, noise = action, np.zeros(7)
        if not descending and (t - sweep_start) in bursts:
            noisy_target = np.clip(q_target + args.action_noise_sigma * unit_ball(noise_rng, 7), q_meas - MAX_JOINT_STEP, q_meas + MAX_JOINT_STEP)
            noise = noisy_target - q_target
            sent = np.concatenate([noisy_target, [GRIPPER_CLOSED]]).astype(np.float32)
            noise_steps += 1
        noise_log.append(noise)
        for key, name in recorded.items():
            frames[name].append(np.asarray(obs[key]))
        actions.append(action)
        extras.append((pos, force, float(state["erased_fraction"])))
        if args.video_dir:
            text = f"t={t:3d} {phase:7s} erased {state['erased_fraction']:.2f} force {force:4.1f} N path {ctrl.progress[0]:.2f}"
            video.append(video_frame(obs, text + ("  NOISE" if np.any(noise) else "")))
        env.step(sent)
        obs = env.observation()
        status = env.status()
        max_drift = max(max_drift, abs(float(debug("finger_width")) - width0))
        gripper_moved = max_drift > args.gripper_tol_mm * 1e-3
        after_done = after_done + 1 if (not descending and ctrl.done) else 0
        if gripper_moved or status.done or after_done >= HOLD_AFTER_DONE:
            break
    final = debug("eraser_state")
    erased = float(final["erased_fraction"])
    arrays = {name: np.stack(vals) for name, vals in frames.items()}
    arrays["actions"] = np.stack(actions)
    arrays["eraser_pos"] = np.stack([e[0] for e in extras]).astype(np.float32)
    arrays["normal_force"] = np.array([e[1] for e in extras], np.float32)
    arrays["erased_fraction"] = np.array([e[2] for e in extras], np.float32)
    if args.noise_fraction > 0:
        arrays["noise"] = np.stack(noise_log).astype(np.float32)
        arrays["noisy"] = np.array(bool(noisy))
    n_sweep = max(len(actions) - (sweep_start or 0), 1)
    info = {
        "seed": seed, "success": erased >= args.min_erased and not gripper_moved, "erased_fraction": round(erased, 4), "gripper_moved": gripper_moved,
        "gripper_drift_mm": round(max_drift * 1000, 3), "steps": len(actions), "descend_steps": descend_steps, "path_done": round(float(ctrl.progress[0]), 3),
        "rows_along": ctrl.rows_along[0], "share_pressing": round(pressed / n_sweep, 3), "max_force_N": float(np.max(arrays["normal_force"])),
        "peak_dev_mm": round(peak_dev * 1000, 1), "mean_dev_noise_mm": round(float(np.mean(dev_noise or [0.0])) * 1000, 1), "mean_dev_quiet_mm": round(float(np.mean(dev_quiet or [0.0])) * 1000, 1),
        "clipped_steps": clipped, "task": "whiteboard_wipe",
    }
    if args.noise_fraction > 0:
        info.update({"noisy": bool(noisy), "noise_sigma_rad": args.action_noise_sigma if noisy else 0.0, "noise_steps": noise_steps, "noise_burst_steps": sorted(bursts)})
    return arrays, info, video


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--out", default=f"demos/isaaclab/{PREFIX}_Robotiq_scripted")
    p.add_argument("--num-episodes", type=int, default=20, help="Successful demos to keep.")
    p.add_argument("--max-attempts", type=int, default=None, help="Default: 2 x num-episodes.")
    p.add_argument("--seed", type=int, default=0, help="Attempt i uses reset seed (seed + i).")
    p.add_argument("--index-start", type=int, default=0, help="Number of the first file written (to add to a folder that already has demos).")
    p.add_argument("--max-steps", type=int, default=None, help="Default: the server's max_steps_per_episode.")
    p.add_argument("--min-erased", type=float, default=0.95, help="A demo is kept when this share of the writing is erased at its end (the task's success is 0.95, the same share).")
    p.add_argument("--target-force", type=float, default=5.0, help="N, what the pressure loop aims at.")
    p.add_argument("--tol", type=float, default=0.025, help="m, the eraser has reached the point it aims at within this.")
    p.add_argument("--look", type=int, default=4, help="Path points between the reached point and the aimed one.")
    p.add_argument("--gripper-tol-mm", type=float, default=GRIPPER_TOL * 1000.0)
    p.add_argument("--noise-fraction", type=float, default=0.0, help="Share of the kept demos recorded with noise injection (0 = none).")
    p.add_argument("--action-noise-sigma", type=float, default=NOISE_SIGMA, help="Radius (rad per step, 7 joints) of the noise of a burst.")
    p.add_argument("--noise-burst-len", type=int, default=5, help="Steps per burst.")
    p.add_argument("--noise-bursts", type=int, default=8, help="Bursts per noisy demo, spread over the whole sweep.")
    p.add_argument("--noise-burst-gap", type=int, default=25, help="Clean steps between two bursts (+0..3).")
    p.add_argument("--noise-start-max", type=int, default=20, help="The first burst starts at a random step of the sweep in [1, this].")
    p.add_argument("--video-dir", default=None)
    p.add_argument("--video-fps", type=int, default=10)
    args = p.parse_args(argv)
    if not 0.0 <= args.noise_fraction <= 1.0:
        raise SystemExit(f"--noise-fraction must be in [0, 1], got {args.noise_fraction}")
    env = SingleEnv(args.host, args.port, hold_steps=1, gripper_can_open=False)
    args.max_steps = args.max_steps or env.max_steps
    env.debug("eraser_state")                       # raises with the fix when the server is not the whiteboard task
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.video_dir:
        Path(args.video_dir).mkdir(parents=True, exist_ok=True)
    n_noisy = int(round(args.noise_fraction * args.num_episodes))
    quota = {"clean": args.num_episodes - n_noisy, "noisy": n_noisy}
    kinds = {k: {"tried": 0, "ok": 0, "steps": [], "dev": [], "dev_noise": [], "dev_quiet": []} for k in quota}
    max_attempts = args.max_attempts or 2 * args.num_episodes
    prompt, saved, attempts = env.prompt, 0, 0
    print(f"connected: {args.host}:{args.port}  max {args.max_steps} steps  target force {args.target_force:g} N  keep when erased >= {args.min_erased:.0%}")
    with open(out / "index.jsonl", "a") as index:
        while saved < args.num_episodes and attempts < max_attempts:
            seed = args.seed + attempts
            attempts += 1
            kind = min((k for k in quota if kinds[k]["ok"] < quota[k]), key=lambda k: kinds[k]["ok"] / quota[k])
            noisy = kind == "noisy"
            kinds[kind]["tried"] += 1
            t0 = time.time()
            arrays, info, video = run_episode(env, seed, args, noisy)
            tag = "OK  " if info["success"] else "FAIL"
            print(f"[{tag}] seed {seed:4d}  {info['steps']:3d} steps  erased {info['erased_fraction']:.3f}  path {info['path_done']:.2f}  pressing {info['share_pressing']:.2f}"
                  f"  max|F| {info['max_force_N']:.1f} N  dev {info['peak_dev_mm']:.0f} mm  drift {info['gripper_drift_mm']:.2f} mm"
                  + (f"  [noisy: {info['noise_steps']} noise steps]" if noisy else "") + f"  ({time.time() - t0:.0f}s)")
            fname = None
            if info["success"]:
                fname = f"ep_{args.index_start + saved:04d}_seed{seed}{'_noisy' if noisy else ''}.npz"
                if sorted(out.glob(f"ep_{args.index_start + saved:04d}_*.npz")):
                    raise SystemExit(f"ep_{args.index_start + saved:04d} already exists in {out}: use --index-start with the number of the first free file.")
                saved += 1
                kinds[kind]["ok"] += 1
                kinds[kind]["steps"].append(info["steps"])
                kinds[kind]["dev"].append(info["peak_dev_mm"])
                kinds[kind]["dev_noise"].append(info["mean_dev_noise_mm"])
                kinds[kind]["dev_quiet"].append(info["mean_dev_quiet_mm"])
                np.savez(out / fname, **arrays, prompt=np.array(prompt), seed=np.array(seed))
            if args.video_dir:
                write_video(Path(args.video_dir) / f"{tag.strip()}_seed{seed}{'_noisy' if noisy else ''}.mp4", video, args.video_fps)
            index.write(json.dumps({**info, "file": fname}) + "\n")
            index.flush()
    print(f"\nkept {saved}/{attempts} attempts as demos  ->  {out}")
    for k, s in kinds.items():
        if s["tried"]:
            print(f"  {k:5s}: {s['ok']}/{s['tried']} ok" + (f" | mean length {np.mean(s['steps']):.0f} steps | mean peak deviation {np.mean(s['dev']):.0f} mm | mean distance to the path in the bursts {np.mean(s['dev_noise']):.1f} mm, outside {np.mean(s['dev_quiet']):.1f} mm" if s["ok"] else ""))


if __name__ == "__main__":
    main()
