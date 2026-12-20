"""Replay recorded whiteboard demos (.npz of collect_whiteboard_demos.py / teleop_client.py) in the simulation, as an evaluation would show them.

Runs in .venv (client side), AFTER the env server of the whiteboard task is up, started like for the collection (jobs/job_demos.sh does it for the tool `replay_whiteboard`:
configs/task/whiteboard_wipe.yaml, num_envs=1, success_hold_steps=1, gripper_can_open=false):

    sbatch --time=01:00:00 jobs/job_demos.sh replay_whiteboard --demos-dir demos/isaaclab/Whiteboard_Robotiq_teleop --limit 10 --out-dir demos/isaaclab/Whiteboard_Robotiq_teleop/videos

For every ep_*.npz: reset with the demo's seed, send its 8-value actions one by one (open loop: nothing is corrected), and read what an evaluation reads:

    success          the server's success flag at the end (the share of the writing erased reached the task's `success_erased_fraction`): `success` of an evaluation record
    erased fraction  the share of the writing erased at the end (0 to 1): `erased_fraction` of an evaluation record
    board picture    the writing at the start and at the end, side by side, with the share erased and the verdict (src/eval/board.py, the same file as `--save-boards` of the evaluation)
    video            exterior | wrist cameras and the taxels, like the evaluation videos (src/eval/video_panels.py), with a banner: step, share erased, eraser position, contact force, flag

The replay stops where the demo stopped (F pressed, clean board or its last step). An evaluation goes on until the clean board or the step limit, so the share erased it reports can only be higher.
`recorded` is the share erased the collector wrote for the last frame (the observation BEFORE the last action): `replayed - recorded` tells whether the simulation reproduces the demo.

Files, all in --out-dir (default <demos-dir>/videos): <demo>.mp4, <demo>_board.png and replay_report.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.demos.single_env import SingleEnv
from src.eval import board as board_picture
from src.eval.video_panels import BANNER_H, compose_frame, panel_kwargs, text_banner


def _frame(obs):
    """Exterior | wrist on top, taxel panel below (uint8), or None without images."""
    ext = obs.get("observation/exterior_image_1_left")
    wrist = obs.get("observation/wrist_image_left")
    if ext is None or wrist is None:
        return None
    return compose_frame(ext, wrist, **panel_kwargs(obs))


def _banner(info, verdict, width):
    """Three text lines under a video frame."""
    line1 = f"t={info['step']:3d}  erased {100.0 * info['erased']:5.1f} %   eraser x={info['pos'][0]:+.3f} y={info['pos'][1]:+.3f} m"
    line2 = f"{'SUCCESS' if info['flag'] else '-':8s} | replay: {verdict}"
    line3 = f"normal force {info['force']:5.2f} N"
    lines = [(line1, (255, 255, 255)),
             (line2, (90, 220, 120) if (info["flag"] or verdict == "success") else (200, 200, 200)),
             (line3, (120, 180, 255))]
    return text_banner(lines, width, BANNER_H)


def _write_video(path, frames, infos, verdict, fps):
    import imageio.v3 as iio
    out = []
    for frame, info in zip(frames, infos):
        banner = _banner(info, verdict, frame.shape[1])
        out.append(frame if banner is None else np.concatenate([frame, banner], axis=0))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, out, fps=fps, codec="libx264")


def _scalar(x):
    return float(np.asarray(x, dtype=np.float64).reshape(-1)[0])


def replay_one(env, path, video_path=None, board_path=None, fps=10):
    """Replay one demo; returns its record (what an evaluation records for an episode, and a few numbers on the replay itself)."""
    z = np.load(path)
    seed = int(z["seed"])
    actions = np.asarray(z["actions"], dtype=np.float32)
    joints0 = np.asarray(z["joint_position"][0], dtype=np.float64)
    recorded = float(np.asarray(z["erased_fraction"], dtype=np.float64)[-1]) if "erased_fraction" in z.files else None

    obs = env.reset(seed)
    reset_dev = float(np.abs(np.asarray(obs["observation/joint_position"], dtype=np.float64)[:7] - joints0[:7]).max())
    start_board = np.array(env.debug("ink_image"), dtype=np.uint8)
    state = env.debug("eraser_state")
    frames, infos = [], []

    def record(o, step, flag):
        fr = _frame(o) if video_path is not None else None
        if fr is not None:
            frames.append(fr)
            infos.append({"step": step, "erased": _scalar(state["erased_fraction"]), "pos": np.asarray(state["pos"], dtype=np.float64).reshape(-1)[:2],
                          "force": _scalar(state["normal_force"]), "flag": bool(flag)})

    record(obs, 0, False)
    status, steps_done, ended_early, first_success = None, 0, False, None
    for t in range(len(actions)):
        env.step(actions[t])
        obs = env.observation()
        status = env.status()
        state = env.debug("eraser_state")
        steps_done = t + 1
        record(obs, t + 1, status.success)
        if status.success and first_success is None:
            first_success = t + 1
        if status.done:
            ended_early = t + 1 < len(actions)                  # the server ended the episode (clean board, step limit) before the demo's last action
            break
    erased = _scalar(state["erased_fraction"])
    success = bool(status.success) if status is not None else False
    end_board = np.array(env.debug("ink_image"), dtype=np.uint8)
    name = Path(path).stem
    if board_path is not None:
        board_picture.write_board(Path(board_path), start_board, end_board, erased, success, f"{name} replay")
    if video_path is not None and frames:
        _write_video(video_path, frames, infos, "success" if success else "fail", fps)
    return {"file": Path(path).name, "seed": seed, "steps": steps_done, "demo_steps": len(actions), "success": success, "erased_fraction": erased,
            "recorded_erased_fraction": recorded, "replayed_minus_recorded": None if recorded is None else round(erased - recorded, 4),
            "first_success_step": first_success, "ended_early": bool(ended_early), "reset_joint_dev_rad": reset_dev,
            "board": None if board_path is None else Path(board_path).name, "video": None if (video_path is None or not frames) else Path(video_path).name}


def main(argv=None):
    p = argparse.ArgumentParser(description="Replay whiteboard demos in the simulation: success, share erased, picture of the board and video, as an evaluation would give them.")
    p.add_argument("--host", default="localhost", help="Env server of the whiteboard task (see the top of the file).")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--demos-dir", default="demos/isaaclab/Whiteboard_Robotiq_teleop", help="Folder with ep_*.npz.")
    p.add_argument("--limit", type=int, default=0, help="Replay only the first N demos (0 = all).")
    p.add_argument("--out-dir", default=None, help="Where the videos, the board pictures and the report go (default <demos-dir>/videos).")
    p.add_argument("--no-video", action="store_true", help="Only the board pictures and the report.")
    p.add_argument("--fps", type=int, default=10, help="Video frame rate (the demos run at 15 Hz: 10 is a bit slower).")
    args = p.parse_args(argv)

    files = sorted(Path(args.demos_dir).glob("ep_*.npz"))
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"no ep_*.npz in {args.demos_dir}")
    out = Path(args.out_dir) if args.out_dir else Path(args.demos_dir) / "videos"
    out.mkdir(parents=True, exist_ok=True)

    env = SingleEnv(args.host, args.port, hold_steps=1, gripper_can_open=False)
    env.debug("eraser_state")                                   # raises with the fix when the server is not the whiteboard task
    print(f"replaying {len(files)} whiteboard demos from {args.demos_dir} (open loop) -> {out}\n")
    print(f"{'file':28s} {'seed':>5s} {'steps':>5s}  {'success':7s} {'erased':>7s} {'recorded':>8s}  {'reset dev':>9s}")
    results, t0 = [], time.time()
    for path in files:
        stem = Path(path).stem
        r = replay_one(env, path, None if args.no_video else out / f"{stem}.mp4", out / f"{stem}_board.png", args.fps)
        results.append(r)
        rec = "-" if r["recorded_erased_fraction"] is None else f"{100 * r['recorded_erased_fraction']:.1f} %"
        print(f"{r['file']:28s} {r['seed']:5d} {r['steps']:5d}  {'yes' if r['success'] else 'no':7s} {100 * r['erased_fraction']:6.1f}% {rec:>8s}  {r['reset_joint_dev_rad']:9.1e}"
              + ("   (ended by the server before the demo's end)" if r["ended_early"] else ""), flush=True)
    n = len(results)
    k = sum(r["success"] for r in results)
    fractions = np.array([r["erased_fraction"] for r in results])
    summary = {"n_demos": n, "n_success": k, "success_rate": k / n, "erased_fraction_mean": float(fractions.mean()),
               "erased_fraction_se": float(fractions.std(ddof=1) / np.sqrt(n)) if n > 1 else None, "erased_fraction_median": float(np.median(fractions))}
    print(f"\n{n} demos replayed in {time.time() - t0:.0f} s: success {k}/{n}, erased {100 * summary['erased_fraction_mean']:.1f} % on average "
          f"(median {100 * summary['erased_fraction_median']:.1f} %)")
    worst = max(r["reset_joint_dev_rad"] for r in results)
    print(f"reset reproducibility: worst joint deviation after reset(seed) = {worst:.1e} rad "
          f"({'identical start state' if worst < 1e-4 else 'START STATE DIFFERS: is the server started from the same YAML and settings / CUBLAS_WORKSPACE_CONFIG=:4096:8 ?'})")
    report = out / "replay_report.json"
    report.write_text(json.dumps({"summary": summary, "demos": results}, indent=1))
    print(f"report: {report}")


if __name__ == "__main__":
    main()
