"""Smoke test of the whiteboard task on Isaac Lab (run on a GPU node; nothing of the whiteboard env has been run before this):

    sbatch jobs/job_probe_whiteboard.sh                                   # default: 2 environments, seed 0
    sbatch jobs/job_probe_whiteboard.sh --stage geometry                  # only stages 1 (reset: poses, images)
    sbatch jobs/job_probe_whiteboard.sh --num-envs 4 --seed 3 --tag try2

Stages (each prints what to look at; the whole run is about 5 minutes after the Isaac start-up):
  1. geometry   Reset: where are the board, the eraser, the fingertip? Is the eraser held (finger width, taxel forces)? Does the pad start above the board?
                Images of the exterior and wrist cameras (does the writing show? does it have the right orientation?).
  2. contact    The fingertip goes down in 4 mm steps until the board pushes back: the normal force appears, the board does not sink, the eraser does not slip.
  3. sweep      A scripted boustrophedon with a push proportional to the missing force: the erased fraction must rise towards 1 and the cameras must show the writing disappearing.
                A second ink board follows the same path WITHOUT any force condition: it says whether the path covers the writing (geometry) apart from whether the pressure was enough.
  4. episode    (--stage episode, after 1-3) The same sweep through the VectorEnvManager, the code the env server runs: every answer carries `progress`, the success threshold only sets the flag
                (`end_on_success: false`), and the episode ends `terminated` only on a clean board.
Other stage: --stage pattern  Reset, then an asymmetric "L" is written in place of the strokes (vertical bar on the left, foot to the right, in the BOARD frame): the images say whether the cameras
                see the writing with the orientation of the ink model (the L must read as an L from the exterior camera, and the wrist camera sees it turned the way the hand is).
Output: reports/probe_whiteboard/<tag>/*.png and summary.json. The exit code is 0 when the checks printed as OK all hold.
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/task/whiteboard_wipe.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", choices=["geometry", "pattern", "contact", "sweep", "episode"], default="sweep", help="last stage to run (pattern: only the orientation check)")
    parser.add_argument("--tag", default="probe")
    parser.add_argument("--tol", type=float, default=0.025, help="m: the aimed point moves on when the eraser is this close to it (the larger, the faster and the looser the tracking)")
    parser.add_argument("--look", type=int, default=4, help="path points (6 mm each) between the point the eraser has reached and the one it aims at")
    parser.add_argument("--target-force", type=float, default=5.0, help="N the pressure loop aims at (the rubbing threshold is min_force)")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless, args.enable_cameras = True, True
    app = AppLauncher(args).app
    import faulthandler
    faulthandler.dump_traceback_later(1200, file=sys.__stderr__)          # a run still going after 20 minutes prints where every thread is (once)

    import numpy as np
    import torch
    import yaml
    from PIL import Image
    from src.envs import protocol as P
    from src.envs.isaaclab.forge_backend import ForgeSim, build_env
    from src.envs.whiteboard.sweep import plan_sweep

    cfg = yaml.safe_load(open(args.config))
    cfg["num_envs"] = args.num_envs
    for item in args.set:
        key, _, value = item.partition("=")
        node, *rest = key.strip().split(".")[::-1]
        target = cfg
        for part in rest[::-1]:
            target = target.setdefault(part, {})
        target[node] = yaml.safe_load(value)          # `whiteboard.board_world_joint=false` reaches into the whiteboard block
    out = Path("reports/probe_whiteboard") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    summary, checks = {}, {}

    def ok(name, cond, detail=""):
        checks[name] = bool(cond)
        print(f"[probe] {'OK ' if cond else 'FAIL'} {name} {detail}", flush=True)

    def save(sim, name):
        obs = sim.observe()
        for key, label in ((P.EXTERIOR_IMAGE, "ext"), (P.WRIST_IMAGE, "wrist")):
            Image.fromarray(obs[key][0]).save(out / f"{name}_{label}.png")
        return obs

    np_ = lambda t: t.detach().cpu().numpy()
    env, profile = build_env(cfg)
    sim = ForgeSim(env, profile, cfg.get("gripper_obs", "normalized"), int(cfg.get("reset_passes", 1)), 0, int(cfg.get("reset_rebuild", 0)),
                   int(cfg.get("camera_check", 0)), int(cfg.get("reset_grasp_pin", 0)))
    wb = env._wb
    thickness = float(wb["board_thickness"])

    # ---- 1. geometry --------------------------------------------------------------------------------------------------
    print("[probe] reset ...", flush=True)
    sim.reset(args.seed)
    print("[probe] reset done", flush=True)
    board = np_(env._fixed_asset.data.root_pos_w - env.scene.env_origins)
    eraser = np_(env._held_asset.data.root_pos_w - env.scene.env_origins)
    tip = np_(env.fingertip_midpoint_pos)
    init = np.array(env.cfg.task.fixed_asset.init_state.pos)
    obs = save(sim, "1_reset")
    width = np_(env.gripper_width())
    summary["geometry"] = {"board_pos": board.tolist(), "eraser_pos": eraser.tolist(), "fingertip_pos": tip.tolist(), "finger_width_m": width.tolist(),
                           "ink_cells": env.ink.initial_cells.tolist(), "tactile_sum_N": obs[P.TACTILE].sum(axis=(1, 2, 3)).tolist() if P.TACTILE in obs else None}
    print(f"[probe] board {board.round(4).tolist()}  eraser {eraser.round(4).tolist()}  fingertip {tip.round(4).tolist()}  finger width {width.round(4).tolist()}", flush=True)
    ok("board is where the ink mesh was drawn", np.abs(board - init).max() < 1e-3, f"(max offset {np.abs(board - init).max() * 1000:.2f} mm)")
    clearance = eraser[:, 2] - (board[:, 2] + thickness)
    ok("the pad starts above the board", (clearance > 0.005).all(), f"(clearance {np.round(clearance * 1000, 1).tolist()} mm)")
    ok("the eraser is in the gripper", (np.abs(eraser[:, :2] - tip[:, :2]).max() < 0.03) and (width < 0.035).all(), f"(xy distance to the fingertip {np.abs(eraser[:, :2] - tip[:, :2]).max() * 1000:.1f} mm)")
    ok("the writing exists", (env.ink.initial_cells > 50).all(), f"({env.ink.initial_cells.tolist()} cells)")
    if args.stage == "pattern":
        # ---- orientation check: an "L" drawn in the board frame (x right, y up, row 0 at the bottom) ------------------------------------------------------------------
        mask = (env.ink.cell_x >= -0.12) & (env.ink.cell_x <= -0.10) & (env.ink.cell_y >= -0.08) & (env.ink.cell_y <= 0.08)          # the vertical bar, on the left
        mask |= (env.ink.cell_y >= -0.08) & (env.ink.cell_y <= -0.06) & (env.ink.cell_x >= -0.12) & (env.ink.cell_x <= 0.02)         # the foot, towards the right
        env.ink.ink[:] = mask[None]
        env.ink.initial_cells[:] = int(mask.sum())
        env._render_ink()
        for _ in range(3):
            sim.step_physics(sim.hold_actions())              # the cameras render what was written into the meshes
        save(sim, "1_pattern_L")
        Image.fromarray(env.ink.image()[0][::-1]).resize((env.ink.cols * 3, env.ink.rows * 3), Image.NEAREST).save(out / "1_pattern_L_ink_model.png")
        print("[probe] pattern: look at 1_pattern_L_ext.png (an L, vertical bar on the LEFT, foot towards the RIGHT, seen from the front of the board) and 1_pattern_L_wrist.png; "
              "1_pattern_L_ink_model.png is the model's own picture (the same L)", flush=True)
        (out / "summary.json").write_text(json.dumps({"checks": checks, **summary}, indent=1))
        print(f"[probe] summary and images in {out}  ({sum(checks.values())}/{len(checks)} checks OK)", flush=True)
        sys.stdout.flush()
        os._exit(0 if all(checks.values()) else 1)
    if args.stage not in ("geometry", "pattern"):
        # ---- 2. contact -------------------------------------------------------------------------------------------------
        def arm_action(delta):
            ik = sim._ik_joint_target(delta, np_(env.fingertip_midpoint_quat))
            action = sim.hold_actions().copy()
            action[:, :7] = ik["q_target"]
            return action

        z_before = board[:, 2].copy()
        force_seen, steps_down = np.zeros(env.num_envs), 0
        for steps_down in range(1, 41):
            delta = np.zeros((env.num_envs, 3), dtype=np.float32)
            delta[:, 2] = -0.004
            sim.step_physics(arm_action(delta))
            force_seen = np.maximum(force_seen, np_(env.last_normal_force))
            if (force_seen > float(wb["min_force"])).all():
                break
        board_now = np_(env._fixed_asset.data.root_pos_w - env.scene.env_origins)
        eraser_now = np_(env._held_asset.data.root_pos_w - env.scene.env_origins)
        save(sim, "2_contact")
        summary["contact"] = {"steps_down": steps_down, "max_normal_force_N": force_seen.tolist(), "board_sink_mm": ((z_before - board_now[:, 2]) * 1000).tolist(),
                              "eraser_z_in_hand_change_mm": ((eraser_now[:, 2] - np_(env.fingertip_midpoint_pos)[:, 2]) * 1000).tolist()}
        print(f"[probe] contact after {steps_down} steps: normal force {force_seen.round(2).tolist()} N, board sank {((z_before - board_now[:, 2]) * 1000).round(3).tolist()} mm", flush=True)
        ok("a normal force appears", (force_seen > float(wb["min_force"])).all(), f"({force_seen.round(1).tolist()} N)")
        ok("the board does not sink", np.abs(z_before - board_now[:, 2]).max() < 0.002)
        if args.stage in ("sweep", "episode"):
            # ---- 3. sweep -----------------------------------------------------------------------------------------------
            fraction_start = env.erased_fraction().copy()
            box = tuple(wb["writing_box"])
            quat = np_(env.fingertip_midpoint_quat).copy()
            yaw = env._eraser_pose_in_board()[1]
            plans = [plan_sweep(box, float(y)) for y in yaw]            # one path per environment: the eraser's yaw differs, so the best direction of the rows too
            paths = [pl[0] for pl in plans]
            print(f"[probe] sweep: paths of {[len(q) for q in paths]} points, rows along {[pl[1] for pl in plans]}, {[round(pl[2] * 1000) for pl in plans]} mm apart (eraser yaw {np.degrees(yaw).round(0).tolist()} deg)", flush=True)
            path = paths[0]
            Image.fromarray(env.ink.image()[0][::-1]).resize((env.ink.cols * 3, env.ink.rows * 3), Image.NEAREST).save(out / "3_ink_model_start_env0.png")
            snaps = {0.25: "3_sweep_25", 0.5: "3_sweep_50", 0.75: "3_sweep_75"}               # taken when the slowest environment has done this share of the path
            fractions, forces, trace = [], [], []                  # trace: per step, the eraser position and the waypoint it aims at, in the board frame (m), for env 0 and 1
            from src.envs.whiteboard.ink import InkBoard
            shadow = InkBoard(env.num_envs, env.ink.board_size, env.ink.cell_m, env.ink.writing_box, env.ink.pen_width_m, env.ink.strokes, env.ink.eraser_half_size, min_force=0.0)
            shadow.ink, shadow.initial_cells = env.ink.ink.copy(), env.ink.initial_cells.copy()          # the same writing, erased by the path alone, whatever the force
            # The aimed point is NOT tied to the clock: it moves along the path only when the eraser has reached the previous one (18 Dec. 2026, probe 9: tied to the clock the eraser,
            # slowed down by friction to 1 to 3 mm per step against the 6 mm of the path, fell up to 30 cm behind and cut across the rows, skipping half of the writing).
            n_env = env.num_envs
            last = np.array([len(q) - 1 for q in paths])
            idx = np.zeros(n_env, dtype=int)
            tol, look, budget = args.tol, args.look, 2500
            zoff, f_s = np.zeros(n_env), np.zeros(n_env)                 # the pressure loop: an integrator on the vertical offset, fed by the smoothed force
            k = 0
            while k < budget and not (idx >= last).all():
                pos, _ = env._eraser_pose_in_board()
                for i in range(n_env):
                    while idx[i] < last[i] and np.linalg.norm(paths[i][min(idx[i] + look, last[i])] - pos[i]) < tol:          # reached the point it aims at: aim further
                        idx[i] += 1
                wp = np.array([paths[i][min(idx[i] + look, last[i])] for i in range(n_env)])          # (N, 2): one aimed point per environment
                delta = np.zeros((n_env, 3), dtype=np.float32)
                delta[:, :2] = np.clip(wp - pos, -0.04, 0.04)
                f = np_(env.last_normal_force)
                trace.append(np.concatenate([pos.ravel(), wp.ravel(), f]))
                # The arm's PD turns an offset BELOW the fingertip into a force: about 1.45 N per mm at rest but only 0.44 N per mm while sliding. A proportional law therefore settled at 1 N
                # (probe 11: 6 N aimed, 1 to 2 N obtained, 11 % of the steps over 3 N). The offset is now INTEGRATED: it keeps growing until the smoothed force reaches the target.
                f_s = 0.5 * f_s + 0.5 * f
                zoff = np.clip(zoff - 0.0004 * (args.target_force - f_s), -0.02, 0.004)
                delta[:, 2] = zoff
                ik = sim._ik_joint_target(delta, quat)
                action = sim.hold_actions().copy()
                action[:, :7] = ik["q_target"]
                sim.step_physics(action)
                shadow.erase(*env._eraser_pose_in_board(), np.full(env.num_envs, 99.0))
                fractions.append(env.erased_fraction().copy())
                forces.append(np_(env.last_normal_force).copy())
                k += 1
                if (k - 1) % 25 == 0:
                    lag = np.linalg.norm(wp - pos, axis=1) * 1000
                    print(f"[probe]   step {k - 1:4d}  path {np.round(idx / last, 2).tolist()}  erased {np.round(fractions[-1], 3).tolist()}  force {np.round(forces[-1], 1).tolist()} N  eraser {np.round(pos * 1000).tolist()} mm  lag {np.round(lag, 0).tolist()} mm", flush=True)
                for share in [q for q in snaps if (idx / last).min() >= q]:
                    save(sim, snaps.pop(share))
            save(sim, "3_sweep_end")
            Image.fromarray(env.ink.image()[0][::-1]).resize((env.ink.cols * 3, env.ink.rows * 3), Image.NEAREST).save(out / "3_ink_model_env0.png")
            final = fractions[-1]
            tr = np.array(trace)                                    # (steps, 2N pos + 2N waypoints + N forces)
            n = env.num_envs
            np.savetxt(out / "3_sweep_trace.csv", tr, delimiter=",", header=",".join([f"{a}{i}_{c}" for a in ("pos", "aim") for i in range(n) for c in "xy"] + [f"force{i}" for i in range(n)]), comments="")
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, axes = plt.subplots(1, n, figsize=(6 * n, 4.5), squeeze=False)
                for i, ax in enumerate(axes[0]):
                    ax.plot(paths[i][:, 0] * 1000, paths[i][:, 1] * 1000, "-", color="0.8", lw=3, label="path to follow")
                    sc = ax.scatter(tr[:, 2 * i] * 1000, tr[:, 2 * i + 1] * 1000, c=np.arange(len(tr)), cmap="viridis", s=5, label="eraser (colour = time)")
                    bx = np.array(box) * 1000
                    ax.plot([bx[0], bx[1], bx[1], bx[0], bx[0]], [bx[2], bx[2], bx[3], bx[3], bx[2]], "r--", lw=1, label="writing box")
                    ax.set_aspect("equal"); ax.set_title(f"env {i}: eraser against the path (board frame, mm)"); ax.legend(fontsize=7); fig.colorbar(sc, ax=ax, label="step")
                fig.savefig(out / "3_sweep_trajectory.png", dpi=110, bbox_inches="tight")
                plt.close(fig)
            except Exception as exc:                                  # the plot is a help, not a check
                print(f"[probe] trajectory plot skipped: {exc}", flush=True)
            coverage = shadow.erased_fraction()
            share_pressed = (np.array(forces) >= float(wb["min_force"])).mean(axis=0)
            summary["sweep"] = {"steps": k, "path_points": [len(q) for q in paths], "path_reached": (idx / last).tolist(), "rows_along": [pl[1] for pl in plans], "erased_start": fraction_start.tolist(), "erased_end": final.tolist(), "mean_force_N": np.mean(forces, axis=0).tolist(),
                                "max_force_N": np.max(forces, axis=0).tolist(), "path_coverage_without_force": coverage.tolist(), "share_of_steps_pressing": share_pressed.tolist()}
            print(f"[probe] path coverage without any force condition {np.round(coverage, 3).tolist()}; share of the steps with force >= {wb['min_force']} N: {np.round(share_pressed, 2).tolist()}", flush=True)
            ok("the eraser follows the path to its end in the step budget", (idx >= last).all(), f"(path done {np.round(idx / last, 2).tolist()} after {k} steps; budget {budget})")
            print(f"[probe] the sweep took {k} control steps ({k / 15.0:.0f} s at 15 Hz); max_steps_per_episode is {cfg['max_steps_per_episode']}", flush=True)
            ok("the path covers the writing (geometry, force ignored)", (coverage > 0.95).all(), f"(covered {np.round(coverage, 3).tolist()}; if low: rows, margin, yaw)")
            ok("the sweep erases most of the writing", (final > 0.8).all(), f"(erased {np.round(final, 3).tolist()}; if low while the path covers it: the pressure)")
            ok("the erased fraction never decreases", all((b >= a - 1e-9).all() for a, b in zip(fractions[:-1], fractions[1:])))
            ok("the board did not move during the sweep", np.abs(np_(env._fixed_asset.data.root_pos_w - env.scene.env_origins) - board).max() < 0.001)
            ok("the pressure stays reasonable", np.max(forces) < 60.0, f"(max {np.max(forces):.1f} N)")
    if args.stage == "episode":
        # ---- 4. episode through the manager (what the env server runs) -------------------------------------------------------------------------------------------------
        from src.envs.episode_manager import VectorEnvManager
        end_on_success = bool(cfg.get("end_on_success", True))
        mgr = VectorEnvManager(sim, max_steps=int(cfg["max_steps_per_episode"]), success_hold_steps=int(cfg.get("success_hold_steps", 1)), auto_reset=False, end_on_success=end_on_success)
        threshold = float(wb["success_erased_fraction"])
        res = P.StepResult.from_wire(mgr.reset(seed=args.seed))
        ok("the first answer carries the progress", res.progress is not None and res.progress.shape == (env.num_envs,) and (res.progress == 0).all(), f"({None if res.progress is None else res.progress.tolist()})")
        res = P.StepResult.from_wire(mgr.step(sim.hold_actions()))
        ok("an answer carries the progress, equal to the env's erased fraction", res.progress is not None and np.abs(res.progress - env.erased_fraction()).max() < 1e-6)
        ok("nothing ends or succeeds on an untouched board", not res.terminated.any() and not res.success.any() and res.acting.all())
        # leave half of what the threshold allows (5 % of the ink at 0.95: erased 0.975, past the threshold, board not clean) in environment 0 and 1
        keep_share = 0.5 * (1.0 - threshold)
        for i in range(env.num_envs):
            cells = np.argwhere(env.ink.ink[i])
            keep = cells[: max(1, int(keep_share * env.ink.initial_cells[i]))]
            env.ink.ink[i][:] = False
            env.ink.ink[i][keep[:, 0], keep[:, 1]] = True
        res = P.StepResult.from_wire(mgr.step(sim.hold_actions()))
        print(f"[probe] episode: progress {np.round(res.progress, 3).tolist()} success {res.success.tolist()} terminated {res.terminated.tolist()} acting {res.acting.tolist()}", flush=True)
        ok(f"past {threshold:.0%} the success flag is set", (res.progress >= threshold).all() and res.success.all(), f"(progress {np.round(res.progress, 3).tolist()})")
        ok("the episode " + ("does not end there (end_on_success: false)" if not end_on_success else "ends there (end_on_success: true)"), bool(res.terminated.all()) == end_on_success)
        if not end_on_success:
            env.ink.ink[0][:] = False                                     # environment 0 becomes clean, environment 1 keeps what it had left
            res = P.StepResult.from_wire(mgr.step(sim.hold_actions()))
            print(f"[probe] episode: progress {np.round(res.progress, 3).tolist()} success {res.success.tolist()} terminated {res.terminated.tolist()} acting {res.acting.tolist()}", flush=True)
            ok("a clean board ends the episode (terminated) and the other one goes on", res.terminated.tolist() == [True] + [False] * (env.num_envs - 1) and abs(float(res.progress[0]) - 1.0) < 1e-6)
            res = P.StepResult.from_wire(mgr.step(sim.hold_actions()))
            ok("the ended environment is held, the other one still acts", res.acting.tolist() == [False] + [True] * (env.num_envs - 1))
    (out / "summary.json").write_text(json.dumps({"checks": checks, **summary}, indent=1))
    print(f"[probe] summary and images in {out}  ({sum(checks.values())}/{len(checks)} checks OK)", flush=True)
    sys.stdout.flush()
    os._exit(0 if all(checks.values()) else 1)           # Kit keeps the process alive after main(): exit now


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
