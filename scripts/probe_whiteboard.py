"""Smoke test of the whiteboard task on Isaac Lab (run on a GPU node; nothing of the whiteboard env has been run before this):

    sbatch jobs/job_probe_whiteboard.sh                                   # default: 2 environments, seed 0
    sbatch jobs/job_probe_whiteboard.sh --stage geometry                  # only stages 1 (reset: poses, images)
    sbatch jobs/job_probe_whiteboard.sh --num-envs 4 --seed 3 --tag try2

Stages (each prints what to look at; the whole run is about 5 minutes after the Isaac start-up):
  1. geometry   Reset: where are the board, the eraser, the fingertip? Is the eraser held (finger width, taxel forces)? Does the pad start above the board?
                Images of the exterior and wrist cameras (does the writing show? does it have the right orientation?).
  2. contact    The fingertip goes down in 4 mm steps until the board pushes back: the normal force appears, the board does not sink, the eraser does not slip.
  3. sweep      A scripted boustrophedon with a light push: the erased fraction must rise towards 1 and the cameras must show the writing disappearing.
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
    parser.add_argument("--stage", choices=["geometry", "contact", "sweep"], default="sweep", help="last stage to run")
    parser.add_argument("--tag", default="probe")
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
    from src.envs.whiteboard.sweep import boustrophedon, densify, row_pitch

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
    if args.stage != "geometry":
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
        if args.stage == "sweep":
            # ---- 3. sweep -----------------------------------------------------------------------------------------------
            fraction_start = env.erased_fraction().copy()
            box = tuple(wb["writing_box"])
            quat = np_(env.fingertip_midpoint_quat).copy()
            yaw = env._eraser_pose_in_board()[1]
            half_y = (0.03 * np.abs(np.sin(yaw)) + 0.015 * np.abs(np.cos(yaw))).max()          # widest footprint across the rows, over the environments
            path = densify(boustrophedon(box, row_pitch(half_y, 0.25), margin=0.03), 0.006)
            print(f"[probe] sweep: {len(path)} control steps, rows {row_pitch(half_y, 0.25) * 1000:.0f} mm apart (eraser yaw {np.degrees(yaw).round(0).tolist()} deg)", flush=True)
            Image.fromarray(env.ink.image()[0][::-1]).resize((env.ink.cols * 3, env.ink.rows * 3), Image.NEAREST).save(out / "3_ink_model_start_env0.png")
            snaps = {len(path) // 4: "3_sweep_25", len(path) // 2: "3_sweep_50", 3 * len(path) // 4: "3_sweep_75"}
            fractions, forces = [], []
            for k, wp in enumerate(path):
                pos, _ = env._eraser_pose_in_board()
                delta = np.zeros((env.num_envs, 3), dtype=np.float32)
                delta[:, :2] = np.clip(wp[None, :] - pos, -0.012, 0.012)
                f = np_(env.last_normal_force)
                # Each control step aims at a point BELOW where the fingertip is, and the arm's PD turns that offset into a force: measured on 17 Dec. 2026, 4 mm below gave 5.8 N
                # (about 1.45 N per mm), so a fixed 1.5 mm offset only ever gave 1 to 3 N, under the 5 N the eraser needs to rub. The offset is now proportional to the missing force.
                delta[:, 2] = np.clip(-(12.0 - f) * 0.001, -0.008, 0.004)          # about 7 N at equilibrium
                ik = sim._ik_joint_target(delta, quat)
                action = sim.hold_actions().copy()
                action[:, :7] = ik["q_target"]
                sim.step_physics(action)
                fractions.append(env.erased_fraction().copy())
                forces.append(np_(env.last_normal_force).copy())
                if k % 25 == 0:
                    print(f"[probe]   step {k:4d}  erased {np.round(fractions[-1], 3).tolist()}  force {np.round(forces[-1], 1).tolist()} N", flush=True)
                if k in snaps:
                    save(sim, snaps[k])
            save(sim, "3_sweep_end")
            Image.fromarray(env.ink.image()[0][::-1]).resize((env.ink.cols * 3, env.ink.rows * 3), Image.NEAREST).save(out / "3_ink_model_env0.png")
            final = fractions[-1]
            summary["sweep"] = {"steps": len(path), "erased_start": fraction_start.tolist(), "erased_end": final.tolist(), "mean_force_N": np.mean(forces, axis=0).tolist(),
                                "max_force_N": np.max(forces, axis=0).tolist()}
            ok("the sweep erases most of the writing", (final > 0.8).all(), f"(erased {np.round(final, 3).tolist()}; if low: yaw, pressure or min_force)")
            ok("the erased fraction never decreases", all((b >= a - 1e-9).all() for a, b in zip(fractions[:-1], fractions[1:])))
            ok("the board did not move during the sweep", np.abs(np_(env._fixed_asset.data.root_pos_w - env.scene.env_origins) - board).max() < 0.001)
            ok("the pressure stays reasonable", np.max(forces) < 60.0, f"(max {np.max(forces):.1f} N)")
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
