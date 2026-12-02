"""TEMPORARY (delete it, its job line, its tests and its docs paragraph once the nut-threading question is settled): does turning the nut make it go down, with nobody on the keys?

The teleoperated NutThread demo of December 2026 (seed 100) went down 6 mm while the operator turned the hand and did not touch S. The commanded z of the arm was -0.2 mm per step during the whole turn
(0 in the air without a turn): the IK's single damped solve moves the fingertip while it turns the hand (src/envs/backend.py refined_dq). This script does the operator's job by itself and measures,
for each setting, what the hand and the nut do:

    bash jobs/env_server.sh --set num_envs=1 --set gripper_can_open=false --set success_hold_steps=100000      # ENV_CONFIG=configs/task/nut_thread_forge.yaml
    python -m scripts.demos.tmp_thread_check --out logs/tmp_thread_check
    # or:  ENV_CONFIG=configs/task/nut_thread_forge.yaml sbatch --export=ALL jobs/job_demos.sh tmp_thread_check --out logs/tmp_thread_check

Two kinds of run, both from the reset of --seed (the operator's seed 100 by default, so that it is the same start as the demo), one per setting of --configs:
  air     the hand turns --air-deg clockwise at the reset height (the nut is above the bolt): the drift of the fingertip caused by the turn alone, no contact.
  thread  xy is brought to the bolt (+- 1 mm), the hand goes down to the target plane (z offset 0.5 mm: what W / S did), stays 10 steps with no command (creep), then turns --total-deg
          clockwise (E), 1 degree per step like the client, with no z command at all.
A setting is the number of IK solves (`--configs 1 3 6`: refined_dq) and `+holdz` (`1+holdz`): the z of the fingertip is also brought back to where the last step asked it, like the client's --z-lead-mm does.
Then three `success` runs (the demo protocol: S to the plane, hold, E about 110 degrees, z held as the client now does, one IK solve), which tell whether FORGE's own success is reached and kept: the nut centred to
--success-xy-mm, pushed to --success-offset-mm, turned --total-deg with nothing else, `inserted` counted at every step. Variants: the push --z-rate-mm, a harder one (--hard-z-rate-mm), and a light S held
during the turn (--turn-push-mm per step). `--success-only` skips the first part.
What is read (written to <out>/tmp_thread_check.json, printed as a table):
  descent per degree   mm the hand (and the nut in it) goes down per degree turned clockwise in the first 30 degrees of the turn. A thread of 2 mm pitch asks for 0.0056.
  verdict              ~0: the nut does not follow a thread (or something blocks it); ~0.0056: the thread pulls the nut down; far above: the hand is still being pushed down by the IK.
The same arithmetic as ManagerBackend._teleop_step and the client's guards (anti-windup 3 degrees, xy held to 3 mm), without the PC.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.demos.single_env import SingleEnv
from scripts.demos.yaw_check import quat_mul, rotation_since, yaw_quat
from src.envs.backend import limited_joint_step

THREAD_PITCH_MM = 2.0
FORGE_YAW_WRAP = np.deg2rad(235.0)


def forge_yaw_deg(q):
    """The hand yaw FORGE tests (degrees): the client's `forge_yaw`."""
    w, x, y, z = np.asarray(q, dtype=np.float64)
    yaw = float(np.arctan2(2.0 * (w * z + x * y), w * w + x * x - y * y - z * z) % (2.0 * np.pi))
    return float(np.rad2deg(yaw - 2.0 * np.pi if yaw > FORGE_YAW_WRAP else yaw))


def parse_config(text):
    """'3' -> (3, False); '1+holdz' -> (1, True)."""
    hold_z = text.endswith("+holdz")
    return int(text.removesuffix("+holdz")), hold_z


class Hand:
    """What the client's Session.step does for one control step, on a SingleEnv."""

    def __init__(self, env, args, iterations, hold_z):
        self.env, self.args, self.iterations, self.hold_z = env, args, iterations, hold_z
        pose = env.debug("fingertip_pose")
        self.quat0 = np.asarray(pose["quat"], dtype=np.float64).reshape(-1)
        self.pos = np.asarray(pose["pos"], dtype=np.float64).reshape(-1)[:3]
        self.quat = self.quat0.copy()
        self.ref = self.pos.copy()
        self.yaw = 0.0                      # rad, counter-clockwise: the target turn
        self.obs = env.observation()
        self.status = env.status()

    def turned_deg(self):
        return rotation_since(self.quat0, self.quat)[0]

    def offset_mm(self):
        return 1000.0 * np.asarray(self.obs["extra/peg_socket_offset"], dtype=np.float64).reshape(-1)[:3]

    def step(self, delta_mm=(0.0, 0.0, 0.0), dyaw_deg=0.0, hold_xy=False):
        a = self.args
        if dyaw_deg:
            self.yaw += np.deg2rad(dyaw_deg)
            lead = np.deg2rad(a.yaw_lead_deg)
            turned = np.deg2rad(self.turned_deg())
            self.yaw = float(np.clip(self.yaw, turned - lead, turned + lead))
        target = quat_mul(yaw_quat(self.yaw), self.quat0) if self.yaw else self.quat0
        sent = np.asarray(delta_mm, dtype=np.float64) * 1e-3
        lead_xy, lead_z = a.pos_lead_mm * 1e-3, a.pos_lead_mm * 1e-3
        if hold_xy:
            error = self.ref[:2] - self.pos[:2]
            norm = float(np.linalg.norm(error))
            sent[:2] += error * (lead_xy / norm) if norm > lead_xy else error
        if hold_xy and self.hold_z:
            sent[2] += float(np.clip(self.ref[2] - self.pos[2], -lead_z, lead_z))
        self.ref = self.pos + sent
        ik = self.env.debug("ik_joint_target", delta_pos=sent.astype(np.float32).reshape(1, 3), target_quat=np.asarray(target, np.float32).reshape(1, 4), ik_iterations=self.iterations)
        q_now, q_ik = np.asarray(ik["q_now"], dtype=np.float64).reshape(-1), np.asarray(ik["q_target"], dtype=np.float64).reshape(-1)
        move, _ = limited_joint_step((a.cmd_gain * (q_ik - q_now)).reshape(1, -1), a.max_joint_step, "scale")
        self.env.step(np.concatenate([q_now + move[0], [1.0]]).astype(np.float32))
        self.obs, self.status = self.env.observation(), self.env.status()
        pose = self.env.debug("fingertip_pose")
        self.pos = np.asarray(pose["pos"], dtype=np.float64).reshape(-1)[:3]
        self.quat = np.asarray(pose["quat"], dtype=np.float64).reshape(-1)

    def row(self, phase, i):
        off = self.offset_mm()
        return {"phase": phase, "step": i, "hand_z_mm": float(1000.0 * self.pos[2]), "hand_xy_mm": [float(1000.0 * self.pos[0]), float(1000.0 * self.pos[1])],
                "offset_mm": [float(v) for v in off], "turned_deg": self.turned_deg(), "forge_yaw_deg": forge_yaw_deg(self.quat), "inserted": bool(self.status.inserted),
                "done": bool(self.status.done), "force_n": float(np.linalg.norm(np.asarray(self.obs["extra/ft_force"], dtype=np.float64)))}


def turn(hand, rows, phase, total_deg, rate_deg, hold_xy=True, push_mm=0.0):
    """Clockwise turn of `total_deg` at `rate_deg` per step, nothing else commanded (`push_mm`: a light S held all along)."""
    n = int(round(total_deg / rate_deg))
    for i in range(n):
        hand.step(delta_mm=(0.0, 0.0, -push_mm), dyaw_deg=-rate_deg, hold_xy=hold_xy)
        rows.append(hand.row(phase, len(rows)))
        if hand.status.done:
            break


def descend(hand, rows, args, z_rate_mm=None, xy_tolerance_mm=None, target_offset_mm=None):
    """What the operator does with the mouse and S: xy onto the bolt, then down to the target plane. Returns True when the plane was reached
    (False: the episode ended, the push stalled above it for 20 steps, or --max-descent-steps went by)."""
    z_rate_mm = args.z_rate_mm if z_rate_mm is None else z_rate_mm
    xy_tolerance_mm = args.xy_tolerance_mm if xy_tolerance_mm is None else xy_tolerance_mm
    target_offset_mm = args.target_offset_mm if target_offset_mm is None else target_offset_mm
    recent = []
    for i in range(args.max_descent_steps):
        off = hand.offset_mm()
        xy = -off[:2]
        norm = float(np.linalg.norm(xy))
        xy = xy * (args.xy_step_mm / norm) if norm > args.xy_step_mm else xy
        down = 0.0 if (float(np.linalg.norm(off[:2])) > xy_tolerance_mm and off[2] > 12.0) else -z_rate_mm
        hand.step(delta_mm=(xy[0], xy[1], down))
        rows.append(hand.row("descent", len(rows)))
        if hand.status.done:
            return False
        z = hand.offset_mm()[2]
        if z <= target_offset_mm:
            return True
        recent = (recent + [z])[-20:]
        if down and len(recent) == 20 and max(recent) - min(recent) < 0.02 and z < 3.0:         # pushing for 20 steps and not moving: stalled
            return False
    return False


def slope_per_degree(rows, key_index, window_deg):
    """-d(z)/d(clockwise degrees) over the first `window_deg` of the turn, mm per degree (positive = going down)."""
    x = np.array([-r["turned_deg"] for r in rows])
    y = np.array([r["hand_z_mm"] if key_index is None else r["offset_mm"][key_index] for r in rows])
    keep = (x >= 2.0) & (x <= window_deg)
    if keep.sum() < 3:
        return float("nan")
    return float(-np.polyfit(x[keep], y[keep], 1)[0])


def verdict(descent):
    if not np.isfinite(descent):
        return "not measured (the episode ended or the hand did not turn)"
    if abs(descent) < 0.002:
        return "no descent with the turn: the nut does not follow a thread, or something blocks it"
    if 0.003 <= descent <= 0.009:
        return f"descent ~ the thread pitch ({THREAD_PITCH_MM / 360.0:.4f} mm per degree): the thread pulls the nut down"
    if descent > 0.02:
        return "descent far above the thread pitch: the hand is still pushed down while it turns (the IK drift)"
    return "in between: neither no descent nor a thread"


def longest_run(flags):
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def run_one(env, args, label, iterations, hold_z, mode, z_rate_mm=None, xy_tolerance_mm=None, target_offset_mm=None, settle_steps=None, turn_push_mm=0.0):
    env.reset(args.seed)
    hand = Hand(env, args, iterations, hold_z)
    rows = [hand.row("start", 0)]
    reached = None
    settle_steps = args.settle_steps if settle_steps is None else settle_steps
    if mode in ("thread", "success"):
        reached = descend(hand, rows, args, z_rate_mm, xy_tolerance_mm, target_offset_mm)
        for _ in range(settle_steps):
            hand.step()
            rows.append(hand.row("settle", len(rows)))
    first = len(rows)
    turn(hand, rows, "turn", args.air_deg if mode == "air" else args.total_deg, args.rate_deg, push_mm=turn_push_mm)
    turned = rows[first:]
    zs = [r["hand_z_mm"] for r in turned]
    summary = {"label": label, "mode": mode, "ik_iterations": iterations, "hold_z": hold_z, "reached_plane": reached, "turn_steps": len(turned),
               "turned_deg": turned[-1]["turned_deg"] if turned else 0.0,
               "descent_mm_per_deg": slope_per_degree(turned, None, args.fit_deg) if turned else float("nan"),
               "hand_z_change_mm": (zs[-1] - turned[0]["hand_z_mm"]) if turned else 0.0,
               "nut_offset_z_start_mm": turned[0]["offset_mm"][2] if turned else None, "nut_offset_z_end_mm": turned[-1]["offset_mm"][2] if turned else None,
               "settle_creep_mm": (rows[first - 1]["hand_z_mm"] - rows[first - 1 - settle_steps]["hand_z_mm"]) if (mode == "thread" and settle_steps and first - 1 - settle_steps >= 0) else None,
               "inserted_steps": sum(r["inserted"] for r in turned), "longest_inserted_run": longest_run(r["inserted"] for r in turned),
               "first_inserted_turned_deg": next((r["turned_deg"] for r in turned if r["inserted"]), None), "offset_xy_end_mm": turned[-1]["offset_mm"][:2] if turned else None,
               "forge_yaw_end_deg": turned[-1]["forge_yaw_deg"] if turned else None, "inserted_at_end": bool(turned[-1]["inserted"]) if turned else None,
               "hand_xy_end_mm": turned[-1]["hand_xy_mm"] if turned else None}
    summary["verdict"] = verdict(summary["descent_mm_per_deg"])
    if mode == "success":
        ok = summary["longest_inserted_run"] >= args.success_hold_steps
        summary["success"] = ok
        summary["verdict"] = (f"FORGE success reached and kept ({summary['longest_inserted_run']} steps in a row inserted, first at {summary['first_inserted_turned_deg']:.0f} deg turned)" if ok else
                              ("never inserted: " + ("the plane was not reached (stalled above it)" if not reached else "the nut left the plane or the yaw did not get below 0")) if not summary["inserted_steps"] else
                              f"inserted for only {summary['longest_inserted_run']} steps in a row (needs {args.success_hold_steps})")
    return summary, rows


def main(argv=None):
    p = argparse.ArgumentParser(description="TEMPORARY: turn the nut with nobody on the keys and see whether it goes down (see the top of the file).")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--out", default="logs/tmp_thread_check")
    p.add_argument("--seed", type=int, default=100, help="The reset: the operator's seed of the first NutThread demo.")
    p.add_argument("--configs", nargs="+", default=["1", "3", "6", "1+holdz"], help="IK solves per step; '+holdz' also holds the fingertip's z (e.g. 1 3 6 1+holdz).")
    p.add_argument("--rate-deg", type=float, default=1.0, help="Yaw added to the target per step (the client's --yaw-rate-deg).")
    p.add_argument("--total-deg", type=float, default=110.0, help="Clockwise turn of the thread run.")
    p.add_argument("--air-deg", type=float, default=60.0, help="Clockwise turn of the run in the air.")
    p.add_argument("--fit-deg", type=float, default=30.0, help="The descent per degree is fitted on the first degrees of the turn: after that the fingers meet the base of the bolt.")
    p.add_argument("--z-rate-mm", type=float, default=2.0, help="Descent per step (the client's W / S gives 4).")
    p.add_argument("--xy-step-mm", type=float, default=1.5, help="Largest xy move per step towards the bolt.")
    p.add_argument("--xy-tolerance-mm", type=float, default=1.0, help="The hand does not go down while the nut is further than this from the bolt axis (below 12 mm above the target plane).")
    p.add_argument("--target-offset-mm", type=float, default=0.5, help="The descent stops when the z offset is below this (FORGE's success z is 0.75).")
    p.add_argument("--max-descent-steps", type=int, default=150)
    p.add_argument("--success-only", action="store_true", help="Only the three success runs.")
    p.add_argument("--success-xy-mm", type=float, default=0.3, help="Success runs: the nut is centred on the bolt to this before the push.")
    p.add_argument("--success-offset-mm", type=float, default=0.2, help="Success runs: the push goes on until the z offset is below this (the plane is 0, FORGE's success z is 0.75).")
    p.add_argument("--hard-z-rate-mm", type=float, default=4.0, help="Success runs: the harder push (the client's W / S gives 4).")
    p.add_argument("--turn-push-mm", type=float, default=0.3, help="Success runs: the light S held during the turn of the third run (mm per step).")
    p.add_argument("--success-hold-steps", type=int, default=5, help="Steps in a row `inserted` for the demo to end by success (the teleop server's value).")
    p.add_argument("--settle-steps", type=int, default=10, help="Steps with nothing commanded between the descent and the turn.")
    p.add_argument("--yaw-lead-deg", type=float, default=3.0, help="The client's --yaw-lead-deg.")
    p.add_argument("--pos-lead-mm", type=float, default=3.0, help="The client's --pos-lead-mm.")
    p.add_argument("--max-joint-step", type=float, default=0.05)
    p.add_argument("--cmd-gain", type=float, default=1.0)
    args = p.parse_args(argv)

    env = SingleEnv(args.host, args.port, gripper_can_open=False)
    info = env.debug("robot_info")
    print(f"task {info.get('task', '(not told)')}   prompt {env.prompt!r}   seed {args.seed}   (TEMPORARY check, see the top of scripts/demos/tmp_thread_check.py)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, runs = [], {}
    for text in ([] if args.success_only else args.configs):
        iterations, hold_z = parse_config(text)
        for mode in ("air", "thread"):
            label = f"{mode} {text}"
            summary, rows = run_one(env, args, label, iterations, hold_z, mode)
            summaries.append(summary)
            runs[label] = rows
            print(f"{label:16s} turned {summary['turned_deg']:+7.1f} deg  descent {summary['descent_mm_per_deg']:+.4f} mm/deg  hand z {summary['hand_z_change_mm']:+6.2f} mm  "
                  f"nut z offset {summary['nut_offset_z_start_mm']} -> {summary['nut_offset_z_end_mm']}  forge yaw end {summary['forge_yaw_end_deg']}", flush=True)
    success_plans = [("success push {:g}".format(args.z_rate_mm), dict(z_rate_mm=args.z_rate_mm, turn_push_mm=0.0)),
                     ("success push {:g}".format(args.hard_z_rate_mm), dict(z_rate_mm=args.hard_z_rate_mm, turn_push_mm=0.0)),
                     ("success push {:g} + S {:g}".format(args.z_rate_mm, args.turn_push_mm), dict(z_rate_mm=args.z_rate_mm, turn_push_mm=args.turn_push_mm))]
    for label, over in success_plans:
        summary, rows = run_one(env, args, label, 1, True, "success", xy_tolerance_mm=args.success_xy_mm, target_offset_mm=args.success_offset_mm, settle_steps=0, **over)
        summaries.append(summary)
        runs[label] = rows
        print(f"{label:24s} plane reached {summary['reached_plane']}  turned {summary['turned_deg']:+7.1f} deg  nut z offset {summary['nut_offset_z_start_mm']:.2f} -> {summary['nut_offset_z_end_mm']:.2f} mm  "
              f"inserted {summary['inserted_steps']} steps (longest run {summary['longest_inserted_run']})  forge yaw end {summary['forge_yaw_end_deg']:.1f}", flush=True)
    (out / "tmp_thread_check.json").write_text(json.dumps({"args": vars(args), "summaries": summaries, "runs": runs}, indent=1, default=float))
    print(f"\nwritten to {out}/tmp_thread_check.json\n")
    print(f"{'run':24s} {'descent mm/deg':>15s} {'hand z mm':>10s} {'creep mm':>9s}  verdict (a 2 mm thread = {THREAD_PITCH_MM / 360.0:.4f} mm/deg)")
    for s in summaries:
        creep = "" if s["settle_creep_mm"] is None else f"{s['settle_creep_mm']:+.2f}"
        print(f"{s['label']:24s} {s['descent_mm_per_deg']:+15.4f} {s['hand_z_change_mm']:+10.2f} {creep:>9s}  {s['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
