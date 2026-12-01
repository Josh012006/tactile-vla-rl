"""What flies away in the long run? (needs a running env server of N environments; GPU node)

tests/test_isaac_fidelity.py::test_long_run_is_stable holds every robot where it is (plus a little noise) for 2.2 episodes and asserts the held object
never gets 1 m away from its socket. NutThread fails it (offset 4.5 to 5.4 m, also with finger_effort=3). This runs the SAME loop and records, at every step
and for every environment, the offset (what the test reads), the held object's position, the fingertip's position and the finger opening, so that the
first environment and step where the offset passes `--threshold` can be told apart:
  - the held object left the hand (the hand stays where it was, the object is far from it),
  - the hand itself moved (the fingertip is far from where it began),
  - neither: the held object is near the hand but the offset is large, i.e. the fixed asset (bolt / socket) moved.
and whether it happened in one step (a contact explosion) or over many (a drift). `--noise 0` runs it without the 0.01 of the test's action noise.

    # in the salloc session, a server of 4 environments (what the tests use):
    ENV_CONFIG=configs/task/nut_thread_forge.yaml bash jobs/env_server.sh --set num_envs=4 --set server_port=8102 > logs/probe_long_run_server.log 2>&1 &
    until grep -q "\\[env_server\\] ready" logs/probe_long_run_server.log; do sleep 5; done
    source .venv/bin/activate
    python -m scripts.probe_long_run --port 8102 --noise 0.01 --out reports/long_run_nut_noise0.01.json
    python -m scripts.probe_long_run --port 8102 --noise 0    --out reports/long_run_nut_noise0.json
`--prelude next_round` first does the three resets of test_next_round_is_the_next_seed: the long run fails after that test (and only after it) in the
Isaac tests of NutThread, and passes on a fresh server.
Whatever happens, the report also holds how every environment holds its object at the start of each episode (`episode_starts`): two runs (with and
without `--prelude`, with another `--noise` or server setting) can be compared at the start of the episode where one of them loses the object.
The result is printed and written to `--out` (the step-by-step record of the environments that flew, 12 steps before and 5 after).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np

from src.envs import protocol as P


def first_exceedance(norm: np.ndarray, threshold: float) -> list[Optional[int]]:
    """(T, N) offset norms -> for every environment the first step where it is above `threshold` (None if never)."""
    out: list[Optional[int]] = []
    for e in range(norm.shape[1]):
        hit = np.flatnonzero(norm[:, e] > threshold)
        out.append(int(hit[0]) if len(hit) else None)
    return out


def diagnose(offset: np.ndarray, held: np.ndarray, tip: np.ndarray, width: np.ndarray, *, threshold: float, max_steps: int, before: int = 12, after: int = 5) -> dict:
    """The record of what happened. offset / held / tip: (T, N, 3), width: (T, N). Pure numpy (tests/test_tasks.py checks it on synthetic data)."""
    norm = np.linalg.norm(offset, axis=-1)
    report = {"steps": int(offset.shape[0]), "num_envs": int(offset.shape[1]), "threshold_m": threshold, "max_offset_m": float(norm.max()), "envs": {}}
    for e, k in enumerate(first_exceedance(norm, threshold)):
        if k is None:
            continue
        hand_moved = float(np.linalg.norm(tip[k, e] - tip[0, e]))
        gap = float(np.linalg.norm(held[k, e] - tip[k, e]))                                   # the held object from the fingertip, m
        if gap > 0.15:
            who = "the held object left the hand (the fingertip is where it was, the object is far from it)" if hand_moved < 0.15 else "both the object and the hand are far from where they began"
        elif hand_moved > 0.15:
            who = "the hand itself moved"
        else:
            who = "neither the object nor the hand: the FIXED asset (bolt / socket) moved"
        lo, hi = max(0, k - before), min(offset.shape[0], k + after + 1)
        report["envs"][str(e)] = {
            "first_step": k, "episode_step_if_full_episodes": k % max_steps, "episode": k // max_steps,
            "who": who, "jump_m_in_one_step": float(norm[k, e] - norm[max(k - 1, 0), e]), "offset_norm_m_at_step": float(norm[k, e]),
            "hand_moved_m": hand_moved, "object_from_fingertip_m": gap, "finger_width_at_step": float(width[k, e]), "finger_width_at_start": float(width[0, e]),
            "record": [{"step": int(s), "offset_norm": float(norm[s, e]), "held": held[s, e].round(4).tolist(), "tip": tip[s, e].round(4).tolist(), "finger_width": float(width[s, e])}
                       for s in range(lo, hi)],
        }
    return report


def episode_starts(held: np.ndarray, tip: np.ndarray, width: np.ndarray, *, max_steps: int, after: tuple[int, ...] = (0, 5, 20, 40)) -> list[dict]:
    """How every environment holds its object at the start of each episode, to compare two runs: for each episode (a step that is a multiple
    of `max_steps`) and each k in `after`, the held object minus the fingertip (mm, env frame) and the finger opening (mm), at that step + k.
    held / tip: (T, N, 3) m, width: (T, N) m. Pure numpy (tests/test_tasks.py checks it on synthetic data)."""
    out = []
    for episode, s in enumerate(range(0, held.shape[0], max_steps)):
        rows = {}
        for k in after:
            if s + k < held.shape[0]:
                rows[str(k)] = {"object_minus_fingertip_mm": ((held[s + k] - tip[s + k]) * 1e3).round(2).tolist(),
                                "finger_width_mm": (width[s + k] * 1e3).round(3).tolist()}
        out.append({"episode": episode, "step": s, "after": rows})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--noise", type=float, default=0.01, help="std of the Gaussian noise added to the hold action (the test: 0.01)")
    p.add_argument("--steps", type=int, default=None, help="default: 2.2 episodes, as the test")
    p.add_argument("--threshold", type=float, default=0.3, help="offset (m) from which an environment counts as having flown away")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prelude", choices=["none", "next_round"], default="none",
                   help="resets done on the server before the run. next_round: what tests/test_isaac_fidelity.py::test_next_round_is_the_next_seed does "
                        "(reset(seed=7, round=3), reset() with no argument, reset(seed=7, round=4)), the test that precedes the long run in the file")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    from src.envs.client import VectorEnvClient
    from src.envs.collect import Collector

    env = VectorEnvClient([(args.host, args.port)], connect_timeout_s=60)
    max_steps = int(env.spec.max_steps)
    steps = args.steps if args.steps is not None else int(2.2 * max_steps)
    rng = np.random.default_rng(0)
    hold = {"v": None}
    rec = {"offset": [], "held": [], "tip": [], "width": []}

    def policy(obs):
        if hold["v"] is None:
            hold["v"] = env.hold_actions()
        rec["offset"].append(np.asarray(obs[P.PEG_SOCKET_OFFSET], dtype=np.float64))
        rec["held"].append(np.asarray(env.debug("peg_pose")[0]["pos"], dtype=np.float64))
        rec["tip"].append(np.asarray(env.debug("fingertip_pose")[0]["pos"], dtype=np.float64))
        rec["width"].append(np.asarray(env.debug("finger_width")[0], dtype=np.float64).reshape(-1))
        return hold["v"] + rng.normal(0, args.noise, hold["v"].shape).astype(np.float32)

    if args.prelude == "next_round":
        env.reset(seed=7, round=3)
        env.reset()
        env.reset(seed=7, round=4)
    print(f"{steps} steps of {env.spec.num_envs} environments, noise {args.noise}, max_steps {max_steps}, prelude {args.prelude}", flush=True)
    Collector(env, policy, mode="steps", store_next_obs=False, seed=args.seed).collect(steps)
    report = diagnose(np.stack(rec["offset"]), np.stack(rec["held"]), np.stack(rec["tip"]), np.stack(rec["width"]), threshold=args.threshold, max_steps=max_steps)
    report["noise"], report["prelude"] = args.noise, args.prelude
    report["starts"] = episode_starts(np.stack(rec["held"]), np.stack(rec["tip"]), np.stack(rec["width"]), max_steps=max_steps)
    for ep in report["starts"]:                                   # compact view of the hold at the start of each episode, one line per environment
        for k, row in ep["after"].items():
            print(f"  episode {ep['episode']} (step {ep['step']}) +{k:>2s} steps:  " + "  ".join(
                f"env{e}: obj-tip {d[0]:6.1f} {d[1]:6.1f} {d[2]:6.1f} mm, width {w:6.2f} mm"
                for e, (d, w) in enumerate(zip(row["object_minus_fingertip_mm"], row["finger_width_mm"]))))
    print(f"largest offset over the run: {report['max_offset_m']:.3f} m;  {len(report['envs'])} of {report['num_envs']} environments above {args.threshold} m")
    for e, r in report["envs"].items():
        print(f"  env {e}: step {r['first_step']} (episode {r['episode']}, step {r['episode_step_if_full_episodes']} of it): {r['who']}; "
              f"jump {r['jump_m_in_one_step']:.3f} m in one step, hand moved {r['hand_moved_m']*1e3:.0f} mm, finger width {r['finger_width_at_start']:.4f} -> {r['finger_width_at_step']:.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))
        print("written:", args.out)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
