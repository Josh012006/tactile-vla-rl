"""GearMesh: how many starts of the FIXED evaluation are invalid (the gear is held too high in the fingers, the task cannot go on from it).

    sbatch jobs/job_demos.sh eval_starts --task gear_mesh --seed 42 --n-episodes 500 --envs-per-server 100

It plays NO episode: it only resets the rounds of the evaluation and reads where the gear is. The evaluation's start of episode i is environment `i % K` of round `i // K` of the master `--seed`, from a
FRESH server of K = `--envs-per-server` environments (scripts/eval_sft.py; docs/eval/sft_eval.md section 2; docs/envs/isaaclab_env.md N2: the start depends on (seed, round, num_envs, environment)). So the job starts
its server with that many environments, from the task's YAML as the evaluation reads it, and resets round 0, 1, ... with `reset(seed, round)` exactly as the evaluation does. Pass the SAME --seed, --n-episodes and
--envs-per-server as the evaluation (a different K gives other starts), and use the same GPU model (L40S: the starts are bit-identical on one kind of GPU only, N4). An evaluation made with `--env-set` options needs the
same options on this server: DEMO_SERVER_SETS="--set key=value" sbatch --export=ALL jobs/job_demos.sh eval_starts ...

A start is invalid when the gear is not in the hand: less than 15 mm or more than 30 mm below the fingertip, or the finger bodies less than 60 mm apart (src/envs/isaaclab/gear_lowering.py held_ok; since 7 Dec. 2026, before: height only; docs/demos/demos.md). Nothing is corrected: the evaluation keeps these episodes and records for each of them `start_grasp_mm` and
`start_valid`. Printed: per round, the invalid episodes (episode index, environment, grasp in mm), the total, and where the gears of the valid starts sit. `--out` writes every episode's grasp and validity as JSON.
About 6 minutes with 5 rounds of 100 environments (server start-up about 3 minutes, a reset of 100 environments about 30 s).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.envs.client import VectorEnvClient
from src.eval.episodes import DEFAULT_SEED


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="GearMesh: invalid starts among the episodes of the fixed evaluation (see the top of the file).")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"the evaluation's master seed (default {DEFAULT_SEED}, scripts/eval_sft.py)")
    p.add_argument("--n-episodes", type=int, default=500, help="the evaluation's number of episodes per checkpoint")
    p.add_argument("--envs-per-server", type=int, default=100, metavar="K", help="the evaluation's K; the server of this job must run as many environments (the job takes it from here)")
    p.add_argument("--out", default="", help="write every episode's grasp and validity to this JSON file")
    args = p.parse_args(argv)

    env = VectorEnvClient([(args.host, args.port)])
    k = env.num_envs
    if k != args.envs_per_server:
        raise SystemExit(f"the server runs {k} environments, --envs-per-server is {args.envs_per_server}: the starts of the evaluation are those of a server with {args.envs_per_server} (docs/envs/isaaclab_env.md N2)")
    rounds = math.ceil(args.n_episodes / k)
    grasp, valid, fingers = np.full(args.n_episodes, np.nan), np.zeros(args.n_episodes, bool), np.full(args.n_episodes, np.nan)
    print(f"evaluation of {args.n_episodes} episodes, master seed {args.seed}, {k} environments per server: {rounds} round(s), episode i = environment i % {k} of round i // {k}", flush=True)
    for batch in range(rounds):
        res = env.reset(seed=args.seed, round=batch)
        if res.start is None:
            raise SystemExit("this server does not report its starts (GearMesh only; or an old version of the server: restart it from the current code)")
        ids = np.arange(batch * k, min((batch + 1) * k, args.n_episodes))
        grasp[ids], valid[ids] = res.start["start_grasp_mm"][:len(ids)], res.start["start_valid"][:len(ids)]
        if "start_fingers_mm" in res.start:                       # servers since 7 Dec. 2026: the finger distance the validity was judged on
            fingers[ids] = res.start["start_fingers_mm"][:len(ids)]
        bad = ids[~valid[ids]]
        print(f"round {batch}: {len(bad)} invalid of {len(ids)}" + ("".join(f"\n    episode {i:>4} (environment {i % k:>3}): grasp {grasp[i]:>7.2f} mm, fingers {fingers[i]:>5.1f} mm" for i in bad)), flush=True)
    n_bad = int((~valid).sum())
    good = grasp[valid]
    print(f"\ninvalid starts: {n_bad} of {args.n_episodes} ({100 * n_bad / args.n_episodes:.1f} %); the evaluation's episodes {[int(i) for i in np.flatnonzero(~valid)]}")
    if len(good):
        print(f"valid starts: grasp from {good.min():.2f} to {good.max():.2f} mm, median {np.median(good):.2f} mm")
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"master_seed": args.seed, "n_episodes": args.n_episodes, "envs_per_server": k, "n_invalid": n_bad,
                                    "invalid_episodes": [int(i) for i in np.flatnonzero(~valid)], "start_grasp_mm": [float(g) for g in grasp],
                                    "start_valid": [bool(v) for v in valid], "start_fingers_mm": [None if np.isnan(f) else float(f) for f in fingers]}, indent=1))
        print(f"written: {path}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
