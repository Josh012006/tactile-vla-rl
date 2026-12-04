"""Where does the time of ONE pi0-FAST model call go? (no simulator: a few minutes on a GPU)

    python -m scripts.probe_fast_decode --run <sft run> --step 4000 --obs-file reports/obs_<tag>.npz
    python -m scripts.probe_fast_decode --model pi0_fast --synthetic            # the base model on a fake observation (its strings are not the SFT models')

The real evaluations (150 and 450 steps, K = 100, 7 calls of 15 rows per plan) cost a constant 0.58 s per planned chunk, whatever the share of undecodable chunks (0 % to 5 %), and the SFT
evaluation's `infer_ms` of a 16-row call is the same (5.19 s) when the strings have 11 or 22 tokens on average: the time of a call does not follow the length of the strings. Two
causes were left: (a) the decoding loop does not stop at the end tokens and runs all its `max_decoding_steps` (256), (b) the prefill (948 positions per row, logits over the whole
vocabulary) is most of the call. (a) was the cause: openpi's loop stopped only when every row ended at the SAME step. It is fixed since the openpi fork commit 1769173 (4 Dec. 2026: a per-row `done`,
the loop stops when all rows are done; docs/eval/sft_eval.md section 6.6), so with that commit the first reading below is the expected one. This probe tells the causes apart: ONE call of `--rows` identical rows (default 15, the size of a real call: 100 rows in calls of at most 16) is timed for
several decoding limits (`max_decoding_steps`, default 1 16 32 64 128 256), after a first call that compiles (every limit is its own compilation). Per limit it prints the median / min / max of the
call in ms and the strings the model wrote (mean and max length, how many were cut by the limit, how many could not be decoded). Then, between consecutive limits, the ms per extra decoding step.
How to read it, with strings that end at about 12 to 35 tokens:
  - the time is flat from the limit 64 (or 32) up to 256: the loop stops at the end tokens, the decoding is not the cost, the prefill is (b);
  - the time grows linearly up to 256 (the ms per step stays the same): the loop runs all its steps (a), and a lower limit or an early stop removes that part.
The rows are all the same observation, so all the strings are the same length: a real call stops at its LONGEST string, which can only make it longer, never shorter. Use a real observation of the
run's task (`--obs-file`, saved by scripts/probe_vla.py as reports/obs_<tag>.npz) with a trained checkpoint: the base model on noise writes long strings and would blur the reading.
The report is stored in reports/probe_fast_decode_<tag>.json. Run it through jobs/job_probe_fast_decode.sh.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from typing import Dict, List

import numpy as np

from scripts.eval_sft import discover_checkpoints, find_run_dir, run_seed, with_deterministic_xla
from scripts.probe_determinism import PROMPT, synthetic_obs
from scripts.probe_eval_parallel import probe_tag
from scripts.probe_vla import env_obs_of, load_obs
from scripts.sft import enable_compilation_cache
from src.envs import protocol as P
from src.eval.sweep import gpu_name
from src.models.interface import ROOT, load_model_cfg


def rows_obs(single: Dict[str, np.ndarray], rows: int, jitter: float = 0.0) -> Dict[str, np.ndarray]:
    """`rows` copies of an observation of one environment (the env's format). With `jitter` (rad) every row gets its own joint position (the first one is kept as it is): the state is written
    in the prompt of pi0-FAST, so the rows then differ and so do the strings the model writes, as in a real batch of 100 different environments."""
    out = {k: np.repeat(v, rows, axis=0) for k, v in single.items()}
    if jitter > 0:
        q = out[P.JOINT_POSITION]
        noise = np.random.default_rng(0).normal(0.0, jitter, q.shape).astype(q.dtype)
        noise[0] = 0.0
        out[P.JOINT_POSITION] = q + noise
    return out


def slopes(measured: List[dict]) -> List[dict]:
    """Milliseconds per extra decoding step between consecutive limits that were measured (sorted by limit)."""
    ok = sorted((r for r in measured if "median_ms" in r), key=lambda r: r["limit"])
    return [{"from": a["limit"], "to": b["limit"], "ms_per_step": (b["median_ms"] - a["median_ms"]) / (b["limit"] - a["limit"])} for a, b in zip(ok, ok[1:])]


def measure_limit(base, seed: int, checkpoint, limit: int, obs: dict, prompt: str, rows: int, repeats: int, max_rows=None) -> dict:
    """One `plan` of `rows` rows for the decoding limit `limit` (one model call, or several of at most `max_rows` rows): the first call (compilation included) then `repeats` timed ones.
    Two times per plan: the model's (`infer_ms`, the calls only) and the whole `plan` (`wall_ms`: copies, input transforms, stacking, output transforms, as the evaluation sees it)."""
    from src.algos import sft as sft_mod
    from src.models.openpi_policy import OpenPIPolicy
    base.policy._sample_kwargs["max_decoding_steps"] = int(limit)          # noqa: SLF001  read when the sampler is built: each limit needs its own policy object
    policy = OpenPIPolicy(base.policy, base.train_cfg, base.cfg, seed)
    policy.max_rows = max_rows
    if checkpoint is not None:
        sft_mod.load_checkpoint(policy, checkpoint)
    try:
        t0 = time.monotonic()
        policy.plan(obs, prompt, pad_to=rows)
        first_s = time.monotonic() - t0
        policy.decode_stats.reset()
        times, walls = [], []
        for _ in range(repeats):
            t1 = time.monotonic()
            times.append(policy.plan(obs, prompt, pad_to=rows).infer_ms)
            walls.append(1e3 * (time.monotonic() - t1))
    except Exception as e:  # noqa: BLE001  a limit the model refuses is a result, not a crash
        return {"limit": limit, "error": repr(e)}
    finally:
        stats = policy.decode_stats.summary()
        del policy
        gc.collect()
    return {"limit": limit, "first_s": round(first_s, 1), "median_ms": statistics.median(times), "min_ms": min(times), "max_ms": max(times), "calls_ms": times, "wall_median_ms": statistics.median(walls), "walls_ms": walls,
            "tokens_mean": stats["tokens_mean"], "tokens_max": stats["tokens_max"], "cut": stats["no_eos"], "failed": stats["failed"], "chunks": stats["chunks"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="pi0_fast", help="configs/model/<name>.yaml of the base model, when no --run is given (default pi0_fast)")
    ap.add_argument("--run", help="an SFT run (folder name or path): its model YAML and, with --step, its trained parameters")
    ap.add_argument("--step", type=int, help="checkpoint of --run (0 = the run's initial state)")
    ap.add_argument("--obs-file", help="an observation saved by scripts/probe_vla.py (reports/obs_<tag>.npz); without it a synthetic one (--synthetic)")
    ap.add_argument("--synthetic", action="store_true", help="a fake observation (random images)")
    ap.add_argument("--rows", type=int, default=15, help="rows of the plan (default 15: a real call of the evaluation; 100 = a whole plan of the evaluation, with --max-rows 16)")
    ap.add_argument("--jitter", type=float, default=0.0, help="rad: noise (std) added to the joint position of each row, so that the rows differ like the environments of a real batch (default 0: identical rows)")
    ap.add_argument("--max-rows", type=int, help="most rows of one model call: a larger plan is split in equal calls (the evaluation's --model-batch, 16 for pi0-FAST); default: no split")
    ap.add_argument("--limits", type=int, nargs="+", default=[1, 16, 32, 64, 128, 256], help="values of max_decoding_steps to time (default 1 16 32 64 128 256)")
    ap.add_argument("--repeats", type=int, default=3, help="timed calls per limit after the first, which compiles (default 3)")
    args = ap.parse_args(argv)
    if (args.obs_file is None) == (not args.synthetic):
        raise SystemExit("give exactly one of --obs-file and --synthetic")
    if (args.run is None) != (args.step is None):
        raise SystemExit("--run and --step go together")
    if min(args.limits) < 1 or args.rows < 1 or args.repeats < 1:
        raise SystemExit("--limits, --rows and --repeats must be 1 or more")

    checkpoint, seed = None, 0
    if args.run:
        run_dir = find_run_dir(args.run)
        config = json.loads((run_dir / "config.json").read_text())
        cfg, seed = config["model_cfg"], run_seed(config)
        if args.step != 0:
            found = discover_checkpoints(run_dir)
            if args.step not in found:
                raise SystemExit(f"--step {args.step} not found among the checkpoints of {run_dir}: {sorted(found)}")
            checkpoint = found[args.step]
    else:
        cfg = load_model_cfg(args.model)

    if args.obs_file:
        row = load_obs(args.obs_file)
        single, prompt = env_obs_of(row), str(row["prompt"])
    else:
        single, prompt = synthetic_obs(0), PROMPT
    obs = rows_obs(single, args.rows, args.jitter)

    os.environ["XLA_FLAGS"] = with_deterministic_xla(os.environ.get("XLA_FLAGS", ""))             # as the evaluation
    enable_compilation_cache()
    from src.models import load_model
    base = load_model(cfg, seed=seed)
    if getattr(base, "_fast", None) is None:
        raise SystemExit(f"{cfg.get('name')} is not a pi0-FAST model: this probe is about its token decoding")
    print(f"decoding probe of {cfg.get('name')} on {gpu_name()}: {args.rows} rows ({'identical' if args.jitter <= 0 else f'joint jitter {args.jitter} rad'}) in a plan of calls of at most {args.max_rows or args.rows} rows, prompt {prompt!r}, "
          f"checkpoint {checkpoint if checkpoint else 'none (initial state)'}", flush=True)

    measured = []
    print(f"{'limit':>6} {'first (s)':>10} {'median ms':>10} {'min':>8} {'max':>8} {'tokens mean/max':>16} {'cut':>5} {'undecodable':>12} {'whole plan ms':>14}", flush=True)
    for limit in sorted(set(args.limits)):
        r = measure_limit(base, seed, checkpoint, limit, obs, prompt, args.rows, args.repeats, args.max_rows)
        measured.append(r)
        if "error" in r:
            print(f"{limit:>6}  FAILED: {r['error']}", flush=True)
            continue
        print(f"{limit:>6} {r['first_s']:>10} {r['median_ms']:>10.0f} {r['min_ms']:>8.0f} {r['max_ms']:>8.0f} {r['tokens_mean']:>10.1f}/{r['tokens_max']:<5} {r['cut']:>5} {r['failed']:>6}/{r['chunks']:<5} {r['wall_median_ms']:>14.0f}", flush=True)
    per_step = slopes(measured)
    print("\nms per extra decoding step between consecutive limits: " + ", ".join(f"{s['from']}->{s['to']}: {s['ms_per_step']:.1f}" for s in per_step), flush=True)

    tag = probe_tag(cfg.get("name", args.model), time.strftime("%Y%m%d_%H%M%S"), os.environ.get("SLURM_JOB_ID"))
    path = ROOT / "reports" / f"probe_fast_decode_{tag}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"model": cfg.get("name"), "gpu": gpu_name(), "xla_flags": os.environ.get("XLA_FLAGS", ""), "run": args.run, "step": args.step, "checkpoint": str(checkpoint) if checkpoint else None,
                                "observation": args.obs_file or "synthetic", "rows": args.rows, "max_rows": args.max_rows, "jitter": args.jitter, "repeats": args.repeats, "measured": measured, "ms_per_step": per_step}, indent=1))
    print(f"report: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
