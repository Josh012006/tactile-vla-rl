"""Does the cost of a reset, or the memory of the server, drift over many resets? (needs Isaac Lab + GPU)

    sbatch jobs/job_isaac_tests.sh tests/test_isaac_reset_drift.py --isaac-config configs/task/nut_thread_forge.yaml --isaac-set reset_rebuild=2
    sbatch jobs/job_isaac_tests.sh tests/test_isaac_reset_drift.py --isaac-config configs/task/nut_thread_forge.yaml        # the same without the rebuild
    DRIFT_NUM_ENVS=16 DRIFT_RESETS=100 DRIFT_EVERY=10 DRIFT_TAG=rb2 ...                                                       # the defaults

Why: `reset_rebuild` creates the PhysX scene again (2 times per reset with reset_passes: 2). tests/test_isaac_cost.py saw no memory growth over
about 20 such recreations; a training runs thousands of rounds, so a leak of a few MiB per recreation would matter. This test runs
DRIFT_RESETS rounds on ONE fresh server: reset(seed=i, round=i), then 3 hold steps (a reset is always followed by steps), and every
DRIFT_EVERY rounds it reads the memory of the server process (NVML) and the mean reset time of the block.

MEASUREMENT, no threshold. Reported: the table (round, mean reset s of the block, process MiB, device MiB), the linear slope of both
(from the second block on: the first one allocates lazily built tensors) and the total change; JSON in reports/reset_drift_<tag>.json.
Reading: a slope of the process memory around 0 (a few tenths of a MiB per round at most) and of the reset time around 0 = no drift.
Run it with and without `reset_rebuild=2`: what the second run shows too is not the rebuild's.
"""
import json
import os
import time

import numpy as np
import pytest

pytestmark = pytest.mark.isaac

N = int(os.environ.get("DRIFT_NUM_ENVS", "16"))
RESETS = int(os.environ.get("DRIFT_RESETS", "100"))
EVERY = int(os.environ.get("DRIFT_EVERY", "10"))
HOLD_STEPS = 3


def slope(x, y):
    """Least-squares slope of y against x (0.0 if fewer than 2 points)."""
    if len(x) < 2:
        return 0.0
    return float(np.polyfit(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), 1)[0])


def test_resets_do_not_drift(isaac_pool, reports_dir):
    assert RESETS >= 3 * EVERY, f"DRIFT_RESETS={RESETS} must be at least 3 x DRIFT_EVERY={EVERY} (the first block is not counted, a slope needs two more)"
    srv = isaac_pool.get(N, fresh=True)
    rows, block = [], []
    with srv.client() as env:
        action = env.hold_actions()
        for i in range(RESETS):
            t0 = time.perf_counter()
            env.reset(seed=i, round=i)
            block.append(time.perf_counter() - t0)
            for _ in range(HOLD_STEPS):
                env.step(action, auto_reset=False)
            if (i + 1) % EVERY == 0:
                vram = env.debug("vram")[0]
                rows.append({"rounds_done": i + 1, "reset_s_mean": float(np.mean(block)), "reset_s_max": float(np.max(block)),
                             "process_mib": float(vram["process_mib"]), "device_used_mib": float(vram["device_used_mib"])})
                block = []
                print(f"  rounds {rows[-1]['rounds_done']:4d}   reset {rows[-1]['reset_s_mean']:6.2f} s (max {rows[-1]['reset_s_max']:6.2f})"
                      f"   process {rows[-1]['process_mib']:8.1f} MiB   device {rows[-1]['device_used_mib']:8.1f} MiB", flush=True)
    steady = rows[1:]                     # the first block builds FORGE's lazily created tensors and the camera buffers
    x = [r["rounds_done"] for r in steady]
    result = {"num_envs": N, "rounds": RESETS,
              "table": rows,
              "process_mib_per_round": slope(x, [r["process_mib"] for r in steady]),
              "device_mib_per_round": slope(x, [r["device_used_mib"] for r in steady]),
              "reset_s_per_round": slope(x, [r["reset_s_mean"] for r in steady]),
              "process_mib_change": steady[-1]["process_mib"] - steady[0]["process_mib"],
              "reset_s_change": steady[-1]["reset_s_mean"] - steady[0]["reset_s_mean"]}
    print(f"\nN={N}, {RESETS} rounds, from round {steady[0]['rounds_done']} on:  process memory {result['process_mib_per_round']:+.3f} MiB/round "
          f"({result['process_mib_change']:+.1f} MiB in all)   device {result['device_mib_per_round']:+.3f} MiB/round   "
          f"reset time {result['reset_s_per_round']:+.5f} s/round ({result['reset_s_change']:+.2f} s in all)", flush=True)
    (reports_dir / f"reset_drift_{os.environ.get('DRIFT_TAG', 'last')}.json").write_text(json.dumps(result, indent=2))
