"""Per-channel statistics of the touch signals of a demonstration set, for the controls and the alterations of the taxels.

    python -m scripts.demos.compute_touch_stats --demos-dir demos/isaaclab/ForgePegInsert_Robotiq_teleop --output assets/touch_stats/peg_insert/teleop.json --max-episodes 50

Writes `--output` (src/touch/stats.py describes the file): for the wrist force (3), the gripper effort (1) and the taxels (56), the mean and the standard deviation of every channel over all the
steps of the first `--max-episodes` episodes (0 = all), in raw units and after the map the models read (sign(x) * log1p(|x|)). No GPU, no model, no images: only the touch arrays of the
ep_*.npz files are read.

What needs it (nothing else does; the real signals, `zeros` and `shuffled` use no file):
    input: constant         (model YAML, `action_head.input: constant` + `action_head.touch_stats: <this file>`): the mean of each channel, after the map, is what the model is given
    touch_perturb           (SFT config) and --touch-perturb (scripts/eval_sft.py): the noise is a multiple of the standard deviation of each taxel, raw
One file per demonstration SET, whatever the model: assets/touch_stats/<task>/<set>.json (`peg_insert`, `nut_thread`, `gear_mesh`; `teleop`, `scripted`, `noisy`). The alterations of an
evaluation use the file of the demonstrations the models were trained on (the teleop ones, docs/studies/touch_experiments.md).

It prints, per signal, the range of the standard deviations and the number of channels that never move (a pad that never touches anything: it has a zero standard deviation, and noise
proportional to it is zero too).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.touch import stats as touch_stats  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos-dir", required=True, metavar="DIR", help="a folder of ep_*.npz (e.g. demos/isaaclab/ForgePegInsert_Robotiq_teleop)")
    ap.add_argument("--output", required=True, metavar="FILE", help="the file to write (e.g. assets/touch_stats/peg_insert/teleop.json)")
    ap.add_argument("--max-episodes", type=int, default=0, metavar="N", help="the first N episodes of the folder (0 = all); give the `num_demos` of the SFT (50) so that the statistics are those of the training set")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = ap.parse_args(argv)

    folder = Path(args.demos_dir) if Path(args.demos_dir).is_absolute() else ROOT / args.demos_dir
    out = touch_stats.resolve(args.output)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists: --force overwrites it")
    if args.max_episodes < 0:
        raise SystemExit("--max-episodes must be >= 0")
    try:
        stats = touch_stats.compute_for_folder(folder, args.max_episodes, source=args.demos_dir)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    stats.save(out)
    print(f"{stats.episodes} episodes, {stats.steps} steps of {folder}")
    for name in touch_stats.SIGNALS:
        if not stats.has(name):
            print(f"  {name:12s} not in these demonstrations")
            continue
        s = stats.signals[name]
        still = int(np.sum(s["raw_std"] == 0))
        print(f"  {name:12s} {len(s['raw_std']):3d} channels   raw std {s['raw_std'].min():.4g} .. {s['raw_std'].max():.4g}   mean after the map {s['log_mean'].min():.4g} .. {s['log_mean'].max():.4g}"
              f"   channels that never move: {still}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
