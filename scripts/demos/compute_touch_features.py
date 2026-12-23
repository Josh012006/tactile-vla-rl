"""Statistics of the EXTRACTED touch features of a demonstration set (src/touch/extract.py, docs/touch/features.md). CPU, no model, no image: it reads the `tactile` and `ft_force`
arrays of the ep_*.npz files only.

    python -m scripts.demos.compute_touch_features --demos-dir demos/isaaclab/Whiteboard_Robotiq_teleop --output assets/touch_features/whiteboard_wipe/teleop.json --max-episodes 100

Writes the file the model YAML names in `action_head.feature_stats` (z-scores of the features and the normal axis of the wrist force: src/touch/feature_stats.py), one per task and
demonstration set. Every step of every episode counts once, with the window built the way the training set and the rollouts build it.

What it prints is what the survey of docs/touch/features.md is made of:
  * the wrist-force axis it takes as the normal one (the axis with the largest |mean|) and the mean and std of the three axes;
  * per feature: the mean of its channels' std (how much it moves), the share of its channels that never move, and ETA2, the share of its variance that the progress of the episode
    explains (10 bins of step / (T - 1)): near 0 = the feature does not depend on the phase of the task, near 1 = it is a clock;
  * with --survey FILE: the mean of every channel in each progress bin, as JSON, for the figures.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.touch import extract as X  # noqa: E402
from src.touch import feature_stats as FS  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos-dir", required=True, metavar="DIR", help="a folder of ep_*.npz (e.g. demos/isaaclab/Whiteboard_Robotiq_teleop)")
    ap.add_argument("--output", required=True, metavar="FILE", help="the file to write (e.g. assets/touch_features/whiteboard_wipe/teleop.json)")
    ap.add_argument("--max-episodes", type=int, default=0, metavar="N", help="the first N episodes (0 = all); give the `num_demos` of the SFT so that the statistics are those of the training set")
    ap.add_argument("--survey", metavar="FILE", help="also write the mean of every feature channel per progress bin (JSON)")
    ap.add_argument("--survey-bins", type=int, default=10, metavar="B", help="progress bins of the survey (default 10)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = ap.parse_args(argv)

    folder = Path(args.demos_dir) if Path(args.demos_dir).is_absolute() else ROOT / args.demos_dir
    out = FS.resolve(args.output)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists: --force overwrites it")
    if args.max_episodes < 0 or args.survey_bins < 1:
        raise SystemExit("--max-episodes must be >= 0 and --survey-bins >= 1")
    try:
        stats, survey = FS.compute_for_folder(folder, args.max_episodes, source=args.demos_dir, survey_bins=args.survey_bins)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    stats.save(out)

    print(f"{stats.episodes} episodes, {stats.steps} steps of {folder}   (window {X.WINDOW} steps, contact floor {X.CONTACT_FLOOR_N} N)")
    if stats.force_raw_mean is not None:
        print(f"wrist force raw mean (x, y, z): {np.round(stats.force_raw_mean, 3).tolist()}  -> normal axis = {'xyz'[stats.normal_axis]} (the largest |mean|)")
    print(f"{'feature':18s} {'size':>4s} {'mean std':>9s} {'static':>7s} {'eta2':>6s}   note")
    for f in X.FEATURES:
        if survey is None or f.name not in survey:
            print(f"{f.name:18s} {f.size:4d}   not computed (the demonstrations lack the signal)")
            continue
        sd = survey[f.name]["overall_std"]
        eta2 = survey[f.name]["eta2"]
        static = float(np.mean(sd < X.STD_MIN))
        print(f"{f.name:18s} {f.size:4d} {sd.mean():9.4f} {100 * static:6.0f}% {eta2.mean():6.2f}   {f.doc}")
    if args.survey and survey is not None:
        path = Path(args.survey) if Path(args.survey).is_absolute() else ROOT / args.survey
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"source": args.demos_dir, "episodes": stats.episodes, "steps": stats.steps, "bins": args.survey_bins, "normal_axis": stats.normal_axis,
                                    "features": {n: {k: [[float(x) for x in row] for row in np.atleast_2d(v)] if k == "bin_mean" else [float(x) for x in np.ravel(v)] for k, v in d.items()}
                                                 for n, d in survey.items()}}) + "\n")
        print(f"survey: {path}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
