"""Do the demonstrations contain wrist images that are not a view from the hand? (CPU, numpy only; seconds for hundreds of episodes)

    python -m scripts.demos.check_wrist_images --demos-dir demos/isaaclab/ForgeNutThread_Robotiq_teleop
    python -m scripts.demos.check_wrist_images --demos-dir demos/isaaclab/ForgeGearMesh_Robotiq_scripted --pattern 'ep_*.npz' --threshold 30

Reads the `wrist_image` array of every matching .npz (the teleop client and collect_waypoint_demos.py both save it) and scores every frame with
src/envs/wrist_check.py. Prints one line per episode: its number of frames, how many are wrong, the first and the last wrong frame, the worst score.
An episode with wrong frames is listed at the end (a wrong view lasts for a whole episode in what was seen; a partial one is reported as such).
Exit code 1 if any episode has a wrong frame, so that it can sit in a script before the norm statistics / SFT.
Only valid for the Robotiq wrist camera.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from src.envs.wrist_check import DEFAULT_THRESHOLD, load_reference, wrist_scores


def scan(path, reference, threshold):
    """(frames, wrong frames, first wrong, last wrong, worst score) of one .npz."""
    with np.load(path) as data:
        images = data["wrist_image"]
    scores = wrist_scores(images, reference)
    wrong = np.flatnonzero(scores > threshold)
    return len(scores), len(wrong), (int(wrong[0]) if len(wrong) else -1), (int(wrong[-1]) if len(wrong) else -1), float(scores.max())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--demos-dir", required=True, help="Folder with the .npz demos.")
    p.add_argument("--pattern", default="*.npz", help="Glob of the files to check (default: every .npz, failures included).")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help=f"Score above which a frame is wrong (grey levels, default {DEFAULT_THRESHOLD}).")
    args = p.parse_args(argv)
    files = sorted(Path(args.demos_dir).glob(args.pattern))
    if not files:
        raise SystemExit(f"no file {args.pattern} in {args.demos_dir}")
    reference = load_reference()
    bad, checked = [], 0
    for f in files:
        try:
            n, k, first, last, worst = scan(f, reference, args.threshold)
        except KeyError:
            print(f"{f.name:44s} no wrist_image array, skipped")
            continue
        checked += 1
        flag = "" if k == 0 else ("   <-- WHOLE EPISODE" if k == n else "   <-- PARTIAL")
        print(f"{f.name:44s} frames {n:4d}   wrong {k:4d}   first {first:4d}  last {last:4d}   worst score {worst:6.1f}{flag}")
        if k:
            bad.append(f.name)
    print(f"\n{checked - len(bad)} of {checked} episodes clean" + (f"; with wrong wrist images: {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
