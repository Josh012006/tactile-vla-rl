"""The figures of docs/touch/features.md: one image per (task, extracted touch feature), 4 tasks x 14 features, in docs/touch/features/<task>/<feature>.png.

    python -m scripts.touch_feature_figures                        # all of them
    python -m scripts.touch_feature_figures --task whiteboard_wipe --feature taxel_cop

What a figure is. For each task, a SYNTHETIC episode is built from the phases of the task (close the gripper, transport, align, insert...) and played twice: a nominal run and a run in which
the typical problem of the task happens (a jam, a slip, a lost contact). The amplitudes and the pad's spatial pattern come from the real teleoperation statistics of the task
(assets/touch_stats/<task>/teleop.json); the features are computed by the REAL code (src/touch/extract.py, on the windows that src/touch/history.py builds). So a figure shows what a feature
is, how it moves along the task and how it differs when the problem happens; it is an illustration, not a measurement. The measured profiles of the real demonstrations are those of
`python -m scripts.demos.compute_touch_features --survey` (docs/touch/features.md, "Reading the real data"). The features are shown before their z-score.

The text of a figure (why the feature helps the task, what to expect) is in WHY below; the formulas in FORMULA.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from src.touch import extract as X  # noqa: E402
from src.touch.history import episode_window_index  # noqa: E402

STEPS = 120                        # 8 s at 15 Hz
HZ = 15.0
BLUE, GREEN, PINK, ALARM, GREY = "#0072B2", "#009E73", "#CC79A7", "#D55E00", "#6b6b6b"          # Okabe-Ito; the alarm hue is only for the problem run
FONT = (9, 8, 7)                   # title / label / smallest text (pt)
OUT = ROOT / "docs" / "touch" / "features"

TASKS = ("peg_insert", "gear_mesh", "nut_thread", "whiteboard_wipe")
TITLE = {"peg_insert": "Peg insertion", "gear_mesh": "Gear meshing", "nut_thread": "Nut threading", "whiteboard_wipe": "Whiteboard wiping"}


# -- the synthetic episodes ----------------------------------------------------------------------------------------------------------
def smooth(t, a, b):
    x = np.clip((t - a) / (b - a), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def shift_rows(pattern: np.ndarray, rows: float) -> np.ndarray:
    """(2, 7, 4) pattern moved by `rows` rows (fractional, zero fill)."""
    out = np.zeros_like(pattern)
    whole, frac = int(np.floor(rows)), rows - np.floor(rows)
    for k, w in ((whole, 1 - frac), (whole + 1, frac)):
        if w <= 0:
            continue
        src = slice(max(0, -k), 7 - max(0, k))
        dst = slice(max(0, k), 7 - max(0, -k))
        out[:, dst] += w * pattern[:, src]
    return out


@dataclass
class Episode:
    tactile: np.ndarray                 # (T, 2, 7, 4) N
    force: np.ndarray                   # (T, 3) N (sensor frame, z = normal)
    event: Optional[Tuple[float, float]]
    problem: str


@dataclass
class Task:
    key: str
    phases: List[Tuple[str, float, float]]
    problem: str
    build: Callable[[bool, np.random.Generator, np.ndarray], Episode]
    moments: Tuple[Tuple[str, float], ...]               # for the taxel images: (label, time in [0, 1])
    contrast_moments: Tuple[Tuple[str, float], ...]


def load_stats(task: str) -> Dict[str, np.ndarray]:
    raw = json.loads((ROOT / "assets" / "touch_stats" / task / "teleop.json").read_text())["signals"]
    return {"mean": np.asarray(raw["taxels"]["raw_mean"], float).reshape(2, 7, 4), "std": np.asarray(raw["taxels"]["raw_std"], float).reshape(2, 7, 4),
            "force_std": np.asarray(raw["wrist_force"]["raw_std"], float), "force_mean": np.asarray(raw["wrist_force"]["raw_mean"], float)}


def clock():
    return np.arange(STEPS) / (STEPS - 1)


def build_peg(problem: bool, rng, st) -> Episode:
    t = clock()
    pattern = st["mean"]                                              # the real pad pattern: 16 of the 56 taxels carry the peg
    grip = smooth(t, 0.02, 0.15) * (1 + 0.12 * smooth(t, 0.6, 0.85))
    slip = 2.0 * smooth(t, 0.6, 0.75) if problem else 0.5 * smooth(t, 0.6, 0.85)
    tac = np.stack([shift_rows(pattern, sl) * g * (1 - (0.35 * smooth(ti, 0.6, 0.75) if problem else 0.0)) for ti, g, sl in zip(t, grip, slip)])
    if problem:                                                       # pushed sideways, the peg leans on one finger
        lean = 0.2 * smooth(t, 0.58, 0.68)
        tac[:, 0] *= (1 + lean)[:, None, None]
        tac[:, 1] *= (1 - lean)[:, None, None]
    tac *= 1 + 0.03 * rng.standard_normal(tac.shape)
    f = 0.15 * rng.standard_normal((STEPS, 3))
    rim = np.exp(-((t - 0.52) / 0.05) ** 2)
    if problem:
        f[:, 0] += 3.5 * smooth(t, 0.58, 0.68) + 1.5 * rim
        f[:, 2] += 4.0 * smooth(t, 0.6, 0.7)
    else:
        f[:, 0] += 1.6 * rim
        f[:, 2] += 0.6 * smooth(t, 0.45, 0.6) + 2.0 * smooth(t, 0.6, 0.85) + 0.3 * np.sin(2 * np.pi * 6 * t) * smooth(t, 0.6, 0.85)
    return Episode(np.clip(tac, 0, None), f, (0.6, 0.85) if problem else None, "jam: the peg slips in the grip and is pushed sideways")


def build_gear(problem: bool, rng, st) -> Episode:
    t = clock()
    pattern = st["mean"]
    mesh = smooth(t, 0.6, 0.65) * (1 - smooth(t, 0.82, 0.86))
    osc = np.sin(2 * np.pi * 3.5 * (t - 0.6) / 0.25)
    f = 0.4 * rng.standard_normal((STEPS, 3))
    if problem:
        f[:, 2] += 5.0 * smooth(t, 0.4, 0.6) + 4.0 * smooth(t, 0.6, 0.7)
        f[:, 0] += 6.0 * smooth(t, 0.6, 0.65)
    else:
        f[:, 2] += 5.0 * smooth(t, 0.4, 0.6) * (1 - smooth(t, 0.8, 0.86)) + 1.5 * smooth(t, 0.86, 0.9)
        f[:, 0] += 6.0 * mesh * osc * np.exp(-((t - 0.6) / 0.14))
    grip = smooth(t, 0.02, 0.12) * (1 + (0.25 * smooth(t, 0.6, 0.65) if problem else 0.12 * mesh * osc))
    tac = np.zeros((STEPS, 2, 7, 4))
    for i in range(STEPS):                                              # the torque of the meshing shears the gear in the grip: the pad pattern slides and one finger carries more
        x = np.clip(f[i, 0] / 6.0, -1.5, 1.5)
        pad = shift_rows(pattern, 0.8 * x)
        pad[0] *= 1 + 0.12 * x
        pad[1] *= 1 - 0.12 * x
        tac[i] = pad * grip[i]
    tac *= 1 + 0.03 * rng.standard_normal(tac.shape)
    return Episode(np.clip(tac, 0, None), f, (0.6, 0.85) if problem else None, "jam: tooth on tooth, no rocking, no engagement")


def build_nut(problem: bool, rng, st) -> Episode:
    t = clock()
    tac = 0.05 * rng.random((STEPS, 2, 7, 4))
    hot = np.argsort(st["std"].ravel())[::-1][:8]                       # the taxels that fire in the real demonstrations
    flat = tac.reshape(STEPS, -1)
    flat[:, hot[:4]] += 6.0 * smooth(t, 0.02, 0.1)[:, None] * (1 - smooth(t, 0.12, 0.2))[:, None]
    turn = (t > 0.55) & (t < 0.9)
    for i in np.where(turn)[0]:
        if problem:
            flat[i, hot[0]] += 7.0
        else:
            centre = ((t[i] - 0.55) / 0.35 * 3 * 7) % 7                 # the stripe of contact moves along the pad as the nut turns
            rows = np.arange(7)
            profile = np.exp(-((rows - centre) / 0.8) ** 2)
            pad = np.zeros((2, 7, 4))
            pad[0] = 5.0 * profile[:, None] * np.array([1, 0.6, 0.2, 0.0])[None]
            pad[1] = 4.0 * profile[:, None] * np.array([0.0, 0.2, 0.6, 1])[None]
            flat[i] += pad.ravel()
    tac = flat.reshape(STEPS, 2, 7, 4)
    f = 0.3 * rng.standard_normal((STEPS, 3))
    phi = 2 * np.pi * 3 * (t - 0.55) / 0.35
    if problem:
        f[:, 2] += 4.0 * smooth(t, 0.4, 0.55) + 5.0 * smooth(t, 0.55, 0.7)
        f[:, 0] += 4.5 * smooth(t, 0.55, 0.6)
        f[:, 1] += 3.0 * smooth(t, 0.55, 0.6)
    else:
        f[:, 2] += 4.0 * smooth(t, 0.4, 0.55) - 2.0 * smooth(t, 0.9, 0.95)
        f[:, 0] += 3.5 * np.sin(phi) * turn
        f[:, 1] += 3.5 * np.cos(phi) * turn
    return Episode(tac, f, (0.55, 0.9) if problem else None, "cross-threading: the nut does not turn, force piles up")


def build_wipe(problem: bool, rng, st) -> Episode:
    t = clock()
    press = smooth(t, 0.15, 0.3) * (1 - smooth(t, 0.9, 0.95))
    v = np.sin(2 * np.pi * 3 * (t - 0.3) / 0.6) * ((t > 0.3) & (t < 0.9))
    rows = (np.arange(7) - 3) / 3
    tac = np.zeros((STEPS, 2, 7, 4))
    for i in range(STEPS):
        w = 1 + 0.25 * v[i] * rows[:, None] * np.ones((1, 4))
        pad = np.stack([st["mean"][0] * w, st["mean"][1] * w])
        if problem and 0.5 <= t[i] <= 0.7:
            k = np.array([1, 1, 1, 0.5, 0, 0, 0])[:, None] * 1.7 * smooth(t[i], 0.5, 0.54) + (1 - smooth(t[i], 0.5, 0.54))
            pad = pad * k[None]
        tac[i] = pad * press[i]
    tac *= 1 + 0.03 * rng.standard_normal(tac.shape)
    f = 0.2 * rng.standard_normal((STEPS, 3))
    f[:, 2] += 4.9 * press
    f[:, 0] += 2.3 * v * press / 1.0
    f[:, 1] += 0.6 * np.cos(2 * np.pi * 3 * (t - 0.3) / 0.6) * ((t > 0.3) & (t < 0.9))
    if problem:
        lost = np.where((t >= 0.5) & (t <= 0.7), 1.0, 0.0)
        f[:, 2] -= 3.6 * lost * smooth(t, 0.5, 0.54)
        f[:, 0] *= 1 - 0.9 * lost
        f[:, 1] *= 1 - 0.9 * lost
    return Episode(np.clip(tac, 0, None), f, (0.5, 0.7) if problem else None, "the eraser tilts and skips: pressure drops, half the pad unloaded")


TASK_SPECS: Dict[str, Task] = {
    "peg_insert": Task("peg_insert", [("close", 0.0, 0.15), ("transport", 0.15, 0.45), ("align", 0.45, 0.6), ("insert", 0.6, 0.85), ("seated", 0.85, 1.0)], "jam", build_peg,
                       (("transport", 0.3), ("align", 0.52), ("insert", 0.72), ("seated", 0.95)), (("closing", 0.08), ("align", 0.52), ("insert", 0.66), ("seated", 0.9))),
    "gear_mesh": Task("gear_mesh", [("close", 0.0, 0.12), ("transport", 0.12, 0.4), ("lower", 0.4, 0.6), ("mesh", 0.6, 0.85), ("seated", 0.85, 1.0)], "jam", build_gear,
                      (("transport", 0.3), ("lower", 0.55), ("mesh", 0.72), ("seated", 0.95)), (("closing", 0.07), ("lower", 0.5), ("mesh", 0.67), ("engaged", 0.84))),
    "nut_thread": Task("nut_thread", [("grasp", 0.0, 0.15), ("move", 0.15, 0.4), ("engage", 0.4, 0.55), ("turn", 0.55, 0.9), ("tight", 0.9, 1.0)], "cross-thread", build_nut,
                       (("grasp", 0.05), ("engage", 0.5), ("turn", 0.65), ("turn", 0.8)), (("grasp", 0.05), ("engage", 0.5), ("turn", 0.62), ("turn", 0.7))),
    "whiteboard_wipe": Task("whiteboard_wipe", [("approach", 0.0, 0.15), ("press", 0.15, 0.3), ("wipe", 0.3, 0.9), ("lift", 0.9, 1.0)], "skip", build_wipe,
                            (("press", 0.28), ("wipe →", 0.36), ("wipe ←", 0.46), ("skip", 0.6)), (("press", 0.22), ("wipe →", 0.34), ("skip", 0.52), ("lift", 0.93))),
}


def features_of(ep: Episode) -> Dict[str, np.ndarray]:
    index = episode_window_index(STEPS, X.WINDOW)
    return X.compute(ep.tactile[index], ep.force[index], normal_axis=2)


# -- what each feature shows ---------------------------------------------------------------------------------------------------------
FORMULA = {
    "force_vec": "slog(F) = sign(F)·log1p|F| per axis, then z-scored",
    "force_norm": "log1p(|F|), then z-scored",
    "force_lat_ratio": "min(|F lateral| / (|F normal| + 1 N), 3) / 3   (not z-scored)",
    "force_delta": "slog(F now − F previous step) per axis, then z-scored",
    "win_force_mean": "log1p(mean of |F| over the last 8 steps), then z-scored",
    "win_force_std": "log1p(std of |F| over the last 8 steps), then z-scored",
    "taxel_total": "log1p(sum of the 28 taxels of a finger), per finger, then z-scored",
    "taxel_asym": "(left − right) / (left + right), 0 without contact",
    "taxel_cop": "centre of pressure (row, column) of each finger in [−1, 1], 0 without contact",
    "taxel_area": "share of the 28 taxels of a finger above 0.1 N",
    "win_taxel_mean": "log1p(mean over 8 steps of the load of both fingers), then z-scored",
    "win_taxel_std": "log1p(std over 8 steps of the load of both fingers), then z-scored",
    "taxel_force": "log1p(taxel) of the 2 fingers as two 7×4 images, per-taxel z-score",
    "taxel_contrast": "(now − previous) / (now + previous + 0.1 N) per taxel, 0 if both < 0.1 N",
}

# (expected value for this task, why it helps, what to expect in the figure). The "expect" lines are checked against the numbers the synthetic episodes give; the "value" is a hypothesis
# to be confirmed on the real data: revised on 22 Dec 2026 with the survey of the teleoperation demonstrations (the `Real teleop demos` line of each figure), and in the end by the ablations.
WHY: Dict[str, Dict[str, Tuple[str, str, str]]] = {
    "peg_insert": {
        "force_vec": ("high", "Once the peg hides the hole the cameras cannot tell a rim contact from a push. The wrist force can: F_x for the rim, F_z for the push.",
                      "Nominal: F_z climbs to ≈ 1.3 during insertion, F_x stays ≈ 0 (0.6 only at the rim). Jam: F_x rises to ≈ 1.4 as well."),
        "force_norm": ("medium", "One number for 'how hard am I pushing'. The log keeps the 0.2 N of free motion and the 3 N of the push on one scale.",
                       "0.2 free, 0.7 at the rim, 0.9–1.3 inserting; the jam reaches 1.7–1.8. Separates by level, not by cause."),
        "force_lat_ratio": ("high", "The textbook jam signature: sideways force for little normal force, with no model of the hole and no image. 0 = straight push.",
                            "Nominal ≈ 0.03 while inserting, ≈ 0.24 at the rim; jam ≈ 0.25 and stays there. The best single separator."),
        "force_delta": ("low", "The level says how much, the step says when: the rim is hit, the peg drops in. Alone it is weak; it times the events.",
                        "≈ 0 almost everywhere, steps of 0.1 at the events. Expect it to be redundant with the force itself."),
        "win_force_mean": ("medium", "The same information as |F| smoothed over 0.5 s: a push that has lasted, not a spike.",
                           "Insert phase 0.85 nominal vs 1.5 jam; seated 1.3 vs 1.85."),
        "win_force_std": ("low", "Tells wiggling from steady. Insertion needs small search motions; a jam is steady.",
                          "≈ 0.2 nominal; the jam peaks (0.34) when the force jumps and then falls to 0.15. A weak, transient cue."),
        "taxel_total": ("low", "How firmly the peg is held. If the load on the pads falls, the peg is slipping before the images show it.",
                        "4.0 → 4.1 nominal (the squeeze grows with the push); the slip falls to 3.5 on one finger (a third less in raw N)."),
        "taxel_asym": ("low", "A peg pushed sideways leans on one finger: left-right asymmetry shows the direction of the lean.",
                       "≈ 0.01 nominal; ≈ 0.2 in the jam, with a constant sign."),
        "taxel_cop": ("medium", "Where on the pad the peg is held. When the peg slides, the centre of pressure walks: the first sign of a slip, before any motion is visible.",
                      "Row coordinate −0.64 while held; nominal drifts to −0.47 (half a row); the slip walks it to ≈ 0. Columns do not move."),
        "taxel_area": ("low", "Share of the pad in contact. Only 16 of 56 taxels carry the peg in the real data, so it moves little.",
                       "0.29 held → 0.36 nominal; 0.29–0.32 in the slip. Probably redundant with the total."),
        "win_taxel_mean": ("low", "Smoothed grip load, robust to one-step noise.", "Mirrors taxel_total: 4.7 nominal, 4.4 in the slip."),
        "win_taxel_std": ("low", "Flicker of the load over 0.5 s: only the closing and the slip make the grip change.",
                          "High while closing (2.0), ≈ 0.6–0.8 afterwards; 1.1 at the slip onset."),
        "taxel_force": ("medium", "The footprint of the peg on the pads: which taxels carry it and how much. A CNN reads the shape, not only the sum.",
                        "The same footprint in transport, align and seated; in the slip it slides down the pad and fades."),
        "taxel_contrast": ("low", "The change of each taxel since the last step. Slip shows as a moving edge even when the total load is large.",
                           "Almost blank (mean |c| ≈ 0.01) in steady holds; structure only while the grip changes."),
    },
    "gear_mesh": {
        "force_vec": ("high", "Meshing is a force problem: the teeth rock against each other (F_x swings by several N) before they engage. The axis and sign say which way.",
                      "F_z rises while lowering (1.1) and stays high in the mesh (1.7), then drops (0.7 seated); F_x oscillates around 0. Jam: F_x stuck at +1.8."),
        "force_norm": ("medium", "The gear task has the largest forces (std 5 N): the log keeps the lowering and the jam on one scale.",
                       "1.15 lowering, 1.76 meshing, 0.8 once seated; the jam stays at 2.4."),
        "force_lat_ratio": ("medium", "Engaged teeth transmit force sideways. A high ratio with rocking is meshing; a constant ratio is the jam.",
                            "0.05 lowering, 0.10 meshing (oscillating), 0.19–0.20 in the jam (constant)."),
        "force_delta": ("low", "Engagement is an event: the force drops in one step when the teeth slide in. The level does not show it; the delta does.",
                        "A negative F_z step at engagement (−0.1 mean in the mesh phase); in the jam the F_z delta is positive and there is no later drop."),
        "win_force_mean": ("medium", "The level of the push over 0.5 s, free of the rocking ripple: am I still pressing too hard?",
                           "1.8 meshing, 0.96 seated; the jam stays at 2.3–2.5."),
        "win_force_std": ("high", "The rocking is the signal: the std over 0.5 s measures it. Searching has a large std, stuck has a small one.",
                          "0.4–0.5 while lowering and meshing with a peak at the engagement drop; in the jam one peak at the onset (force jump), then back to ≈ 0.3."),
        "taxel_total": ("low", "Torque shears the gear in the grip, so the grip load follows the meshing force.",
                        "Ripple of ≈ 0.2 at the rocking rate in the mesh phase (nominal); a constant +0.3 on one finger in the jam."),
        "taxel_asym": ("low", "Torque loads one finger more than the other, with the sign of F_x: asymmetry is a second, independent view of the rocking.",
                       "Oscillates around 0 (std 0.04) in the nominal mesh; a constant +0.11 in the jam."),
        "taxel_cop": ("medium", "The gear slides on the pad under torque: the centre of pressure follows the rocking, and sits offset when jammed.",
                      "Row −0.84 held; ripple ±0.05 in the nominal mesh; a constant offset to −0.6 in the jam."),
        "taxel_area": ("low", "Share of the pad in contact; a gear held by a wide face keeps it nearly constant.",
                       "0.31 throughout; 0.35 meshing and 0.41 in the jam, because the load spreads. Likely redundant."),
        "win_taxel_mean": ("low", "Smoothed grip load, robust to the rocking.", "4.7 in all phases of the nominal run; 4.9 in the jam."),
        "win_taxel_std": ("medium", "The grip load ripples when the gear rocks in the fingers, and not when it is jammed.",
                          "2.6 in the nominal mesh phase against 1.2 in the jam; 0.9–1.3 elsewhere."),
        "taxel_force": ("medium", "The grasp pattern: a CNN can tell a gear held by the rim from one held by the hub, and see it shear under torque.",
                        "A stable footprint; in the mesh moments the pattern slides by up to a row with the rocking, and sits sheared in the jam."),
        "taxel_contrast": ("low", "Rocking is a back-and-forth of the load across the pad: the contrast alternates sign with it.",
                           "Near 0 while held; opposite-sign bands in the nominal mesh moments; nothing in the jam (the load does not move)."),
    },
    "nut_thread": {
        "force_vec": ("high", "Threading turns the nut: F_x and F_y trace a circle, F_z is the push on the thread. The phase of the circle says how far the nut has turned.",
                      "F_z 0.9 at engagement, 1.6 while turning; F_x/F_y out-of-phase sinusoids around 0 in the nominal turn; constant offsets (1.6, 1.3) in the cross-thread."),
        "force_norm": ("medium", "The turn keeps |F| steady while its direction rotates: |F| is the engagement quality, free of the rotation.",
                       "1.0 engaging, 1.8 turning, 1.2 tight; the cross-thread climbs to 2.3–2.4."),
        "force_lat_ratio": ("medium", "Threads convert sideways force into progress. A nut pressed down without turning has ratio ≈ 0; a good turn has a high ratio.",
                            "0.06 engaging; 0.23 while turning (oscillating); 0.19 in the cross-thread but constant."),
        "force_delta": ("low", "The F_x/F_y circle has a known derivative: the delta gives the angular speed. A zero delta with high force is a stuck nut.",
                        "Sinusoidal in the nominal turn; close to 0 in the cross-thread; negative F_z step when the nut tightens."),
        "win_force_mean": ("medium", "Threading needs a steady engagement push: not too low (slips off), not too high (cross-thread).",
                           "1.8 turning nominal; 2.25–2.45 in the cross-thread."),
        "win_force_std": ("medium", "A turning nut makes the force vary continuously; a stuck one does not: a progress meter without encoder.",
                          "0.27–0.4 turning; 0.59 at the tightening step; the cross-thread peaks at 0.41 at the jam onset then falls."),
        "taxel_total": ("high", "The nut is held lightly: the real taxels read 0 most of the time. Contact only appears at the grasp and with the turn: the events to catch.",
                        "2.1 at the grasp, 0.5–0.8 in transport, 2.5 while turning; the cross-thread keeps one finger at the floor (0.5) and one burst."),
        "taxel_asym": ("medium", "As the nut turns the load passes from one finger to the other: asymmetry follows the rotation.",
                       "0.35 at the grasp; ≈ 0.1 mean with large swings in the turn; 0.84 constant in the cross-thread."),
        "taxel_cop": ("high", "The contact stripe travels along the pad as the nut turns in the fingers: its position encodes the rotation angle.",
                      "Sawtooth along the rows while turning (nominal); a fixed point in the cross-thread."),
        "taxel_area": ("medium", "Share of taxels touching: jumps up at each re-grasp, and is ≈ 0 when the nut is simply hanging.",
                       "0.02–0.09 outside the turn; 0.28 while turning; 0.04 in the cross-thread."),
        "win_taxel_mean": ("medium", "Bursts are short: averaging 0.5 s turns them into a usable 'am I gripping' level.", "0.9 engaging, 3.05 turning, 1.7 tight; 2.15 in the cross-thread."),
        "win_taxel_std": ("high", "The burstiness itself: a turning nut shifts its contact continuously, a stuck one does not.",
                          "1.38 while turning against 0.32 in the cross-thread: the clearest progress signal of the family."),
        "taxel_force": ("high", "Sparse and moving: where the nut touches the pad now. A CNN reads the stripe and its position.",
                        "Mostly empty; a stripe that moves along the rows at the turn moments; one fixed spot in the cross-thread."),
        "taxel_contrast": ("medium", "With such sparse contacts the contrast is the natural input: it lights only the taxels that just changed.",
                           "A leading edge (+) and trailing edge (−) of the moving stripe in the nominal turn; strictly blank in the cross-thread."),
    },
    "whiteboard_wipe": {
        "force_vec": ("high", "Wiping is a friction problem: F_z is the pressing force, F_x/F_y the friction. The sign of F_x gives the direction of the stroke.",
                      "F_z 1.8 once pressed, F_x flips sign with each stroke (std 0.9); in the skip F_z drops to ≈ 0.9 and F_x shrinks."),
        "force_norm": ("medium", "The magnitude of the load: pressing too lightly leaves ink, too hard stalls the arm. Keep it near the demonstrated 5 N.",
                       "1.1 pressing, 1.8 wiping, 0.7 lifting; 1.55 mean over the phase with a skip."),
        "force_lat_ratio": ("medium", "Friction over pressure is the friction coefficient of the stroke: high when the eraser drags, low when it floats. A direct measure of wiping.",
                            "0.09 wiping (oscillating with the strokes, 0.02–0.14); ≈ 0.02 in the skip (0.01–0.04)."),
        "force_delta": ("low", "At each reversal the friction flips: the delta marks the turnaround, which tells when the next stroke starts.",
                        "Spikes at every reversal, ≈ 0 mean. A timing cue; mostly redundant with the force."),
        "win_force_mean": ("medium", "The pressing force over 0.5 s, free of the stroke's oscillation.", "1.8 while wiping, 1.56 over the phase with a skip (it dips to ≈ 0.9)."),
        "win_force_std": ("low", "How much the force varies in 0.5 s: stroking against hovering.", "0.23 wiping, 0.34 with the skip, 0.42–0.73 at the press and the lift transients."),
        "taxel_total": ("low", "Both pads are loaded uniformly (≈ 3.6 N per taxel in the real data): the sum is the pressing force as the fingers feel it.",
                        "4.0 while wiping; 2.8 pressing; the skip redistributes the load (the sum changes little)."),
        "taxel_asym": ("low", "Left-right asymmetry shows if the eraser is held rotated.", "≈ 0 in all phases of both runs: only a rotated grip would change it."),
        "taxel_cop": ("low", "Friction twists the eraser against the pad: the centre of pressure moves along the rows with the stroke velocity, and jumps when the eraser tilts.",
                      "Row coordinate −0.29 with a ±0.1 oscillation at the strokes; in the skip it jumps to ≈ −0.6 and stays."),
        "taxel_area": ("low", "Contact area: a flat eraser loads all 56 taxels, a tilted one loads half. The cheapest 'is it flat?' signal.",
                       "1.0 while wiping; 0.57 during the skip, then back to 1.0."),
        "win_taxel_mean": ("low", "A smoothed pressure level for the press phase.", "2.75 pressing, 4.7 wiping."),
        "win_taxel_std": ("medium", "Stick-slip makes the load flicker: a high std over 0.5 s means chatter.", "1.2 wiping (the strokes modulate the load), 1.46 with the skip."),
        "taxel_force": ("low", "A pressure image of the eraser: flat contact, tilt and edge pressing look different, and so does the stroke direction.",
                        "Uniform with a gradient along the stroke; in the skip half the pad is empty and the loaded half is brighter."),
        "taxel_contrast": ("low", "Strokes shift the load between the leading and trailing edges: the contrast image shows the direction of motion.",
                           "Mean |c| 0.02 wiping, 0.14 at the lift; a sudden large − area at the start of the skip."),
    },
}


def measured(task: str, name: str) -> Optional[str]:
    """What the survey of the real teleoperation demonstrations says of a feature (`compute_touch_features --survey`): the mean over its channels of the std, and of eta2, the share of its
    variance explained by the progress of the episode. None without the survey file."""
    path = ROOT / "assets" / "touch_features" / task / "teleop_survey.json"
    if not path.is_file():
        return None
    f = json.loads(path.read_text())["features"][name]
    return f"std {np.mean(f['overall_std']):.3g}, phase explains {100 * np.mean(f['eta2']):.0f} % of the variance"


# -- drawing -------------------------------------------------------------------------------------------------------------------------
def style():
    plt.rcParams.update({"font.size": FONT[1], "axes.titlesize": FONT[0], "axes.labelsize": FONT[1], "xtick.labelsize": FONT[2], "ytick.labelsize": FONT[2], "legend.fontsize": FONT[2],
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.titleweight": "normal",
                         "axes.titlelocation": "left", "figure.dpi": 100, "savefig.dpi": 200, "font.family": "DejaVu Sans"})


def inputs_of(name: str, ep: Episode):
    """(series dict label -> (T,), ylabel, colors) of the raw signal a feature comes from."""
    f, tac = ep.force, ep.tactile
    if name.startswith("taxel") or name.startswith("win_taxel"):
        total = tac.sum(axis=(2, 3))
        return {"left finger": total[:, 0], "right finger": total[:, 1]}, "raw pad load (N)", [BLUE, PINK]
    if name in ("force_vec", "force_delta"):
        return {"F x": f[:, 0], "F y": f[:, 1], "F z (normal)": f[:, 2]}, "raw wrist force (N)", [BLUE, GREEN, PINK]
    if name == "force_lat_ratio":
        return {"lateral": np.linalg.norm(f[:, :2], axis=1), "normal |F z|": np.abs(f[:, 2])}, "raw wrist force (N)", [BLUE, PINK]
    return {"|F|": np.linalg.norm(f, axis=1)}, "raw wrist force (N)", [BLUE]


def channels_of(name: str) -> Tuple[List[int], List[str], List[str], List[str], str]:
    """(channel indices, labels, colors, linestyles, y label)."""
    table = {
        "force_vec": ([0, 1, 2], ["F x", "F y", "F z"], [BLUE, GREEN, PINK], ["-"] * 3, "slog(F)"),
        "force_norm": ([0], ["|F|"], [BLUE], ["-"], "log1p |F|"),
        "force_lat_ratio": ([0], ["lateral / normal"], [BLUE], ["-"], "ratio / 3"),
        "force_delta": ([0, 1, 2], ["Δ F x", "Δ F y", "Δ F z"], [BLUE, GREEN, PINK], ["-"] * 3, "slog(ΔF)"),
        "win_force_mean": ([0], ["mean |F|"], [BLUE], ["-"], "log1p mean"),
        "win_force_std": ([0], ["std |F|"], [BLUE], ["-"], "log1p std"),
        "taxel_total": ([0, 1], ["left", "right"], [BLUE, PINK], ["-", "-"], "log1p load"),
        "taxel_asym": ([0], ["(L−R)/(L+R)"], [BLUE], ["-"], "asymmetry"),
        "taxel_cop": ([0, 1, 2, 3], ["left row", "left col", "right row", "right col"], [BLUE, BLUE, PINK, PINK], ["-", "--", "-", "--"], "centre of pressure"),
        "taxel_area": ([0, 1], ["left", "right"], [BLUE, PINK], ["-", "-"], "share > 0.1 N"),
        "win_taxel_mean": ([0], ["mean load"], [BLUE], ["-"], "log1p mean"),
        "win_taxel_std": ([0], ["std load"], [BLUE], ["-"], "log1p std"),
    }
    return table[name]


def draw_phase_strip(ax, task: Task):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, (name, a, b) in enumerate(task.phases):
        ax.add_patch(plt.Rectangle((a, 0), b - a, 1, color="#e9e9e9" if i % 2 == 0 else "#cfcfcf", lw=0))
        ax.text((a + b) / 2, 0.5, str(i + 1), ha="center", va="center", fontsize=FONT[2])


def time_axis(ax, last: bool):
    ax.set_xlim(0, STEPS / HZ)
    ax.margins(y=0.08)
    if not last:
        ax.tick_params(labelbottom=False)


def shade_event(ax, ev, color=ALARM):
    if ev:
        ax.axvspan(ev[0] * STEPS / HZ, ev[1] * STEPS / HZ, color=color, alpha=0.12, lw=0)


VALUE_COLOR = {"high": "#00785a", "medium": "#9a6b00", "low": GREY}
WRAP = 38
LINE = 0.037                        # height of one line of 7 pt text in axes units


def text_panel(fig, ax, task: Task, name: str):
    ax.axis("off")
    value, why, expect = WHY[task.key][name]
    y = 1.0
    ax.text(1.0, 1.0, f"expected: {value}", fontsize=FONT[2], ha="right", va="top", color=VALUE_COLOR[value], fontweight="bold", transform=ax.transAxes)
    for head, body in (("Why it helps", why), ("What to expect", expect), ("Definition", FORMULA[name])):
        ax.text(0, y, head, fontsize=FONT[1], fontweight="bold", va="top", transform=ax.transAxes)
        y -= 0.07
        wrapped = textwrap.fill(body, WRAP)
        ax.text(0, y, wrapped, fontsize=FONT[2], va="top", transform=ax.transAxes, linespacing=1.25)
        y -= LINE * (wrapped.count("\n") + 1) + 0.05
    real = measured(task.key, name)
    if real:
        ax.text(0, y, "Real teleop demos", fontsize=FONT[1], fontweight="bold", va="top", transform=ax.transAxes)
        y -= 0.07
        ax.text(0, y, textwrap.fill(real, WRAP), fontsize=FONT[2], va="top", transform=ax.transAxes, linespacing=1.25)
    key = "  ".join(f"{i + 1} {p[0]}" for i, p in enumerate(task.phases))
    ax.text(0, 0.0, textwrap.fill("phases: " + key, WRAP + 4), fontsize=FONT[2], va="bottom", color=GREY, transform=ax.transAxes, linespacing=1.25)


def figure_series(task: Task, name: str, eps: Dict[str, Episode], feats: Dict[str, Dict[str, np.ndarray]]):
    fig = plt.figure(figsize=(7.2, 3.9))
    gs = GridSpec(4, 3, figure=fig, height_ratios=[0.12, 1, 1.25, 0.0001], width_ratios=[1, 1, 1.12], left=0.075, right=0.985, top=0.9, bottom=0.15, wspace=0.14, hspace=0.12)
    idx, labels, colors, styles, ylab = channels_of(name)
    t = np.arange(STEPS) / HZ
    series_lim = {}
    axes = {}
    for col, run in enumerate(("nominal", "problem")):
        ep = eps[run]
        strip = fig.add_subplot(gs[0, col])
        draw_phase_strip(strip, task)
        top = fig.add_subplot(gs[1, col])
        bottom = fig.add_subplot(gs[2, col], sharex=top)
        axes[run] = (top, bottom)
        series, raw_label, raw_colors = inputs_of(name, ep)
        for (lab, y), c in zip(series.items(), raw_colors):
            top.plot(t, y, color=c, lw=1.2, label=lab)
        v = feats[run][name]
        for k, lab, c, ls in zip(idx, labels, colors, styles):
            bottom.plot(t, v[:, k], color=c, lw=1.3, ls=ls, label=lab)
        for ax in (top, bottom):
            shade_event(ax, ep.event)
        title = "nominal run" if run == "nominal" else f"problem run · {ep.problem.split(':')[0]}"
        strip.set_title(title, color=(ALARM if run == "problem" else "black"), fontsize=FONT[0], pad=2)
        time_axis(top, False)
        time_axis(bottom, True)
        bottom.set_xlabel("time (s)")
        if col == 0:
            top.set_ylabel(raw_label)
            bottom.set_ylabel(ylab)
            top.legend(loc="upper left", ncol=3, handlelength=1.2, columnspacing=0.8)
        else:
            bottom.legend(loc="upper left", ncol=2, handlelength=1.6, columnspacing=0.8)
    for row in (0, 1):                                              # same scale in both runs, so that they can be compared
        lo = min(axes[r][row].get_ylim()[0] for r in axes)
        hi = max(axes[r][row].get_ylim()[1] for r in axes)
        pad = 0.18 * (hi - lo) if row == 1 else 0.12 * (hi - lo)
        for r in axes:
            axes[r][row].set_ylim(lo, hi + pad)
    axes["problem"][0].tick_params(labelleft=False)
    axes["problem"][1].tick_params(labelleft=False)
    text = fig.add_subplot(gs[:, 2])
    text_panel(fig, text, task, name)
    fig.text(0.075, 0.012, textwrap.fill(f"Illustrative synthetic episode (amplitudes from the real teleoperation statistics), features before the z-score. Shaded: {eps['problem'].problem}.", 120),
             fontsize=FONT[2], color=GREY, ha="left", va="bottom")
    return fig


def figure_images(task: Task, name: str, eps: Dict[str, Episode], feats: Dict[str, Dict[str, np.ndarray]]):
    fig = plt.figure(figsize=(7.2, 3.9))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.9, 1.1], left=0.075, right=0.985, top=0.88, bottom=0.14, wspace=0.08)
    inner = outer[0].subgridspec(2, 4, wspace=0.14, hspace=0.22)
    moments = task.moments if name == "taxel_force" else task.contrast_moments
    image = name == "taxel_force"
    vmax = max(float(feats[r][name].max()) for r in feats) if image else 1.0
    last = None
    for row, run in enumerate(("nominal", "problem")):
        v = feats[run][name]
        for col, (label, tm) in enumerate(moments):
            ax = fig.add_subplot(inner[row, col])
            i = int(round(tm * (STEPS - 1)))
            grid = v[i].reshape(2, 7, 4)
            both = np.concatenate([grid[0], np.full((7, 1), np.nan), grid[1]], axis=1)
            last = ax.imshow(both, cmap="viridis" if image else "PuOr", vmin=0 if image else -1, vmax=vmax if image else 1, aspect="equal", interpolation="nearest")
            ax.set_xticks([1.5, 6.5])
            ax.set_xticklabels(["left", "right"])
            ax.set_yticks([0, 6])
            ax.set_yticklabels(["row 0", "row 6"] if col == 0 else [])
            ax.tick_params(length=2)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{label} · {tm * STEPS / HZ:.1f} s" if row == 0 else f"{label} · {tm * STEPS / HZ:.1f} s", fontsize=FONT[2], pad=2)
            if col == 0:
                ax.set_ylabel("nominal" if row == 0 else "problem", color="black" if row == 0 else ALARM, fontsize=FONT[1])
    cax = fig.add_axes([0.075, 0.085, 0.3, 0.016])
    cb = fig.colorbar(last, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=FONT[2], length=2)
    cb.set_label("log1p(taxel force, N), 0 = no contact" if image else "contrast, − = unloaded, + = loaded", fontsize=FONT[2])
    text = fig.add_subplot(outer[1])
    text_panel(fig, text, task, name)
    fig.text(0.075, 0.965, "Both fingers (7 rows × 4 columns each) at 4 moments of the task: nominal run (top), problem run (bottom)", fontsize=FONT[2], color=GREY, ha="left", va="top")
    fig.text(0.42, 0.012, textwrap.fill(f"Illustrative synthetic episode (real pad pattern and amplitudes), before the z-score. Problem run: {eps['problem'].problem}.", 70),
             fontsize=FONT[2], color=GREY, ha="left", va="bottom")
    return fig


def render(task_key: str, name: str, cache: Dict[str, tuple]) -> Path:
    task = TASK_SPECS[task_key]
    if task_key not in cache:
        st = load_stats(task_key)
        eps = {run: task.build(run == "problem", np.random.default_rng(7), st) for run in ("nominal", "problem")}
        cache[task_key] = (eps, {run: features_of(ep) for run, ep in eps.items()})
    eps, feats = cache[task_key]
    fig = (figure_images if name in ("taxel_force", "taxel_contrast") else figure_series)(task, name, eps, feats)
    path = OUT / task_key / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, help="one task (default: all)")
    ap.add_argument("--feature", choices=X.NAMES, help="one feature (default: all)")
    args = ap.parse_args(argv)
    style()
    cache: Dict[str, tuple] = {}
    n = 0
    for task in ([args.task] if args.task else TASKS):
        for name in ([args.feature] if args.feature else X.NAMES):
            if name == "grip_effort":
                continue
            render(task, name, cache)
            n += 1
    print(f"{n} figures in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
