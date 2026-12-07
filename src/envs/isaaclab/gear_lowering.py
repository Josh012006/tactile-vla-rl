"""GearMesh: when is the gear held too high in the fingers, and by how much to lower it. Pure arithmetic, no Isaac.

`grasp` is the number the env and the probes print: the gear's origin minus the fingertip, z, in mm (negative: the origin is below the fingertip; FORGE places it at -16.5 and the pads then move it).
On the 64 seeds 2000-2063 of the teleoperation of 4 Dec. 2026 the 50 demonstrations that were recorded all have grasp <= -15.2, and 13 of the 14 seeds that were skipped because the task would not go
on have grasp >= -14.5 (docs/demos/demos.md): a gear held less than about 15 mm below the fingertip is too high for the pads to come down to the seated pose.
"""
from __future__ import annotations

import numpy as np

# A start whose gear is held less than this many mm below the fingertip is INVALID: the task cannot go on from it (4 Dec. 2026, see above); so is one where the gear is not in the hand (below). Not a setting: it is the definition of an invalid start,
# the same for every evaluation, and it changes nothing in the simulation (the number is only read), so it is not part of the frozen protocol of an evaluation.
MIN_HELD_MM = 15.0
# Added 7 Dec. 2026 (closing_trace on the 500 starts of the fixed evaluation, docs/demos/demos.md "Escapes"): with the hold of `reset_grasp_hold` a start can have the gear at a good height and still not
# in the hand. 9 of 500 starts: the gear is thrown out during the first records of the closing (down, or sideways: ep 199 ended 93 mm from the hand) and the fingers close on nothing (finger bodies 20.4 mm
# apart) or on a gear that is half out (50-54 mm). A gear that is held keeps the finger bodies 62-67 mm apart (the 5th percentile of the 500 is 64.9 mm, the highest 67.4).
MAX_HELD_MM = 30.0          # a gear more than this far below the fingertip has slipped out (the slipped starts are -35.8 ... -46.3 mm; the held ones -45.8 ... -15 by the old criterion, which had no lower bound)
MIN_FINGERS_MM = 60.0       # finger bodies closer than this: the pads are not around the gear (4 of the 9 escaped starts with the hold sit at 20.4 mm, the others at 50-54 mm)


def held_ok(grasp_mm, fingers_mm=None):
    """(N,) bool: the gear is in the hand. grasp_mm: its origin minus the fingertip, z (negative = below); fingers_mm: the distance between the two finger bodies, or None (then only the height is checked,
    as before 7 Dec. 2026). Valid = MIN_HELD_MM <= -grasp <= MAX_HELD_MM and fingers >= MIN_FINGERS_MM."""
    held = -np.asarray(grasp_mm, dtype=np.float64).reshape(-1)
    ok = (held >= MIN_HELD_MM) & (held <= MAX_HELD_MM)
    if fingers_mm is not None:
        ok &= np.asarray(fingers_mm, dtype=np.float64).reshape(-1) >= MIN_FINGERS_MM
    return ok


def start_report(grasp_mm, fingers_mm=None) -> dict:
    """What the server tells the client about the starts of a round (GearMesh): {"start_grasp_mm": (N,) float32, "start_valid": (N,) bool} and, when the finger distance is given,
    "start_fingers_mm": (N,) float32. A start is valid when `held_ok`: the gear is MIN_HELD_MM to MAX_HELD_MM below the fingertip and the finger bodies are at least MIN_FINGERS_MM apart."""
    grasp = np.asarray(grasp_mm, dtype=np.float64).reshape(-1)
    out = {"start_grasp_mm": grasp.astype(np.float32), "start_valid": held_ok(grasp, fingers_mm)}
    if fingers_mm is not None:
        out["start_fingers_mm"] = np.asarray(fingers_mm, dtype=np.float64).reshape(-1).astype(np.float32)
    return out


def plan_lowering(grasp_mm: float, below_mm: float, target_mm: float, max_mm: float) -> tuple[float, bool]:
    """(lowering in mm, whether it will be done). A gear with -grasp >= below_mm is good: (0, True), it is not touched. Otherwise it has to go down to -grasp = target_mm: the lowering is the difference.
    More than max_mm: (that amount, False), the caller leaves the start as it is and reports it. below_mm <= 0 switches the whole thing off."""
    held = -float(grasp_mm)
    if below_mm <= 0.0 or held >= below_mm:
        return 0.0, True
    need = max(0.0, float(target_mm) - held)
    return need, need <= max_mm
