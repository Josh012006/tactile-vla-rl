"""GearMesh: when is the gear held too high in the fingers, and by how much to lower it. Pure arithmetic, no Isaac.

`grasp` is the number the env and the probes print: the gear's origin minus the fingertip, z, in mm (negative: the origin is below the fingertip; FORGE places it at -16.5 and the pads then move it).
On the 64 seeds 2000-2063 of the teleoperation of 4 Dec. 2026 the 50 demonstrations that were recorded all have grasp <= -15.2, and 13 of the 14 seeds that were skipped because the task would not go
on have grasp >= -14.5 (docs/demos/demos.md): a gear held less than about 15 mm below the fingertip is too high for the pads to come down to the seated pose.
"""
from __future__ import annotations

import numpy as np

# A start whose gear is held less than this many mm below the fingertip is INVALID: the task cannot go on from it (4 Dec. 2026, see above). Not a setting: it is the definition of an invalid start,
# the same for every evaluation, and it changes nothing in the simulation (the number is only read), so it is not part of the frozen protocol of an evaluation.
MIN_HELD_MM = 15.0


def start_report(grasp_mm) -> dict:
    """What the server tells the client about the starts of a round (GearMesh): {"start_grasp_mm": (N,) float32, "start_valid": (N,) bool}. A start is valid when the gear is held at least
    MIN_HELD_MM below the fingertip (-grasp >= MIN_HELD_MM)."""
    grasp = np.asarray(grasp_mm, dtype=np.float64).reshape(-1)
    return {"start_grasp_mm": grasp.astype(np.float32), "start_valid": (-grasp >= MIN_HELD_MM)}


def plan_lowering(grasp_mm: float, below_mm: float, target_mm: float, max_mm: float) -> tuple[float, bool]:
    """(lowering in mm, whether it will be done). A gear with -grasp >= below_mm is good: (0, True), it is not touched. Otherwise it has to go down to -grasp = target_mm: the lowering is the difference.
    More than max_mm: (that amount, False), the caller leaves the start as it is and reports it. below_mm <= 0 switches the whole thing off."""
    held = -float(grasp_mm)
    if below_mm <= 0.0 or held >= below_mm:
        return 0.0, True
    need = max(0.0, float(target_mm) - held)
    return need, need <= max_mm
