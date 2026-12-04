"""GearMesh: when is the gear held too high in the fingers, and by how much to lower it. Pure arithmetic, no Isaac.

`grasp` is the number the env and the probes print: the gear's origin minus the fingertip, z, in mm (negative: the origin is below the fingertip; FORGE places it at -16.5 and the pads then move it).
On the 64 seeds 2000-2063 of the teleoperation of 4 Dec. 2026 the 50 demonstrations that were recorded all have grasp <= -15.2, and 13 of the 14 seeds that were skipped because the task would not go
on have grasp >= -14.5 (docs/demos/demos.md): a gear held less than about 15 mm below the fingertip is too high for the pads to come down to the seated pose.
"""
from __future__ import annotations


def plan_lowering(grasp_mm: float, below_mm: float, target_mm: float, max_mm: float) -> tuple[float, bool]:
    """(lowering in mm, whether it will be done). A gear with -grasp >= below_mm is good: (0, True), it is not touched. Otherwise it has to go down to -grasp = target_mm: the lowering is the difference.
    More than max_mm: (that amount, False), the caller leaves the start as it is and reports it. below_mm <= 0 switches the whole thing off."""
    held = -float(grasp_mm)
    if below_mm <= 0.0 or held >= below_mm:
        return 0.0, True
    need = max(0.0, float(target_mm) - held)
    return need, need <= max_mm
