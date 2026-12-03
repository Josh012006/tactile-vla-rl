"""scripts/demos/gear_geometry.py on synthetic gears (extruded toothed discs on a base with three shafts). Pure: needs `pxr` (usd-core), no Isaac Sim."""
import math

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, Vt  # noqa: E402

from scripts.demos import gear_geometry as gg  # noqa: E402


def _write_prism(stage, path, ring, z0, z1, centre=(0.0, 0.0)):
    """Extruded polygon: ring = list of (x, y) in mm (as metres in the file), between z0 and z1 (mm)."""
    n = len(ring)
    pts = [Gf.Vec3f((x + centre[0]) * 1e-3, (y + centre[1]) * 1e-3, z0 * 1e-3) for x, y in ring] + \
          [Gf.Vec3f((x + centre[0]) * 1e-3, (y + centre[1]) * 1e-3, z1 * 1e-3) for x, y in ring]
    counts, idx = [], []
    for i in range(n):
        j = (i + 1) % n
        counts.append(4)
        idx += [i, j, n + j, n + i]
    counts += [n, n]
    idx += list(range(n)) + [n + i for i in range(n)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray(pts))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(idx))


def gear_ring(n_teeth, r_tip, r_root, phase_deg=0.0, per_tooth=24):
    """Square-ish teeth: tip radius over the first half of each pitch (from phase_deg), root radius over the second."""
    ring = []
    for k in range(n_teeth * per_tooth):
        a = math.radians(360.0 * k / (n_teeth * per_tooth) + phase_deg)
        in_tooth = (k % per_tooth) < per_tooth // 2
        r = r_tip if in_tooth else r_root
        ring.append((r * math.cos(a), r * math.sin(a)))
    return ring


def circle_ring(r, n=32):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


@pytest.fixture
def asset_dir(tmp_path):
    specs = {"small": (16, 15.5, 13.5), "medium": (16, 16.0, 14.0), "large": (36, 36.0, 34.0)}
    for name, (n, tip, root) in specs.items():
        x = gg.SHAFT_X_MM[name]
        stage = Usd.Stage.CreateNew(str(tmp_path / f"factory_gear_{name}.usd"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        _write_prism(stage, "/gear/teeth", gear_ring(n, tip, root, phase_deg=3.0), 0.0, 4.0, centre=(x, 0.0))
        _write_prism(stage, "/gear/hub", circle_ring(5.0), 4.0, 8.0, centre=(x, 0.0))
        _write_prism(stage, "/gear/ridge", circle_ring(1.0, 8), 1.0, 3.0, centre=(x + 8.0, 0.0))   # off-centre: the mean of the vertices is not on the axis
        stage.Save()
    stage = Usd.Stage.CreateNew(str(tmp_path / "factory_gear_base.usd"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    _write_prism(stage, "/base/plate", [(-80.0, -30.0), (80.0, -30.0), (80.0, 30.0), (-80.0, 30.0)], 0.0, 4.0)
    for name, x in gg.SHAFT_X_MM.items():
        _write_prism(stage, f"/base/shaft_{name}", circle_ring(3.0), 4.0, 24.0, centre=(x, 0.0))
    stage.Save()
    return tmp_path


def test_tooth_counts_pitch_and_phase_are_recovered(asset_dir):
    pts, _, _ = gg.load_points(asset_dir / "factory_gear_medium.usd")
    g = gg.analyse_gear(pts)
    assert g["axis"] == 2
    assert g["centre"] == pytest.approx([20.25, 0.0], abs=0.05)
    assert g["best"]["n"] == 16
    assert g["best"]["tip"] == pytest.approx(16.0, abs=0.3) and g["best"]["root"] == pytest.approx(14.0, abs=0.3)
    pitch = 360.0 / 16
    # the centre of the tooth that starts at 3 deg and spans half a pitch is at 3 + pitch / 4 = 8.6 deg (one 0.5 deg bin of slack)
    assert abs(g["best"]["phase"] - (3.0 + pitch / 4)) < 1.5
    pts_l, _, _ = gg.load_points(asset_dir / "factory_gear_large.usd")
    assert gg.analyse_gear(pts_l)["best"]["n"] == 36


def test_the_count_is_not_a_harmonic_of_the_true_one():
    """Teeth with two bumps each: the spectrum peak can sit on twice the count, the pitch must not."""
    th = np.radians(np.arange(gg.NBINS) * 360.0 / gg.NBINS)
    prof = 20.0 + 1.0 * np.cos(40 * th) + 0.9 * np.cos(80 * th)
    n, depth, _ = gg.tooth_fit(prof)
    assert n == 40 and depth > 0.5


def test_the_shaft_radius_is_read_around_the_given_centre(asset_dir):
    pts, _, _ = gg.load_points(asset_dir / "factory_gear_base.usd")
    median, largest = gg.shaft_radius(pts, np.array([20.25, 0.0]), 8.0)
    assert median == pytest.approx(3.0, abs=0.05) and largest == pytest.approx(3.0, abs=0.05)
    assert pts[:, 2].max() == pytest.approx(24.0, abs=0.01)


def test_the_overlap_is_periodic_in_one_pitch_and_the_report_gives_a_window(asset_dir):
    lines = []
    gg.report(asset_dir, out=lines.append)
    text = "\n".join(lines)
    assert "teeth 16" in text and "teeth 36" in text
    assert "WINDOW" in text and "fits for psi" in text
    # rotating the medium gear by one pitch gives the same overlap
    pts = {n: gg.load_points(asset_dir / f"factory_gear_{n}.usd")[0] for n in ("small", "medium", "large")}
    prof = {n: gg.analyse_gear(p)["best"]["prof"] for n, p in pts.items()}
    c = {"small": np.array([50.75, 0.0]), "medium": np.array([20.25, 0.0]), "large": np.array([-30.25, 0.0])}
    a = gg.overlap_curve(prof["medium"], c["medium"], [(prof["small"], c["small"]), (prof["large"], c["large"])], np.array([0.0, 22.5]))
    assert a[0] == pytest.approx(a[1], abs=0.3)
