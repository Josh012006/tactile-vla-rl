"""Reads the geometry of the GearMesh assets: tooth count and pitch of the three gears, tooth heights, where the three shafts are,
and the yaw window in which the teeth of the medium gear (the held one) fit between the teeth of the two others.

Why: the scripted GearMesh demos fail on some seeds because the held gear lands tooth on tooth and the search for the right yaw is blind.
This script measures what the search is looking for (pitch, phase, window) instead of guessing it.

It reads Isaac Lab's Factory USD files (factory_gear_{base,small,medium,large}.usd). They live on NVIDIA's asset server, so run it on a compute node, where Kit can
fetch them (this is the default: it starts Kit headless, like the env server):

    sbatch jobs/job_gear_geometry.sh

or on local USD files (no Kit, only `pxr` and numpy):

    python -m scripts.demos.gear_geometry --usd-dir PATH/TO/Factory

Everything is printed in mm and degrees. Assumptions, printed again where they matter: the gear axis is the asset's up axis, the three gears sit on the three shafts of
the base with their own frame aligned with the base frame, and the free gears are at their default angle (what the env resets them to).
"""
import argparse
import math
import os
import sys
import traceback

import numpy as np

USD_FILES = {"base": "factory_gear_base.usd", "small": "factory_gear_small.usd", "medium": "factory_gear_medium.usd", "large": "factory_gear_large.usd"}
SHAFT_X_MM = {"small": 50.75, "medium": 20.25, "large": -30.25}   # shaft offsets along the base's x axis (isaaclab_tasks factory_tasks_cfg.py)
NBINS = 720               # angular bins of a polar profile (0.5 deg)
ZBANDS = 16               # slices along the gear axis
MIN_TOOTH_DEPTH_MM = 0.3  # a band is "toothed" when its outer radius varies by at least this much
GRID_MM = 0.1             # grid step of the overlap test
PSI_STEP_DEG = 0.25       # step of the medium gear's rotation in the window scan
FIT_AREA_MM2 = 0.05       # a rotation fits when the overlap area is within this of the smallest one


def load_points(path):
    """All mesh vertices of a USD file in its own world frame, in mm, rotated to z up. Also the mesh summary."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"cannot open {path}")
    mm = UsdGeom.GetStageMetersPerUnit(stage) * 1000.0
    up = UsdGeom.GetStageUpAxis(stage)
    cache = UsdGeom.XformCache()
    chunks, meshes = [], []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if not pts:
            continue
        a = np.array(pts, dtype=float)
        m = np.array(cache.GetLocalToWorldTransform(prim))          # row-vector convention
        a = (a @ m[:3, :3] + m[3, :3]) * mm
        chunks.append(a)
        meshes.append((str(prim.GetPath()), len(a), a.min(0), a.max(0)))
    if not chunks:
        raise RuntimeError(f"{path}: no mesh found")
    pts = np.vstack(chunks)
    if up == "Y":
        pts = np.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], axis=1)
    elif up != "Z":
        raise RuntimeError(f"{path}: up axis {up} is not supported")
    return pts, meshes, up


def polar_profile(uv, nbins=NBINS):
    """Outer radius as a function of the angle (nbins values from 0 to 360 deg), empty bins filled by interpolation. None if too empty."""
    r = np.hypot(uv[:, 0], uv[:, 1])
    th = np.arctan2(uv[:, 1], uv[:, 0]) % (2 * np.pi)
    b = (th / (2 * np.pi) * nbins).astype(int) % nbins
    prof = np.full(nbins, -1.0)
    np.maximum.at(prof, b, r)
    filled = prof >= 0
    if filled.mean() < 0.5:
        return None
    idx = np.arange(nbins)
    return np.interp(idx, idx[filled], prof[filled], period=nbins)


def tooth_fit(prof):
    """(tooth count, depth in mm, phase in deg) of a polar profile. The phase is the angle of the centre of a tooth, modulo one pitch."""
    spec = np.fft.rfft(prof - prof.mean())
    amp = np.abs(spec)
    amp[:3] = 0.0                       # no 1, 2 fold shapes: those are an off-centre axis, not teeth
    k = int(np.argmax(amp))
    depth = float(np.percentile(prof, 95) - np.percentile(prof, 5))
    phase = float((-np.degrees(np.angle(spec[k])) / k) % (360.0 / k))
    return k, depth, phase


def analyse_gear(pts):
    """Tooth count, pitch, tip / root radius, phase and z extents of one gear. The profile used later is the one of the most toothed band."""
    ext = pts.max(0) - pts.min(0)
    asym = [abs(ext[(a + 1) % 3] - ext[(a + 2) % 3]) / max(ext[(a + 1) % 3], ext[(a + 2) % 3]) for a in range(3)]
    axis = min(range(3), key=lambda a: (round(asym[a], 2), ext[a]))     # the axis the gear is round around (ties: the thinner one)
    perp = [(axis + 1) % 3, (axis + 2) % 3]                             # right-handed pair around the axis
    uv_all = pts[:, perp]
    centre = uv_all.mean(0)             # the vertex set is symmetric under the tooth rotation: its mean is on the axis
    w = pts[:, axis]
    edges = np.linspace(w.min(), w.max(), ZBANDS + 1)
    bands = []
    for i in range(ZBANDS):
        sel = (w >= edges[i]) & (w <= edges[i + 1]) if i == ZBANDS - 1 else (w >= edges[i]) & (w < edges[i + 1])
        if sel.sum() < 50:
            continue
        uv = uv_all[sel] - centre
        prof = polar_profile(uv)
        if prof is None:
            continue
        n, depth, phase = tooth_fit(prof)
        bands.append({"w0": float(edges[i]), "w1": float(edges[i + 1]), "n": n, "depth": depth, "phase": phase, "prof": prof,
                      "tip": float(np.percentile(prof, 95)), "root": float(np.percentile(prof, 5)), "rmin": float(np.hypot(uv[:, 0], uv[:, 1]).min())})
    toothed = [b for b in bands if b["depth"] >= MIN_TOOTH_DEPTH_MM]
    return {"axis": axis, "centre": centre, "bands": bands, "toothed": toothed, "w_range": (float(w.min()), float(w.max())),
            "extent": ext, "best": max(toothed, key=lambda b: b["depth"]) if toothed else None}


def find_shafts(pts):
    """The three shaft tips of the base: the highest vertices, grouped in x y. Returns the centres (x, y), the tip height, the tip radius, the plate height."""
    top = pts[:, 2].max()
    sel = pts[pts[:, 2] >= top - 0.3][:, :2]
    centres, members = [], []
    for p in sel:
        for i, c in enumerate(centres):
            if np.hypot(*(p - c)) < 4.0:
                members[i].append(p)
                centres[i] = np.mean(members[i], axis=0)
                break
        else:
            centres.append(p.copy())
            members.append([p])
    centres = [np.mean(m, axis=0) for m in members]
    radii = [float(np.mean([np.hypot(*(p - c)) for p in m])) for c, m in zip(centres, members)]
    far = np.array([np.min([np.hypot(*(p[:2] - c)) for c in centres]) for p in pts[::5]])
    plate_top = float(pts[::5][far > 1.5 * max(radii) + 2.0][:, 2].max()) if (far > 1.5 * max(radii) + 2.0).any() else float("nan")
    return centres, float(top), radii, plate_top


def overlap_curve(prof_m, c_m, flanks, psis_deg):
    """Overlap area (mm^2) of the medium gear with the free gears for each rotation psi of the medium gear (deg, counter-clockwise about the axis).
    A gear is the star-shaped region inside its polar profile. flanks: [(profile, centre)]; the free gears are not rotated."""
    idx = np.arange(NBINS)
    areas = np.zeros(len(psis_deg))
    r_m_max = prof_m.max()
    for prof_f, c_f in flanks:
        r_f_max = prof_f.max()
        lo = np.minimum(c_m, c_f) - max(r_m_max, r_f_max)
        hi = np.maximum(c_m, c_f) + max(r_m_max, r_f_max)
        xs = np.arange(lo[0], hi[0], GRID_MM)
        ys = np.arange(lo[1], hi[1], GRID_MM)
        X, Y = np.meshgrid(xs, ys)
        P = np.stack([X.ravel(), Y.ravel()], axis=1)
        d_f = P - c_f
        r_f = np.hypot(d_f[:, 0], d_f[:, 1])
        th_f = np.degrees(np.arctan2(d_f[:, 1], d_f[:, 0])) % 360.0
        in_f = r_f <= np.interp(th_f / 360.0 * NBINS, idx, prof_f, period=NBINS)
        d_m = P[in_f] - c_m
        r_m = np.hypot(d_m[:, 0], d_m[:, 1])
        near = r_m <= r_m_max
        r_m, th_m = r_m[near], np.degrees(np.arctan2(d_m[near, 1], d_m[near, 0]))
        for j, psi in enumerate(psis_deg):
            a = ((th_m - psi) % 360.0) / 360.0 * NBINS
            areas[j] += float((r_m <= np.interp(a, idx, prof_m, period=NBINS)).sum()) * GRID_MM ** 2
    return areas


def intervals(psis, ok):
    """Runs of True in ok as (start, end) in the values of psis."""
    runs, start = [], None
    for i, flag in enumerate(ok):
        if flag and start is None:
            start = i
        if (not flag or i == len(ok) - 1) and start is not None:
            runs.append((float(psis[start]), float(psis[i if flag else i - 1])))
            start = None
    return runs


def report(usd_dir, out=print):
    usd_dir = str(usd_dir).rstrip("/")
    data = {}
    for name, fname in USD_FILES.items():
        path = f"{usd_dir}/{fname}"
        pts, meshes, up = load_points(path)
        data[name] = pts
        out(f"\n== {name}: {path}")
        out(f"   up axis {up}; {len(pts)} vertices; bounding box (mm) x {pts[:, 0].min():.2f}..{pts[:, 0].max():.2f}  y {pts[:, 1].min():.2f}..{pts[:, 1].max():.2f}  z {pts[:, 2].min():.2f}..{pts[:, 2].max():.2f}")
        for m_name, n, lo, hi in meshes[:12]:
            out(f"   mesh {m_name.split('/')[-1]}: {n} vertices, z {lo[2]:.2f}..{hi[2]:.2f}")
    out("\n==== GEARS (one pitch = the rotation that maps the gear onto itself)")
    gears = {}
    for name in ("small", "medium", "large"):
        g = analyse_gear(data[name])
        gears[name] = g
        axis = "xyz"[g["axis"]]
        if g["best"] is None:
            out(f"{name}: no toothed band found (axis {axis}, extent {np.round(g['extent'], 2)} mm)")
            continue
        b = g["best"]
        ns = sorted({t["n"] for t in g["toothed"]})
        out(f"{name}: axis {axis}  teeth {b['n']}  pitch {360.0 / b['n']:.3f} deg  tip radius {b['tip']:.2f} mm  root radius {b['root']:.2f} mm  tooth depth {b['depth']:.2f} mm  "
            f"angle of a tooth's centre {b['phase']:.2f} deg  (tooth counts seen in the toothed bands: {ns})")
        out(f"   toothed z range {min(t['w0'] for t in g['toothed']):.2f}..{max(t['w1'] for t in g['toothed']):.2f} mm of the gear's {g['w_range'][0]:.2f}..{g['w_range'][1]:.2f}  "
            f"smallest radius (bore) {min(t['rmin'] for t in g['bands']):.2f} mm")
    out("\n==== BASE")
    centres, top, radii, plate_top = find_shafts(data["base"])
    order = sorted(range(len(centres)), key=lambda i: -centres[i][0])
    out(f"shaft tips found: {len(centres)} at z {top:.2f} mm, radius {np.round(radii, 2).tolist()} mm; plate top about z {plate_top:.2f} mm (the highest vertex far from the shafts)")
    for i in order:
        out(f"   shaft tip centre x {centres[i][0]:.2f}  y {centres[i][1]:.2f}")
    if len(centres) == 3:
        xs = [centres[i][0] for i in order]
        out(f"   spacing along x: {xs[0] - xs[1]:.2f} and {xs[1] - xs[2]:.2f} mm (expected {SHAFT_X_MM['small'] - SHAFT_X_MM['medium']:.2f} and {SHAFT_X_MM['medium'] - SHAFT_X_MM['large']:.2f}, small / medium / large)")
    ready = len(centres) == 3 and all(gears[n]["best"] is not None and gears[n]["axis"] == 2 for n in gears)
    if not ready:
        out("\nWindow scan skipped: it needs three shafts in the base and three toothed gears round the z axis.")
        return
    shaft = {"small": centres[order[0]], "medium": centres[order[1]], "large": centres[order[2]]}
    prof = {n: gears[n]["best"]["prof"] for n in gears}
    n_m = gears["medium"]["best"]["n"]
    pitch = 360.0 / n_m
    psis = np.arange(0.0, pitch, PSI_STEP_DEG)
    areas = overlap_curve(prof["medium"], shaft["medium"], [(prof["small"], shaft["small"]), (prof["large"], shaft["large"])], psis)
    best = float(areas.min())
    fits = intervals(psis, areas <= best + FIT_AREA_MM2)
    out(f"\n==== WINDOW: rotation psi of the medium gear (deg, counter-clockwise seen from +z, 0 = the asset's own orientation) in which its teeth fit between the others")
    out(f"medium pitch {pitch:.3f} deg. Overlap area with the two free gears: at psi = 0 {areas[0]:.2f} mm^2, smallest {best:.2f} mm^2 at psi = {psis[int(areas.argmin())]:.2f} deg")
    for a, b in fits:
        out(f"   fits for psi in [{a:.2f}, {b:.2f}] deg  (width {b - a + PSI_STEP_DEG:.2f} deg, centre {(a + b) / 2:.2f})")
    out("   overlap area (mm^2) by psi (deg): " + "  ".join(f"{psis[i]:.1f}:{areas[i]:.2f}" for i in range(0, len(psis), int(round(1.0 / PSI_STEP_DEG)))))
    out(f"\nSo: any held yaw is at most {pitch / 2:.2f} deg from a fitting one (half the pitch). The fitting window is {pitch:.2f} deg apart, and as wide as listed above.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--usd-dir", default=None, help="Folder (or URL) holding factory_gear_{base,small,medium,large}.usd. Default: Isaac Lab's Factory asset folder, read through Kit (needs a compute node).")
    args = p.parse_args()
    kit = args.usd_dir is None
    try:
        usd_dir = args.usd_dir
        if kit:
            from isaaclab.app import AppLauncher
            ap = argparse.ArgumentParser()
            AppLauncher.add_app_launcher_args(ap)
            AppLauncher(ap.parse_args(["--headless"]))
            from isaaclab_tasks.direct.factory import factory_tasks_cfg
            usd_dir = factory_tasks_cfg.ASSET_DIR
            print(f"Factory asset folder: {usd_dir}")
            try:
                print(f"GearMesh config: {factory_tasks_cfg.GearMesh()}")
            except Exception as exc:  # noqa: BLE001
                print(f"(GearMesh config not printed: {exc})")
        report(usd_dir)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        if kit:
            os._exit(1)      # Kit keeps the process alive after an exception
        raise
    sys.stdout.flush()
    if kit:
        os._exit(0)          # Kit's threads never finish: leave now


if __name__ == "__main__":
    main()
