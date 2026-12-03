"""Reads the geometry of the GearMesh assets: tooth count and pitch of the three gears, tooth heights, where the three shafts are,
and the yaw window in which the teeth of the medium gear (the held one) fit between the teeth of the two others.

Why: the scripted GearMesh demos fail on some seeds because the held gear lands tooth on tooth and the search for the right yaw is blind.
This script measures what the search is looking for (pitch, phase, window) instead of guessing it.

It reads Isaac Lab's Factory USD files (factory_gear_{base,small,medium,large}.usd). They live on NVIDIA's asset server, so run it on a compute node, where Kit can
fetch them (this is the default: it starts Kit headless, like the env server):

    sbatch jobs/job_gear_geometry.sh

or on local USD files (no Kit, only `pxr` and numpy):

    python -m scripts.demos.gear_geometry --usd-dir PATH/TO/Factory

Second mode, on a running env server (what `sbatch jobs/job_demos.sh gear_probe --task gear_mesh` starts): it checks in a real episode what the window above
needs, and tries it:
  1. SURVEY: for a number of seeds, the yaw of the base, of the held gear and of the two free gears at reset (is the base turned at random? are the free gears at the base's yaw?).
  2. PROBE: for each seed, the hand goes above the hole, turns by 3 degrees to find which way the gear's yaw moves with the hand's, then turns the hand until the gear's yaw
     relative to the base is in the window, goes down and inserts. It prints what happens, step by step.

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
    """(tooth count, depth in mm, phase in deg) of a polar profile. The pitch is the first strong self-similarity of the profile (a spectrum peak alone
    can sit on a harmonic: twice the true count); the count is then refined on the spectrum. The phase is the angle of the centre of a tooth, modulo one pitch."""
    s = prof - prof.mean()
    depth = float(np.percentile(prof, 95) - np.percentile(prof, 5))
    spec = np.fft.rfft(s)
    ac = np.fft.irfft(np.abs(spec) ** 2, n=len(s))
    if ac[0] <= 1e-9:
        return 0, depth, 0.0
    ac = ac / ac[0]
    hi = len(s) // 3
    top = ac[4:hi].max()
    k0 = 0
    for lag in range(4, hi):
        if ac[lag] >= ac[lag - 1] and ac[lag] >= ac[lag + 1] and ac[lag] >= 0.9 * top:
            k0 = int(round(len(s) / lag))
            break
    if k0 < 3:
        return 0, depth, 0.0
    amp = np.abs(spec)
    ks = np.arange(max(3, k0 - 2), k0 + 3)
    k = int(ks[np.argmax(amp[ks])])
    phase = float((-np.degrees(np.angle(spec[k])) / k) % (360.0 / k))
    return k, depth, phase


def analyse_gear(pts):
    """Tooth count, pitch, tip / root radius, phase and z extents of one gear. The profile used later is the one of the most toothed band."""
    ext = pts.max(0) - pts.min(0)
    asym = [abs(ext[(a + 1) % 3] - ext[(a + 2) % 3]) / max(ext[(a + 1) % 3], ext[(a + 2) % 3]) for a in range(3)]
    axis = min(range(3), key=lambda a: (round(asym[a], 2), ext[a]))     # the axis the gear is round around (ties: the thinner one)
    perp = [(axis + 1) % 3, (axis + 2) % 3]                             # right-handed pair around the axis
    uv_all = pts[:, perp]
    centre = (uv_all.min(0) + uv_all.max(0)) / 2     # middle of the bounding box: exact for an even tooth count (the vertex mean is biased by any hub or ridge)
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
    toothed = [b for b in bands if b["depth"] >= MIN_TOOTH_DEPTH_MM and b["n"] >= 3]
    counts = [b["n"] for b in toothed]
    usual = max(set(counts), key=counts.count) if counts else 0
    return {"axis": axis, "centre": centre, "bands": bands, "toothed": toothed, "w_range": (float(w.min()), float(w.max())),
            "extent": ext, "best": max((b for b in toothed if b["n"] == usual), key=lambda b: b["depth"]) if toothed else None}


def shaft_radius(base_pts, centre, z_min):
    """Radius of the shaft around `centre` (x, y): the vertices of the base within 8 mm of it and higher than z_min (above the plate). (median, largest) in mm."""
    d = np.hypot(base_pts[:, 0] - centre[0], base_pts[:, 1] - centre[1])
    sel = (d < 8.0) & (base_pts[:, 2] > z_min)
    if not sel.any():
        return float("nan"), float("nan")
    return float(np.median(d[sel])), float(d[sel].max())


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
        out(f"{name}: axis {axis}  teeth {b['n']}  (module {2 * b['tip'] / (b['n'] + 2):.2f} mm if the tip radius is m(N+2)/2)  pitch {360.0 / b['n']:.3f} deg  tip radius {b['tip']:.2f} mm  root radius {b['root']:.2f} mm  tooth depth {b['depth']:.2f} mm  "
            f"angle of a tooth's centre {b['phase']:.2f} deg  (tooth counts seen in the toothed bands: {ns})")
        out(f"   toothed z range {min(t['w0'] for t in g['toothed']):.2f}..{max(t['w1'] for t in g['toothed']):.2f} mm of the gear's {g['w_range'][0]:.2f}..{g['w_range'][1]:.2f}  "
            f"smallest radius (bore) {min(t['rmin'] for t in g['bands']):.2f} mm")
    out("\n==== BASE AND SHAFTS")
    base = data["base"]
    top = float(base[:, 2].max())
    centres = {n: np.array([SHAFT_X_MM[n], 0.0]) for n in SHAFT_X_MM}
    out(f"shaft tips at z {top:.2f} mm (base bounding box). The gears are modelled on their shafts in the base frame: gear centres (middle of the bounding boxes) vs the shaft offsets of the config:")
    for n in ("small", "medium", "large"):
        g = gears[n]
        out(f"   {n}: gear centre x {g['centre'][0]:.2f} y {g['centre'][1]:.2f}   config x {SHAFT_X_MM[n]:.2f}   shaft radius (median, largest vertex) {shaft_radius(base, centres[n], 8.0)} mm   "
            f"bore radius {min(t['rmin'] for t in g['bands']):.2f} mm")
    out(f"   spacing small-medium {gears['small']['centre'][0] - gears['medium']['centre'][0]:.2f} mm, medium-large {gears['medium']['centre'][0] - gears['large']['centre'][0]:.2f} mm (config: "
        f"{SHAFT_X_MM['small'] - SHAFT_X_MM['medium']:.2f}, {SHAFT_X_MM['medium'] - SHAFT_X_MM['large']:.2f})")
    ready = all(gears[n]["best"] is not None and gears[n]["axis"] == 2 for n in gears)
    if not ready:
        out("\nWindow scan skipped: it needs three toothed gears round the z axis.")
        return
    shaft = centres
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


# ---- Second mode: what a real episode says ------------------------------------------------------
def yaw_deg(quat):
    """Rotation about the vertical (deg) of a quaternion (w, x, y, z)."""
    w, x, y, z = (float(v) for v in np.asarray(quat, dtype=np.float64).reshape(-1)[:4])
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def wrap_deg(angle, period=360.0):
    """angle brought to [-period/2, period/2)."""
    return (angle + period / 2.0) % period - period / 2.0


def read_yaws(debug):
    """(held, base, fingertip) yaw in the env frame (deg), and the free gears' yaw (deg, None when the server cannot say)."""
    g = debug("grasp_trace")
    flank = {}
    try:
        info = debug("flank_gears")
        flank = {n: yaw_deg(info[n]["quat"]) for n in ("small", "large") if isinstance(info, dict) and n in info}
    except Exception:  # noqa: BLE001 -- a server without the op
        pass
    return yaw_deg(g["held_quat"]), yaw_deg(g["fixed_quat"]), yaw_deg(g["fingertip_quat"]), flank


def survey(env, seeds, pitch, window, out=print):
    out("\n==== SURVEY at reset (deg): yaw of the base, and of the held and the free gears relative to it")
    out("seed   base yaw   held - base   (held - base) mod pitch   small - base   large - base")
    for seed in seeds:
        env.reset(seed)
        held, base, _, flank = read_yaws(env.debug)
        rel = wrap_deg(held - base)
        free = "   ".join(f"{wrap_deg(flank[n] - base):+9.3f}" if n in flank else "      n/a" for n in ("small", "large"))
        out(f"{seed:4d}  {base:+9.3f}  {rel:+11.3f}   {rel % pitch:22.3f}   {free}")


def probe_seed(env, seed, args, out=print):
    """One episode: hover, find the sign (gear yaw per hand yaw), turn the gear into the window, insert. Returns a dict."""
    from scripts.demos import collect_waypoint_demos as collect
    from scripts.demos.yaw_check import quat_mul, rotation_since, yaw_quat
    debug, pitch, window = env.debug, args.pitch_deg, args.window_deg
    env.reset(seed)
    geom = debug("task_geometry")
    quat0 = np.asarray(debug("fingertip_pose")["quat"], dtype=np.float64)
    rim = geom["hole_depth"] + collect.GEAR_RIM_EXTRA_MM * 1e-3
    waypoints = collect.make_waypoints(rim, collect.ALIGN_TOL_MM * 1e-3, collect.HOVER_MARGIN, 1.0, collect.Caps(), None,
                                       collect.GEAR_INSERT_GATE_MM * 1e-3, collect.GEAR_INSERT_FADE_MM * 1e-3)
    state = {"obs": env.observation(), "yaw_cmd": 0.0, "t": 0, "inserted_run": 0, "status": None}
    lead = np.deg2rad(2.0)

    def offset():
        return np.asarray(state["obs"]["extra/peg_socket_offset"], dtype=np.float64)

    def goal_move(w):
        limit = np.array([w.max_xy, w.max_xy, w.max_z])
        return np.clip(np.asarray(w.goal(offset())) - offset(), -limit, limit)

    def step(peg_delta, turn_deg=0.0):
        """One env step: the peg moves by peg_delta, the hand's yaw command moves by turn_deg (about the gear's own axis: the swing of the lever is cancelled)."""
        peg_delta = np.array(peg_delta, dtype=np.float64)
        if turn_deg != 0.0:
            hand = debug("fingertip_pose")
            turned = np.deg2rad(rotation_since(quat0, hand["quat"])[0])
            new = float(np.clip(state["yaw_cmd"] + np.deg2rad(turn_deg), turned - lead, turned + lead))
            turn = new - turned
            state["yaw_cmd"] = new
            lever = np.asarray(debug("peg_pose")["pos"], np.float64)[:2] - np.asarray(hand["pos"], np.float64)[:2]
            peg_delta[:2] -= collect.swing_of_a_turn(lever, turn)
        q_meas = np.asarray(state["obs"]["observation/joint_position"], dtype=np.float64)
        q_ik = np.asarray(debug("ik_joint_target", delta_pos=peg_delta, target_quat=quat_mul(yaw_quat(state["yaw_cmd"]), quat0))["q_target"], dtype=np.float64)
        q_target = q_meas + np.clip(q_ik - q_meas, -collect.MAX_JOINT_STEP, collect.MAX_JOINT_STEP)
        env.step(np.concatenate([q_target, [collect.GRIPPER_CLOSED]]).astype(np.float32))
        state["obs"], state["status"] = env.observation(), env.status()
        state["t"] += 1
        state["inserted_run"] = state["inserted_run"] + 1 if state["status"].inserted else 0

    def rel_yaw():
        held, base, hand, _ = read_yaws(debug)
        return wrap_deg(held - base), hand

    result = {"seed": seed, "ok": False}
    # 1. above the hole
    for _ in range(150):
        w = waypoints[1] if waypoints[0].reached(offset()) else waypoints[0]
        if w is waypoints[1] and w.reached(offset()):
            break
        step(goal_move(w))
    rel0, hand0 = rel_yaw()
    held, base, _, flank = read_yaws(debug)
    out(f"\nseed {seed}: above the hole after {state['t']} steps, xy {np.hypot(*offset()[:2]) * 1e3:.2f} mm, z {offset()[2] * 1e3:.1f} mm. Gear yaw relative to the base {rel0:+.2f} deg "
        f"(mod pitch {rel0 % pitch:.2f}; the window is at {window:.2f} mod {pitch:g}); base yaw {base:+.2f}"
        + (f"; free gears relative to the base: " + ", ".join(f"{n} {wrap_deg(v - base):+.2f}" for n, v in flank.items()) if flank else ""))
    # 2. which way does the gear turn when the hand turns?
    for _ in range(3):
        step(goal_move(waypoints[1]), turn_deg=1.0)
    for _ in range(5):
        step(goal_move(waypoints[1]))
    rel1, hand1 = rel_yaw()
    d_hand, d_gear = wrap_deg(hand1 - hand0), wrap_deg(rel1 - rel0)
    gain = d_gear / d_hand if abs(d_hand) > 0.5 else float("nan")
    out(f"   a turn of the hand: +1 deg x 3 -> the hand turned {d_hand:+.2f} deg, the gear {d_gear:+.2f} deg: gear / hand = {gain:+.2f}  (xy now {np.hypot(*offset()[:2]) * 1e3:.2f} mm)")
    if not np.isfinite(gain) or abs(gain) < 0.3:
        out("   the gear does not follow the hand: no alignment possible, stop.")
        result.update(gain=gain)
        return result
    gain = math.copysign(1.0, gain)
    # 3. turn the gear into the window, 4. insert; the yaw is corrected all along
    inserted_at, log_every, aligned_at = None, 10, None
    for _ in range(args.max_steps):
        rel, _ = rel_yaw()
        err = wrap_deg(window - rel, pitch)
        rate = args.yaw_rate_deg if aligned_at is None else 0.2
        turn = float(np.clip(0.6 * err * gain, -rate, rate)) if abs(err) > 0.15 else 0.0
        if aligned_at is None and abs(err) <= 0.15:
            aligned_at = state["t"]
            out(f"   in the window at step {state['t']}: gear yaw {rel:+.2f} (error {err:+.2f} deg), xy {np.hypot(*offset()[:2]) * 1e3:.2f} mm")
        w = waypoints[1] if aligned_at is None else None
        if w is None:
            wp = max(2, 0)
            while wp < len(waypoints) - 1 and waypoints[wp].reached(offset()):
                wp += 1
            w = waypoints[wp]
        step(goal_move(w), turn_deg=turn)
        if (state["t"] % log_every) == 0:
            out(f"   t={state['t']:3d} {w.name:7s} xy {np.hypot(*offset()[:2]) * 1e3:5.2f} mm  z {offset()[2] * 1e3:5.1f} mm  gear yaw {rel:+7.2f}  error {err:+6.2f}")
        if state["status"].done or state["inserted_run"] >= collect.HOLD_AFTER_SUCCESS:
            break
    rel, _ = rel_yaw()
    result.update(ok=bool(state["inserted_run"] >= collect.HOLD_AFTER_SUCCESS or state["status"].success), steps=state["t"], gain=gain, aligned_at=aligned_at,
                  final_mm=(offset() * 1e3).round(2).tolist(), final_yaw_mod=round(rel % pitch, 2))
    out(f"   {'INSERTED' if result['ok'] else 'NOT inserted'} after {state['t']} steps; final offset (mm) {result['final_mm']}; gear yaw mod {pitch:g} = {result['final_yaw_mod']:.2f} (window {window:.2f})")
    return result


def run_probe(args, out=print):
    from scripts.demos import collect_waypoint_demos as collect
    from scripts.demos.single_env import SingleEnv
    env = SingleEnv(args.host, args.port, hold_steps=collect.HOLD_AFTER_SUCCESS, gripper_can_open=False)
    if env.debug("task_geometry").get("task") not in (None, "gear_mesh"):
        raise SystemExit("this probe needs the GearMesh server: sbatch jobs/job_demos.sh gear_probe --task gear_mesh")
    survey_seeds = list(range(args.survey_from, args.survey_from + args.survey_count))
    if survey_seeds:
        survey(env, survey_seeds, args.pitch_deg, args.window_deg, out)
    results = [probe_seed(env, int(s), args, out) for s in args.seeds.split(",") if s.strip()]
    out("\n==== SUMMARY")
    for r in results:
        out(f"seed {r['seed']}: {'INSERTED' if r.get('ok') else 'not inserted'}  steps {r.get('steps', '-')}  gear/hand {r.get('gain', float('nan')):+.2f}  final offset {r.get('final_mm', '-')}")
    out(f"{sum(bool(r.get('ok')) for r in results)} of {len(results)} inserted")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--usd-dir", default=None, help="Folder (or URL) holding factory_gear_{base,small,medium,large}.usd. Default: Isaac Lab's Factory asset folder, read through Kit (needs a compute node).")
    p.add_argument("--probe", action="store_true", help="Second mode: survey and episodes on a running GearMesh env server (see the top of this file).")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--seeds", default="100,101,102,103,104", help="--probe: the seeds of the episodes.")
    p.add_argument("--survey-from", type=int, default=100, help="--probe: first seed of the survey.")
    p.add_argument("--survey-count", type=int, default=20, help="--probe: number of seeds of the survey (0 = none).")
    p.add_argument("--window-deg", type=float, default=5.12, help="--probe: the gear's yaw relative to the base (deg, modulo --pitch-deg) at which its teeth fit (the window of the geometry report).")
    p.add_argument("--pitch-deg", type=float, default=9.0, help="--probe: the medium gear's tooth pitch (deg).")
    p.add_argument("--yaw-rate-deg", type=float, default=0.5, help="--probe: the fastest turn of the hand per step while aligning (deg).")
    p.add_argument("--max-steps", type=int, default=200, help="--probe: steps of the episode after the hover.")
    args = p.parse_args()
    if args.probe:
        run_probe(args)
        return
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
