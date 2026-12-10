"""Properties of a demonstration set (section 7 of docs/studies/q1_demo_properties.md), computed from the .npz files alone.

No evaluation, no GPU, no server. The same functions can be applied to the `trajectories/<step>/ep_<i>.npz` files of a rollout
(same array names; the observations have one more row than the actions and are cut to the length of the actions).

Everything that fixes a number (tolerance, success heights, engagement height, bin grids, thresholds, floors) is a constant of this
file, the same for the three tasks, written before any result was looked at.

Units: offsets in the files are metres (`peg_socket_offset`, target pose minus held object); here they are millimetres.
Normalised xy = xy offset / 2.5 mm. Normalised height h = z offset / success height of the task (z = 0 is the fully seated pose).
"""
import numpy as np

# ---- fixed constants -------------------------------------------------------------------------------------------------------------------

DT = 1.0 / 15.0                      # control step, s
XY_TOL_MM = 2.5                      # FORGE xy success tolerance
TASKS = {                            # folder prefix, success height (mm: fixed asset height or thread pitch x success threshold), horizon (steps)
    "peg_insert": {"folder": "ForgePegInsert", "success_z_mm": 1.0, "horizon": 150},
    "gear_mesh": {"folder": "ForgeGearMesh", "success_z_mm": 1.0, "horizon": 300},
    "nut_thread": {"folder": "ForgeNutThread", "success_z_mm": 0.75, "horizon": 450},
}
SETS = ("scripted", "noisy", "teleop")
ENGAGE_H = 25.0                      # engagement height, in success heights (peg: the rim of the hole, 25 mm); the same normalised value for every task
CONTACT_N = 5.0                      # contact force threshold, N
SPIKE_N = 10.0                       # force spike threshold, N (upward crossings are counted)
IDLE_RAD = 1e-3                      # a step with every joint moving less than this is idle
REV_H = 1.0                          # a rise of the height of more than 1 success height in one step is a progress reversal ...
REV_XY = 0.2                         # ... as is a rise of the xy error of more than 0.2 tolerance (0.5 mm)
XY_EDGES = np.array([1, 2, 4, 8, 16, 32], float)                    # bin edges of the normalised xy (7 bins)
H_EDGES = np.array([1, 2, 5, 10, 25, 50, 100], float)               # bin edges of the normalised height (8 bins)
H_BANDS = (2.0, 10.0, 25.0)                                          # bands of the normalised height for the time fractions
N_RESAMPLE = 64                      # points of a path resampled on normalised time (median path)
N_DTW = 32                           # points of a path for the dynamic time warping
K_NEIGHBOURS = 3                     # nearest neighbours in initial-offset space for the consistency measure
LATERAL_SCALE_MM = 20.0              # scale of x and y in the path distances (8 tolerances); the vertical scale is the engagement height
MIN_DEMOS_PER_BIN = 2                # a bin enters the action variance when at least this many demonstrations visit it

# name -> (group, label)
PER_DEMO = {
    "init_xy_n": ("Coverage", "initial xy offset (tolerances)"),
    "init_h": ("Coverage", "initial height (success heights)"),
    "recovery_frac": ("Recovery", "share of off-tolerance frames where the next step reduces the xy error"),
    "median_path_dist": ("Recovery", "distance of the path to the median path of the set"),
    "reversals": ("Recovery", "progress reversals after engagement (events per demo)"),
    "jerk_mrad": ("Smoothness", "mean absolute second difference of the joint targets (mrad)"),
    "disp_mean_mrad": ("Smoothness", "mean joint displacement per step (mrad)"),
    "disp_peak_mrad": ("Smoothness", "peak joint displacement per step (mrad)"),
    "lead_mrad": ("Smoothness", "command lead: mean over steps of the largest joint gap target - position (mrad)"),
    "steps": ("Timing", "steps to success"),
    "steps_frac": ("Timing", "steps to success / horizon"),
    "band_lt2": ("Timing", "time share at h < 2"),
    "band_2_10": ("Timing", "time share at 2 <= h < 10"),
    "band_10_25": ("Timing", "time share at 10 <= h < 25"),
    "band_ge25": ("Timing", "time share at h >= 25"),
    "idle_frac": ("Timing", "share of idle steps"),
    "force_peak": ("Contact and force", "peak force norm (N)"),
    "force_mean": ("Contact and force", "mean force norm (N)"),
    "impulse": ("Contact and force", "force impulse below the engagement height (N s)"),
    "spikes": ("Contact and force", "force spikes (number of crossings of the spike threshold)"),
    "t_contact": ("Contact and force", "steps to first contact (demos with a contact)"),
    "has_contact": ("Contact and force", "share of demos with a contact"),
    "xy_at_engage_n": ("Precision", "xy error when the engagement height is first crossed (tolerances)"),
    "path_eff": ("Precision", "path length / straight-line distance (offset space, mm)"),
    "final_xy_n": ("Precision", "final xy error (tolerances)"),
    "dtw_nn": ("Consistency", "DTW distance to the nearest neighbours in the set"),
}
SET_LEVEL = {
    "init_xy_sd": ("Coverage", "SD of the initial xy offset (tolerances)"),
    "init_xy_range": ("Coverage", "range of the initial xy error (tolerances)"),
    "init_h_sd": ("Coverage", "SD of the initial height (success heights)"),
    "init_h_range": ("Coverage", "range of the initial height (success heights)"),
    "occupancy": ("Coverage", "share of the 56 (xy, h) bins visited by the set"),
    "action_sd_mrad": ("Coverage", "SD of the action (target - position) across demos in the same bin (mrad)"),
    "steps_cv": ("Timing", "coefficient of variation of the steps to success"),
}
ALL_METRICS = {**PER_DEMO, **SET_LEVEL}
ORDER = ["Coverage", "Recovery", "Smoothness", "Timing", "Contact and force", "Precision", "Consistency"]

NB_BINS = (len(XY_EDGES) + 1) * (len(H_EDGES) + 1)


# ---- loading ---------------------------------------------------------------------------------------------------------------------------

def load_demo(path):
    """The arrays of one .npz as floats, cut to the number of actions T: {"act" (T, 7) targets, "q" (T, 7) positions, "off" (T, 3) mm, "force" (T,) N}."""
    with np.load(path) as d:
        act = np.asarray(d["actions"], float)[:, :7]
        T = len(act)
        q = np.asarray(d["joint_position"], float)[:T, :7]
        off = np.asarray(d["peg_socket_offset"], float)[:T, :3] * 1000.0
        force = np.linalg.norm(np.asarray(d["ft_force"], float)[:T, :3], axis=1)
    n = min(len(q), len(off), len(force))
    return {"act": act[:n], "q": q[:n], "off": off[:n], "force": force[:n]}


def _rising_edges(mask):
    mask = np.asarray(mask, bool)
    return int(mask[0]) + int(np.sum(mask[1:] & ~mask[:-1])) if len(mask) else 0


def _scaled_path(off, success_z_mm):
    """Offsets (T, 3) in mm as coordinates of comparable size: x, y over 20 mm, z over the engagement height."""
    return off / np.array([LATERAL_SCALE_MM, LATERAL_SCALE_MM, ENGAGE_H * success_z_mm])


def _resample(path, n):
    u = np.linspace(0.0, 1.0, len(path))
    v = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(v, u, path[:, k]) for k in range(path.shape[1])], axis=1)


def dtw(a, b):
    """Dynamic-time-warping distance of two paths (n, 3) and (m, 3), divided by n + m."""
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, m] / (n + m))


def bin_index(xy_n, h):
    """Index of the (xy, h) bin of every frame, 0 .. NB_BINS - 1."""
    return np.digitize(xy_n, XY_EDGES) * (len(H_EDGES) + 1) + np.digitize(h, H_EDGES)


# ---- one demonstration -----------------------------------------------------------------------------------------------------------------

def demo_metrics(d, task):
    """Per-demonstration metrics (PER_DEMO without the two that need the whole set: median_path_dist, dtw_nn)."""
    cfg = TASKS[task]
    off, q, act, force = d["off"], d["q"], d["act"], d["force"]
    T = len(off)
    xy_n = np.hypot(off[:, 0], off[:, 1]) / XY_TOL_MM
    h = off[:, 2] / cfg["success_z_mm"]
    out = {"init_xy_n": xy_n[0], "init_h": h[0], "steps": float(T), "steps_frac": T / cfg["horizon"]}

    m = xy_n[:-1] > 1.0
    out["recovery_frac"] = float(np.mean(xy_n[1:][m] < xy_n[:-1][m])) if m.any() else np.nan
    below = np.flatnonzero(h <= ENGAGE_H)
    e = int(below[0]) if len(below) else None
    if e is not None and T - e > 1:
        rev = (np.diff(h[e:]) > REV_H) | (np.diff(xy_n[e:]) > REV_XY)
        out["reversals"] = float(_rising_edges(rev))
    else:
        out["reversals"] = np.nan if e is None else 0.0

    dq = np.diff(q, axis=0)
    step = np.linalg.norm(dq, axis=1)
    out["jerk_mrad"] = float(np.mean(np.abs(np.diff(act, n=2, axis=0)))) * 1e3 if T > 2 else np.nan
    out["disp_mean_mrad"] = float(step.mean()) * 1e3 if len(step) else np.nan
    out["disp_peak_mrad"] = float(step.max()) * 1e3 if len(step) else np.nan
    out["lead_mrad"] = float(np.mean(np.max(np.abs(act - q), axis=1))) * 1e3
    out["idle_frac"] = float(np.mean(np.max(np.abs(dq), axis=1) < IDLE_RAD)) if len(dq) else np.nan

    lo, mid, hi = H_BANDS
    out["band_lt2"] = float(np.mean(h < lo))
    out["band_2_10"] = float(np.mean((h >= lo) & (h < mid)))
    out["band_10_25"] = float(np.mean((h >= mid) & (h < hi)))
    out["band_ge25"] = float(np.mean(h >= hi))

    out["force_peak"] = float(force.max())
    out["force_mean"] = float(force.mean())
    out["impulse"] = float(force[h <= ENGAGE_H].sum() * DT)
    out["spikes"] = float(_rising_edges(force >= SPIKE_N))
    contact = np.flatnonzero(force >= CONTACT_N)
    out["has_contact"] = float(len(contact) > 0)
    out["t_contact"] = float(contact[0]) if len(contact) else np.nan

    out["xy_at_engage_n"] = float(xy_n[e]) if e is not None else np.nan
    length = float(np.sum(np.linalg.norm(np.diff(off, axis=0), axis=1)))
    straight = float(np.linalg.norm(off[-1] - off[0]))
    out["path_eff"] = length / straight if straight > 1e-6 else np.nan
    out["final_xy_n"] = float(xy_n[-1])
    return out


def sanity(d, task):
    """Checks of the file against the success test: last recorded xy and height, and whether they satisfy it."""
    cfg = TASKS[task]
    xy_n = float(np.hypot(d["off"][-1, 0], d["off"][-1, 1]) / XY_TOL_MM)
    h = float(d["off"][-1, 2] / cfg["success_z_mm"])
    return {"final_xy_n": xy_n, "final_h": h, "final_ok": float(xy_n <= 1.0 and h <= 1.0)}


# ---- one set ---------------------------------------------------------------------------------------------------------------------------

def set_arrays(demos, task):
    """Everything computed once per set: per-demo metrics table (n, len(PER_DEMO)), per-demo bin means of the action, presence per bin."""
    cfg = TASKS[task]
    rows = [demo_metrics(d, task) for d in demos]
    paths = [_scaled_path(d["off"], cfg["success_z_mm"]) for d in demos]
    # distance to the median path (paths resampled on normalised time)
    res = np.stack([_resample(p, N_RESAMPLE) for p in paths])
    med = np.median(res, axis=0)
    for r, x in zip(rows, res):
        r["median_path_dist"] = float(np.mean(np.linalg.norm(x - med, axis=1)))
    # DTW to the nearest neighbours in initial-offset space
    short = [_resample(p, N_DTW) for p in paths]
    start = np.stack([p[0] for p in paths])
    n = len(demos)
    k = min(K_NEIGHBOURS, n - 1)
    dist = np.linalg.norm(start[:, None, :] - start[None, :, :], axis=2)
    for i, r in enumerate(rows):
        if k < 1:
            r["dtw_nn"] = np.nan
            continue
        nn = [j for j in np.argsort(dist[i]) if j != i][:k]
        r["dtw_nn"] = float(np.mean([dtw(short[i], short[j]) for j in nn]))
    table = np.array([[r[name] for name in PER_DEMO] for r in rows], float)
    # per demo: mean action (target - position) in each bin, and which bins were visited
    means = np.full((n, NB_BINS, 7), np.nan)
    for i, d in enumerate(demos):
        xy_n = np.hypot(d["off"][:, 0], d["off"][:, 1]) / XY_TOL_MM
        h = d["off"][:, 2] / cfg["success_z_mm"]
        b = bin_index(xy_n, h)
        delta = d["act"] - d["q"]
        for v in np.unique(b):
            means[i, v] = delta[b == v].mean(axis=0)
    return {"table": table, "bins": means}


def set_level(arr, idx):
    """Metrics of the set made of the demonstrations `idx` (indices into the arrays, repeats allowed for a bootstrap sample)."""
    t = arr["table"][idx]
    col = {name: t[:, i] for i, name in enumerate(PER_DEMO)}
    out = {name: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for name, v in col.items()}
    xy0, h0 = col["init_xy_n"], col["init_h"]
    out["init_xy_sd"] = float(np.std(xy0, ddof=1)) if len(idx) > 1 else np.nan
    out["init_xy_range"] = float(xy0.max() - xy0.min())
    out["init_h_sd"] = float(np.std(h0, ddof=1)) if len(idx) > 1 else np.nan
    out["init_h_range"] = float(h0.max() - h0.min())
    steps = col["steps"]
    out["steps_cv"] = float(np.std(steps, ddof=1) / steps.mean()) if len(idx) > 1 and steps.mean() > 0 else np.nan
    sel = arr["bins"][idx]
    present = ~np.isnan(sel[:, :, 0])
    cnt = present.sum(axis=0)
    out["occupancy"] = float(np.mean(cnt > 0))
    ok = cnt >= MIN_DEMOS_PER_BIN
    if ok.any():
        x = np.where(present[:, :, None], sel, 0.0)
        s1, s2 = x.sum(axis=0), (x ** 2).sum(axis=0)
        c = np.maximum(cnt, 1)[:, None]
        var = np.clip((s2 - s1 ** 2 / c) / np.maximum(c - 1, 1), 0.0, None)   # (bins, 7)
        out["action_sd_mrad"] = float(np.sqrt(np.mean(var[ok]))) * 1e3
    else:
        out["action_sd_mrad"] = np.nan
    return out


def bootstrap(arr, n_boot, rng):
    """Point estimate and 95 % percentile interval over demonstrations, for every metric: {name: (value, lo, hi)}."""
    n = len(arr["table"])
    point = set_level(arr, np.arange(n))
    draws = [set_level(arr, rng.integers(0, n, n)) for _ in range(n_boot)]
    out = {}
    for name in ALL_METRICS:
        v = np.array([x[name] for x in draws], float)
        v = v[np.isfinite(v)]
        out[name] = (point[name], float(np.percentile(v, 2.5)) if len(v) > 20 else np.nan, float(np.percentile(v, 97.5)) if len(v) > 20 else np.nan)
    return out


# ---- across the sets of a task ---------------------------------------------------------------------------------------------------------

def eta_squared(values, labels):
    """Between-set sum of squares / total sum of squares, of one metric over the demonstrations of all the sets (NaN dropped)."""
    values, labels = np.asarray(values, float), np.asarray(labels)
    ok = np.isfinite(values)
    values, labels = values[ok], labels[ok]
    if len(values) < 3 or len(set(labels)) < 2:
        return np.nan
    total = np.sum((values - values.mean()) ** 2)
    if total <= 0:
        return np.nan
    between = sum(np.sum(labels == g) * (values[labels == g].mean() - values.mean()) ** 2 for g in set(labels))
    return float(between / total)


def effective_rank(table, names, min_valid=0.9):
    """Dimensions among the per-demonstration metrics of a task (rows = demonstrations of all sets).
    Columns with fewer than `min_valid` finite values or no variance are left out, NaN replaced by the column mean, columns standardised.
    Returns {"n_columns", "eigenvalues", "n80", "n90", "participation_ratio"}."""
    table = np.asarray(table, float)
    keep = [i for i in range(table.shape[1]) if np.isfinite(table[:, i]).mean() >= min_valid and np.nanstd(table[:, i]) > 0]
    x = table[:, keep].copy()
    for j in range(x.shape[1]):
        bad = ~np.isfinite(x[:, j])
        x[bad, j] = np.nanmean(x[:, j])
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    corr = np.corrcoef(x, rowvar=False)
    eig = np.sort(np.clip(np.linalg.eigvalsh(corr), 0, None))[::-1]
    share = eig / eig.sum()
    cum = np.cumsum(share)
    return {"columns": [names[i] for i in keep], "eigenvalues": eig, "n80": int(np.searchsorted(cum, 0.80) + 1), "n90": int(np.searchsorted(cum, 0.90) + 1),
            "participation_ratio": float(eig.sum() ** 2 / np.sum(eig ** 2))}
