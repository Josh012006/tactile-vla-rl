"""GearMesh: can the hand still reach the seated pose with the gear where it is held? (clearance of the hand over the gear base and the two free gears)

Why. The held gear is put in the fingers by FORGE, the fingers close, and the pads move it (measured, 7 seeds: 14.2 to 18.6 mm between the fingertip and the gear's origin, 4.4 mm of spread). Nothing checked that
the gear sticks out of the fingers far enough: when it does not, the fingers (or the hand) meet the plate of the base or a free gear before the gear is seated, and the task cannot be done from that start.

What is computed, for one environment, at the START of an episode: the hand is moved rigidly to where it would be with the gear seated (the gear's origin goes to the success pose: its x y onto the
shaft, its z to FORGE's target; yaw is ignored), and for every point of the robot's collision meshes the height above the top surface of what stands on the table (the base, the two free gears) at the same x y is measured.
The smallest of these heights is the CLEARANCE: >= 0 the hand can go down without touching anything, < 0 it cannot (the amount is how far the gear should be lower in the fingers).
`plan_lowering` turns it into the distance to push the gear down in the fingers.

Pure numpy except the extraction of the meshes from the USD stage (`pxr`, which Isaac's Kit brings). The poses come from the simulation, the meshes from the assets: the numbers live in the USD files of the robot and of the
Factory gears, which are not in the repo (they are fetched / built on the cluster), so the check runs in the env server (src/envs/isaaclab/forge_env.py, forge_backend.py `gear_clearance`).
Frames: positions in metres, quaternions (w, x, y, z), as Isaac Lab.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CELL_M = 5e-4                # side of a cell of the height map (0.5 mm)
MAX_CELLS_PER_SIDE = 800     # a bigger scene gets bigger cells: the map stays small


# ---- quaternions -----------------------------------------------------------------------------------------------------------
def quat_apply(q, v):
    """Rotate the vectors v (..., 3) by the quaternion q (4,) (w, x, y, z)."""
    q = np.asarray(q, dtype=np.float64)
    w, u = q[0], q[1:4]
    v = np.asarray(v, dtype=np.float64)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def quat_apply_inverse(q, v):
    q = np.asarray(q, dtype=np.float64)
    return quat_apply(np.array([q[0], -q[1], -q[2], -q[3]]), v)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


# ---- the top surface of a mesh, on a grid -----------------------------------------------------------------------------------
class HeightMap:
    """Highest z of the surfaces of the meshes above every cell of a grid of the x y plane (-inf where there is nothing). In the frame the points were given in."""

    def __init__(self, x0: float, y0: float, cell: float, grid: np.ndarray):
        self.x0, self.y0, self.cell, self.grid = float(x0), float(y0), float(cell), grid

    def top(self, xy: np.ndarray) -> np.ndarray:
        """Highest surface below / at each x y (N, 2): -inf outside the map or on an empty cell."""
        ix = np.floor((xy[:, 0] - self.x0) / self.cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - self.y0) / self.cell).astype(np.int64)
        ny, nx = self.grid.shape
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        out = np.full(len(xy), -np.inf)
        out[inside] = self.grid[iy[inside], ix[inside]]
        return out


def sample_triangles(points: np.ndarray, triangles: np.ndarray, spacing: float) -> np.ndarray:
    """Points on the surface of the triangles, at most `spacing` apart (their vertices included): (K, 3). Triangles are grouped by the number of subdivisions their longest edge needs."""
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    longest = np.maximum(np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1)), np.linalg.norm(a - c, axis=1))
    n_sub = np.maximum(1, np.ceil(longest / spacing).astype(np.int64))
    chunks = []
    for n in np.unique(n_sub):
        sel = n_sub == n
        ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (ii + jj) <= n
        w1, w2 = ii[keep] / n, jj[keep] / n
        w0 = 1.0 - w1 - w2
        pts = w0[None, :, None] * a[sel][:, None, :] + w1[None, :, None] * b[sel][:, None, :] + w2[None, :, None] * c[sel][:, None, :]
        chunks.append(pts.reshape(-1, 3))
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3))


def top_heightmap(points: np.ndarray, triangles: np.ndarray, cell: float = CELL_M) -> HeightMap:
    """The top surface of a triangle mesh (several meshes: concatenate them first) as a height map. Each cell also takes the value of its eight neighbours: the lookup of a point
    that falls a hair outside the surface can only say 'there is something' (the check errs towards the cautious side)."""
    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    lo, hi = points[:, :2].min(0), points[:, :2].max(0)
    cell = max(cell, float((hi - lo).max()) / MAX_CELLS_PER_SIDE)
    samples = sample_triangles(points, triangles, cell / 2.0)
    nx, ny = int(np.floor((hi[0] - lo[0]) / cell)) + 1, int(np.floor((hi[1] - lo[1]) / cell)) + 1
    grid = np.full((ny, nx), -np.inf)
    ix = np.clip(np.floor((samples[:, 0] - lo[0]) / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((samples[:, 1] - lo[1]) / cell).astype(np.int64), 0, ny - 1)
    np.maximum.at(grid, (iy, ix), samples[:, 2])
    padded = np.pad(grid, 1, constant_values=-np.inf)
    out = grid.copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out = np.maximum(out, padded[dy:dy + ny, dx:dx + nx])
    return HeightMap(lo[0], lo[1], cell, out)


# ---- the clearance of the hand ----------------------------------------------------------------------------------------------
class HandClearance:
    """The robot's meshes (one array of points per link, in the link's frame) and the height map of what stands on the table (in the fixed object's frame).

    `clearance(...)` for one environment: link poses (B, 3) / (B, 4) in the world, the fixed object's pose, and `shift` (3,), the move the hand would make to bring the gear to its seated pose."""

    def __init__(self, link_names: Sequence[str], link_points: Sequence[np.ndarray], heightmap: HeightMap):
        self.link_names = list(link_names)
        self.link_points = [np.asarray(p, dtype=np.float64).reshape(-1, 3) for p in link_points]
        self.heightmap = heightmap

    def clearance(self, link_pos: np.ndarray, link_quat: np.ndarray, fixed_pos: np.ndarray, fixed_quat: np.ndarray, shift: np.ndarray) -> Tuple[float, str, np.ndarray]:
        """(smallest height (m) of a robot point over the surfaces below it once the hand is moved by `shift`, name of the link that has it, smallest height of every link)."""
        per_link = np.full(len(self.link_names), np.inf)
        for k, pts in enumerate(self.link_points):
            if not len(pts):
                continue
            world = quat_apply(link_quat[k], pts) + link_pos[k] + shift                  # the point, with the hand where it would be
            local = quat_apply_inverse(fixed_quat, world - fixed_pos)                    # ... in the fixed object's frame, where the height map is
            top = self.heightmap.top(local[:, :2])
            height = local[:, 2] - top                                                   # +inf where nothing is below (top = -inf)
            per_link[k] = float(height.min())
        k = int(np.argmin(per_link))
        return float(per_link[k]), self.link_names[k], per_link


def plan_lowering(clearance_m: float, margin_m: float, max_lowering_m: float) -> Tuple[float, bool]:
    """How far (m, >= 0) the gear has to go down in the fingers so that the clearance reaches `margin_m`, and whether that can be done (False = more than `max_lowering_m`, nothing should be done).
    A hand that clears the table by `margin_m` or more asks for 0: those starts are never touched."""
    need = margin_m - clearance_m
    if need <= 0.0:
        return 0.0, True
    return need, need <= max_lowering_m


# ---- the meshes of the USD stage (pxr) ------------------------------------------------------------------------------------------
def _meshes_under(stage, root_prim, relative_to_prim, collision_only: bool, prune_paths=()):
    """[(points (M, 3) in metres in the frame of `relative_to_prim`, triangles (T, 3))] of the meshes below `root_prim` (instance proxies included).
    collision_only: the meshes that have a collision API (themselves or an ancestor below `root_prim`); when there is none, every mesh.
    prune_paths: paths of prims whose subtree is skipped (the nested links of a link: their meshes belong to them)."""
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.XformCache()
    scale = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    up = UsdGeom.GetStageUpAxis(stage)
    prune = {str(p) for p in prune_paths}
    found = []
    it = iter(Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()))
    for prim in it:
        if prim != root_prim and str(prim.GetPath()) in prune:
            it.PruneChildren()
            continue
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts, counts, idx = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or counts is None or idx is None:
            continue
        has_collision, p = False, prim
        while p and p.IsValid():
            if p.HasAPI(UsdPhysics.CollisionAPI):
                has_collision = True
                break
            if p == root_prim:
                break
            p = p.GetParent()
        m = np.array(cache.ComputeRelativeTransform(prim, relative_to_prim)[0], dtype=np.float64)       # row-vector convention
        a = (np.array(pts, dtype=np.float64) @ m[:3, :3] + m[3, :3]) * scale
        if up == "Y":
            a = np.stack([a[:, 0], -a[:, 2], a[:, 1]], axis=1)
        tris, k = [], 0
        for c in counts:                                  # fan triangulation of every face
            for j in range(1, c - 1):
                tris.append((idx[k], idx[k + j], idx[k + j + 1]))
            k += c
        found.append((has_collision, a, np.array(tris, dtype=np.int64).reshape(-1, 3)))
    if collision_only and any(h for h, _, _ in found):
        found = [f for f in found if f[0]]
    return [(a, t) for _, a, t in found]


def link_paths_by_name(stage, robot_root_path: str, link_names: Sequence[str]) -> List[str]:
    """Fallback when the physics view does not give the prim path of every link: the first prim under the robot's root called like each body. Two bodies with one name are an error."""
    from pxr import Usd
    root = stage.GetPrimAtPath(robot_root_path)
    if not root or not root.IsValid():
        raise RuntimeError(f"no robot prim at {robot_root_path}")
    if len(set(link_names)) != len(link_names):
        raise RuntimeError("two links have the same name: the prim of a link cannot be found by its name")
    found = {}
    wanted = set(link_names)
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.GetName() in wanted and prim.GetName() not in found:
            found[prim.GetName()] = str(prim.GetPath())
    missing = [n for n in link_names if n not in found]
    if missing:
        raise RuntimeError(f"links without a prim under {robot_root_path}: {missing}")
    return [found[n] for n in link_names]


def robot_link_points(stage, link_paths: Sequence[str]) -> List[np.ndarray]:
    """For every link (given by the path of its prim), the vertices of its collision meshes in the link's frame. A mesh belongs to the NEAREST link above it (the links of a Robotiq are nested
    prims): the subtree of a nested link is skipped."""
    prims = []
    for path in link_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"no link prim at {path}")
        prims.append(prim)
    out = []
    for prim in prims:
        keep = [pts for pts, _ in _meshes_under(stage, prim, prim, collision_only=True, prune_paths=link_paths)]
        out.append(np.concatenate(keep, axis=0) if keep else np.zeros((0, 3)))
    return out


def asset_mesh(stage, asset_root_path: str, pose_in_fixed: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(points, triangles) of an asset in the frame of its root prim (collision meshes when it has any), then, with `pose_in_fixed` = (position, quaternion w x y z) of the asset in the fixed object's frame,
    in that frame."""
    root = stage.GetPrimAtPath(asset_root_path)
    if not root or not root.IsValid():
        raise RuntimeError(f"no prim at {asset_root_path}")
    pts_all, tri_all, offset = [], [], 0
    for pts, tris in _meshes_under(stage, root, root, collision_only=True):
        if pose_in_fixed is not None:
            pts = quat_apply(pose_in_fixed[1], pts) + pose_in_fixed[0]
        pts_all.append(pts)
        tri_all.append(tris + offset)
        offset += len(pts)
    if not pts_all:
        raise RuntimeError(f"no mesh under {asset_root_path}")
    return np.concatenate(pts_all, axis=0), np.concatenate(tri_all, axis=0)
