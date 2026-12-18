"""USD files of the whiteboard task: the board and the eraser (needs pxr: runs inside Isaac Sim / Kit, or with usd-core).

    ensure_whiteboard_usds(params)  ->  (board_usd, eraser_usd)     written to third_party/whiteboard/_build/ (gitignored), rebuilt when a dimension changes

Both files have the same shape as the FORGE assets they replace: ONE rigid body (the default prim) that is also the articulation root, with
box colliders as children. FORGE spawns them as `FixedAsset` (the board) and `HeldAsset` (the eraser).

Eraser frame: origin at the CENTRE OF THE BOTTOM FACE of the pad, z up, x along the long side of the pad. Pad (felt) PAD_SIZE, handle on top:
    z 0 .. PAD_SIZE[2]                      pad
    z PAD_SIZE[2] .. ERASER_HEIGHT          handle (HANDLE_SIZE[0] x HANDLE_SIZE[1], what the fingers hold)
Board frame: origin at the centre of the BOTTOM face, top face at z = thickness (FORGE's fixed asset has the same convention: its origin is its base).

Not run yet (no Isaac here): the first thing to do on the cluster is `scripts/probe_whiteboard.py` (see its docstring).
"""
from __future__ import annotations

import json
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

REPO_ROOT = Path(__file__).resolve().parents[3]
BUILD_DIR = REPO_ROOT / "third_party" / "whiteboard" / "_build"
BUILDER_VERSION = 5

PAD_SIZE = (0.06, 0.03, 0.015)          # m, the footprint is what rubs the ink: keep it equal to `eraser_half_size` * 2 of the ink model
HANDLE_SIZE = (0.025, 0.025, 0.05)      # m, 25 mm: the fingers close on it (FORGE's `held_asset_cfg.diameter` is set to the first value)
PAD_RGB = (0.60, 0.27, 0.27)      # grey-red: the ink is dark blue, the board white, the handle orange, the gripper black (the pad was blue: it blended with the writing in the wrist camera)
ERASER_HEIGHT = PAD_SIZE[2] + HANDLE_SIZE[2]


def _box(stage, path, size, centre, colour, collide=True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*centre))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def _root(stage, name, mass):
    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(mass))
    return root


def _new_stage(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)            # two jobs may build the same file at the same time
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def build_board_usd(path: Path, board_size=(0.60, 0.40), thickness=0.02, mass=20.0, world_joint=False):
    stage = _new_stage(path)
    _root(stage, "board", mass)
    _box(stage, "/board/slab", (board_size[0], board_size[1], thickness), (0.0, 0.0, thickness / 2.0), (0.96, 0.96, 0.96))
    if world_joint:
        # Fixed to the world: body0 is left empty (= the world), body1 is the board. The articulation root stays on the board's own prim (no move to a parent).
        joint = UsdPhysics.FixedJoint.Define(stage, "/board/world_joint")
        joint.CreateBody1Rel().SetTargets([Sdf.Path("/board")])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    stage.GetRootLayer().Save()


def build_eraser_usd(path: Path, mass=0.1):
    stage = _new_stage(path)
    _root(stage, "eraser", mass)
    _box(stage, "/eraser/pad", PAD_SIZE, (0.0, 0.0, PAD_SIZE[2] / 2.0), PAD_RGB)
    _box(stage, "/eraser/handle", HANDLE_SIZE, (0.0, 0.0, PAD_SIZE[2] + HANDLE_SIZE[2] / 2.0), (0.9, 0.5, 0.1))
    stage.GetRootLayer().Save()


def ensure_whiteboard_usds(params: dict, log=print):
    """(board_usd, eraser_usd). `params`: board_size (m, 2), board_thickness, board_mass, eraser_mass (the `whiteboard:` block of the task YAML)."""
    key = {"v": BUILDER_VERSION, "board": [float(v) for v in params["board_size"]], "thickness": float(params["board_thickness"]),
           "board_mass": float(params["board_mass"]), "world_joint": bool(params.get("board_world_joint", False)), "eraser_mass": float(params["eraser_mass"]), "pad": PAD_SIZE, "handle": HANDLE_SIZE}
    board, eraser, stamp = BUILD_DIR / "board.usda", BUILD_DIR / "eraser.usda", BUILD_DIR / "stamp.json"
    if board.exists() and eraser.exists() and stamp.exists() and json.loads(stamp.read_text()) == json.loads(json.dumps(key)):
        return board, eraser
    log(f"[whiteboard] building the USD files in {BUILD_DIR}")
    build_board_usd(board, key["board"], key["thickness"], key["board_mass"], key["world_joint"])
    build_eraser_usd(eraser, key["eraser_mass"])
    stamp.write_text(json.dumps(key))
    return board, eraser


# ---- the writing, as a coloured grid of faces above the board --------------------------------------------------------------
INK_RGB, CLEAN_RGB = (0.05, 0.08, 0.35), (0.96, 0.96, 0.96)      # dark blue marker on a white board
INK_LIFT = 0.0005                                                  # m above the top face: no z-fighting, far below what a camera resolves


def define_ink_mesh(stage, path: str, cols: int, rows: int, cell_m: float, centre_xy, z: float):
    """A flat grid of cols x rows quads at height z, centred on centre_xy (parent frame), one face per ink cell: face j * cols + i is the cell of row j (row 0 at
    the bottom, y smallest) and column i (x smallest), the layout of ink.InkBoard.ink.reshape(n, -1). Its colour is the primvar displayColor (uniform = per face),
    painted by set_ink_colors. No collision, no physics: a picture."""
    import numpy as np
    from pxr import Vt
    mesh = UsdGeom.Mesh.Define(stage, path)
    xs = centre_xy[0] - cols * cell_m / 2.0 + cell_m * np.arange(cols + 1)
    ys = centre_xy[1] - rows * cell_m / 2.0 + cell_m * np.arange(rows + 1)
    gx, gy = np.meshgrid(xs, ys)                                                     # (rows + 1, cols + 1)
    points = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=-1).astype(np.float32)
    i, j = np.meshgrid(np.arange(cols), np.arange(rows))
    v0 = (j * (cols + 1) + i).ravel()
    faces = np.stack([v0, v0 + 1, v0 + 1 + (cols + 1), v0 + (cols + 1)], axis=-1).astype(np.int32)        # counter-clockwise seen from +z: normal up
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(rows * cols, 4, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform)
    set_ink_colors(mesh, np.zeros(rows * cols, dtype=bool))
    return mesh


def set_ink_colors(mesh, ink_flat):
    """Paint the faces of an ink mesh: ink_flat (rows * cols,) bool, True = ink."""
    import numpy as np
    from pxr import Vt
    colours = np.where(np.asarray(ink_flat, dtype=bool)[:, None], np.float32(INK_RGB), np.float32(CLEAN_RGB)).astype(np.float32)
    UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor").Set(Vt.Vec3fArray.FromNumpy(colours))
