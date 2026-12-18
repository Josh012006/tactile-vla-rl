"""The USD side of the whiteboard task without Isaac: usd-core (`pip install usd-core`) is enough. Skipped when pxr is missing."""
import numpy as np
import pytest

from src.envs.whiteboard.params import DEFAULTS, whiteboard_params

pxr = pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

from src.envs.isaaclab import whiteboard_assets as wa  # noqa: E402


@pytest.fixture
def usds(tmp_path, monkeypatch):
    monkeypatch.setattr(wa, "BUILD_DIR", tmp_path)
    return wa.ensure_whiteboard_usds({**DEFAULTS}, log=lambda m: None), tmp_path


def test_params_unknown_key_and_threshold_range():
    assert whiteboard_params({})["success_erased_fraction"] == DEFAULTS["success_erased_fraction"]
    with pytest.raises(ValueError):
        whiteboard_params({"sucess_erased_fraction": 0.9})
    for bad in (0.0, 1.2):
        with pytest.raises(ValueError):
            whiteboard_params({"success_erased_fraction": bad})


def test_assets_are_single_rigid_bodies_with_the_documented_frames(usds):
    (board, eraser), _ = usds
    for path in (board, eraser):
        stage = Usd.Stage.Open(str(path))
        prim = stage.GetDefaultPrim()
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.HasAPI(UsdPhysics.ArticulationRootAPI)

    def bbox(path):
        stage = Usd.Stage.Open(str(path))
        prim = stage.GetDefaultPrim()
        r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim).ComputeAlignedRange()
        return np.array(r.GetMin()), np.array(r.GetMax())

    stage = Usd.Stage.Open(str(board))
    assert not stage.GetPrimAtPath("/board/world_joint")                                                                          # a world joint anchors the board at the world origin (17 Dec. 2026 probe): off by default
    assert stage.GetDefaultPrim().HasAPI(UsdPhysics.ArticulationRootAPI)
    with_joint = board.parent / "board_joint.usda"
    wa.build_board_usd(with_joint, (0.6, 0.4), 0.02, 20.0, world_joint=True)
    joint_stage = Usd.Stage.Open(str(with_joint))                                                  # kept alive: a prim of a stage that was freed is expired
    joint = UsdPhysics.FixedJoint(joint_stage.GetPrimAtPath("/board/world_joint"))
    assert joint and not joint.GetBody0Rel().GetTargets() and [str(t) for t in joint.GetBody1Rel().GetTargets()] == ["/board"]      # the debug option: fixed to the world
    lo, hi = bbox(board)
    assert np.allclose(lo, [-0.30, -0.20, 0.0], atol=1e-6) and np.allclose(hi, [0.30, 0.20, 0.02], atol=1e-6)      # origin: centre of the bottom face
    lo, hi = bbox(eraser)
    assert np.allclose(lo, [-0.03, -0.015, 0.0], atol=1e-6) and np.allclose(hi, [0.03, 0.015, wa.ERASER_HEIGHT], atol=1e-6)


def test_build_is_cached_and_follows_the_dimensions(usds):
    (board, eraser), tmp = usds
    stamp = (tmp / "stamp.json").stat().st_mtime_ns
    wa.ensure_whiteboard_usds({**DEFAULTS}, log=lambda m: None)
    assert (tmp / "stamp.json").stat().st_mtime_ns == stamp                      # same parameters: nothing rebuilt
    wa.ensure_whiteboard_usds({**DEFAULTS, "board_thickness": 0.03}, log=lambda m: None)
    assert (tmp / "stamp.json").stat().st_mtime_ns != stamp


def test_ink_mesh_layout_matches_the_ink_model():
    from src.envs.whiteboard.ink import InkBoard
    ink = InkBoard(1)
    stage = Usd.Stage.CreateInMemory()
    mesh = wa.define_ink_mesh(stage, "/Ink", ink.cols, ink.rows, ink.cell_m, (0.6, 0.0), 0.0205)
    ink.reset(3)
    wa.set_ink_colors(mesh, ink.ink[0].ravel())
    colours = np.array(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor").Get())
    assert len(colours) == ink.rows * ink.cols
    assert (np.isclose(colours[:, 2], wa.INK_RGB[2]) == ink.ink[0].ravel()).all()           # face j * cols + i <-> cell (row j, col i)
    points, idx = np.array(mesh.GetPointsAttr().Get()), np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)
    cell = lambda j, i: points[idx[j * ink.cols + i]].mean(axis=0)
    assert np.allclose(cell(0, 0)[:2], [0.6 - ink.board_size[0] / 2 + ink.cell_m / 2, -ink.board_size[1] / 2 + ink.cell_m / 2], atol=1e-5)      # row 0 = bottom, column 0 = left
    assert np.allclose(cell(0, 1)[:2] - cell(0, 0)[:2], [ink.cell_m, 0.0], atol=1e-5) and np.allclose(cell(1, 0)[:2] - cell(0, 0)[:2], [0.0, ink.cell_m], atol=1e-5)
    # the cell centres of the ink model are the centres of the faces (board centre at (0.6, 0))
    assert np.allclose(cell(5, 7)[:2], [0.6 + ink.cell_x[5, 7], ink.cell_y[5, 7]], atol=1e-5)
