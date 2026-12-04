"""src/envs/isaaclab/gear_clearance.py: the clearance of the hand over what stands on the table, on synthetic scenes. Pure: numpy, and `pxr` (usd-core) for the stage tests; no Isaac Sim."""
import numpy as np
import pytest

from src.envs.isaaclab import gear_clearance as gc

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def box(x0, x1, y0, y1, z0, z1):
    """(points, triangles) of an axis-aligned box, in metres."""
    p = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], dtype=float)
    quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    return p, np.array(tris)


def quat_z(deg):
    h = np.deg2rad(deg) / 2.0
    return np.array([np.cos(h), 0.0, 0.0, np.sin(h)])


# ---- the height map -----------------------------------------------------------------------------------------------------------
def test_heightmap_of_a_plate_with_a_post():
    plate_p, plate_t = box(-0.05, 0.05, -0.03, 0.03, 0.0, 0.005)
    post_p, post_t = box(0.01, 0.02, -0.005, 0.005, 0.005, 0.025)
    points = np.concatenate([plate_p, post_p])
    tris = np.concatenate([plate_t, post_t + len(plate_p)])
    hm = gc.top_heightmap(points, tris)
    top = hm.top(np.array([[0.0, 0.0], [0.015, 0.0], [-0.04, 0.02], [0.2, 0.0], [0.0, 0.2]]))
    assert top[0] == pytest.approx(0.005, abs=1e-9)           # on the plate
    assert top[1] == pytest.approx(0.025, abs=1e-9)           # on the post
    assert top[2] == pytest.approx(0.005, abs=1e-9)
    assert np.isneginf(top[3]) and np.isneginf(top[4])        # outside the map: nothing


def test_heightmap_is_cautious_at_an_edge():
    """A point a hair outside the post (less than a cell) reads the post's height, never less."""
    post_p, post_t = box(0.0, 0.01, 0.0, 0.01, 0.0, 0.02)
    hm = gc.top_heightmap(post_p, post_t)
    assert hm.top(np.array([[0.01 + 0.0002, 0.005]]))[0] == pytest.approx(0.02, abs=1e-9)


def test_big_triangles_are_covered():
    """A 120 mm plate is two triangles: sampling must fill the whole surface, not only the corners."""
    p, t = box(-0.06, 0.06, -0.06, 0.06, 0.0, 0.005)
    hm = gc.top_heightmap(p, t)
    xy = np.random.default_rng(0).uniform(-0.059, 0.059, (500, 2))
    assert np.allclose(hm.top(xy), 0.005)


# ---- the clearance ------------------------------------------------------------------------------------------------------------
def scene():
    plate_p, plate_t = box(-0.05, 0.05, -0.05, 0.05, 0.0, 0.005)           # the plate, top at 5 mm
    return gc.HandClearance(["finger"], [np.array([[0.0, 0.0, 0.0], [0.003, 0.0, 0.002]])], gc.top_heightmap(plate_p, plate_t))


def test_clearance_is_the_height_of_the_lowest_point_over_the_plate_after_the_shift():
    s = scene()
    # the finger's lowest point is at 12 mm; the hand has to come down by 9 mm to seat the gear: it would end at 3 mm, 2 mm under the plate's top
    c, link, per_link = s.clearance(np.array([[0.0, 0.0, 0.012]]), IDENTITY[None], np.zeros(3), IDENTITY, np.array([0.0, 0.0, -0.009]))
    assert c == pytest.approx(-0.002, abs=1e-9) and link == "finger" and per_link == pytest.approx([-0.002])
    c, _, _ = s.clearance(np.array([[0.0, 0.0, 0.012]]), IDENTITY[None], np.zeros(3), IDENTITY, np.array([0.0, 0.0, -0.004]))
    assert c == pytest.approx(0.003, abs=1e-9)


def test_clearance_follows_the_pose_of_the_fixed_object_and_of_the_links():
    s = scene()
    # plate turned by 90 degrees about z and moved by 0.3 m in x, y: the same hand relation gives the same answer
    fq, fp = quat_z(90.0), np.array([0.3, -0.2, 0.1])
    link_p = fp + np.array([0.0, 0.0, 0.012])
    c, _, _ = s.clearance(link_p[None], fq[None], fp, fq, np.array([0.0, 0.0, -0.009]))
    assert c == pytest.approx(-0.002, abs=1e-9)
    # the link is turned too: its point (0.003, 0, 0.002) goes to (0, 0.003, ...), still over the plate
    c2, _, _ = s.clearance(link_p[None], quat_z(90.0)[None], fp, fq, np.array([0.0, 0.0, -0.009]))
    assert c2 == pytest.approx(-0.002, abs=1e-9)


def test_a_point_beyond_the_plate_has_nothing_below():
    s = scene()
    c, _, _ = s.clearance(np.array([[0.5, 0.0, 0.002]]), IDENTITY[None], np.zeros(3), IDENTITY, np.array([0.0, 0.0, -0.1]))
    assert np.isposinf(c)


def test_the_xy_shift_moves_the_hand_over_the_post():
    plate_p, plate_t = box(-0.05, 0.05, -0.05, 0.05, 0.0, 0.005)
    post_p, post_t = box(0.02, 0.03, -0.005, 0.005, 0.005, 0.02)             # a free gear's hub, top at 20 mm
    hm = gc.top_heightmap(np.concatenate([plate_p, post_p]), np.concatenate([plate_t, post_t + 8]))
    s = gc.HandClearance(["finger"], [np.array([[0.0, 0.0, 0.0]])], hm)
    free, _, _ = s.clearance(np.array([[0.0, 0.0, 0.03]]), IDENTITY[None], np.zeros(3), IDENTITY, np.array([0.0, 0.0, -0.02]))
    over, _, _ = s.clearance(np.array([[0.0, 0.0, 0.03]]), IDENTITY[None], np.zeros(3), IDENTITY, np.array([0.025, 0.0, -0.02]))
    assert free == pytest.approx(0.005, abs=1e-9) and over == pytest.approx(-0.01, abs=1e-9)


# ---- what to do about it -------------------------------------------------------------------------------------------------------
def test_plan_lowering_leaves_good_starts_alone_and_refuses_what_it_cannot_fix():
    assert gc.plan_lowering(0.004, 0.001, 0.008) == (0.0, True)                      # enough room: nothing moves
    assert gc.plan_lowering(0.001, 0.001, 0.008) == (0.0, True)                      # exactly the margin: nothing moves
    d, ok = gc.plan_lowering(-0.002, 0.001, 0.008)
    assert d == pytest.approx(0.003) and ok
    d, ok = gc.plan_lowering(-0.02, 0.001, 0.008)
    assert d == pytest.approx(0.021) and not ok                                      # more than the cap: the caller leaves the start as it is
    assert gc.plan_lowering(np.inf, 0.001, 0.008) == (0.0, True)                     # nothing below the hand


# ---- the meshes of a USD stage ------------------------------------------------------------------------------------------------
pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt  # noqa: E402


def define_box(stage, path, p, t, collision=True):
    """Mesh prim with the triangles of `box(...)`."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, r)) for r in p]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(t)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(i) for tri in t for i in tri]))
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    return mesh


def make_stage():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def test_robot_links_get_their_own_meshes_in_their_own_frame():
    stage = make_stage()
    UsdGeom.Xform.Define(stage, "/Robot")
    hand = UsdGeom.Xform.Define(stage, "/Robot/hand")
    finger = UsdGeom.Xform.Define(stage, "/Robot/hand/finger")                       # nested link, 4 cm below its parent
    finger.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.04))
    p, t = box(-0.01, 0.01, -0.01, 0.01, 0.0, 0.02)
    define_box(stage, "/Robot/hand/palm", p, t)
    p2, t2 = box(-0.002, 0.002, -0.002, 0.002, -0.03, 0.0)
    define_box(stage, "/Robot/hand/finger/pad", p2, t2)
    define_box(stage, "/Robot/hand/finger/visual_only", *box(-1, 1, -1, 1, -1, 1), collision=False)     # a visual mesh next to collision ones is ignored
    pts = gc.robot_link_points(stage, ["/Robot/hand", "/Robot/hand/finger"])
    assert pts[0].shape == (8, 3) and pts[0][:, 2].min() == pytest.approx(0.0) and pts[0][:, 2].max() == pytest.approx(0.02)       # the palm only, the finger's pad is not counted here
    assert pts[1].shape == (8, 3) and pts[1][:, 2].min() == pytest.approx(-0.03) and pts[1][:, 2].max() == pytest.approx(0.0)       # the pad, in the finger's frame (not the parent's)


def test_a_link_without_a_prim_is_an_error_and_the_name_fallback_finds_the_links():
    stage = make_stage()
    UsdGeom.Xform.Define(stage, "/Robot")
    UsdGeom.Xform.Define(stage, "/Robot/arm/hand")
    UsdGeom.Xform.Define(stage, "/Robot/arm/hand/finger")
    with pytest.raises(RuntimeError, match="no link prim"):
        gc.robot_link_points(stage, ["/Robot/nowhere"])
    assert gc.link_paths_by_name(stage, "/Robot", ["hand", "finger"]) == ["/Robot/arm/hand", "/Robot/arm/hand/finger"]
    with pytest.raises(RuntimeError, match="links without a prim"):
        gc.link_paths_by_name(stage, "/Robot", ["hand", "elbow"])
    with pytest.raises(RuntimeError, match="same name"):
        gc.link_paths_by_name(stage, "/Robot", ["hand", "hand"])


def test_asset_mesh_in_the_frame_of_the_fixed_object():
    stage = make_stage()
    UsdGeom.Xform.Define(stage, "/Free")
    p, t = box(-0.01, 0.01, -0.01, 0.01, 0.0, 0.01)
    define_box(stage, "/Free/body", p, t)
    pts, tris = gc.asset_mesh(stage, "/Free", pose_in_fixed=(np.array([0.1, 0.0, 0.0]), quat_z(90.0)))
    assert tris.shape == (12, 3) and pts[:, 0].mean() == pytest.approx(0.1) and pts[:, 2].max() == pytest.approx(0.01)
    assert np.ptp(pts[:, 0]) == pytest.approx(0.02)


def test_y_up_stage_is_turned_to_z_up_and_centimetres_to_metres():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.Xform.Define(stage, "/A")
    p, t = box(0.0, 1.0, 0.0, 2.0, 0.0, 3.0)                       # in stage units (cm), y up: height 2 cm ... as y
    define_box(stage, "/A/m", p, t)
    pts, _ = gc.asset_mesh(stage, "/A")
    assert np.ptp(pts[:, 0]) == pytest.approx(0.01) and np.ptp(pts[:, 1]) == pytest.approx(0.03) and np.ptp(pts[:, 2]) == pytest.approx(0.02)
