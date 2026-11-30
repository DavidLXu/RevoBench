"""Four RevoTron robots seated around a luxury automatic mahjong table with
neatly stacked double-layer face-down walls, taking turns counter-clockwise
to physically pinch, lift, stand upright, and line up tiles in front of themselves.

Uses RevoBench's official RevoTron MT articulation, 56D joint contract, and fixed
global gains. The fingers move the free rigid tiles through PhysX contact.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np


TABLE_TOP_Z = 0.8225
FELT_HALF = 0.44  # 0.88 m x 0.88 m warm camel-tan playing area
RIM_WIDTH = 0.050  # 0.98 m x 0.98 m outer matte-black frame
RIM_HEIGHT = 0.022  # 2.2 cm raised frame above felt
TABLE_THICKNESS = 0.048
ROBOT_DIST = 0.57  # Distance from table center (0, 0) to each robot base

TILE_L = 0.040  # Local Y, vertical in the rack
TILE_W = 0.030  # Local X, between the gripped sides
TILE_H = 0.020  # 20 mm thickness (2 stacked layers -> 40 mm wall height)
FINGER_FRICTION = (1.75, 1.55)
TILE_FRICTION = (1.40, 1.20)
TILE_MASS = 0.032  # 32 g per tile

# 14 stacks x 2 layers = 28 tiles per wall (112 tiles total).
SHARED_PITCH = 0.047
WALL_STACKS = 14
WALL_PITCH = 0.0310  # 1.0 mm clean micro-gap between adjacent stacks


def _chamfered_box_mesh(
    lx: float, ly: float, lz: float, bevel: float = 0.0016, z_offset: float = 0.0
):
    hx, hy, hz = lx * 0.5, ly * 0.5, lz * 0.5
    b = min(bevel, hx * 0.35, hy * 0.35, hz * 0.35)
    zs = [z_offset - hz, z_offset - hz + b, z_offset + hz - b, z_offset + hz]
    ix, iy = hx - b, hy - b
    ox, oy = hx, hy
    inner = [(-ix, -iy), (ix, -iy), (ix, iy), (-ix, iy)]
    outer = [(-ox, -oy), (ox, -oy), (ox, oy), (-ox, oy)]
    verts = []
    for x, y in inner:
        verts.append((x, y, zs[0]))
    for x, y in outer:
        verts.append((x, y, zs[1]))
    for x, y in outer:
        verts.append((x, y, zs[2]))
    for x, y in inner:
        verts.append((x, y, zs[3]))
    faces = [(0, 3, 2, 1), (12, 13, 14, 15)]
    for base in (0, 4, 8):
        for i in range(4):
            j = (i + 1) % 4
            faces.append((base + i, base + j, base + 4 + j, base + 4 + i))
    return verts, [len(f) for f in faces], [idx for f in faces for idx in f]


def _smooth_disc_mesh(radius: float, height: float, segments: int = 48):
    hz = height * 0.5
    verts = [(0.0, 0.0, -hz), (0.0, 0.0, hz)]
    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        cx, cy = radius * math.cos(a), radius * math.sin(a)
        verts.append((cx, cy, -hz))
        verts.append((cx, cy, hz))
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        b0, t0 = 2 + 2 * i, 3 + 2 * i
        b1, t1 = 2 + 2 * j, 3 + 2 * j
        faces.append((0, b1, b0))  # bottom
        faces.append((1, t0, t1))  # top
        faces.append((b0, b1, t1, t0))  # rim
    return verts, [len(f) for f in faces], [idx for f in faces for idx in f]


def _define_pbr_material(
    stage,
    path: str,
    color,
    roughness: float,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if clearcoat > 0.0:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.14)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _bind_material(prim, mat):
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _bind_physics_material(
    stage,
    prim,
    mat_path: str,
    static_f: float,
    dynamic_f: float,
    restitution: float,
    friction_combine: str = "average",
):
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    mat_prim = stage.GetPrimAtPath(mat_path)
    if not mat_prim.IsValid():
        mat = UsdShade.Material.Define(stage, mat_path)
        mat_prim = mat.GetPrim()
        phys_mat = UsdPhysics.MaterialAPI.Apply(mat_prim)
        phys_mat.CreateStaticFrictionAttr(float(static_f))
        phys_mat.CreateDynamicFrictionAttr(float(dynamic_f))
        phys_mat.CreateRestitutionAttr(float(restitution))
        px_mat = PhysxSchema.PhysxMaterialAPI.Apply(mat_prim)
        px_mat.CreateFrictionCombineModeAttr(friction_combine)
        px_mat.CreateRestitutionCombineModeAttr("min")
    else:
        mat = UsdShade.Material(mat_prim)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat, UsdShade.Tokens.weakerThanDescendants, "physics"
    )


def _add_static_box(
    stage, path: str, center, size, visual_mat, physics_mat_args=None, collider=True
):
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    _bind_material(cube.GetPrim(), visual_mat)
    if collider:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if physics_mat_args is not None:
            _bind_physics_material(stage, cube.GetPrim(), *physics_mat_args)
    return cube


def _add_smooth_disc(
    stage,
    path: str,
    center,
    radius: float,
    height: float,
    visual_mat,
    segments: int = 48,
):
    from pxr import Gf, UsdGeom, Vt

    verts, counts, indices = _smooth_disc_mesh(radius, height, segments=segments)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in verts]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdGeom.Xformable(mesh).AddTranslateOp().Set(Gf.Vec3d(*center))
    _bind_material(mesh.GetPrim(), visual_mat)
    return mesh


def build_luxury_mahjong_table(stage):
    """Build a modern camel-tan & matte-black automatic mahjong table with circular console disc."""
    from pxr import Gf, UsdGeom, UsdLux

    UsdGeom.Xform.Define(stage, "/World/Materials")
    mat_floor = _define_pbr_material(
        stage, "/World/Materials/RoomFloor", (0.76, 0.74, 0.71), 0.88, 0.0
    )
    mat_felt = _define_pbr_material(
        stage, "/World/Materials/CamelFelt", (0.58, 0.39, 0.23), 0.90, 0.0
    )
    mat_black_rim = _define_pbr_material(
        stage, "/World/Materials/MatteBlackRim", (0.07, 0.072, 0.08), 0.34, 0.05, 0.25
    )
    mat_walnut = _define_pbr_material(
        stage, "/World/Materials/WalnutApron", (0.24, 0.145, 0.082), 0.45, 0.02, 0.15
    )
    mat_chrome = _define_pbr_material(
        stage, "/World/Materials/ConsoleChrome", (0.76, 0.78, 0.81), 0.20, 0.85
    )
    mat_console = _define_pbr_material(
        stage, "/World/Materials/ConsoleDark", (0.09, 0.095, 0.105), 0.24, 0.30, 0.45
    )
    mat_btn_red = _define_pbr_material(
        stage, "/World/Materials/ConsoleAccent", (0.70, 0.16, 0.14), 0.26, 0.10
    )

    _add_static_box(
        stage,
        "/World/StudioFloor",
        center=(0.0, 0.0, -0.025),
        size=(24.0, 24.0, 0.05),
        visual_mat=mat_floor,
        collider=True,
    )

    UsdGeom.Xform.Define(stage, "/World/MahjongTable")
    felt_phys = ("/World/Materials/FeltPhysics", 0.55, 0.48, 0.01, "average")
    rim_phys = ("/World/Materials/RimPhysics", 0.35, 0.28, 0.05, "average")

    felt_size = 2.0 * FELT_HALF
    _add_static_box(
        stage,
        "/World/MahjongTable/FeltTop",
        center=(0.0, 0.0, TABLE_TOP_Z - TABLE_THICKNESS * 0.5),
        size=(felt_size, felt_size, TABLE_THICKNESS),
        visual_mat=mat_felt,
        physics_mat_args=felt_phys,
        collider=True,
    )

    outer_half = FELT_HALF + RIM_WIDTH
    rail_h = TABLE_THICKNESS + RIM_HEIGHT
    rail_cz = TABLE_TOP_Z + RIM_HEIGHT - rail_h * 0.5
    for tag, sy in (
        ("NorthRim", FELT_HALF + RIM_WIDTH * 0.5),
        ("SouthRim", -(FELT_HALF + RIM_WIDTH * 0.5)),
    ):
        _add_static_box(
            stage,
            f"/World/MahjongTable/{tag}",
            center=(0.0, sy, rail_cz),
            size=(2.0 * outer_half, RIM_WIDTH, rail_h),
            visual_mat=mat_black_rim,
            physics_mat_args=rim_phys,
            collider=True,
        )
    for tag, sx in (
        ("EastRim", FELT_HALF + RIM_WIDTH * 0.5),
        ("WestRim", -(FELT_HALF + RIM_WIDTH * 0.5)),
    ):
        _add_static_box(
            stage,
            f"/World/MahjongTable/{tag}",
            center=(sx, 0.0, rail_cz),
            size=(RIM_WIDTH, felt_size, rail_h),
            visual_mat=mat_black_rim,
            physics_mat_args=rim_phys,
            collider=True,
        )

    apron_h = 0.095
    apron_z = TABLE_TOP_Z - TABLE_THICKNESS - apron_h * 0.5
    _add_static_box(
        stage,
        "/World/MahjongTable/Apron",
        center=(0.0, 0.0, apron_z),
        size=(2.0 * outer_half - 0.02, 2.0 * outer_half - 0.02, apron_h),
        visual_mat=mat_walnut,
        collider=False,
    )
    leg_h = TABLE_TOP_Z - TABLE_THICKNESS
    leg_off = outer_half - 0.050
    for idx, (lx, ly) in enumerate(
        [
            (-leg_off, -leg_off),
            (leg_off, -leg_off),
            (leg_off, leg_off),
            (-leg_off, leg_off),
        ]
    ):
        _add_static_box(
            stage,
            f"/World/MahjongTable/Leg_{idx}",
            center=(lx, ly, leg_h * 0.5),
            size=(0.062, 0.062, leg_h),
            visual_mat=mat_black_rim,
            collider=True,
        )

    # Smooth 48-segment circular automatic mahjong center lift/dice disc
    _add_smooth_disc(
        stage,
        "/World/MahjongTable/ConsoleOuterRing",
        (0.0, 0.0, TABLE_TOP_Z + 0.0005),
        0.106,
        0.0010,
        mat_chrome,
    )
    _add_smooth_disc(
        stage,
        "/World/MahjongTable/ConsoleBase",
        (0.0, 0.0, TABLE_TOP_Z + 0.0010),
        0.096,
        0.0012,
        mat_console,
    )
    _add_smooth_disc(
        stage,
        "/World/MahjongTable/ConsoleInnerRing",
        (0.0, 0.0, TABLE_TOP_Z + 0.0014),
        0.044,
        0.0012,
        mat_chrome,
    )
    _add_smooth_disc(
        stage,
        "/World/MahjongTable/ConsoleCenter",
        (0.0, 0.0, TABLE_TOP_Z + 0.0017),
        0.036,
        0.0012,
        mat_console,
    )
    for b_idx, ang in enumerate((0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)):
        bx, by = 0.068 * math.cos(ang), 0.068 * math.sin(ang)
        _add_smooth_disc(
            stage,
            f"/World/MahjongTable/ConsoleBtn_{b_idx}",
            (bx, by, TABLE_TOP_Z + 0.0020),
            0.011,
            0.0012,
            mat_btn_red if b_idx == 0 else mat_chrome,
            segments=24,
        )

    dome = UsdLux.DomeLight.Define(stage, "/World/StudioDomeLight")
    dome.CreateIntensityAttr(640.0)
    dome.CreateColorAttr(Gf.Vec3f(0.98, 0.97, 0.95))

    key = UsdLux.DistantLight.Define(stage, "/World/StudioKeyLight")
    key.CreateIntensityAttr(1750.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.975, 0.94))
    key.CreateAngleAttr(3.2)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(45.0, -32.0, 26.0))

    fill = UsdLux.DistantLight.Define(stage, "/World/StudioFillLight")
    fill.CreateIntensityAttr(420.0)
    fill.CreateColorAttr(Gf.Vec3f(0.90, 0.94, 1.0))
    fill.CreateAngleAttr(10.0)
    UsdGeom.Xformable(fill).AddRotateXYZOp().Set(Gf.Vec3f(-36.0, 48.0, -28.0))


def local_to_world_xy(robot_idx: int, xl: float, yl: float) -> np.ndarray:
    a = robot_idx * (math.pi * 0.5)
    ca, sa = math.cos(a), math.sin(a)
    return np.array([ca * xl - sa * yl, sa * xl + ca * yl], dtype=float)


def shared_draw_sequence(rounds):
    """Consume one common wall, top then bottom, continuing inward from its open end."""
    return [
        (i % 4, i // 4, WALL_STACKS - 1 - i // 2, 1 - i % 2) for i in range(4 * rounds)
    ]


def wall_layout(side, stack):
    if side == 0:
        # The row runs diagonally. Its open end is shared by all four seats.
        along = np.array([1.0, 1.0]) / math.sqrt(2.0)
        xy = along * (0.065 - (WALL_STACKS - 1 - stack) * SHARED_PITCH)
        return xy, -math.pi / 4
    # Keep the three reserve walls out of the central reach corridor.
    along = (stack - (WALL_STACKS - 1) / 2) * WALL_PITCH
    if side == 1:
        return np.array([0.174, along - 0.100]), math.pi / 2
    if side == 2:
        return np.array([0.079 - along, 0.153]), math.pi
    return np.array([-0.159, 0.091 + along]), -math.pi / 2


def player_tile_rotation(pinch_axis):
    """Local -Z is the decorated face and local Y is the 40 mm long edge."""
    from scipy.spatial.transform import Rotation

    # Both signs preserve a portrait face towards the player's side of the table.
    sign = 1.0 if pinch_axis[0] >= 0 else -1.0
    return Rotation.from_matrix([[sign, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -sign, 0.0]])


def dot_face_mesh(tile_id):
    """One through nine dots on the printed (-Z) side. These meshes are visual only."""
    layouts = (
        [(0, 0)],
        [(0, -1), (0, 1)],
        [(-1, -1), (0, 0), (1, 1)],
        [(-1, -1), (-1, 1), (1, -1), (1, 1)],
        [(-1, -1), (-1, 1), (0, 0), (1, -1), (1, 1)],
        [(x, y) for x in (-1, 1) for y in (-1, 0, 1)],
        [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)],
        [(x, y) for x in (-1, 1) for y in (-1.45, -0.48, 0.48, 1.45)],
        [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)],
    )
    dots = layouts[tile_id % 9]
    radius = 0.0052 if len(dots) == 1 else 0.0030
    vertices, counts, indices = [], [], []
    for x, y in dots:
        start = len(vertices)
        for ring in (radius, radius * 0.43):
            for a in np.linspace(0.0, 2 * math.pi, 20, endpoint=False):
                vertices.append(
                    (
                        x * 0.008 + ring * math.cos(a),
                        y * 0.010 + ring * math.sin(a),
                        -TILE_H / 2 - 0.00014,
                    )
                )
        for j in range(20):
            k = (j + 1) % 20
            counts.append(4)
            indices.extend((start + j, start + 20 + j, start + 20 + k, start + k))
    return vertices, counts, indices


def spawn_mahjong_walls(stage, task=None, four_draw=None):
    """Spawn 4 neatly stacked double-layer pinwheel walls (4 x 14 x 2 = 112 ocean-blue/ivory tiles)."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt
    from scipy.spatial.transform import Rotation

    mat_blue = _define_pbr_material(
        stage,
        "/World/Materials/TileBlue",
        (0.085, 0.43, 0.80),
        roughness=0.18,
        metallic=0.0,
        clearcoat=0.45,
    )
    mat_ivory = _define_pbr_material(
        stage,
        "/World/Materials/TileIvory",
        (0.95, 0.94, 0.90),
        roughness=0.16,
        metallic=0.0,
        clearcoat=0.35,
    )
    face_accents = [
        _define_pbr_material(
            stage, "/World/Materials/FaceRed", (0.72, 0.14, 0.12), roughness=0.25
        ),
        _define_pbr_material(
            stage, "/World/Materials/FaceGreen", (0.10, 0.46, 0.22), roughness=0.25
        ),
        _define_pbr_material(
            stage, "/World/Materials/FaceBlue", (0.12, 0.28, 0.62), roughness=0.25
        ),
    ]

    blue_h = TILE_H * 0.36
    ivory_h = TILE_H * 0.66
    b_verts, b_counts, b_idx = _chamfered_box_mesh(
        TILE_W, TILE_L, blue_h, bevel=0.0015, z_offset=TILE_H * 0.5 - blue_h * 0.5
    )
    w_verts, w_counts, w_idx = _chamfered_box_mesh(
        TILE_W, TILE_L, ivory_h, bevel=0.0015, z_offset=-TILE_H * 0.5 + ivory_h * 0.5
    )
    b_pts = Vt.Vec3fArray([Gf.Vec3f(*v) for v in b_verts])
    w_pts = Vt.Vec3fArray([Gf.Vec3f(*v) for v in w_verts])
    b_fc, b_fi = Vt.IntArray(b_counts), Vt.IntArray(b_idx)
    w_fc, w_fi = Vt.IntArray(w_counts), Vt.IntArray(w_idx)

    UsdGeom.Xform.Define(stage, "/World/MahjongTiles")
    tile_friction = (.38, .32) if four_draw or (task is not None and task.compact) else TILE_FRICTION
    tile_phys = ("/World/Materials/TilePhysics", *tile_friction, 0.01, "max")

    wall_tiles = [[[None, None] for _ in range(WALL_STACKS)] for _ in range(4)]
    all_tiles = []

    tile_id = 0
    for side in range(1 if hasattr(task, "seat_rotation") else 4):
        _, yaw = wall_layout(side, 0)
        if task is not None and side == 0:
            yaw = task.yaw_offset if task.compact else yaw + task.yaw_offset
        qx, qy, qz, qw = Rotation.from_euler("z", yaw).as_quat()
        for s_idx in range(WALL_STACKS):
            (wx, wy), yaw = wall_layout(side, s_idx)
            if four_draw:
                if s_idx < WALL_STACKS - four_draw.stack_count:
                    continue
                (wx, wy), yaw = four_draw.tile(side, s_idx)
                qx, qy, qz, qw = Rotation.from_euler("z", yaw).as_quat()
            elif task is not None and side == 0:
                if not task.stack_present(s_idx):
                    continue
                offset = wall_layout(0, task.stack)[0]
                yaw += task.yaw_offset
                xy = np.array([wx, wy]) - offset
                if task.compact:
                    xy = np.array([.031 * (s_idx - task.stack), 0.])
                    yaw = task.yaw_offset
                wx, wy = task.rotate_xy(xy) + task.source_xy
            elif task is not None:
                wx, wy = np.array([wx, wy]) + np.array([[0, 0], [.14, 0], [0, .16], [-.16, 0]])[side]
            if hasattr(task,"seat_rotation"):
                wx,wy,_ = task.seat_rotation.apply([wx,wy,0.])
                yaw += task.seat_rotation.as_euler("zyx")[0]
                qx,qy,qz,qw = Rotation.from_euler("z",yaw).as_quat()
            xl, yl = local_to_world_xy(-side, wx, wy)
            for layer in (0, 1):
                if task is not None and (side, s_idx, layer) == (0, task.stack, 1) and task.layer == 0:
                    continue
                tz = TABLE_TOP_Z + TILE_H * (0.5 + layer) + 0.0005 * (layer + 1)
                tpath = f"/World/MahjongTiles/Wall{side}_S{s_idx:02d}_L{layer}"
                xf = UsdGeom.Xform.Define(stage, tpath)
                prim = xf.GetPrim()
                xf.AddTranslateOp().Set(Gf.Vec3d(float(wx), float(wy), float(tz)))
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
                    Gf.Quatd(float(qw), float(qx), float(qy), float(qz))
                )

                rb = UsdPhysics.RigidBodyAPI.Apply(prim)
                rb.CreateRigidBodyEnabledAttr(True)
                UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(TILE_MASS)
                px_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                px_rb.CreateLinearDampingAttr(1.0)
                px_rb.CreateAngularDampingAttr(2.0)
                px_rb.CreateMaxDepenetrationVelocityAttr(1.2)
                px_rb.CreateSolverPositionIterationCountAttr(24)
                px_rb.CreateSolverVelocityIterationCountAttr(4)

                col = UsdGeom.Cube.Define(stage, f"{tpath}/Collider")
                col.CreateSizeAttr(1.0)
                UsdGeom.Xformable(col).AddScaleOp().Set(
                    Gf.Vec3f(TILE_W, TILE_L, TILE_H)
                )
                UsdGeom.Imageable(col).MakeInvisible()
                UsdPhysics.CollisionAPI.Apply(col.GetPrim())
                px_col = PhysxSchema.PhysxCollisionAPI.Apply(col.GetPrim())
                px_col.CreateContactOffsetAttr(0.0015)
                px_col.CreateRestOffsetAttr(0.0)
                _bind_physics_material(stage, col.GetPrim(), *tile_phys)

                bm = UsdGeom.Mesh.Define(stage, f"{tpath}/BlueBack")
                bm.CreatePointsAttr(b_pts)
                bm.CreateFaceVertexCountsAttr(b_fc)
                bm.CreateFaceVertexIndicesAttr(b_fi)
                bm.CreateSubdivisionSchemeAttr("none")
                _bind_material(bm.GetPrim(), mat_blue)

                wm = UsdGeom.Mesh.Define(stage, f"{tpath}/IvoryBody")
                wm.CreatePointsAttr(w_pts)
                wm.CreateFaceVertexCountsAttr(w_fc)
                wm.CreateFaceVertexIndicesAttr(w_fi)
                wm.CreateSubdivisionSchemeAttr("none")
                _bind_material(wm.GetPrim(), mat_ivory)

                em = UsdGeom.Mesh.Define(stage, f"{tpath}/FaceEmblem")
                verts, counts, indices = dot_face_mesh(tile_id)
                em.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in verts]))
                em.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
                em.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
                em.CreateDoubleSidedAttr(True)
                em.CreateSubdivisionSchemeAttr("none")
                _bind_material(em.GetPrim(), face_accents[tile_id % len(face_accents)])

                info = dict(
                    index=tile_id,
                    path=tpath,
                    side=side,
                    yaw=yaw,
                    stack=s_idx,
                    layer=layer,
                    local_xyz=np.array([xl, yl, tz], dtype=float),
                    world_xyz=np.array([wx, wy, tz], dtype=float),
                )
                wall_tiles[side][s_idx][layer] = info
                all_tiles.append(info)
                tile_id += 1

    return wall_tiles, all_tiles


def _set_robot_finger_friction(stage, robot_root: str):
    from pxr import Usd, UsdPhysics

    root_prim = stage.GetPrimAtPath(robot_root)
    if not root_prim.IsValid():
        return 0
    mat_args = ("/World/Materials/FingertipPhysics", *FINGER_FRICTION, 0.01, "max")
    count = 0
    for prim in Usd.PrimRange(root_prim):
        name = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.CollisionAPI) and any(
            k in name
            for k in (
                "_DIP_",
                "_PIP_",
                "_MCP_",
                "_thumb_",
                "_index_",
                "_middle_",
                "_ring_",
                "_little_",
            )
        ):
            _bind_physics_material(stage, prim, *mat_args)
            count += 1
    return count


def load_grip_hulls(kin, stage, side):
    from types import SimpleNamespace
    from scipy.spatial import ConvexHull
    from revobench.simulation.geometry import local_vertices

    keys = ["palm"] + [
        f"{finger}_{seg}"
        for finger in ("thumb", "index", "middle", "ring", "little")
        for seg in ("MCP", "PIP", "DIP")
    ]
    specs = []
    for key in keys:
        name = side + ("_hand_base_link" if key == "palm" else f"_{key}_Link")
        specs.append(
            SimpleNamespace(
                name=key, prim_path="/World/envs/env_0/Robot_0/" + name, scale=None
            )
        )
    for number in (4, 5, 6, 7):
        link = f"Link{number}_{side[0].upper()}"
        kin.models[link] = kin._model(link, np.zeros(3))
        specs.append(
            SimpleNamespace(
                name=link, prim_path="/World/envs/env_0/Robot_0/" + link, scale=None
            )
        )
    for key, vertices in local_vertices(stage, specs, collision_only=True).items():
        points = np.unique(vertices, axis=0)
        kin.collision_hulls[key] = points[ConvexHull(points).vertices]


def thumb_pad_geometry(side):
    """Central volar rubber surface in the thumb DIP frame, away from its rounded end."""
    from revobench.robots.resources import asset_root

    mesh = (
        asset_root().parent
        / "meshes"
        / "hands"
        / "collision"
        / side
        / f"{side}_thumb_DIP_rubber_link.STL"
    )
    with mesh.open("rb") as stream:
        stream.seek(80)
        count = int.from_bytes(stream.read(4), "little")
        facets = np.fromfile(
            stream,
            dtype=[
                ("normal", "<f4", (3,)),
                ("vertices", "<f4", (3, 3)),
                ("attr", "<u2"),
            ],
            count=count,
        )
    vertices = facets["vertices"]
    centres = vertices.mean(axis=1)
    normals = facets["normal"]
    longitudinal = abs(centres[:, 1])
    # The fixed rubber joint uses the DIP frame. Positive flexion bends the
    # thumb toward +X on both hands; the rounded distal cap lies near |Y|=34 mm.
    volar = (
        (centres[:, 0] > 0.002)
        & (normals[:, 0] > 0.62)
        & (longitudinal >= 0.016)
        & (longitudinal <= 0.027)
        & (abs(centres[:, 2]) < 0.009)
    )
    target_start, target_end = (0.023, 0.0265) if side == "right" else (0.021, 0.025)
    middle = (
        volar
        & (longitudinal >= target_start)
        & (longitudinal < target_end)
        & (abs(centres[:, 2]) < 0.0045)
    )
    area = np.linalg.norm(
        np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]),
        axis=1,
    )
    point = np.average(centres[middle], axis=0, weights=area[middle])
    normal = np.average(normals[middle], axis=0, weights=area[middle])
    return point, normal / np.linalg.norm(normal), centres[volar]


def solve_pinch_pose(
    kin,
    tile_center: np.ndarray,
    *,
    gap_half_y: float,
    seed: np.ndarray,
    palm_min_z: float = 0.895,
    pinch_direction=None,
    to_rack=None,
    source_axes=None,
):
    """Fit thumb, index and middle contacts on the end tile with the other fingers tucked."""
    from scipy.optimize import least_squares

    tx, ty, tz = float(tile_center[0]), float(tile_center[1]), float(tile_center[2])
    # Keep pinch fingertips >= 12.5 mm above table felt so layer-0 pinch never drags on felt;
    # bias X slightly toward +X (open air beyond wall end) to leave >= 6 mm clearance from left neighbor stack!
    tz_pinch = max(tz, TABLE_TOP_Z + 0.0125)
    normal = np.asarray(pinch_direction)
    tangent = np.array([normal[1], -normal[0], 0.0])
    if kin.names[0].endswith("_L"):
        tangent *= -1
    centre = np.array([tx, ty, tz_pinch])
    # Shift the contact band towards the upper half of the future upright tile.
    # This leaves room for both opposing finger pads at the felt.
    centre = centre + 0.008 * to_rack[2]
    targets = {
        "thumb": centre + 0.003 * tangent - gap_half_y * normal,
        "index": centre - 0.002 * tangent + gap_half_y * normal,
        "middle": centre + 0.012 * tangent + gap_half_y * normal,
    }

    seed = np.asarray(seed, dtype=float).copy()
    natural = seed.copy()
    for j, name in enumerate(kin.names):
        if j < 7:
            continue
        if "_thumb_CMP_" in name:
            natural[j] = 1.12
        elif "_thumb_CMR_" in name:
            natural[j] = 0.68
        elif "_thumb_MCP_" in name:
            natural[j] = 0.44
        elif "_thumb_PIP_" in name:
            natural[j] = 0.34
        elif "_thumb_DIP_" in name:
            natural[j] = 0.20
        elif any(f in name for f in ("_index_", "_middle_")):
            if "_MPR_" in name:
                natural[j] = 0.0
            elif "_MCP_" in name:
                natural[j] = 0.55
            elif "_PIP_" in name:
                natural[j] = 0.65
            elif "_DIP_" in name:
                natural[j] = 0.35
        elif any(f in name for f in ("_ring_", "_little_")):
            # Curl ring & little cleanly into palm so they stay compact and out of the way!
            if "_MPR_" in name:
                natural[j] = -0.15
            elif "_MCP_" in name:
                natural[j] = 1.38
            elif "_PIP_" in name:
                natural[j] = 1.45
            elif "_DIP_" in name:
                natural[j] = 1.15

    # Stronger regularization on ring/little so they stay tightly tucked
    reg = np.r_[np.full(7, 0.015), np.full(len(seed) - 7, 0.04)]
    for j, name in enumerate(kin.names):
        if any(f in name for f in ("_ring_", "_little_")):
            reg[j] = 0.85

    # The next stack starts one pitch behind the target, with a tile on top.
    # A link may pass its end, either side, or above the stack.
    wall_normals = np.stack(
        [source_axes[:, 1], source_axes[:, 0], -source_axes[:, 0], [0.0, 0.0, 1.0]]
    )
    wall_edges = wall_normals @ tile_center + np.array(
        [
            -SHARED_PITCH + TILE_L / 2,
            TILE_W / 2,
            TILE_W / 2,
            TABLE_TOP_Z + 2 * TILE_H - tz,
        ]
    )
    side = "left" if kin.names[0].endswith("_L") else "right"
    pad_point, pad_normal, _ = thumb_pad_geometry(side)
    cache = {}
    palm_fwd = np.array([0.0, 1.0, 0.0])

    def evaluate(q):
        key = q.tobytes()
        if cache.get("key") == key:
            return cache["res"], cache["jac"]
        res, jac = [], []
        links = kin.fk_many(
            q, ("thumb", "index", "middle", "ring", "little", *kin.collision_hulls)
        )
        for finger, tgt in targets.items():
            p, r, jmat = links[finger]
            normal_link = kin.optical_normals[finger]
            normal_weight = 0.8
            if finger == "thumb":
                p, r, jmat = links["thumb_DIP"]
                offset = r @ pad_point
                p = p + offset
                jmat = jmat.copy()
                jmat[:3] += np.cross(jmat[3:].T, offset).T
                normal_link = pad_normal
                normal_weight = 6.0 if side == "right" else 3.8
            res.extend((p - tgt) * 118.0)
            jac.extend(jmat[:3] * 118.0)
            opt = r @ normal_link
            des = normal if finger == "thumb" else -normal
            res.extend((opt - des) * normal_weight)
            jac.extend(np.cross(jmat[3:].T, opt).T * normal_weight)

        p_palm, r_palm, j_palm = links["palm"]
        for axis, des, wt in [(0, [0.0, 0.0, -1.0], 1.1), (2, palm_fwd, 0.55)]:
            res.extend((r_palm[:, axis] - des) * wt)
            jac.extend(np.cross(j_palm[3:].T, r_palm[:, axis]).T * wt)

        low_p = min(p_palm[2] - palm_min_z, 0.0)
        res.append(low_p * 50.0)
        jac.append(j_palm[2] * 50.0 if low_p < 0 else np.zeros(len(q)))

        # Keep tucked ring/little fingertips strictly above the 40 mm double wall!
        for finger in ("ring", "little"):
            for seg in ("PIP", "DIP"):
                pf, _, jf = links[f"{finger}_{seg}"]
                low = min(pf[2] - (TABLE_TOP_Z + 0.056), 0.0)
                res.append(low * 55.0)
                jac.append(jf[2] * 55.0 if low < 0 else np.zeros(len(q)))

        # Check the physical shells in both the pickup and intended rack orientation.
        for link, hull in kin.collision_hulls.items():
            point, rotation, joint_jac = links[link]
            offsets = hull @ rotation.T
            if link.startswith("Link"):
                corner = offsets[:, 2].argmin()
                clearance = point[2] + offsets[corner, 2] - TABLE_TOP_Z - 0.048
                res.append(min(clearance, 0.0) * 150.0)
                jac.append(
                    150.0
                    * (joint_jac[:3] + np.cross(joint_jac[3:].T, offsets[corner]).T)[2]
                    if clearance < 0
                    else np.zeros(len(q))
                )
                continue
            for normal_z, baseline in (
                (np.array([0.0, 0.0, 1.0]), point[2] - TABLE_TOP_Z),
                (to_rack[2], TILE_L / 2 + to_rack[2] @ (point - tile_center)),
            ):
                depths = offsets @ normal_z
                corner = depths.argmin()
                clearance = baseline + depths[corner] - 0.0018
                res.append(min(clearance, 0.0) * 100.0)
                jac.append(
                    100.0
                    * normal_z
                    @ (joint_jac[:3] + np.cross(joint_jac[3:].T, offsets[corner]).T)
                    if clearance < 0
                    else np.zeros(len(q))
                )

            if to_rack[2] @ source_axes[:, 1] > 0.0:
                distances = (offsets + point) @ wall_normals.T - wall_edges
                corners = distances.argmin(axis=0)
                separations = distances[corners, np.arange(len(wall_edges))]
                plane = separations.argmax()
                clearance = separations[plane] - 0.003
                res.append(min(clearance, 0.0) * 110.0)
                jac.append(
                    110.0
                    * wall_normals[plane]
                    @ (
                        joint_jac[:3]
                        + np.cross(joint_jac[3:].T, offsets[corners[plane]]).T
                    )
                    if clearance < 0
                    else np.zeros(len(q))
                )

        res.extend((q - natural) * reg)
        jac.extend(np.diag(reg))
        cache.update(key=key, res=np.asarray(res), jac=np.asarray(jac))
        return cache["res"], cache["jac"]

    lo = kin.limits[:, 0] + 1e-4
    hi = kin.limits[:, 1] - 1e-4
    for j, name in enumerate(kin.names):
        if "_thumb_DIP_" in name:
            hi[j] = min(hi[j], 0.46)
        elif "_thumb_PIP_" in name:
            hi[j] = min(hi[j], 0.90)
    x0 = np.clip(seed, lo, hi)
    fit = least_squares(
        lambda v: evaluate(v)[0],
        x0,
        jac=lambda v: evaluate(v)[1],
        bounds=(lo, hi),
        max_nfev=240,
    )
    q_sol = fit.x
    errs = {
        f: float(np.linalg.norm(kin.fk(q_sol, f)[0] - p)) for f, p in targets.items()
    }
    thumb_origin, thumb_rot, _ = kin.fk(q_sol, "thumb_DIP")
    errs["thumb"] = float(
        np.linalg.norm(thumb_origin + thumb_rot @ pad_point - targets["thumb"])
    )
    return q_sol, errs


def build_ready_poses(kin_l, kin_r, seat_rotation=None, translation=(0., 0., 0.)):
    """Calm waiting poses tucked neatly in front of each robot (>25 cm clear of neighbors & walls)."""

    def palm_down(yaw_rad: float, pitch_rad: float = 0.24):
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        ez = np.array([sy * cp, cy * cp, -sp], dtype=float)
        ex = np.array([-sy * sp, -cy * sp, -cp], dtype=float)
        ey = np.cross(ez, ex)
        ey /= np.linalg.norm(ey)
        return np.column_stack([ex, ey, ez])

    def relaxed_hand(kin):
        q = kin.qref.copy()
        for j, name in enumerate(kin.names):
            if j < 7:
                continue
            if "_thumb_CMP_" in name:
                v = 0.45
            elif "_thumb_CMR_" in name:
                v = 0.22
            elif "_MCP_" in name:
                v = 0.42
            elif "_PIP_" in name:
                v = 0.48
            elif "_DIP_" in name:
                v = 0.25
            else:
                v = 0.0
            lo, hi = kin.limits[j]
            q[j] = float(np.clip(v, lo + 1e-4, hi - 1e-4))
        return q

    seat_rotation = np.eye(3) if seat_rotation is None else seat_rotation
    ql_seed = relaxed_hand(kin_l)
    qr_seed = relaxed_hand(kin_r)
    qr_seed[:7] = [0.0, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0]
    ql_seed[:7] = [0.0, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0]

    # Park both wrists near the chest to leave neighbouring arms a path to the row.
    ql_ready = kin_l.arm_pose(
        translation + seat_rotation @ np.array([-0.10, -0.51, 1.085]),
        seat_rotation @ palm_down(yaw_rad=0.10, pitch_rad=0.22),
        ql_seed,
        position_tolerance=0.015,
        orientation_tolerance=0.18,
    )
    qr_ready = kin_r.arm_pose(
        translation + seat_rotation @ np.array([0.10, -0.51, 1.085]),
        seat_rotation @ palm_down(yaw_rad=-0.10, pitch_rad=0.22),
        qr_seed,
        position_tolerance=0.015,
        orientation_tolerance=0.18,
    )
    return ql_ready, qr_ready


def _append_smooth_segment(
    frames: list[np.ndarray], q0: np.ndarray, q1: np.ndarray, n_steps: int
):
    for s in range(1, n_steps + 1):
        u = s / n_steps
        w = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        frames.append((1.0 - w) * q0 + w * q1)


def append_clear_return(frames, kin, retreat, ready, hz):
    """Reorient the empty wrist above the rack before returning to its waiting pose."""
    from scipy.spatial.transform import Rotation

    palm, orientation, _ = kin.fk(retreat)
    home, home_orientation, _ = kin.fk(ready)
    height = max(palm[2], TABLE_TOP_Z + 0.225)
    high = palm.copy()
    high[2] = height
    current = kin.arm_pose(
        high, orientation, retreat, position_tolerance=0.018, orientation_tolerance=0.48
    )
    _append_smooth_segment(frames, retreat, current, round(0.45 * hz))
    angle = Rotation.from_matrix(orientation.T @ home_orientation).as_rotvec()
    for u in np.linspace(0.2, 1.0, 5):
        orientation_u = orientation @ Rotation.from_rotvec(u * angle).as_matrix()
        position = high + u * (np.array([home[0], home[1] + 0.105, height]) - high)
        nxt = kin.arm_pose(
            position,
            orientation_u,
            current,
            position_tolerance=0.018,
            orientation_tolerance=0.48,
        )
        _append_smooth_segment(frames, current, nxt, round(0.24 * hz))
        current = nxt
    _append_smooth_segment(frames, current, ready, round(0.55 * hz))


def plan_single_tile_draw(
    kin_r,
    q_r_ready: np.ndarray,
    tile_local_xyz: np.ndarray,
    place_local_xy: np.ndarray,
    *,
    tile_yaw: float,
    stand_upright: bool = True,
    control_hz: int = 60,
):
    """Surgical pick -> high vertical lift -> pull back clear of wall -> turn upright -> place -> release."""
    from scipy.spatial.transform import Rotation

    source_rotation = Rotation.from_euler("z", tile_yaw)
    short_axis = source_rotation.as_matrix()[:, 0]
    pinch_direction = short_axis if short_axis[1] >= 0 else -short_axis
    desired_tile = player_tile_rotation(short_axis)
    # 1. Precision pinch on the exposed end tile (ring & little tightly curled!)
    reference = getattr(kin_r, "wall_grip", None)
    reused = False
    if reference is not None:
        center_ref, yaw_ref, q_ref, err_open, err_closed = reference
        delta_yaw = (tile_yaw - yaw_ref + math.pi / 2) % math.pi - math.pi / 2
        adjust = Rotation.from_euler("z", delta_yaw).as_matrix()
        p0, R0, _ = kin_r.fk(q_ref)
        outward = np.zeros(3)
        if kin_r.names[0].endswith("_L") and math.cos(tile_yaw - yaw_ref) < 0:
            outward = 0.016 * source_rotation.as_matrix()[:, 1]
        try:
            q_grasp_closed = kin_r.arm_pose(
                tile_local_xyz + outward + adjust @ (p0 - center_ref),
                adjust @ R0,
                q_ref,
                position_tolerance=0.0035,
                orientation_tolerance=0.07,
            )
            arm_links = [key for key in kin_r.collision_hulls if key.startswith("Link")]
            transforms = kin_r.fk_many(q_grasp_closed, arm_links)
            clearance = min(
                transforms[key][0][2]
                + (kin_r.collision_hulls[key] @ transforms[key][1].T)[:, 2].min()
                - TABLE_TOP_Z
                for key in arm_links
            )
            reused = bool(clearance > 0.012)
        except RuntimeError:
            reused = False
    if not reused:
        q_grasp_open, err_open = solve_pinch_pose(
            kin_r,
            tile_local_xyz,
            gap_half_y=0.030,
            pinch_direction=pinch_direction,
            source_axes=source_rotation.as_matrix(),
            to_rack=(desired_tile * source_rotation.inv()).as_matrix(),
            seed=q_r_ready,
            palm_min_z=TABLE_TOP_Z + 0.063,
        )
        q_grasp_closed, err_closed = solve_pinch_pose(
            kin_r,
            tile_local_xyz,
            pinch_direction=pinch_direction,
            source_axes=source_rotation.as_matrix(),
            to_rack=(desired_tile * source_rotation.inv()).as_matrix(),
            gap_half_y=0.009,
            seed=q_grasp_open,
            palm_min_z=TABLE_TOP_Z + 0.060,
        )

        if reference is None:
            kin_r.wall_grip = (
                tile_local_xyz.copy(),
                tile_yaw,
                q_grasp_closed.copy(),
                err_open,
                err_closed,
            )
    # Approach with the same wrist and palm that will hold the tile. Only the three
    # participating digits move while the thumb pad and opposing pads close.
    q_grasp_open = open_pinch_laterally(kin_r, q_grasp_closed, source_rotation)
    p_palm_open, R_palm_open, _ = kin_r.fk(q_grasp_open, "palm")
    p_palm_closed, R_palm_closed, _ = kin_r.fk(q_grasp_closed, "palm")
    tile_in_palm = R_palm_closed.T @ (tile_local_xyz - p_palm_closed)

    # Approach from above before closing the pinch.
    p_hover_pick = p_palm_open + np.array([0.0, 0.0, 0.073])
    q_hover_pick = kin_r.arm_pose(
        p_hover_pick,
        R_palm_open,
        q_grasp_open,
        position_tolerance=0.015,
        orientation_tolerance=0.18,
    )

    # Lift before crossing the wall.
    p_lift = p_palm_closed + np.array([0.0, 0.0, 0.078])
    q_lift = kin_r.arm_pose(
        p_lift,
        R_palm_closed,
        q_grasp_closed,
        position_tolerance=0.015,
        orientation_tolerance=0.18,
    )

    # Translate the tile, accounting for its offset from the wrist.
    p_pullback = p_lift.copy()
    p_pullback[:2] += place_local_xy - tile_local_xyz[:2]
    R_place = (
        (desired_tile * source_rotation.inv()).as_matrix() @ R_palm_closed
        if stand_upright
        else R_palm_closed
    )
    turn_vector = Rotation.from_matrix(R_palm_closed.T @ R_place).as_rotvec()
    carry_waypoints = []
    previous = q_lift
    for u in np.linspace(0.25, 1.0, 4):
        carry_rotation = (
            R_palm_closed @ Rotation.from_rotvec(0.4 * u * turn_vector).as_matrix()
        )
        wrist = (
            p_lift
            + u * (p_pullback - p_lift)
            + (R_palm_closed - carry_rotation) @ tile_in_palm
        )
        previous = kin_r.arm_pose(
            wrist,
            carry_rotation,
            previous,
            position_tolerance=0.015,
            orientation_tolerance=0.245,
        )
        carry_waypoints.append(previous)
    q_pullback = carry_waypoints[-1]

    # 5. Rotate smoothly in open air above the player's front rack slot, then lower straight down!
    if stand_upright:
        # Roll about the pinch axis. The forearm stays on the player's side of
        # the wall throughout the descent.
        R_place = (desired_tile * source_rotation.inv()).as_matrix() @ R_palm_closed
        target_tile_z = TABLE_TOP_Z + TILE_L * 0.5 + 0.0020
    else:
        R_place = R_palm_closed.copy()
        target_tile_z = TABLE_TOP_Z + TILE_H * 0.5 + 0.0020

    target_tile_pos = np.array(
        [place_local_xy[0], place_local_xy[1], target_tile_z], dtype=float
    )
    p_palm_place = target_tile_pos - R_place @ tile_in_palm

    # Rotate around the tile centre while it is above the destination.
    # Continuation from the previous arm solution avoids a wrist branch change.
    air_center = target_tile_pos + np.array([0.0, 0.0, 0.080])
    turn_vector = Rotation.from_matrix(R_palm_closed.T @ R_place).as_rotvec()
    rotations = []
    previous = q_pullback
    for fraction in np.linspace(0.4, 1.0, 7):
        rotation = (
            R_palm_closed @ Rotation.from_rotvec(fraction * turn_vector).as_matrix()
        )
        waypoint = air_center - rotation @ tile_in_palm
        previous = kin_r.arm_pose(
            waypoint,
            rotation,
            previous,
            position_tolerance=0.015,
            orientation_tolerance=0.22,
        )
        rotations.append(previous)
    q_above_place = rotations[-1]
    try:
        q_place = kin_r.arm_pose(
            p_palm_place,
            R_place,
            q_above_place,
            position_tolerance=0.015,
            orientation_tolerance=0.18,
        )
    except RuntimeError:
        if not stand_upright:
            raise
        q_place = fit_supported_placement(
            kin_r,
            q_above_place,
            tile_in_palm,
            R_palm_closed.T @ source_rotation.as_matrix(),
            desired_tile,
            np.asarray(place_local_xy),
        )
    q_release = q_place.copy()
    q_release[7:] = q_grasp_open[7:]
    q_retreat = q_above_place.copy()
    q_retreat[7:] = q_release[7:]

    def n(sec: float) -> int:
        return max(2, int(round(sec * control_hz)))

    seq = [q_r_ready.copy()]
    phases = {}
    home_p, home_R, _ = kin_r.fk(q_r_ready)
    high_p = home_p.copy()
    high_p[2] = max(p_hover_pick[2], home_p[2]) + 0.025
    previous = kin_r.arm_pose(
        high_p, home_R, q_r_ready, position_tolerance=0.018, orientation_tolerance=0.22
    )
    _append_smooth_segment(seq, q_r_ready, previous, n(0.40))
    reach_rotation = Rotation.from_matrix(home_R.T @ R_palm_open).as_rotvec()
    for u in np.linspace(0.125, 1.0, 8):
        rotation = home_R @ Rotation.from_rotvec(u * reach_rotation).as_matrix()
        waypoint = kin_r.arm_pose(
            high_p + u * (p_hover_pick - high_p),
            rotation,
            previous,
            position_tolerance=0.018,
            orientation_tolerance=0.22,
        )
        waypoint[7:] = (1 - u) * q_r_ready[7:] + u * q_grasp_open[7:]
        _append_smooth_segment(seq, previous, waypoint, n(0.19))
        previous = waypoint
    _append_smooth_segment(seq, previous, q_hover_pick, n(0.23))
    _append_smooth_segment(seq, q_hover_pick, q_hover_pick, n(0.22))
    phases["01_hover"] = len(seq) - 1
    _append_smooth_segment(seq, q_hover_pick, q_grasp_open, n(0.48))
    _append_smooth_segment(seq, q_grasp_open, q_grasp_open, n(0.18))
    phases["02_open"] = len(seq) - 1
    _append_smooth_segment(seq, q_grasp_open, q_grasp_closed, n(0.42))
    _append_smooth_segment(seq, q_grasp_closed, q_grasp_closed, n(0.25))
    phases["03_closed"] = len(seq) - 1
    _append_smooth_segment(seq, q_grasp_closed, q_lift, n(0.65))
    phases["04_lift"] = len(seq) - 1
    previous = q_lift
    for waypoint in carry_waypoints:
        _append_smooth_segment(seq, previous, waypoint, n(0.22))
        previous = waypoint
    phases["05_pullback"] = len(seq) - 1
    previous = q_pullback
    for rotated in rotations:
        duration = max(0.14, np.max(np.abs(rotated[:7] - previous[:7])) / 1.1)
        _append_smooth_segment(seq, previous, rotated, n(duration))
        previous = rotated
    _append_smooth_segment(seq, q_above_place, q_above_place, n(0.25))
    phases["06_above_place"] = len(seq) - 1
    _append_smooth_segment(seq, q_above_place, q_place, n(0.65))
    _append_smooth_segment(seq, q_place, q_place, n(0.28))
    phases["07_place"] = len(seq) - 1
    _append_smooth_segment(seq, q_place, q_release, n(0.30))
    _append_smooth_segment(seq, q_release, q_retreat, n(0.45))
    phases["08_retreat"] = len(seq) - 1
    append_clear_return(seq, kin_r, q_retreat, q_r_ready, control_hz)

    diag = dict(
        open_err_mm=round(max(err_open.values()) * 1000.0, 2),
        closed_err_mm=round(max(err_closed.values()) * 1000.0, 2),
        placed_upright=stand_upright,
        reused_reference_grip=reused,
        goal_tile_quat_xyzw=desired_tile.as_quat().tolist(),
        target_tile_local=target_tile_pos.tolist(),
        phases=phases,
    )
    return seq, diag


def open_pinch_laterally(kin, place, goal):
    """Unload the three contact pads along the short edge without dragging the tile face."""
    from scipy.optimize import least_squares

    release = place.copy()
    axis = goal.as_matrix()[:, 0]
    thumb = kin.fk(place, "thumb")[0]
    index = kin.fk(place, "index")[0]
    if (index - thumb) @ axis < 0.0:
        axis = -axis
    for finger, direction in (("thumb", -axis), ("index", axis), ("middle", axis)):
        ids = np.array(
            [j for j, name in enumerate(kin.names) if "_" + finger + "_" in name]
        )
        link = finger
        pad_offset = np.zeros(3)
        normal_link = kin.optical_normals[finger]
        if finger == "thumb":
            link = "thumb_DIP"
            side = "left" if kin.names[0].endswith("_L") else "right"
            pad_offset, normal_link, _ = thumb_pad_geometry(side)
        p, orientation, _ = kin.fk(place, link)
        p = p + orientation @ pad_offset
        tip_goal = p + 0.022 * direction
        q = place.copy()

        def residual(angles):
            q[ids] = angles
            point, rot, _ = kin.fk(q, link)
            point = point + rot @ pad_offset
            return np.r_[
                65 * (point - tip_goal),
                0.32 * (rot @ normal_link - orientation @ normal_link),
                0.035 * (angles - place[ids]),
            ]

        solution = least_squares(
            residual,
            place[ids],
            bounds=(kin.limits[ids, 0], kin.limits[ids, 1]),
            max_nfev=75,
        )
        release[ids] = solution.x
    return release


def fit_supported_placement(kin, seed, offset, relative_rotation, goal, slot):
    """Place the lower tile edge on the felt while keeping the forearm and hand shells clear."""
    from scipy.optimize import least_squares

    goal = goal.as_matrix()
    half = np.array([TILE_W, TILE_L, TILE_H]) * 0.5
    q = seed.copy()
    cache = {}

    def evaluate(angles):
        key = angles.tobytes()
        if key == cache.get("key"):
            return cache["res"], cache["jac"]
        q[:7] = angles
        links = kin.fk_many(q, tuple(kin.collision_hulls))
        p, R, J = links["palm"]
        J = J[:, :7]
        T = R @ relative_rotation
        v = R @ offset
        centre = p + v
        jac_centre = J[:3] + np.cross(J[3:].T, v).T
        lowest = T @ (-half * np.sign(T[2]))
        jac_low = jac_centre[2] + np.cross(J[3:].T, lowest).T[2]
        res = list(112 * (centre[:2] - slot)) + [
            128 * (centre[2] + lowest[2] - TABLE_TOP_Z - 0.0004)
        ]
        jac = list(112 * jac_centre[:2]) + [128 * jac_low]
        for col in range(3):
            res.extend(3.0 * (T[:, col] - goal[:, col]))
            jac.extend(3.0 * np.cross(J[3:].T, T[:, col]).T)
        for name, mesh in kin.collision_hulls.items():
            origin, rot, A = links[name]
            A = A[:, :7]
            shell = mesh @ rot.T
            idx = shell[:, 2].argmin()
            margin = 0.024 if name.startswith("Link") else 0.0018
            clear = origin[2] + shell[idx, 2] - TABLE_TOP_Z - margin
            res.append(115 * min(0.0, clear))
            jac.append(
                115 * (A[:3] + np.cross(A[3:].T, shell[idx]).T)[2]
                if clear < 0
                else np.zeros(7)
            )
        res.extend(0.035 * (angles - seed[:7]))
        jac.extend(np.eye(7) * 0.035)
        cache.update(key=key, res=np.asarray(res), jac=np.asarray(jac))
        return cache["res"], cache["jac"]

    ans = least_squares(
        lambda v: evaluate(v)[0],
        seed[:7],
        jac=lambda v: evaluate(v)[1],
        bounds=(kin.limits[:7, 0] + 1e-5, kin.limits[:7, 1] - 1e-5),
        max_nfev=110,
    )
    q[:7] = ans.x
    return q


def plan_release_from_measurement(
    kin, above, old_release, ready, palm_pos, palm_rot, tile_pose, slot, hz, goal_quat
):
    """Use the in-hand pose to lower the tile with its decorated face towards the seat."""
    from scipy.spatial.transform import Rotation

    tile_rot = Rotation.from_quat(tile_pose[3:]).as_matrix()
    towards_seat = math.atan2(-slot[0], ROBOT_DIST + slot[1])
    goal = Rotation.from_euler("z", towards_seat * 0.65) * Rotation.from_quat(goal_quat)
    goal_rot = goal.as_matrix() @ tile_rot.T @ palm_rot
    offset = palm_rot.T @ (tile_pose[:3] - palm_pos)
    centre = np.array([*slot, TABLE_TOP_Z + TILE_L / 2 + 0.0003])
    goal_palm = centre - goal_rot @ offset
    try:
        place = kin.arm_pose(
            goal_palm,
            goal_rot,
            above,
            position_tolerance=0.015,
            orientation_tolerance=0.18,
        )
    except RuntimeError:
        place = above
    place = fit_supported_placement(
        kin, place, offset, palm_rot.T @ tile_rot, goal, np.asarray(slot)
    )
    release = open_pinch_laterally(kin, place, goal)
    # Retrace the reachable descent after the fingers are open.
    retreat = above.copy()
    retreat[7:] = release[7:]
    tail = []
    for start, end, seconds in [
        (above, place, 0.65),
        (place, place, 0.28),
        (place, release, 0.30),
        (release, retreat, 0.45),
    ]:
        _append_smooth_segment(tail, start, end, round(seconds * hz))
    append_clear_return(tail, kin, retreat, ready, hz)
    return tail


def _add_badge(
    frame_rgb: np.ndarray, text: str, font_path: str | None = None
) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(frame_rgb)
    h = img.height
    font_size = max(16, int(round(h * 0.032)))
    font = None
    candidates = [
        font_path,
        str(Path(os.environ.get("REVOBENCH_ROOT", ".")) / "outputs/fonts/HiraginoSansGB.ttc"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            try:
                font = ImageFont.truetype(str(cand), font_size)
                break
            except OSError:
                pass
    if font is None:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(img, "RGBA")
    x, y = int(h * 0.03), int(h * 0.025)
    box = draw.textbbox((x, y), text, font=font)
    pad_x, pad_y = int(font_size * 0.55), int(font_size * 0.30)
    draw.rounded_rectangle(
        (box[0] - pad_x, box[1] - pad_y, box[2] + pad_x, box[3] + pad_y),
        radius=max(4, int(font_size * 0.25)),
        fill=(22, 24, 28, 190),
    )
    draw.text((x, y), text, font=font, fill=(246, 248, 250, 255))
    return np.asarray(img)


def _create_camera(
    stage, path: str, eye, target, focal_length: float, width: int, height: int
):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(float(focal_length))
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(36.0 * (height / width))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
    cam.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0))
        .GetInverse()
    )
    return cam


def run_demo(args):
    import carb.settings
    import imageio.v2 as imageio
    import torch
    from PIL import Image
    from scipy.spatial.transform import Rotation

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from revobench.control.gains import apply_gains
    from revobench.core.contracts import JOINT_NAMES, robot_profile
    from revobench.robots.articulation import make_robot_config
    from revobench.robots.kinematics import HandKinematics

    t0_wall = time.time()
    out_dir = args.output.resolve()
    frames_dir = out_dir / "keyframes"
    frames_dir.mkdir(parents=True, exist_ok=True)

    physics_hz = 300
    control_hz = 60
    decimation = physics_hz // control_hz  # 5
    physics_dt = 1.0 / physics_hz

    sim_cfg = sim_utils.SimulationCfg(
        device=args.device,
        dt=physics_dt,
        render_interval=100000,
        enable_scene_query_support=True,
        log_dir=str(out_dir / "isaac_logs"),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="min",
            static_friction=0.65,
            dynamic_friction=0.55,
            restitution=0.01,
        ),
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    scene = InteractiveScene(
        InteractiveSceneCfg(num_envs=1, env_spacing=5.0, replicate_physics=False)
    )
    stage = sim.stage

    settings = carb.settings.get_settings()
    settings.set_bool("/physics/disableContactProcessing", False)
    settings.set_bool("/rtx/directLighting/domeLight/visibleInPrimaryRay", True)
    settings.set("/rtx/rendermode", "RayTracedLighting")
    settings.set("/rtx/post/aa/op", 3)

    profile = robot_profile()
    s2 = math.sqrt(0.5)
    robot_spawns = [
        ("robot_south", (0.0, -ROBOT_DIST, 0.0), (s2, 0.0, 0.0, s2)),
        ("robot_east", (ROBOT_DIST, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        ("robot_north", (0.0, ROBOT_DIST, 0.0), (s2, 0.0, 0.0, -s2)),
        ("robot_west", (-ROBOT_DIST, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ]
    seat_rotation = Rotation.from_euler("z", args.seat_angle_deg, degrees=True)
    if args.cartesian_draw:
        root_quat = (seat_rotation * Rotation.from_euler("z",90,degrees=True)).as_quat()
        robot_spawns = [("draw_robot", tuple(seat_rotation.apply([0.,-ROBOT_DIST,0.])),
                         tuple(root_quat[[3,0,1,2]]))]

    four_draw = None
    if args.four_seat_draw:
        from mahjong_four_seat import DrawSeats

        four_draw = DrawSeats(
            ROBOT_DIST,
            WALL_PITCH,
            WALL_STACKS,
            args.stack_count,
            args.wall_end_xy,
            args.wall_angle_deg,
            args.torso_yaw_deg,
            args.seat_outset,
            lateral_offset=args.seat_lateral_offset,
            rack_depth=args.rack_depth,
        )
        four_draw.check_walls(FELT_HALF, TILE_W, TILE_L)
        robot_spawns = [
            (
                name,
                tuple(four_draw.base(k)),
                tuple(
                    (
                        four_draw.hand_frame(k)
                        * Rotation.from_euler("z", 90, degrees=True)
                    ).as_quat()[[3, 0, 1, 2]]
                ),
            )
            for k, (name, _, _) in enumerate(robot_spawns)
        ]
    robots = []
    for idx, (rname, pos, rot) in enumerate(robot_spawns):
        rcfg = make_robot_config(
            f"/World/envs/env_.*/Robot_{idx}",
            init_pos=pos,
            init_rot=rot,
            profile=profile,
        )
        rcfg.spawn.activate_contact_sensors = True
        art = Articulation(rcfg)
        scene.articulations[rname] = art
        robots.append(art)

    build_luxury_mahjong_table(stage)
    task = getattr(args, "goal_trial", None)
    schedule = shared_draw_sequence(args.rounds) if task is None else [(0, 0, task.stack, task.layer)]
    if args.cartesian_draw:
        task.seat_rotation = seat_rotation
        task.goal_xy = seat_rotation.apply([*task.goal_xy,0.])[:2]
    if four_draw:
        schedule = [
            (k, r, WALL_STACKS - 1 - r // 2, 1 - r % 2)
            for r in range(args.rounds)
            for k in range(4)
        ]
    wall_tiles, all_tiles = spawn_mahjong_walls(stage, task, four_draw)
    scene.clone_environments(copy_from_source=False)

    for idx in range(len(robots)):
        n_fp = _set_robot_finger_friction(stage, f"/World/envs/env_0/Robot_{idx}")
        if idx == 0:
            print(
                f"[Physics] Bound grippy fingertip material to {n_fp} colliders per robot",
                flush=True,
            )

    # Filter forces by the particular tile drawn on each turn.
    from pxr import PhysxSchema

    digits = ("thumb", "index", "middle", "ring", "little")
    for k, _, stack, layer in schedule:
        prim = stage.GetPrimAtPath(wall_tiles[k if four_draw else 0][stack][layer]["path"])
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    sim.reset()
    scene.reset()

    # Restore authored poses after the robot warm-up, then measure the settled wall.
    tile_rb_view = sim.physics_sim_view.create_rigid_body_view("/World/MahjongTiles/*")
    tile_view_paths = list(tile_rb_view.prim_paths)
    path_to_view_idx = {p: i for i, p in enumerate(tile_view_paths)}
    pristine_wall_transforms = tile_rb_view.get_transforms().clone()
    for tile in all_tiles:
        angle = tile["yaw"] / 2
        pristine_wall_transforms[path_to_view_idx[tile["path"]]] = (
            pristine_wall_transforms.new_tensor(
                [*tile["world_xyz"], 0.0, 0.0, math.sin(angle), math.cos(angle)]
            )
        )
    zero_tile_vels = torch.zeros(
        (len(tile_view_paths), 6), device=args.device, dtype=torch.float32
    )
    all_tile_indices = torch.arange(
        len(tile_view_paths), device=args.device, dtype=torch.int32
    )

    to_art = [JOINT_NAMES.index(name) for name in robots[0].joint_names]
    to_named = np.argsort(to_art)
    for art in robots:
        art.write_joint_state_to_sim(
            art.data.default_joint_pos, torch.zeros_like(art.data.default_joint_vel)
        )
        apply_gains(art, profile)

    for _ in range(15):
        for art in robots:
            art.set_joint_position_target(art.data.default_joint_pos)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(physics_dt)

    kin_l = HandKinematics(robots[0], side="left")
    kin_r = HandKinematics(robots[0], side="right")
    load_grip_hulls(kin_l, stage, "left")
    load_grip_hulls(kin_r, stage, "right")
    idx_l = [JOINT_NAMES.index(n) for n in kin_l.names]
    idx_r = [JOINT_NAMES.index(n) for n in kin_r.names]

    if args.pilot:
        (out_dir / "kinematics.json").write_text(json.dumps(kin_r.snapshot()))
        (out_dir / "left_kinematics.json").write_text(json.dumps(kin_l.snapshot()))
    q_l_ready, q_r_ready = build_ready_poses(
        kin_l,
        kin_r,
        (four_draw.hand_frame(0) if four_draw else seat_rotation).as_matrix(),
        four_draw.origin(0) if four_draw else np.zeros(3),
    )
    if four_draw:
        if args.relaxed_left:
            # Let the upper arm hang beside the torso, with a soft elbow and neutral wrist.
            q_l_ready[:7] = [1.74092349, -1.46387676, -1.47538488, -0.57668028, -0.05794226, 0.11346352, -0.02224401]
        else:
            # Fold the waiting left elbow toward the torso, outside the next seat's
            # low wrist approach. Angles follow Joint1_L through Joint7_L.
            q_l_ready[:7] = [1.837892, -1.505807, -.735476, -2.5157, 2.821988, .609511, -1.5558]
            if args.rounds == 3 or args.square_row:
                # Keep the waiting elbow behind the adjacent player's forearm
                # while that player follows a lower tile that rotated on the felt.
                q_l_ready[:2] = [1.977892, -1.605807]
    if args.waiting_right:
        from mahjong_four_seat import RIGHT_APPROACH_ARM, RIGHT_WAIT_ARM
        q_r_ready[:7] = RIGHT_APPROACH_ARM
    q56_ready = np.zeros(56, dtype=np.float32)
    q56_ready[idx_l] = q_l_ready
    q56_ready[idx_r] = q_r_ready

    rounds = args.rounds
    place_y = -0.329
    slot_pitch = min(0.064, 0.32 / max(1, rounds - 1))
    place_xs = [(r - (rounds - 1) * 0.5) * slot_pitch for r in range(rounds)]
    rack_slots = {
        (k, r): [x if k % 2 == 0 else -x, place_y]
        for k in range(4)
        for r, x in enumerate(place_xs)
    }
    turn_seqs, turn_diags, turn_events = {}, {}, []
    lead_steps = round(0.5 * control_hz)
    cursor = lead_steps
    if task is not None:
        rack_slots[0, 0] = task.goal_xy
    if args.turn_limit is not None:
        schedule = schedule[: args.turn_limit]
    hands = [(kin_r, q_r_ready, idx_r, "right"), (kin_l, q_l_ready, idx_l, "left")] * 2
    seat_trials = {}
    if four_draw:
        from mahjong_cartesian_draw import CartesianTrial, WallClearance

        hands = [
            (
                kin_r if k == 0 else HandKinematics(art, side="right"),
                q_r_ready,
                idx_r,
                "right",
            )
            for k, art in enumerate(robots)
        ]
        if args.side_elbow_ik:
            for kin, _, _, _ in hands:
                kin.models["Link4_R"] = kin._model("Link4_R", np.zeros(3))
                shoulder = kin.robot.body_names.index("Link1_R")
                kin.mahjong_shoulder = kin.robot.data.body_pos_w[0, shoulder].cpu().numpy().copy()
    for k, r, stack, layer in schedule:
        wall = k if four_draw else 0
        tile_info = wall_tiles[wall][stack][layer]
        local_xy = local_to_world_xy(-k, *tile_info["world_xyz"][:2])
        local_xyz = np.r_[local_xy, tile_info["world_xyz"][2]]
        kin, ready, _, side = hands[k]
        if four_draw:
            if args.square_row:
                local_goal = four_draw.rack_slot(r, rounds)
            else:
                local_goal = [
                    ((rounds - 1) / 2 - r) * min(0.065, 0.155 / max(1, rounds - 1)),
                    -0.250,
                ]
                if rounds == 3:
                    local_goal = [(0.075, -0.075, 0.0)[r], -0.250]
            rack_slots[k, r] = local_goal
            trial = CartesianTrial(
                tile_info["path"],
                local_xy,
                four_draw.world(k, local_goal),
                None,
                wall=wall,
            )
            if args.long_four_round_wall:
                trial.clearance = WallClearance(
                    approach_yaw_deg=-7.0, stroke_yaw_deg=-55.0, stroke_scale=1.55,
                    extra_pull_m=0.010 if r == 1 else 0.0,
                    neighbor_on_thumb_side=args.waiting_right and r == 3,
                )
            if args.side_elbow_ik and layer:
                # The inner stack is behind a standing tile. Use the reference
                # arm seed there to give the forearm clearance on the approach.
                trial.continue_arm_pose = r == 0
                trial.elbow_step_rad = 0.02 if r == 0 else 0.012
            trial.follow_upper_edge = args.extended_straight_wall and r == 2
            trial.track_lower_grasp = rounds == 3 or args.square_row
            trial.seat_rotation = four_draw.hand_frame(k)
            trial.table_translation = four_draw.origin(k)
            seat_trials[k, r] = trial
            initial_pose = (
                pristine_wall_transforms[path_to_view_idx[tile_info["path"]]]
                .cpu()
                .numpy()
            )
            seq, diag = trial.trial_timing(ready, initial_pose)
        elif task is not None and task.actor is not None:
            initial_pose = pristine_wall_transforms[path_to_view_idx[tile_info["path"]]].cpu().numpy()
            seq, diag = task.trial_timing(ready, initial_pose)
            rack_slots[k, r] = task.goal_xy
        else:
            seq, diag = plan_single_tile_draw(
                kin,
                ready,
                local_xyz,
                rack_slots[k, r],
                tile_yaw=tile_info["yaw"] - k * math.pi / 2,
                stand_upright=args.stand_upright,
                control_hz=control_hz,
            )
            if max(diag["closed_err_mm"], diag["open_err_mm"]) > 7:
                raise RuntimeError(f"Unreachable grasp seat {k} at {local_xyz}: {diag}")
        turn_seqs[k, r] = seq
        turn_diags[k, r] = dict(
            robot=k, round=r, stack=stack, layer=layer, wall=wall, hand=side, **diag
        )
        slot = seat_trials[k,r].goal_xy if four_draw else local_to_world_xy(k, *rack_slots[k, r])
        turn_events.append((k, r, cursor, cursor + len(seq), tile_info, slot))
        print(
            f"[Draw] seat={k} tile={tile_info['path']} worker={'policy' if task and task.actor else 'planner'}",
            flush=True,
        )
        # The next seat may reach once the preceding hand has cleared the shared wall.
        handoff = diag["phases"]["05_pullback"] + round(0.35 * control_hz)
        # These return paths cross the next arm’s approach to the shared row.
        if k == 2 or (k == 0 and r > 0):
            handoff = len(seq) - round(0.30 * control_hz)
        cursor += len(seq) if four_draw else handoff
    total_steps = max(event[3] for event in turn_events) + round(0.7 * control_hz)
    if four_draw and args.relaxed_left and args.left_gestures != "hang":
        total_steps += round(5.0 * control_hz)  # Allow the final hand to lower after the tile is released.
    traj = np.broadcast_to(q56_ready[None, None, :], (len(robots), total_steps, 56)).copy()
    for k, r, st, en, _, _ in turn_events:
        seq_arr = np.asarray(turn_seqs[k, r], dtype=np.float32)
        for j_loc, j_glob in enumerate(hands[k][2]):
            traj[k, st:en, j_glob] = seq_arr[:, j_loc]

    lo56 = np.zeros(56, dtype=np.float32)
    hi56 = np.zeros(56, dtype=np.float32)
    lo56[idx_l] = kin_l.limits[:, 0] + 1e-5
    hi56[idx_l] = kin_l.limits[:, 1] - 1e-5
    lo56[idx_r] = kin_r.limits[:, 0] + 1e-5
    hi56[idx_r] = kin_r.limits[:, 1] - 1e-5
    traj = np.clip(traj, lo56[None, None, :], hi56[None, None, :])

    initial_targets = []
    for seat, art in enumerate(robots):
        initial = q56_ready.copy()
        if args.waiting_right and seat != turn_events[0][0]:
            initial[idx_r[:7]] = RIGHT_WAIT_ARM
        init_t = torch.as_tensor(initial[to_art], device=args.device)[None]
        initial_targets.append(init_t)
        art.write_joint_state_to_sim(init_t, torch.zeros_like(init_t))
        art.set_joint_position_target(init_t)
    # This is the final scene reset before any draw begins.
    tile_rb_view.set_transforms(pristine_wall_transforms, all_tile_indices)
    tile_rb_view.set_velocities(zero_tile_vels, all_tile_indices)
    for _ in range(90):
        for art, target in zip(robots, initial_targets):
            art.set_joint_position_target(target)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(physics_dt)

    # Baseline for movement during manipulation.
    init_transforms = (
        tile_rb_view.get_transforms().cpu().numpy().copy()
    )  # (N, 7): x, y, z, qx, qy, qz, qw
    settle_disp_mm = (
        float(
            np.linalg.norm(
                init_transforms[:, :3] - pristine_wall_transforms.cpu().numpy()[:, :3],
                axis=1,
            ).max()
        )
        * 1000.0
    )
    print(
        f"[Walls] Pristine reset settled; max settle disp = {settle_disp_mm:.2f} mm",
        flush=True,
    )

    if settle_disp_mm > 4.0:
        raise RuntimeError(f"Wall reset moved a tile by {settle_disp_mm:.1f} mm")
    traces = {(k, r): [] for k, r, *_ in turn_events}
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools
    from collections import defaultdict
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def body_path(encoded):
        return str(PhysicsSchemaTools.intToSdfPath(encoded))

    target_paths = {info["path"] for _, _, _, _, info, _ in turn_events}
    impulses = defaultdict(float)
    raw_thumb_points = defaultdict(list)
    pad_points = defaultdict(list)
    thumb_ids = [
        robots[k].body_names.index(hands[k][3] + "_thumb_DIP_Link") for k in range(len(robots))
    ]
    palmar_surface = [thumb_pad_geometry(hands[k][3])[2] for k in range(len(robots))]
    inter_robot_pairs = set()
    inter_robot_peak_N = 0.0
    inter_robot_contact_steps = 0
    body_pair_impulses = defaultdict(float)
    obstacle_impulses = defaultdict(float)

    left_environment_impulses = defaultdict(float)
    left_contact_trace = []
    palm_contacts = []
    idle_contacts = []

    def measure_contacts(headers, data):
        for h in headers:
            a, b = body_path(h.actor0), body_path(h.actor1)
            if args.relaxed_left and h.num_contact_data:
                robot, obstacle = (a, b) if "/Robot_" in a else (b, a)
                link = robot.rsplit("/", 1)[-1]
                if (
                    obstacle.startswith(("/World/MahjongTable/", "/World/MahjongTiles/"))
                    and (link.startswith("left_") or link.endswith("_L"))
                    and "/Robot_" in robot
                ):
                    seat = int(robot.split("/Robot_", 1)[1].split("/", 1)[0])
                    impulse = sum(
                        np.linalg.norm(data[i].impulse)
                        for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)
                    )
                    left_environment_impulses[seat, link, obstacle.rsplit("/", 1)[-1]] += (
                        impulse * control_hz
                    )
                    if link == "left_hand_base_link" and impulse > 1e-6:
                        collider = body_path(h.collider0 if robot == a else h.collider1).split(
                            "/collisions/"
                        )[-1]
                        for i in range(
                            h.contact_data_offset, h.contact_data_offset + h.num_contact_data
                        ):
                            if np.linalg.norm(data[i].impulse) > 1e-6:
                                palm_contacts.append(
                                    [
                                        step,
                                        seat,
                                        obstacle.rsplit("/", 1)[-1],
                                        collider,
                                        list(map(float, data[i].position)),
                                        float(np.linalg.norm(data[i].impulse) * control_hz),
                                    ]
                                )
                if (
                    args.waiting_right
                    and "/Robot_" in robot
                    and (link.startswith("right_") or link.endswith("_R"))
                    and obstacle.startswith(("/World/MahjongTable/", "/World/MahjongTiles/"))
                ):
                    seat = int(robot.split("/Robot_", 1)[1].split("/", 1)[0])
                    if waiting[seat, step]:
                        impulse = sum(
                            np.linalg.norm(data[i].impulse)
                            for i in range(
                                h.contact_data_offset, h.contact_data_offset + h.num_contact_data
                            )
                        )
                        if impulse * control_hz > 0.001:
                            idle_contacts.append([step,seat,link,obstacle.rsplit("/",1)[-1],float(impulse*control_hz)])
            if args.pilot and ("/Robot_" in a or "/Robot_" in b) and h.num_contact_data:
                j = sum(
                    np.linalg.norm(data[ix].impulse)
                    for ix in range(
                        h.contact_data_offset,
                        h.contact_data_offset + h.num_contact_data,
                    )
                )
                obstacle_impulses[a, b] += j * control_hz
            if "/Robot_" in a and "/Robot_" in b:
                owner_a = a.split("/Robot_", 1)[1].split("/", 1)[0]
                owner_b = b.split("/Robot_", 1)[1].split("/", 1)[0]
                if owner_a != owner_b and h.num_contact_data:
                    pair = tuple(sorted((a, b)))
                    body_pair_impulses[pair] += sum(
                        np.linalg.norm(data[i].impulse)
                        for i in range(
                            h.contact_data_offset,
                            h.contact_data_offset + h.num_contact_data,
                        )
                    )
            if b in target_paths:
                a, b = b, a
            if a in target_paths and "/Robot_" in b and h.num_contact_data:
                impulse = sum(
                    np.linalg.norm(data[i].impulse)
                    for i in range(
                        h.contact_data_offset,
                        h.contact_data_offset + h.num_contact_data,
                    )
                )
                impulses[a, b] += impulse
                if b.endswith("_thumb_DIP_Link"):
                    k = int(b.split("/Robot_", 1)[1].split("/", 1)[0])
                    for i in range(
                        h.contact_data_offset,
                        h.contact_data_offset + h.num_contact_data,
                    ):
                        j = float(np.linalg.norm(data[i].impulse))
                        if j > 1e-9:
                            collider = body_path(
                                h.collider0 if b == body_path(h.actor0) else h.collider1
                            )
                            raw_thumb_points[k, a].append(
                                (list(data[i].position), j, collider)
                            )

    contact_subscription = (
        get_physx_simulation_interface().subscribe_contact_report_events(
            measure_contacts
        )
    )
    body_history, tile_history = [], []
    untouched_ids = [
        path_to_view_idx[t["path"]] for t in all_tiles if t["path"] not in target_paths
    ]
    untouched_start = torch.as_tensor(
        init_transforms[untouched_ids], device=args.device
    )
    peak_displacement = torch.zeros(len(untouched_ids), device=args.device)
    peak_rotation = torch.zeros_like(peak_displacement)
    palm_ids = [
        robot.body_names.index(hands[k][3] + "_hand_base_link")
        for k, robot in enumerate(robots)
    ]
    w, h = args.width, args.height
    if not args.physics_only:
        import omni.replicator.core as rep

        cam_main = _create_camera(
            stage,
            "/World/CamOverview",
            eye=(1.82, -1.88, 2.48),
            target=(0.0, 0.0, 0.94),
            focal_length=31.0,
            width=w,
            height=h,
        )
        # Look back at the south hand from the centre side of the table.
        cam_close = _create_camera(
            stage,
            "/World/CamCloseDraw",
            eye=(0.52, 0.04, 1.20),
            target=(0.16, -0.28, 0.923),
            focal_length=40.0,
            width=w,
            height=h,
        )

        prod_main = rep.create.render_product(str(cam_main.GetPath()), (w, h))
        rgb_main = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_main.attach([prod_main])

        prod_close = rep.create.render_product(str(cam_close.GetPath()), (w, h))
        rgb_close = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_close.attach([prod_close])

        for _ in range(16):
            sim.render()

        for tag, ann in (("init_overview", rgb_main), ("init_close", rgb_close)):
            Image.fromarray(np.asarray(ann.get_data())[..., :3].copy()).save(
                frames_dir / f"{tag}.jpg", quality=92
            )
    print(
        f"[Run] Simulating {total_steps} steps ({total_steps / control_hz:.1f}s) "
        f"phase_shots={args.phase_shots}...",
        flush=True,
    )

    # Map Robot 0's phase steps for closed-loop visual inspection contact sheets
    phase_capture_steps = {}  # step -> (round_idx, phase_name, tile_path)
    for k, r, st, en, tile_info, _ in turn_events:
        if k == 0:
            for pname, rel_step in turn_diags[k, r]["phases"].items():
                phase_capture_steps[st + rel_step] = (r, pname, tile_info["path"])
    phase_images = {
        r: [] for r in range(rounds)
    }  # list of (phase_name, img_rgb, tile_xyz)

    turn0_start, turn0_end = turn_events[0][2], turn_events[0][3]
    slomo_start_step = turn0_start + int(round(0.20 * control_hz))
    slomo_end_step = min(
        turn0_end - int(round(0.20 * control_hz)),
        slomo_start_step + int(round(2.45 * control_hz)),
    )

    main_stride = max(1, control_hz // args.fps)
    main_frames = []
    slomo_frames = []
    substep_counter = 0

    starts = {st: (k, r, en, info) for k, r, st, en, info, _ in turn_events}

    def lookup_pose(path):
        return tile_rb_view.get_transforms()[path_to_view_idx[path]].cpu().numpy()

    if task is not None:
        tile_path = turn_events[0][4]["path"]
        task.begin(out_dir, tile_path, control_hz, kin_r, idx_r, lo56, hi56, lookup_pose)
    if four_draw and args.relaxed_left:
        from mahjong_four_seat import plan_left_gestures
        left_arm_plan, left_follow, gesture_seed = plan_left_gestures(
            turn_events, turn_diags, q_l_ready[:7], total_steps, control_hz, args.left_gestures, args.left_gesture_seed,
        )
        if args.waiting_right:
            from mahjong_four_seat import plan_waiting_right

            waiting_plan, waiting, idle_events = plan_waiting_right(
                turn_events,
                total_steps,
                control_hz,
                q_r_ready,
                kin_r.names,
                kin_r.limits,
                gesture_seed,
            )
            for seat in range(4):
                traj[seat][np.ix_(waiting[seat], idx_r)] = waiting_plan[seat, waiting[seat]]
        # Extend the fingers as the palm comes down onto the rail.
        for seat, turn, start, _, _, _ in turn_events:
            diag = turn_diags[seat, turn]
            if diag["left_gesture"] != "rim":
                continue
            _, hi = diag["left_gesture_hold_frames"]
            ticks = np.arange(start, min(diag["left_gesture_end_frame"], total_steps))
            weight = np.minimum(
                np.clip((ticks - start - 0.8 * control_hz) / (1.4 * control_hz), 0.0, 1.0),
                np.clip((hi + 2.8 * control_hz - ticks) / (1.5 * control_hz), 0.0, 1.0),
            )
            weight = weight**3 * (10.0 + weight * (-15.0 + 6.0 * weight))
            for j, name in enumerate(kin_l.names[7:], 7):
                if "thumb" in name:
                    target = 0.10 if "CMR" not in name else -0.20
                elif "MPR" in name:
                    target = q_l_ready[j]
                else:
                    target = 0.055
                traj[seat,ticks,idx_l[j]] = q_l_ready[j] + weight*(target-q_l_ready[j])
        if args.waiting_right:
            from mahjong_four_seat import resting_motion

            t = np.arange(total_steps) / control_hz
            for seat in range(len(robots)):
                # Ease the idle signal out as the hand leaves its rest pose for a rail or rack gesture.
                distance = np.linalg.norm(left_arm_plan[seat] - q_l_ready[:7], axis=1)
                blend = np.clip(1 - distance / .32, 0, 1)
                blend = blend**3 * (10 + blend * (-15 + 6 * blend))
                # Keep full idle motion while waiting, and a quarter-strength
                # human-IK micro-motion during a draw so the opposite arm never freezes.
                blend *= np.where(waiting[seat], 1.0, 0.25)
                motion = 1.0 * resting_motion(t, gesture_seed, seat, "left", kin_l.names)
                left_arm_plan[seat, :, :4] += blend[:, None] * motion[:, :4]
                fingers = idx_l[7:]
                resting_fingers = traj[seat][:, fingers] + blend[:, None] * motion[:, 7:]
                traj[seat][:, fingers] = np.clip(resting_fingers, lo56[fingers], hi56[fingers])
        wrist_body = robots[0].body_names.index("right_hand_base_link")
        right_home = np.stack([art.data.body_pos_w[0, wrist_body].cpu().numpy() for art in robots])
        if args.waiting_right:
            right_home = np.stack([hand[0].fk(q_r_ready)[0] for hand in hands])
        # Seat axes are right and forward. Let the shoulder and elbow carry the hand together.
        # Penalize height and orientation changes so fingertips follow the palm.
        seat_xy = np.stack([four_draw.hand_frame(k).as_matrix()[:2, :2] for k in range(len(robots))])
        arm_jacobian = kin_l.fk(q_l_ready)[2][:, :4]
        swing_jacobian = np.vstack([
            arm_jacobian[:2], 0.25 * arm_jacobian[2], 0.18 * arm_jacobian[3:], 0.018 * np.eye(4)
        ])
        arm_per_metre = np.linalg.pinv(swing_jacobian)[:, :2] @ seat_xy[0]
        left_offset = np.zeros((len(robots), 2))
        settle_rate = -np.expm1(-1.0 / (0.38 * control_hz))
    active_turn = None
    turn_outcomes = {}
    for step in range(total_steps):
        if four_draw and step in starts:
            k, r, en, info = starts[step]
            trial = seat_trials[k, r]
            path = info["path"]
            exposed = info["layer"] == 1
            if not exposed:
                top = wall_tiles[info["side"]][info["stack"]][1]["path"]
                above = lookup_pose(top)[:3] - lookup_pose(path)[:3]
                exposed = above[2] < 0.008 or np.linalg.norm(above[:2]) > TILE_L
            if exposed:
                trial.begin(
                    out_dir / f"round{r + 1}_seat{k}",
                    path,
                    control_hz,
                    hands[k][0],
                    idx_r,
                    lo56,
                    hi56,
                    lookup_pose,
                )
                active_turn = (trial, k, path)
            else:
                turn_outcomes[k, r] = "covered"
        if not four_draw and step in starts and (task is None or task.actor is None):
            k, r, en, info = starts[step]
            pose = (
                tile_rb_view.get_transforms()[path_to_view_idx[info["path"]]]
                .cpu()
                .numpy()
            )
            rot = Rotation.from_quat(pose[3:])
            yaw = math.atan2(rot.as_matrix()[1, 0], rot.as_matrix()[0, 0])
            yaw_diff = math.atan2(
                math.sin(yaw - info["yaw"]), math.cos(yaw - info["yaw"])
            )
            xy_shift = np.linalg.norm(pose[:2] - info["world_xyz"][:2])
            if xy_shift > 0.002 or abs(yaw_diff) > math.radians(3.0):
                kin, ready, joints, _ = hands[k]
                tile_local = np.r_[local_to_world_xy(-k, *pose[:2]), pose[2]]
                replanned, revised = plan_single_tile_draw(
                    kin,
                    ready,
                    tile_local,
                    rack_slots[k, r],
                    tile_yaw=yaw - k * math.pi / 2,
                    stand_upright=args.stand_upright,
                    control_hz=control_hz,
                )
                # Preserve the wall schedule; match phase boundaries when the wrist turn takes longer.
                phases = turn_diags[k, r]["phases"]
                old_t = [0, *phases.values(), en - step - 1]
                new_t = [0, *revised["phases"].values(), len(replanned) - 1]
                t = np.interp(np.arange(en - step), old_t, new_t)
                commands = np.asarray(replanned)
                resampled = np.stack(
                    [np.interp(t, np.arange(len(commands)), col) for col in commands.T],
                    axis=1,
                )
                traj[k, step:en][:, joints] = resampled
                turn_seqs[k, r] = resampled
                turn_diags[k, r].update(
                    goal_tile_quat_xyzw=revised["goal_tile_quat_xyzw"],
                    observed_target_shift_mm=round(float(xy_shift) * 1000, 2),
                    observed_target_yaw_deg=round(math.degrees(yaw_diff), 2),
                )
                print(
                    f"[Target] seat={k} round={r} shift={xy_shift * 1000:.1f} mm yaw={math.degrees(yaw_diff):.1f} deg",
                    flush=True,
                )
        impulses.clear()
        pad_points.clear()
        body_pair_impulses.clear()
        obstacle_impulses.clear()
        left_environment_impulses.clear()
        if task is not None and turn0_start <= step < turn0_end:
            state = robots[0].data.joint_pos[0].cpu().numpy()[to_named]
            pose = lookup_pose(tile_path)
            traj[0, step] = task.command(state, pose, traj[0, step])
        if four_draw and args.relaxed_left:
            for k, art in enumerate(robots):
                wrist = art.data.body_pos_w[0, wrist_body].cpu().numpy()
                lateral, forward = seat_xy[k].T @ (wrist - right_home[k])[:2]
                desired = np.array([0.10 * lateral + 0.03 * forward, 0.112 * forward])
                if args.waiting_right and waiting[k,step]:
                    desired[:] = 0.0
                desired *= 0.044 / max(0.044, np.linalg.norm(desired))
                left_offset[k] += settle_rate * (desired - left_offset[k])
                left_arm = left_arm_plan[k, step].copy()
                left_arm[:4] += left_follow[k, step] * (arm_per_metre @ left_offset[k])
                traj[k, step, idx_l[:7]] = left_arm
        if active_turn is not None:
            trial, seat, path = active_turn
            state = robots[seat].data.joint_pos[0].cpu().numpy()[to_named]
            traj[seat, step] = trial.command(state, lookup_pose(path), traj[seat, step])
        for k, art in enumerate(robots):
            tgt = torch.as_tensor(traj[k, step, to_art], device=args.device)[None]
            art.set_joint_position_target(tgt)

        in_slomo = (not args.phase_shots) and (
            slomo_start_step <= step < slomo_end_step
        )
        is_phase_step = step in phase_capture_steps
        for sub in range(decimation):
            raw_thumb_points.clear()
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(physics_dt)
            for (player, path), samples in raw_thumb_points.items():
                art = robots[player]
                bone = thumb_ids[player]
                origin = art.data.body_pos_w[0, bone].cpu().numpy()
                quat = art.data.body_quat_w[0, bone].cpu().numpy()[[1, 2, 3, 0]]
                local = (
                    Rotation.from_quat(quat)
                    .inv()
                    .apply(np.asarray([p for p, _, _ in samples]) - origin)
                )
                for p, (_, impulse, collider) in zip(local, samples):
                    distance = np.linalg.norm(palmar_surface[player] - p, axis=1).min()
                    on_pad = bool(
                        "_thumb_DIP_rubber_link" in collider
                        and distance <= 0.0035
                        and 0.013 <= abs(p[1]) <= 0.028
                        and p[0] > 0.001
                    )
                    pad_points[player, path].append(
                        [
                            *p.round(6).tolist(),
                            round(impulse * control_hz, 6),
                            on_pad,
                            collider,
                        ]
                    )
            substep_counter += 1

            need_main = (
                (not args.phase_shots)
                and (sub == decimation - 1)
                and (step % main_stride == 0)
            )
            need_slomo = in_slomo and (substep_counter % 4 == 0)
            need_phase = (sub == decimation - 1) and is_phase_step
            if not args.physics_only and (need_main or need_slomo or need_phase):
                sim.render()
                if need_main:
                    main_frames.append(np.asarray(rgb_main.get_data())[..., :3].copy())
                if need_slomo:
                    slomo_frames.append(
                        np.asarray(rgb_close.get_data())[..., :3].copy()
                    )
                if need_phase:
                    r_idx, pname, tpath = phase_capture_steps[step]
                    vi = path_to_view_idx[tpath]
                    tpos = tile_rb_view.get_transforms()[vi, :3].cpu().numpy().tolist()
                    fr = np.asarray(rgb_close.get_data())[..., :3].copy()
                    label = f"R{r_idx} {pname} z={tpos[2]:.3f}"
                    phase_images[r_idx].append(
                        (pname, _add_badge(fr, label, args.font), tpos)
                    )
                    print(
                        f"[Phase] {label} pos=({tpos[0]:+.3f},{tpos[1]:+.3f},{tpos[2]:.3f})",
                        flush=True,
                    )

        if body_pair_impulses:
            forces_N = {
                pair: impulse * control_hz
                for pair, impulse in body_pair_impulses.items()
            }
            inter_robot_peak_N = max(inter_robot_peak_N, max(forces_N.values()))
            interacting = {pair for pair, force in forces_N.items() if force > 0.02}
            inter_robot_pairs.update(interacting)
            inter_robot_contact_steps += bool(interacting)
        poses = tile_rb_view.get_transforms()
        untouched = poses[untouched_ids]
        peak_displacement = torch.maximum(
            peak_displacement, (untouched[:, :3] - untouched_start[:, :3]).norm(dim=1)
        )
        cosine = (
            (untouched[:, 3:] * untouched_start[:, 3:]).sum(dim=1).abs().clamp(0, 1)
        )
        peak_rotation = torch.maximum(peak_rotation, 2 * torch.acos(cosine))
        if args.relaxed_left:
            left_contact_trace.extend([step, seat, link, obj, round(float(force), 4)]
                                      for (seat, link, obj), force in left_environment_impulses.items() if force > .001)
        if args.physics_only:
            body_history.append(
                np.stack(
                    [
                        torch.cat(
                            [
                                a.data.body_pos_w[0],
                                a.data.body_quat_w[0, :, [1, 2, 3, 0]],
                            ],
                            dim=-1,
                        )
                        .cpu()
                        .numpy()
                        for a in robots
                    ]
                )
            )
            tile_history.append(poses.cpu().numpy().copy())
        for k, r, st, en, info, _ in turn_events:
            if st <= step < en:
                art = robots[k]
                kin, ready, joint_ids, side = hands[k]
                palm_id = palm_ids[k]
                xyz = poses[path_to_view_idx[info["path"]], :3].cpu().numpy()
                palm = art.data.body_pos_w[0, palm_id].cpu().numpy()
                quat = art.data.body_quat_w[0, palm_id].cpu().numpy()
                relative = (
                    Rotation.from_quat(quat[[1, 2, 3, 0]]).inv().apply(xyz - palm)
                )
                links = {
                    path.rsplit("/", 1)[-1]: value * control_hz
                    for (tile, path), value in impulses.items()
                    if tile == info["path"] and f"/Robot_{k}/" in path
                }
                forces = [
                    sum(
                        force
                        for link, force in links.items()
                        if link.startswith(f"{side}_{finger}_")
                    )
                    for finger in digits
                ]
                if active_turn is not None:
                    trial.actor.forces = np.asarray(forces)
                    if step + 1 == en:
                        outcome = trial.actor.result()
                        turn_outcomes[k, r] = outcome
                        trial.finish(dict(seat=k, round=r, controller_result=outcome))
                        active_turn = None
                if args.cartesian_draw:
                    task.actor.forces = np.asarray(forces)
                traces[k, r].append(
                    dict(
                        step=step - st,
                        xyz=xyz.tolist(),
                        in_palm=relative.tolist(),
                        forces=forces,
                        contacts_N=links,
                        thumb_DIP_contacts=pad_points.get((k, info["path"]), []),
                    )
                )
                phases = turn_diags[k, r]["phases"]
                if (
                    args.stand_upright
                    and not four_draw and (task is None or task.actor is None)
                    and step - st == phases["06_above_place"]
                    and xyz[2] > TABLE_TOP_Z + 0.060
                    and forces[0] > 0.015
                    and max(forces[1:]) > 0.015
                ):
                    # Each seat has the same morphology in a rotated world frame.
                    seat_rot = Rotation.from_euler("z", -90 * k, degrees=True)
                    actual = poses[path_to_view_idx[info["path"]]].cpu().numpy()
                    tile_local = np.r_[
                        seat_rot.apply(xyz),
                        (seat_rot * Rotation.from_quat(actual[3:])).as_quat(),
                    ]
                    above = traj[k, step, joint_ids].astype(float)
                    release = turn_seqs[k, r][phases["08_retreat"]]
                    tail = plan_release_from_measurement(
                        kin,
                        above,
                        release,
                        ready,
                        seat_rot.apply(palm),
                        (seat_rot * Rotation.from_quat(quat[[1, 2, 3, 0]])).as_matrix(),
                        tile_local,
                        rack_slots[k, r],
                        control_hz,
                        turn_diags[k, r]["goal_tile_quat_xyzw"],
                    )
                    traj[k, step + 1 : en][:, joint_ids] = np.asarray(
                        tail, dtype=np.float32
                    )
                if step - st == phases["05_pullback"]:
                    window = traces[k, r][phases["04_lift"] :]
                    load = sum(v["forces"][0] for v in window)
                    belly = sum(
                        s[3] for v in window for s in v["thumb_DIP_contacts"] if s[4]
                    )
                    print(
                        f"[Pad] seat={k} round={r} pad-load={belly / max(load, 1e-10):.3f}",
                        flush=True,
                    )
                if step - st in turn_diags[k, r]["phases"].values():
                    if args.pilot:
                        contacts = [
                            (
                                a.rsplit("/", 1)[-1],
                                b.rsplit("/", 1)[-1],
                                round(float(force), 2),
                            )
                            for (a, b), force in obstacle_impulses.items()
                            if force > 0.1
                            and any(f"/Robot_{k}/" in item for item in (a, b))
                        ]
                        print(
                            f"[Obstacles] seat={k} frame={step - st} pairs={sorted(contacts, key=lambda item: -item[2])[:8]}",
                            flush=True,
                        )
                    print(
                        f"[Measured] seat={k} round={r} frame={step - st} tile={xyz.round(4)} forces={np.round(forces, 2)}",
                        flush=True,
                    )
        if not args.physics_only and (
            step == total_steps - 1
            or (
                (not args.phase_shots)
                and step in (total_steps // 3, (2 * total_steps) // 3)
            )
        ):
            sim.render()
            Image.fromarray(np.asarray(rgb_main.get_data())[..., :3].copy()).save(
                frames_dir / f"step{step:04d}_overview.jpg", quality=92
            )
            Image.fromarray(np.asarray(rgb_close.get_data())[..., :3].copy()).save(
                frames_dir / f"step{step:04d}_close.jpg", quality=92
            )
            print(
                f"[Progress] step {step + 1}/{total_steps} ({step / control_hz:.1f}s/{total_steps / control_hz:.1f}s) | "
                f"main={len(main_frames)} slomo={len(slomo_frames)} | elapsed={time.time() - t0_wall:.1f}s",
                flush=True,
            )

    del contact_subscription
    if args.physics_only:
        np.savez_compressed(
            out_dir / "replay.npz",
            bodies=body_history,
            tiles=tile_history,
            body_names=robots[0].body_names,
            tile_paths=tile_view_paths,
            events=[[k, r, st, en] for k, r, st, en, _, _ in turn_events],
            hz=control_hz,
        )
    # Save 2x4 phase contact sheets for fast closed-loop visual inspection!
    for r_idx, items in phase_images.items():
        if not items:
            continue
        cols = 4
        rows_n = math.ceil(len(items) / cols)
        tw, th = 427, 240
        sheet = Image.new("RGB", (cols * tw, rows_n * th), (24, 26, 30))
        for idx_p, (_, fr_rgb, _) in enumerate(items):
            tile_im = Image.fromarray(fr_rgb).resize((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(tile_im, ((idx_p % cols) * tw, (idx_p // cols) * th))
        sheet.save(frames_dir / f"phase_sheet_r{r_idx}.jpg", quality=92)

    # Use final settled positions for placement and the airborne trace for grip.
    final_transforms = (
        tile_rb_view.get_transforms().cpu().numpy()
    )  # (N, 7): x, y, z, qx, qy, qz, qw
    drawn_paths = {ev[4]["path"] for ev in turn_events}

    draw_results = []
    measured_lifts = []
    success_count = 0
    upright_count = 0
    for k, r, st, en, tile_info, tgt_world_xy in turn_events:
        vi = path_to_view_idx[tile_info["path"]]
        pos = final_transforms[vi, :3]
        quat_xyzw = final_transforms[vi, 3:7]
        rot_m = Rotation.from_quat(quat_xyzw).as_matrix()
        # Long axis vertical and decorated (-Z) face towards the player.
        upright_cos = abs(float(rot_m[2, 1]))
        towards_rack = local_to_world_xy(k, 0.0, -1.0)
        toward_player = local_to_world_xy(k, 0.0, -ROBOT_DIST) - pos[:2]
        if args.cartesian_draw:
            towards_rack = seat_rotation.apply([0.,-1.,0.])[:2]
            toward_player = ROBOT_DIST*towards_rack-pos[:2]
        if four_draw:
            towards_rack = four_draw.hand_frame(k).apply([0.0, -1.0, 0.0])[:2]
            toward_player = four_draw.base(k)[:2] - pos[:2]
        toward_player /= np.linalg.norm(toward_player)
        face_cos = float(-rot_m[:2, 2] @ toward_player)
        rack_cos = float(-rot_m[:2, 2] @ towards_rack)
        err_xy = float(np.linalg.norm(pos[:2] - tgt_world_xy))
        moved = float(np.linalg.norm(pos[:2] - init_transforms[vi, :2]))
        phases = turn_diags[k, r]["phases"]
        held = traces[k, r][phases["04_lift"] : phases["05_pullback"] + 1]
        rel = np.asarray([row["in_palm"] for row in held])
        forces = np.asarray([row["forces"] for row in held])
        opposed = (forces[:, 0] > 0.015) & (forces[:, 1:].max(axis=1) > 0.015)
        lift = min(row["xyz"][2] for row in held) - init_transforms[vi, 2]
        slip = np.linalg.norm(rel - rel[0], axis=1).max()
        carry = np.linalg.norm(np.subtract(held[-1]["xyz"][:2], held[0]["xyz"][:2]))
        picked = bool(
            lift > 0.04 and slip < 0.012 and opposed.mean() >= 0.7 and carry > 0.05
        )
        sustained = 0
        first_lift = None
        for row in traces[k, r]:
            force = row["forces"]
            supported = (
                row["xyz"][2] > init_transforms[vi, 2] + 0.040
                and force[0] > 0.015
                and max(force[1:]) > 0.015
            )
            sustained = sustained + 1 if supported else 0
            if sustained == 3:
                first_lift = st + row["step"] - 2
                measured_lifts.append((first_lift, tile_info["path"]))
                break
        ok = bool(picked and err_xy < 0.045 and pos[2] >= TABLE_TOP_Z + 0.008)
        is_up = ok and (upright_cos > 0.94) and min(face_cos, rack_cos) > 0.94
        if ok:
            success_count += 1
        if is_up:
            upright_count += 1
        thumb_load = sum(row["forces"][0] for row in held)
        pad_load = sum(
            sample[3]
            for row in held
            for sample in row["thumb_DIP_contacts"]
            if sample[4]
        )
        pad_fraction = pad_load / max(thumb_load, 1e-10)
        draw_results.append(
            dict(
                robot=k,
                round=r,
                tile=tile_info["path"].split("/")[-1],
                grasped=picked,
                thumb_pad_load_fraction=round(float(pad_fraction), 3),
                first_sustained_lift_frame=first_lift,
                held_min_lift_mm=round(float(lift) * 1000, 1),
                held_max_slip_mm=round(float(slip) * 1000, 1),
                carry_mm=round(float(carry) * 1000, 1),
                opposed_contact_fraction=round(float(opposed.mean()), 3),
                moved_m=round(moved, 4),
                slot_err_m=round(err_xy, 4),
                final_z_m=round(float(pos[2]), 4),
                upright_cos=round(upright_cos, 3),
                face_towards_seat_cos=round(face_cos, 4),
                face_rack_normal_cos=round(rack_cos, 4),
                upright=is_up,
                success=ok,
            )
        )

    # Check untouched wall tiles: how many moved > 1.0 cm?
    untouched_disps = []
    for info in all_tiles:
        if info["path"] in drawn_paths:
            continue
        vi = path_to_view_idx[info["path"]]
        d = float(np.linalg.norm(final_transforms[vi, :3] - init_transforms[vi, :3]))
        untouched_disps.append(d)
    disturbed_wall_tiles = sum(1 for d in untouched_disps if d > 0.010)
    max_wall_disp_mm = (
        round(max(untouched_disps) * 1000.0, 2) if untouched_disps else 0.0
    )

    video_path = out_dir / "revotron_mahjong_draw_demo.mp4"
    if not args.phase_shots and main_frames:
        with imageio.get_writer(
            video_path,
            fps=args.fps,
            codec="libx264",
            macro_block_size=1,
            ffmpeg_params=["-crf", "17", "-threads", "4", "-movflags", "+faststart"],
        ) as writer:
            for fr in main_frames:
                writer.append_data(fr)
            for fr in slomo_frames:
                writer.append_data(
                    _add_badge(fr, "摸牌立牌特写 · 0.4× 慢放", args.font)
                )

        overview_path = out_dir / "overview_only.mp4"
        with imageio.get_writer(
            overview_path,
            fps=args.fps,
            codec="libx264",
            macro_block_size=1,
            ffmpeg_params=["-crf", "18", "-threads", "4", "-movflags", "+faststart"],
        ) as writer:
            for fr in main_frames:
                writer.append_data(fr)

    (out_dir / "grasp_traces.json").write_text(
        json.dumps(
            [
                dict(
                    robot=k,
                    round=r,
                    tile=info["path"],
                    digits=digits,
                    frames=traces[k, r],
                )
                for k, r, _, _, info, _ in turn_events
            ]
        )
    )
    measured_order = [path for frame, path in sorted(measured_lifts)]
    report = dict(
        measured_draw_order=measured_order,
        measured_order_complete=measured_order
        == [info["path"] for _, _, _, _, info, _ in turn_events],
        physical_device=args.device,
        robot_count=len(robots),
        seat_angle_deg=args.seat_angle_deg,
        friction_static_dynamic={
            "fingers": FINGER_FRICTION,
            "tiles": (0.38, 0.32)
            if four_draw or (task is not None and task.compact)
            else TILE_FRICTION,
            "combine": "max",
        },
        contact_coordinate_frame="own thumb DIP link, metres",
        thumb_contact_sample_columns=[
            "x",
            "y",
            "z",
            "contact_impulse_magnitude_times_control_hz",
            "on_official_palmar_rubber_surface",
            "physx_collider",
        ],
        physical_pad_grasp_success=sum(
            row["grasped"] and row["thumb_pad_load_fraction"] >= 0.70
            for row in draw_results
        ),
        physical_pad_upright_success=sum(
            row["upright"] and row["thumb_pad_load_fraction"] >= 0.70
            for row in draw_results
        ),
        specified_draw_order=[info["path"] for _, _, _, _, info, _ in turn_events],
        inter_robot_contact_steps=inter_robot_contact_steps,
        inter_robot_peak_N=round(inter_robot_peak_N, 3),
        inter_robot_contact_pairs=sorted(inter_robot_pairs),
        reset_max_displacement_mm=round(settle_disp_mm, 2),
        physical_grasp_success=sum(row["grasped"] for row in draw_results),
        pilot=args.pilot,
        rounds=rounds,
        total_draws=len(turn_events),
        physical_draw_success=success_count,
        physical_upright_success=upright_count,
        disturbed_wall_tiles=disturbed_wall_tiles,
        untouched_tiles_over_10mm_during_motion=int((peak_displacement > 0.010).sum()),
        peak_untouched_displacement_mm=round(float(peak_displacement.max()) * 1000, 2)
        if peak_displacement.numel()
        else 0.0,
        peak_untouched_rotation_deg=round(math.degrees(float(peak_rotation.max())), 2)
        if peak_rotation.numel()
        else 0.0,
        max_untouched_wall_disp_mm=max_wall_disp_mm,
        stand_upright=args.stand_upright,
        fps=args.fps,
        resolution=[w, h],
        frames_main=len(main_frames),
        frames_slomo=len(slomo_frames),
        total_video_duration_s=round(
            (len(main_frames) + len(slomo_frames)) / args.fps, 2
        ),
        wall_time_s=round(time.time() - t0_wall, 2),
        plan_diagnostics=list(turn_diags.values()),
        draw_results=draw_results,
        video=str(video_path) if video_path.exists() else None,
    )
    if four_draw:
        report.update(
            command_source="cartesian_planner",
            relaxed_left=args.relaxed_left,
            waiting_right=args.waiting_right,
            waiting_right_actions=idle_events if args.waiting_right else [],
            left_gesture_seed=gesture_seed if args.relaxed_left else None,
            arm_ik="side_elbow" if args.side_elbow_ik else "reference",
            seat_lateral_offset_m=args.seat_lateral_offset,
            stacks_per_wall=args.stack_count,
            initial_tile_count=len(all_tiles),
            wall_pitch_m=WALL_PITCH,
            wall_angle_deg=args.wall_angle_deg,
            wall_end_xy=args.wall_end_xy,
            seat_outset_m=args.seat_outset,
            torso_yaw_deg=args.torso_yaw_deg,
            square_row=args.square_row,
        )
        for row in draw_results:
            row["controller_result"] = turn_outcomes[row["robot"], row["round"]]
    if task is not None:
        task.finish(report)
    (out_dir / "manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    if four_draw and args.relaxed_left:
        (out_dir / "left_environment_contacts.json").write_text(json.dumps(left_contact_trace))
        (out_dir / "palm_contacts.json").write_text(json.dumps(palm_contacts))
        (out_dir / "waiting_contacts.json").write_text(json.dumps(idle_contacts))
    if four_draw and args.physics_only:
        from verify_mahjong_four_seat import verify

        verification = verify(out_dir)
        (out_dir / "sequence_check.json").write_text(json.dumps(verification, indent=2) + "\n")
    print("[DONE]", json.dumps(report, indent=2, ensure_ascii=False), flush=True)

    if not args.physics_only:
        rgb_main.detach()
        rgb_close.detach()
        prod_main.destroy()
        prod_close.destroy()
    sim.clear_all_callbacks()
    sim.clear_instance()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Place tiles flat instead of standing upright",
    )
    parser.add_argument(
        "--phase-shots",
        action="store_true",
        help="Fast closed-loop mode: render only phase contact sheets",
    )
    parser.add_argument(
        "--physics-only", action="store_true", help="Run PhysX on CPU without rendering"
    )
    parser.add_argument(
        "--side-elbow-ik", action="store_true",
        help="Prefer an elbow position beside the shoulder during upper-wall draws",
    )
    parser.add_argument(
        "--relaxed-left", action=argparse.BooleanOptionalAction, default=None,
        help="Lower the left arm and gently follow horizontal right-hand motion (default for the square four-round side-elbow demo)",
    )
    parser.add_argument(
        "--left-gestures", choices=("mixed", "hang", "rim", "guard"),
        help="Shuffle the three left-hand gestures per seat, or choose one for every draw",
    )
    parser.add_argument(
        "--waiting-right",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Lower inactive right hands and add independent, intermittent fidgets",
    )
    parser.add_argument("--left-gesture-seed", type=int, help="Replay the same left-hand choices and right-hand fidget schedules")
    parser.add_argument("--turn-limit", type=int, choices=range(1, 25))
    parser.add_argument("--font", type=str, default=None)
    parser.add_argument("--seat-angle-deg", type=float, default=0., help="Rotate the single seat, wall layout and goal together about table Z")
    parser.add_argument(
        "--four-seat-draw",
        action="store_true",
        help="Face the table squarely and use the Cartesian skill to draw in turn from four compact walls",
    )
    parser.add_argument(
        "--torso-yaw-deg",
        type=float,
        default=None,
        help="Torso rotation from the inward table normal in degrees (four-seat default: 0)",
    )
    parser.add_argument(
        "--seat-outset",
        type=float,
        default=None,
        help="Seat and local wall outward offset in metres",
    )
    parser.add_argument(
        "--wall-angle-deg",
        type=float,
        default=None,
        help="Rotation of each compact wall about its open end in seat coordinates",
    )
    parser.add_argument("--wall-end-xy", type=float, nargs=2, default=None, help="Open stack centre in the torso reference frame (metres)")
    parser.add_argument("--cartesian-draw", action="store_true", help="Single-robot fingertip and wrist Cartesian planner")
    parser.add_argument("--upright-rl", type=Path, help="Residual PPO checkpoint for upright placement")
    parser.add_argument("--rl-sample-seed", type=int, help="Sample on-policy actions for training")
    parser.add_argument("--target-id", help="World rigid-body path for a single south-seat draw")
    parser.add_argument("--source-xy", type=float, nargs=2, help="Reset position of the requested tile in metres")
    parser.add_argument("--goal-xy", type=float, nargs=2)
    parser.add_argument("--row-end", type=int, help="Last present stack ID, independently selectable at reset")
    parser.add_argument("--stack-count", type=int, choices=range(1, 15), default=None)
    parser.add_argument("--compact-wall", action="store_true", help="Use the close-packed index-rub demo layout and its original tile material")
    parser.add_argument("--yaw-offset-deg", type=float, default=0.)
    parser.add_argument("--policy-checkpoint", type=Path)
    args = parser.parse_args()
    if args.relaxed_left and not args.four_seat_draw:
        parser.error("--relaxed-left requires --four-seat-draw")
    if args.side_elbow_ik and not args.four_seat_draw:
        parser.error("--side-elbow-ik requires --four-seat-draw")
    if args.rounds is None:
        args.rounds = 1 if args.pilot else 2
    if args.stack_count is None:
        args.stack_count = 8 if args.four_seat_draw else 4
        if args.four_seat_draw and args.rounds in (2, 3) and args.torso_yaw_deg in (None, 0.0):
            args.stack_count = 10
        elif args.four_seat_draw and args.rounds == 4 and args.torso_yaw_deg in (None, 0.0):
            args.stack_count = 12
    if args.upright_rl and not args.policy_checkpoint:
        parser.error("--upright-rl requires a base --policy-checkpoint")
    if args.policy_checkpoint and not args.target_id:
        parser.error("--policy-checkpoint requires --target-id")
    if args.seat_angle_deg and not args.cartesian_draw:
        parser.error("--seat-angle-deg requires --cartesian-draw")
    if args.cartesian_draw and (not args.target_id or args.policy_checkpoint or args.flat):
        parser.error("--cartesian-draw needs --target-id and an upright planner-only trial")
    if args.cartesian_draw:
        args.compact_wall = True
        if args.source_xy is None:
            args.source_xy = (.018, -.025)
        if args.goal_xy is None:
            args.goal_xy = (0., -.235 if args.target_id.endswith("L1") else -.280)
    if args.target_id:
        from mahjong_goal_policy import GoalTrial
        if args.source_xy is None:
            args.source_xy = (.065, .015) if args.compact_wall else (.046, .046)
        if args.cartesian_draw:
            from mahjong_cartesian_draw import CartesianTrial
            trial_class = CartesianTrial
        elif args.upright_rl:
            from mahjong_upright_rl import UprightTrial
            trial_class = UprightTrial
        else:
            trial_class = GoalTrial
        args.goal_trial = trial_class(args.target_id, args.source_xy, args.goal_xy, args.policy_checkpoint, args.row_end, args.yaw_offset_deg, args.compact_wall, args.stack_count)
        if args.upright_rl:
            args.goal_trial.setup_rl(args.policy_checkpoint, args.upright_rl, args.rl_sample_seed or 0, args.rl_sample_seed is not None)
        args.rounds = 1

    args.device = "cpu" if args.physics_only else f"cuda:{args.gpu}"
    args.stand_upright = not args.flat
    three_round_table = args.four_seat_draw and args.rounds == 3
    args.square_row = args.four_seat_draw and args.torso_yaw_deg in (None, 0.0)
    layout_angle = 0.0 if args.square_row else (-24.0 if three_round_table else -28.0)
    if args.wall_angle_deg is None:
        args.wall_angle_deg = layout_angle
    if args.torso_yaw_deg is None:
        args.torso_yaw_deg = layout_angle
    args.seat_lateral_offset = 0.0
    args.rack_depth = None
    args.extended_straight_wall = args.square_row and three_round_table and args.stack_count in (9, 10)
    args.long_four_round_wall = args.square_row and args.rounds == 4 and args.stack_count == 12 and args.wall_angle_deg == 0.0
    if args.long_four_round_wall:
        # The rightmost stack stays at the same tabletop position as in the
        # ten-stack layout. Smaller stack indices extend each player's left end.
        wall_end = (0.031, -0.018)
        outset = 0.157
        args.seat_lateral_offset = 0.085 - wall_end[0]
        args.rack_depth = -0.244
        args.extended_straight_wall = True
    elif args.extended_straight_wall:
        # Keep the neighbouring wall clear of the right forearm on the third reach.
        # Offsets are in metres along the table normal and along its edge.
        outset, args.seat_lateral_offset, args.rack_depth = {
            9: (0.1655, 0.0155, -0.245),
            10: (0.160, 0.060, -0.237),
        }[args.stack_count]
        wall_end = (0.025, -0.015)
    elif args.square_row:
        outset, wall_end = (0.15, (0.018, -0.025)) if args.rounds == 2 else (0.13, (0.049, -0.025))
    elif three_round_table:
        outset, wall_end = 0.09, (0.049, -0.025)
    else:
        outset, wall_end = 0.10, (0.025, -0.015)
    if args.seat_outset is None:
        args.seat_outset = outset
    if args.wall_end_xy is None:
        args.wall_end_xy = wall_end
    if args.relaxed_left is None:
        args.relaxed_left = (
            args.side_elbow_ik and args.long_four_round_wall
            and args.seat_outset == outset and tuple(args.wall_end_xy) == wall_end
        )
    calibrated_left = (args.relaxed_left and args.long_four_round_wall
                       and args.seat_outset == outset and tuple(args.wall_end_xy) == wall_end)
    if args.waiting_right is None:
        args.waiting_right = bool(calibrated_left)
    if args.waiting_right and not calibrated_left:
        parser.error("--waiting-right uses the calibrated four-round straight-wall setup")
    if args.left_gesture_seed is not None and args.left_gesture_seed < 0:
        parser.error("--left-gesture-seed must be nonnegative")
    if args.left_gestures is None:
        args.left_gestures = "mixed" if calibrated_left else "hang"
    if args.left_gestures != "hang" and not calibrated_left:
        parser.error("rim and guard poses use the relaxed four-round straight-wall setup")
    if not 1 <= args.rounds <= 6:
        parser.error("--rounds must be between 1 and 6")
    if args.four_seat_draw and (
        args.target_id
        or args.cartesian_draw
        or args.flat
        or args.rounds > 2 * args.stack_count
    ):
        parser.error("--four-seat-draw requires distinct exposed upright draws within the configured walls")
    if args.width is None:
        args.width = 854 if args.pilot else 1280
    if args.height is None:
        args.height = 480 if args.pilot else 720

    args.output.mkdir(parents=True, exist_ok=False)

    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=not args.physics_only,
        device=args.device,
        kit_args=(
            f"--/renderer/multiGpu/enabled=false --/renderer/activeGpu={args.gpu} "
            "--/plugins/carb.tasking.plugin/threadCount=8 --enable omni.usd.schema.omni_lens_distortion"
        ),
    ).app
    try:
        run_demo(args)
    except Exception:
        import traceback

        tb = traceback.format_exc()
        (args.output / "failure.txt").write_text(tb)
        try:
            print(tb, flush=True)
        finally:
            os._exit(1)
    os._exit(0)
