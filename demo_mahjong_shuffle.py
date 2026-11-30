"""Four RevoTron robots seated around a mahjong table shuffling 144 mahjong tiles.

Standalone multi-robot Isaac Sim / Isaac Lab demo reusing RevoBench's official
RevoTron MT articulation, exact 56D joint contract, and fixed global gains.
Generates an overview + 0.2x slow-motion close-up contact demo video.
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
FELT_HALF = 0.42        # 0.84 m x 0.84 m green felt playing area
RIM_WIDTH = 0.045       # 0.93 m x 0.93 m outer table dimension
RIM_HEIGHT = 0.025      # 2.5 cm raised wooden rim above felt
TABLE_THICKNESS = 0.045
ROBOT_DIST = 0.65       # Distance from table center (0, 0) to each robot base

TILE_L = 0.040          # 40 mm length (classic Chinese mahjong size)
TILE_W = 0.030          # 30 mm width
TILE_H = 0.020          # 20 mm thickness
TILE_MASS = 0.035       # 35 g per tile


def _chamfered_box_mesh(lx: float, ly: float, lz: float, bevel: float = 0.0018, z_offset: float = 0.0):
    """Build a crisp 24-vertex beveled prism (octagonal bevel in XY + top/bottom chamfer)."""
    hx, hy, hz = lx * 0.5, ly * 0.5, lz * 0.5
    b = min(bevel, hx * 0.35, hy * 0.35, hz * 0.35)
    # 4 z-layers: bottom face, lower rim, upper rim, top face
    zs = [z_offset - hz, z_offset - hz + b, z_offset + hz - b, z_offset + hz]
    # Inner (inset by b) and outer loops (4 corners each, CCW)
    ix, iy = hx - b, hy - b
    ox, oy = hx, hy
    inner = [(-ix, -iy), (ix, -iy), (ix, iy), (-ix, iy)]
    outer = [(-ox, -oy), (ox, -oy), (ox, oy), (-ox, oy)]
    verts = []
    # Layer 0 (bottom cap): 0..3
    for x, y in inner:
        verts.append((x, y, zs[0]))
    # Layer 1 (lower outer): 4..7
    for x, y in outer:
        verts.append((x, y, zs[1]))
    # Layer 2 (upper outer): 8..11
    for x, y in outer:
        verts.append((x, y, zs[2]))
    # Layer 3 (top cap): 12..15
    for x, y in inner:
        verts.append((x, y, zs[3]))

    faces = []
    # Bottom cap (normal -Z, CW when viewed from +Z)
    faces.append((0, 3, 2, 1))
    # Top cap (normal +Z, CCW)
    faces.append((12, 13, 14, 15))
    # Side strips between layers (0->1, 1->2, 2->3)
    for base in (0, 4, 8):
        for i in range(4):
            j = (i + 1) % 4
            faces.append((base + i, base + j, base + 4 + j, base + 4 + i))

    counts = [len(f) for f in faces]
    indices = [idx for f in faces for idx in f]
    return verts, counts, indices


def _define_pbr_material(stage, path: str, color, roughness: float, metallic: float = 0.0, clearcoat: float = 0.0):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if clearcoat > 0.0:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.15)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _bind_material(prim, mat):
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _bind_physics_material(stage, prim, mat_path: str, static_f: float, dynamic_f: float, restitution: float):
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
        px_mat.CreateFrictionCombineModeAttr("average")
        px_mat.CreateRestitutionCombineModeAttr("min")
    else:
        mat = UsdShade.Material(mat_prim)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat, UsdShade.Tokens.weakerThanDescendants, "physics"
    )


def _add_static_box(stage, path: str, center, size, visual_mat, physics_mat_args=None, collider=True):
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


def build_studio_and_mahjong_table(stage):
    """Author a bright studio floor, lighting, and square green-felt wooden mahjong table."""
    from pxr import Gf, UsdGeom, UsdLux

    UsdGeom.Xform.Define(stage, "/World/Materials")
    mat_floor = _define_pbr_material(stage, "/World/Materials/StudioFloor", (0.76, 0.77, 0.79), 0.90, 0.0)
    mat_felt = _define_pbr_material(stage, "/World/Materials/MahjongFelt", (0.058, 0.295, 0.155), 0.92, 0.0)
    mat_wood = _define_pbr_material(stage, "/World/Materials/MahjongWood", (0.20, 0.095, 0.042), 0.40, 0.02, 0.22)
    mat_wood_dark = _define_pbr_material(stage, "/World/Materials/MahjongWoodDark", (0.14, 0.065, 0.028), 0.48, 0.02)

    # Studio floor plane (huge clean studio backdrop floor)
    _add_static_box(
        stage,
        "/World/StudioFloor",
        center=(0.0, 0.0, -0.025),
        size=(24.0, 24.0, 0.05),
        visual_mat=mat_floor,
        collider=True,
    )

    UsdGeom.Xform.Define(stage, "/World/MahjongTable")
    felt_phys = ("/World/Materials/FeltPhysics", 0.34, 0.26, 0.05)
    rim_phys = ("/World/Materials/RimPhysics", 0.30, 0.22, 0.10)

    # Green felt tabletop slab: top at exact TABLE_TOP_Z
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

    # 4 raised wooden border rails around the green felt
    outer_half = FELT_HALF + RIM_WIDTH
    rail_h = TABLE_THICKNESS + RIM_HEIGHT
    rail_cz = TABLE_TOP_Z + RIM_HEIGHT - rail_h * 0.5
    # North (+Y) & South (-Y) rails span full outer width
    for tag, sy in (("NorthRim", FELT_HALF + RIM_WIDTH * 0.5), ("SouthRim", -(FELT_HALF + RIM_WIDTH * 0.5))):
        _add_static_box(
            stage,
            f"/World/MahjongTable/{tag}",
            center=(0.0, sy, rail_cz),
            size=(2.0 * outer_half, RIM_WIDTH, rail_h),
            visual_mat=mat_wood,
            physics_mat_args=rim_phys,
            collider=True,
        )
    # East (+X) & West (-X) rails span inner felt length
    for tag, sx in (("EastRim", FELT_HALF + RIM_WIDTH * 0.5), ("WestRim", -(FELT_HALF + RIM_WIDTH * 0.5))):
        _add_static_box(
            stage,
            f"/World/MahjongTable/{tag}",
            center=(sx, 0.0, rail_cz),
            size=(RIM_WIDTH, felt_size, rail_h),
            visual_mat=mat_wood,
            physics_mat_args=rim_phys,
            collider=True,
        )

    # Under-table wooden apron & 4 legs down to z = 0
    apron_h = 0.065
    apron_z = TABLE_TOP_Z - TABLE_THICKNESS - apron_h * 0.5
    _add_static_box(
        stage,
        "/World/MahjongTable/Apron",
        center=(0.0, 0.0, apron_z),
        size=(2.0 * outer_half - 0.04, 2.0 * outer_half - 0.04, apron_h),
        visual_mat=mat_wood_dark,
        collider=False,
    )
    leg_h = TABLE_TOP_Z - TABLE_THICKNESS
    leg_off = outer_half - 0.045
    for idx, (lx, ly) in enumerate(
        [(-leg_off, -leg_off), (leg_off, -leg_off), (leg_off, leg_off), (-leg_off, leg_off)]
    ):
        _add_static_box(
            stage,
            f"/World/MahjongTable/Leg_{idx}",
            center=(lx, ly, leg_h * 0.5),
            size=(0.056, 0.056, leg_h),
            visual_mat=mat_wood,
            collider=True,
        )

    # Studio lighting: balanced soft dome + sculptural key distant light + cool fill (no highlight clipping)
    dome = UsdLux.DomeLight.Define(stage, "/World/StudioDomeLight")
    dome.CreateIntensityAttr(620.0)
    dome.CreateColorAttr(Gf.Vec3f(0.95, 0.965, 0.99))

    key = UsdLux.DistantLight.Define(stage, "/World/StudioKeyLight")
    key.CreateIntensityAttr(1700.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.985, 0.96))
    key.CreateAngleAttr(3.0)
    key_xf = UsdGeom.Xformable(key)
    key_xf.AddRotateXYZOp().Set(Gf.Vec3f(46.0, -30.0, 28.0))

    fill = UsdLux.DistantLight.Define(stage, "/World/StudioFillLight")
    fill.CreateIntensityAttr(420.0)
    fill.CreateColorAttr(Gf.Vec3f(0.90, 0.95, 1.0))
    fill.CreateAngleAttr(10.0)
    fill_xf = UsdGeom.Xformable(fill)
    fill_xf.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 48.0, -30.0))


def spawn_mahjong_tiles(stage, num_tiles: int = 144, seed: int = 42):
    """Spawn `num_tiles` dynamic two-tone chamfered mahjong tiles on the table."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt

    rng = np.random.default_rng(seed)
    mat_green = _define_pbr_material(
        stage, "/World/Materials/TileGreen", (0.028, 0.235, 0.115), roughness=0.20, metallic=0.0, clearcoat=0.45
    )
    mat_ivory = _define_pbr_material(
        stage, "/World/Materials/TileIvory", (0.935, 0.910, 0.845), roughness=0.18, metallic=0.0, clearcoat=0.35
    )

    # Precompute chamfered two-tone geometry
    green_h = TILE_H * 0.38
    ivory_h = TILE_H * 0.64
    g_verts, g_counts, g_idx = _chamfered_box_mesh(
        TILE_L, TILE_W, green_h, bevel=0.0016, z_offset=TILE_H * 0.5 - green_h * 0.5
    )
    w_verts, w_counts, w_idx = _chamfered_box_mesh(
        TILE_L, TILE_W, ivory_h, bevel=0.0016, z_offset=-TILE_H * 0.5 + ivory_h * 0.5
    )
    g_pts = Vt.Vec3fArray([Gf.Vec3f(*v) for v in g_verts])
    w_pts = Vt.Vec3fArray([Gf.Vec3f(*v) for v in w_verts])
    g_fc = Vt.IntArray(g_counts)
    g_fi = Vt.IntArray(g_idx)
    w_fc = Vt.IntArray(w_counts)
    w_fi = Vt.IntArray(w_idx)

    # Generate organic densely-packed initial tile poses inside [-0.30, +0.30]^2
    # Layer 1: ~116 tiles on a jittered grid; Layer 2: remaining ~28 tiles gently stacked near center
    poses = []
    # 11 x 11 grid = 121 slots spaced by 0.053 m => span [-0.265, +0.265] m
    coords_l1 = []
    for ix in range(-5, 6):
        for iy in range(-5, 6):
            cx = ix * 0.053 + rng.uniform(-0.006, 0.006)
            cy = iy * 0.053 + rng.uniform(-0.006, 0.006)
            if abs(cx) > 0.24 and abs(cy) > 0.24 and rng.random() < 0.45:
                continue
            coords_l1.append((cx, cy))
    rng.shuffle(coords_l1)
    n_l1 = min(len(coords_l1), max(num_tiles - 28, int(num_tiles * 0.80)))
    for cx, cy in coords_l1[:n_l1]:
        yaw = rng.uniform(0.0, 2.0 * math.pi)
        flipped = rng.random() < 0.04
        poses.append((cx, cy, TABLE_TOP_Z + TILE_H * 0.5 + 0.003, yaw, flipped))

    # Layer 2: remaining tiles resting in the center pile
    rem = num_tiles - len(poses)
    coords_l2 = []
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            cx = ix * 0.056 + rng.uniform(-0.008, 0.008)
            cy = iy * 0.056 + rng.uniform(-0.008, 0.008)
            if math.hypot(cx, cy) < 0.23:
                coords_l2.append((cx, cy))
    rng.shuffle(coords_l2)
    for k in range(rem):
        cx, cy = coords_l2[k % len(coords_l2)]
        yaw = rng.uniform(0.0, 2.0 * math.pi)
        flipped = rng.random() < 0.08
        z = TABLE_TOP_Z + TILE_H * 1.65 + 0.004 * (k // max(len(coords_l2), 1))
        poses.append((cx, cy, z, yaw, flipped))

    UsdGeom.Xform.Define(stage, "/World/MahjongTiles")
    tile_phys = ("/World/Materials/TilePhysics", 0.28, 0.20, 0.05)

    from scipy.spatial.transform import Rotation

    tile_paths = []
    for i, (tx, ty, tz, yaw, flipped) in enumerate(poses):
        tpath = f"/World/MahjongTiles/Tile_{i:03d}"
        xf = UsdGeom.Xform.Define(stage, tpath)
        prim = xf.GetPrim()

        rot = Rotation.from_euler("zx", [yaw, math.pi if flipped else 0.0])
        qx, qy, qz, qw = rot.as_quat()
        xf.AddTranslateOp().Set(Gf.Vec3d(float(tx), float(ty), float(tz)))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(qw), float(qx), float(qy), float(qz)))

        # Rigid body & mass
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
        rb.CreateRigidBodyEnabledAttr(True)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(TILE_MASS)
        px_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        px_rb.CreateLinearDampingAttr(0.65)
        px_rb.CreateAngularDampingAttr(1.35)
        px_rb.CreateMaxDepenetrationVelocityAttr(2.5)
        px_rb.CreateSolverPositionIterationCountAttr(16)
        px_rb.CreateSolverVelocityIterationCountAttr(4)

        # Clean box collider (invisible)
        col = UsdGeom.Cube.Define(stage, f"{tpath}/Collider")
        col.CreateSizeAttr(1.0)
        col_xf = UsdGeom.Xformable(col)
        col_xf.AddScaleOp().Set(Gf.Vec3f(TILE_L, TILE_W, TILE_H))
        UsdGeom.Imageable(col).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        px_col = PhysxSchema.PhysxCollisionAPI.Apply(col.GetPrim())
        px_col.CreateContactOffsetAttr(0.002)
        px_col.CreateRestOffsetAttr(0.0)
        _bind_physics_material(stage, col.GetPrim(), *tile_phys)

        # Visual green back mesh
        gm = UsdGeom.Mesh.Define(stage, f"{tpath}/GreenBack")
        gm.CreatePointsAttr(g_pts)
        gm.CreateFaceVertexCountsAttr(g_fc)
        gm.CreateFaceVertexIndicesAttr(g_fi)
        gm.CreateSubdivisionSchemeAttr("none")
        _bind_material(gm.GetPrim(), mat_green)

        # Visual ivory body mesh
        wm = UsdGeom.Mesh.Define(stage, f"{tpath}/IvoryBody")
        wm.CreatePointsAttr(w_pts)
        wm.CreateFaceVertexCountsAttr(w_fc)
        wm.CreateFaceVertexIndicesAttr(w_fi)
        wm.CreateSubdivisionSchemeAttr("none")
        _bind_material(wm.GetPrim(), mat_ivory)

        tile_paths.append(tpath)

    return tile_paths


def palm_down_rotation(yaw_rad: float, pitch_down_rad: float = 0.22, roll_rad: float = 0.0) -> np.ndarray:
    """Build target palm rotation matrix for Revo3 MT hands (in Robot 0 frame facing +Y).

    Verified from URDF & HandKinematics:
      - Local +X = palm front normal (points down -Z, tilted slightly back when pitched down)
      - Local +Z = wrist-to-fingers axis (points forward +Y rotated by yaw_rad, tilted down by pitch_down_rad)
      - Local +Y = Z x X
    """
    from scipy.spatial.transform import Rotation

    cp, sp = math.cos(pitch_down_rad), math.sin(pitch_down_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    # Fingers direction (+Z_local): forward +Y rotated by yaw around Z, dipped down by pitch
    ez = np.array([sy * cp, cy * cp, -sp], dtype=float)
    # Palm front normal (+X_local): downward -Z, tilted slightly backward to stay orthogonal to ez
    ex = np.array([-sy * sp, -cy * sp, -cp], dtype=float)
    ey = np.cross(ez, ex)
    ey /= np.linalg.norm(ey)
    R = np.column_stack([ex, ey, ez])
    if abs(roll_rad) > 1e-6:
        R = R @ Rotation.from_euler("z", roll_rad).as_matrix()
    return R


def build_finger_pose(kin, side: str, curl: float = 0.0) -> np.ndarray:
    """Return natural arched-and-splayed mahjong-shuffling finger joint angles for `kin` (28-dim arm+hand)."""
    q = kin.qref.copy()
    # Slight natural arch so fingertips rake the tiles cleanly while palm stays elevated
    c = float(curl)  # -0.15 .. +0.15 modulation
    for j, name in enumerate(kin.names):
        if j < 7:
            continue
        if "_thumb_CMP_" in name:
            val = 0.55 + 0.12 * c
        elif "_thumb_CMR_" in name:
            val = 0.28 + 0.10 * c
        elif "_thumb_MCP_" in name:
            val = 0.30 + 0.12 * c
        elif "_thumb_PIP_" in name:
            val = 0.26 + 0.10 * c
        elif "_thumb_DIP_" in name:
            val = 0.18 + 0.08 * c
        elif "_MPR_" in name:
            # Gently fan the 4 fingers open like human hands shuffling tiles
            if side == "right":
                fan = {"index": 0.14, "middle": 0.04, "ring": -0.05, "little": -0.14}
            else:
                fan = {"index": -0.14, "middle": -0.04, "ring": 0.05, "little": 0.14}
            finger = name.split("_")[1]
            val = fan.get(finger, 0.0)
        elif "_MCP_" in name:
            val = 0.36 + 0.16 * c
        elif "_PIP_" in name:
            val = 0.42 + 0.18 * c
        elif "_DIP_" in name:
            val = 0.24 + 0.12 * c
        else:
            val = 0.0
        lo, hi = kin.limits[j]
        q[j] = float(np.clip(val, lo + 1e-4, hi - 1e-4))
    return q


def local_to_world_xy(robot_idx: int, xl: float, yl: float) -> np.ndarray:
    """Rotate local table coordinates of robot_idx (0=South,1=East,2=North,3=West) to world XY."""
    a = robot_idx * (math.pi * 0.5)
    ca, sa = math.cos(a), math.sin(a)
    return np.array([ca * xl - sa * yl, sa * xl + ca * yl], dtype=float)


def world_to_local_xy(robot_idx: int, xw: float, yw: float) -> np.ndarray:
    a = -robot_idx * (math.pi * 0.5)
    ca, sa = math.cos(a), math.sin(a)
    return np.array([ca * xw - sa * yw, sa * xw + ca * yw], dtype=float)


def generate_shuffling_trajectories(
    kin_l,
    kin_r,
    duration: float,
    control_hz: int = 60,
    ik_hz: int = 15,
    approach_s: float = 0.75,
):
    """Generate smooth, collision-free 60 Hz joint trajectories for all 4 robots.

    Returns:
      traj: ndarray of shape (4, num_steps, 56) in canonical JOINT_NAMES order
      diagnostics: dict with IK errors and inter-hand separation metrics
    """
    from scipy.interpolate import CubicSpline
    from revobench.core.contracts import JOINT_NAMES

    # 1. Calibrate exact fingertip drop below hand_base_link for our arched shuffle hand posture
    # Robot 0 sits at (0, -ROBOT_DIST, 0) facing +Y, so table center is (0, 0) in world coords!
    q_l_base = build_finger_pose(kin_l, "left", curl=0.0)
    q_r_base = build_finger_pose(kin_r, "right", curl=0.0)

    def calibrate_hand(kin, q_base, side: str):
        x_nom = -0.14 if side == "left" else 0.14
        y_nom = -0.19
        z_test = TABLE_TOP_Z + 0.115
        R_nom = palm_down_rotation(yaw_rad=0.12 if side == "left" else -0.12, pitch_down_rad=0.22)
        q_nom = kin.arm_pose(np.array([x_nom, y_nom, z_test]), R_nom, q_base, position_tolerance=0.015, orientation_tolerance=0.15)
        palm_p = kin.fk(q_nom, "palm")[0]
        tip_ps = {f: kin.fk(q_nom, f)[0] for f in ("thumb", "index", "middle", "ring", "little")}
        min_tip_z = min(p[2] for p in tip_ps.values())
        avg_tip_xy = np.mean([tip_ps[f][:2] for f in ("index", "middle", "ring")], axis=0)
        tip_drop = float(palm_p[2] - min_tip_z)
        tip_fwd = float(avg_tip_xy[1] - palm_p[1])
        return q_nom, tip_drop, tip_fwd, {f: p.tolist() for f, p in tip_ps.items()}

    q_l_nom, drop_l, fwd_l, tips_l = calibrate_hand(kin_l, q_l_base, "left")
    q_r_nom, drop_r, fwd_r, tips_r = calibrate_hand(kin_r, q_r_base, "right")
    print(f"[Calib] Left tip_drop={drop_l:.4f}m fwd={fwd_l:.4f}m | Right tip_drop={drop_r:.4f}m fwd={fwd_r:.4f}m", flush=True)

    # Target fingertip sweeping height: 5.5 mm above green felt -> slices cleanly through 19 mm tiles!
    z_tip_sweep = TABLE_TOP_Z + 0.0055
    z_wrist_l = z_tip_sweep + drop_l
    z_wrist_r = z_tip_sweep + drop_r
    z_hover_offset = 0.085  # Start 8.5 cm above tiles, smoothly lower into the pile

    # 2. Design organic, lively counter-rotating shuffling paths in local table coordinates
    # Recall: fingertips are `fwd` (~0.14m) in front of the wrist!
    # So we design trajectories in FINGERTIP CENTER coordinates (tx, ty) on the table, then shift back by `fwd` for wrist!
    # Table inner felt is [-0.39, +0.39]^2.
    # For each player, fingertip center sweeps organically in their sector while reaching into the center pile!
    n_ik = int(round(duration * ik_hz)) + 1
    t_ik = np.linspace(0.0, duration, n_ik)

    # Per-robot phase & slight tempo variation so all 4 players feel alive & human, not robotic clones
    # 90-degree phase stagger creates a natural pinwheel weave near the center!
    robot_configs = [
        dict(phase=0.00, freq=0.52, r_scale=1.00, drift_phase=0.3),
        dict(phase=1.57, freq=0.50, r_scale=0.98, drift_phase=1.7),
        dict(phase=3.14, freq=0.53, r_scale=1.02, drift_phase=3.1),
        dict(phase=4.71, freq=0.51, r_scale=0.99, drift_phase=4.5),
    ]

    # Raw fingertip-center targets: shape (4, 2, n_ik, 2) -> [robot, side(0=L,1=R), time, xy_world]
    tip_world = np.zeros((4, 2, n_ik, 2), dtype=float)
    for k, cfg in enumerate(robot_configs):
        w = 2.0 * math.pi * cfg["freq"]
        for i, t in enumerate(t_ik):
            # Smooth ramp of swirl motion after approach
            s = max(0.0, t - approach_s * 0.5)
            ramp = min(1.0, s / 0.8)
            ramp = ramp * ramp * (3.0 - 2.0 * ramp)

            # Slow organic center drift across the player's half of the table
            dx_drift = 0.032 * math.sin(0.65 * s + cfg["drift_phase"])
            dy_drift = 0.028 * math.cos(0.48 * s + cfg["drift_phase"] * 0.7)

            # Left hand: clockwise swirl around (-0.145, -0.185)
            ang_l = w * s + cfg["phase"]
            rx_l = 0.088 * cfg["r_scale"] * (1.0 + 0.14 * math.sin(0.7 * s + k))
            ry_l = 0.095 * cfg["r_scale"] * (1.0 + 0.14 * math.cos(0.55 * s + k))
            lx = -0.145 + dx_drift * 0.6 + ramp * rx_l * math.cos(ang_l)
            ly = -0.185 + dy_drift + ramp * ry_l * math.sin(ang_l)
            # Pinch x inward when reaching deep toward center so adjacent corners stay clean
            center_pinch_l = max(0.0, (ly + 0.16) / 0.16)
            lx = lx * (1.0 - 0.35 * center_pinch_l)

            # Right hand: counter-clockwise swirl around (+0.145, -0.185), offset in phase
            ang_r = -w * s + cfg["phase"] + 1.25
            rx_r = 0.088 * cfg["r_scale"] * (1.0 + 0.14 * math.cos(0.62 * s + k))
            ry_r = 0.095 * cfg["r_scale"] * (1.0 + 0.14 * math.sin(0.51 * s + k))
            rx = +0.145 + dx_drift * 0.6 + ramp * rx_r * math.cos(ang_r)
            ry = -0.185 - dy_drift * 0.7 + ramp * ry_r * math.sin(ang_r)
            center_pinch_r = max(0.0, (ry + 0.16) / 0.16)
            rx = rx * (1.0 - 0.35 * center_pinch_r)

            # Clamp strictly inside felt bounds with margin for tile width & hand breadth
            lx = float(np.clip(lx, -0.29, -0.055))
            ly = float(np.clip(ly, -0.31, -0.035))
            rx = float(np.clip(rx, 0.055, 0.29))
            ry = float(np.clip(ry, -0.31, -0.035))

            tip_world[k, 0, i] = local_to_world_xy(k, lx, ly)
            tip_world[k, 1, i] = local_to_world_xy(k, rx, ry)

    # 3. Pairwise repulsion pass across all 8 hands in world XY so hands NEVER collide!
    min_sep_target = 0.165  # 16.5 cm minimum center-to-center fingertip separation
    pts = tip_world.reshape(8, n_ik, 2)
    for _ in range(32):
        for i in range(n_ik):
            for a in range(8):
                for b in range(a + 1, 8):
                    d = pts[a, i] - pts[b, i]
                    dist = float(np.linalg.norm(d))
                    if dist < min_sep_target and dist > 1e-6:
                        push = 0.55 * (min_sep_target - dist) * (d / dist)
                        pts[a, i] += push
                        pts[b, i] -= push
            # Keep every hand safely inside the felt while repelling
            pts[:, i, 0] = np.clip(pts[:, i, 0], -0.32, 0.32)
            pts[:, i, 1] = np.clip(pts[:, i, 1], -0.32, 0.32)
    # Light temporal smoothing followed by a final separation polish
    for h in range(8):
        for dim in range(2):
            kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
            padded = np.pad(pts[h, :, dim], 2, mode="edge")
            pts[h, :, dim] = np.convolve(padded, kernel, mode="valid")
    for _ in range(12):
        for i in range(n_ik):
            for a in range(8):
                for b in range(a + 1, 8):
                    d = pts[a, i] - pts[b, i]
                    dist = float(np.linalg.norm(d))
                    if dist < min_sep_target * 0.92 and dist > 1e-6:
                        push = 0.52 * (min_sep_target * 0.92 - dist) * (d / dist)
                        pts[a, i] += push
                        pts[b, i] -= push
    tip_world = pts.reshape(4, 2, n_ik, 2)

    # Measure final minimum pairwise separation across all 8 hands
    min_pair_dist = 999.0
    for i in range(n_ik):
        p8 = tip_world[:, :, i, :].reshape(8, 2)
        for a in range(8):
            for b in range(a + 1, 8):
                min_pair_dist = min(min_pair_dist, float(np.linalg.norm(p8[a] - p8[b])))
    print(f"[Choreography] Min pairwise fingertip-center separation across all 8 hands: {min_pair_dist:.4f} m", flush=True)

    # 4. Solve warm-started bounded IK at 15 Hz for all 4 robots (using Robot 0's calibrated kinematics!)
    joint_index_l = [JOINT_NAMES.index(n) for n in kin_l.names]
    joint_index_r = [JOINT_NAMES.index(n) for n in kin_r.names]

    q_ik_all = np.zeros((4, n_ik, 56), dtype=float)
    max_pos_err = 0.0
    max_rot_err = 0.0

    for k in range(4):
        q_prev_l = q_l_nom.copy()
        q_prev_r = q_r_nom.copy()
        for i, t in enumerate(t_ik):
            # Smooth vertical approach during [0, approach_s]
            u = min(1.0, t / max(approach_s, 1e-3))
            u_s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))  # quintic smoothstep
            z_extra = (1.0 - u_s) * z_hover_offset
            # Tiny natural vertical bobbing (+0..4mm) during sweeping so fingers glide over double-stacked tiles
            bob_l = 0.004 * (0.5 + 0.5 * math.sin(2.0 * math.pi * 0.52 * t + k * 1.5)) * u_s
            bob_r = 0.004 * (0.5 + 0.5 * math.cos(2.0 * math.pi * 0.50 * t + k * 1.5)) * u_s

            # Convert world fingertip target back to robot k's local frame (same frame as Robot 0!)
            tl = world_to_local_xy(k, tip_world[k, 0, i, 0], tip_world[k, 0, i, 1])
            tr = world_to_local_xy(k, tip_world[k, 1, i, 0], tip_world[k, 1, i, 1])

            # Gentle inward wrist yaw following hand X position (natural human forearm alignment!)
            yaw_l = float(np.clip(-tl[0] * 1.15 + 0.08 * math.sin(1.8 * t + k), -0.38, 0.42))
            yaw_r = float(np.clip(-tr[0] * 1.15 - 0.08 * math.cos(1.8 * t + k), -0.42, 0.38))

            # Subtle organic finger curl modulation while raking through tiles
            curl_l = 0.14 * math.sin(2.5 * t + k) * u_s
            curl_r = 0.14 * math.cos(2.4 * t + k + 0.8) * u_s

            # Compute wrist position from fingertip center by stepping back along finger axis (-fwd)
            wl_xy = tl - np.array([math.sin(yaw_l) * fwd_l, math.cos(yaw_l) * fwd_l])
            wr_xy = tr - np.array([math.sin(yaw_r) * fwd_r, math.cos(yaw_r) * fwd_r])

            p_l = np.array([wl_xy[0], wl_xy[1], z_wrist_l + z_extra + bob_l])
            p_r = np.array([wr_xy[0], wr_xy[1], z_wrist_r + z_extra + bob_r])
            R_l = palm_down_rotation(yaw_l, pitch_down_rad=0.22, roll_rad=0.04)
            R_r = palm_down_rotation(yaw_r, pitch_down_rad=0.22, roll_rad=-0.04)

            # Update finger joints smoothly while solving 7-DoF arm IK
            seed_l = build_finger_pose(kin_l, "left", curl=curl_l)
            seed_l[:7] = q_prev_l[:7]
            seed_r = build_finger_pose(kin_r, "right", curl=curl_r)
            seed_r[:7] = q_prev_r[:7]

            ql = kin_l.arm_pose(p_l, R_l, seed_l, position_tolerance=0.015, orientation_tolerance=0.18)
            qr = kin_r.arm_pose(p_r, R_r, seed_r, position_tolerance=0.015, orientation_tolerance=0.18)

            # Track actual FK error
            pl_fk, rl_fk, _ = kin_l.fk(ql)
            pr_fk, rr_fk, _ = kin_r.fk(qr)
            from scipy.spatial.transform import Rotation
            max_pos_err = max(max_pos_err, float(np.linalg.norm(pl_fk - p_l)), float(np.linalg.norm(pr_fk - p_r)))
            max_rot_err = max(
                max_rot_err,
                float(Rotation.from_matrix(R_l @ rl_fk.T).magnitude()),
                float(Rotation.from_matrix(R_r @ rr_fk.T).magnitude()),
            )

            q_prev_l, q_prev_r = ql, qr
            q_ik_all[k, i, joint_index_l] = ql
            q_ik_all[k, i, joint_index_r] = qr

    print(f"[IK] Solved {4 * n_ik * 2} arm poses | max_pos_err={max_pos_err*1000:.2f} mm, max_rot_err={math.degrees(max_rot_err):.2f} deg", flush=True)

    # 5. Cubic spline upsample from 15 Hz to 60 Hz for silky-smooth C2 joint trajectories
    num_steps = int(round(duration * control_hz))
    t_60 = np.linspace(0.0, duration, num_steps)
    traj = np.zeros((4, num_steps, 56), dtype=np.float32)
    for k in range(4):
        cs = CubicSpline(t_ik, q_ik_all[k], axis=0, bc_type="clamped")
        traj[k] = cs(t_60).astype(np.float32)

    # Clamp to exact joint limits
    lo56 = np.zeros(56, dtype=np.float32)
    hi56 = np.zeros(56, dtype=np.float32)
    lo56[joint_index_l] = kin_l.limits[:, 0] + 1e-5
    hi56[joint_index_l] = kin_l.limits[:, 1] - 1e-5
    lo56[joint_index_r] = kin_r.limits[:, 0] + 1e-5
    hi56[joint_index_r] = kin_r.limits[:, 1] - 1e-5
    traj = np.clip(traj, lo56[None, None, :], hi56[None, None, :])

    diagnostics = dict(
        drop_l_m=drop_l,
        drop_r_m=drop_r,
        fwd_l_m=fwd_l,
        fwd_r_m=fwd_r,
        min_pairwise_hand_sep_m=min_pair_dist,
        max_ik_pos_err_m=max_pos_err,
        max_ik_rot_err_rad=max_rot_err,
    )
    return traj, diagnostics


def _add_badge(frame_rgb: np.ndarray, text: str, font_path: str | None = None) -> np.ndarray:
    """Draw a clean translucent top-left badge matching the reference video style."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(frame_rgb)
    h = img.height
    font_size = max(16, int(round(h * 0.032)))
    font = None
    candidates = [
        font_path,
        str(Path(os.environ.get("REVOBENCH_ROOT", ".")) / "outputs/fonts/HiraginoSansGB.ttc"),
        str(Path(os.environ.get("REVOBENCH_ROOT", ".")) / "outputs/fonts/STHeiti_Medium.ttc"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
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
        fill=(24, 28, 32, 185),
    )
    draw.text((x, y), text, font=font, fill=(245, 248, 250, 255))
    return np.asarray(img)


def _create_camera(stage, path: str, eye, target, focal_length: float, width: int, height: int):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(float(focal_length))
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(36.0 * (height / width))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
    cam.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
    )
    return cam


def run_demo(args):
    import carb.settings
    import imageio.v2 as imageio
    import omni.replicator.core as rep
    import torch
    from PIL import Image
    from pxr import UsdGeom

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

    # Physics at 300 Hz = 5x 60 Hz control; rendering every 2 substeps = exact 150 Hz = 5x 30 fps (0.2x slow-mo)!
    physics_hz = 300
    control_hz = 60
    decimation = physics_hz // control_hz  # 5
    physics_dt = 1.0 / physics_hz

    sim_cfg = sim_utils.SimulationCfg(
        device=f"cuda:{args.gpu}",
        dt=physics_dt,
        render_interval=100000,
        enable_scene_query_support=True,
        log_dir=str(out_dir / "isaac_logs"),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="min",
            static_friction=0.45,
            dynamic_friction=0.35,
            restitution=0.05,
        ),
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    scene = InteractiveScene(InteractiveSceneCfg(num_envs=1, env_spacing=5.0, replicate_physics=False))
    stage = sim.stage

    # Configure rendering quality
    settings = carb.settings.get_settings()
    settings.set_bool("/rtx/directLighting/domeLight/visibleInPrimaryRay", True)
    if args.render_mode == "pathtracing":
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", args.spp)
        settings.set("/rtx/pathtracing/totalSpp", args.spp)
        settings.set("/rtx/pathtracing/clampSpp", args.spp)
        settings.set("/rtx/pathtracing/maxBounces", 6)
        settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
        settings.set("/rtx/pathtracing/optixDenoiser/temporalMode/enabled", False)
    else:
        settings.set("/rtx/rendermode", "RayTracedLighting")
        settings.set("/rtx/post/aa/op", 3)  # DLSS / TAA clean edges

    # Spawn 4 RevoTron robots around the 4 sides of the mahjong table (0=South, 1=East, 2=North, 3=West)
    profile = robot_profile()
    s2 = math.sqrt(0.5)
    robot_spawns = [
        ("robot_south", (0.0, -ROBOT_DIST, 0.0), (s2, 0.0, 0.0, s2)),      # +90 deg yaw -> faces +Y
        ("robot_east", (ROBOT_DIST, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),      # +180 deg yaw -> faces -X
        ("robot_north", (0.0, ROBOT_DIST, 0.0), (s2, 0.0, 0.0, -s2)),      # -90 deg yaw -> faces -Y
        ("robot_west", (-ROBOT_DIST, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),     # 0 deg yaw -> faces +X
    ]
    robots = []
    for idx, (rname, pos, rot) in enumerate(robot_spawns):
        rcfg = make_robot_config(
            f"/World/envs/env_.*/Robot_{idx}",
            init_pos=pos,
            init_rot=rot,
            profile=profile,
        )
        rcfg.spawn.activate_contact_sensors = False
        art = Articulation(rcfg)
        scene.articulations[rname] = art
        robots.append(art)

    build_studio_and_mahjong_table(stage)
    tile_paths = spawn_mahjong_tiles(stage, num_tiles=args.num_tiles, seed=args.seed)
    scene.clone_environments(copy_from_source=False)

    # Reset simulation and apply RevoBench's fixed global gains to all 4 robots
    sim.reset()
    scene.reset()
    to_art = [JOINT_NAMES.index(name) for name in robots[0].joint_names]
    for art in robots:
        art.write_joint_state_to_sim(art.data.default_joint_pos, torch.zeros_like(art.data.default_joint_vel))
        apply_gains(art, profile)

    # Step 10 frames at default pose so kinematics & physics settle cleanly
    for _ in range(10):
        for art in robots:
            art.set_joint_position_target(art.data.default_joint_pos)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(physics_dt)

    # Calibrate HandKinematics on Robot 0 (South, facing +Y)
    kin_l = HandKinematics(robots[0], side="left")
    kin_r = HandKinematics(robots[0], side="right")

    # Precompute smooth 60 Hz trajectories for all 4 robots
    duration = args.duration
    traj_56, diag = generate_shuffling_trajectories(
        kin_l, kin_r, duration=duration, control_hz=control_hz, ik_hz=15, approach_s=0.75
    )
    num_steps = traj_56.shape[1]

    # Pre-position all 4 robots at their initial hover pose (t=0) and let the 144 mahjong tiles settle on the felt!
    init_targets = [
        torch.as_tensor(traj_56[k, 0, to_art], device=f"cuda:{args.gpu}")[None] for k in range(4)
    ]
    for k, art in enumerate(robots):
        art.write_joint_state_to_sim(init_targets[k], torch.zeros_like(init_targets[k]))
        art.set_joint_position_target(init_targets[k])

    # Settle tiles for 0.6 s (180 physics steps) while robots hold hover pose above the pile
    for _ in range(180):
        for k, art in enumerate(robots):
            art.set_joint_position_target(init_targets[k])
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(physics_dt)
    print(f"[Sim] Settled {len(tile_paths)} tiles and 4 RevoTron robots at hover pose.", flush=True)

    # Set up 3 cameras matching the reference video structure:
    # 1) Overview: elevated 3/4 diagonal showing all 4 RevoTron heads + bodies + entire mahjong table
    # 2) CloseContact: angled tabletop close-up showing 3-4 hands sweeping tiles (0.2x slow-mo)
    # 3) TwoHandMacro: clean top-angled two-hand macro without foreground arm occlusion (0.2x slow-mo)
    w, h = args.width, args.height
    cam_main = _create_camera(
        stage,
        "/World/CamOverview",
        eye=(1.76, -1.82, 2.44),
        target=(0.0, 0.0, 0.96),
        focal_length=30.0,
        width=w,
        height=h,
    )
    cam_close1 = _create_camera(
        stage,
        "/World/CamCloseContact",
        eye=(0.48, -0.54, 1.34),
        target=(0.0, -0.02, 0.84),
        focal_length=38.0,
        width=w,
        height=h,
    )
    cam_close2 = _create_camera(
        stage,
        "/World/CamTwoHandMacro",
        eye=(0.30, -0.34, 1.30),
        target=(-0.03, -0.08, 0.835),
        focal_length=48.0,
        width=w,
        height=h,
    )

    prod_main = rep.create.render_product(str(cam_main.GetPath()), (w, h))
    rgb_main = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_main.attach([prod_main])

    prod_c1 = rep.create.render_product(str(cam_close1.GetPath()), (w, h))
    rgb_c1 = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_c1.attach([prod_c1])

    prod_c2 = rep.create.render_product(str(cam_close2.GetPath()), (w, h))
    rgb_c2 = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_c2.attach([prod_c2])

    # Warm up renderer so lighting/shadows/TAA settle
    for _ in range(16):
        sim.render()

    # Save initial 3-camera framing check snapshots right away
    for tag, ann in (("init_overview", rgb_main), ("init_close1", rgb_c1), ("init_close2", rgb_c2)):
        px = np.asarray(ann.get_data())[..., :3].copy()
        Image.fromarray(px).save(frames_dir / f"{tag}.jpg", quality=92)
    print(f"[Render] Saved initial 3-camera snapshots to {frames_dir}", flush=True)

    # Decide slow-motion capture windows (real physics seconds):
    # At 30 fps output, 0.2x slow-mo = 150 Hz capture (every 2 physics substeps at 300 Hz).
    if args.pilot:
        slomo1_window = (1.4, 1.8)   # 0.4s physics -> 2.0s @ 0.2x
        slomo2_window = (2.2, 2.6)   # 0.4s physics -> 2.0s @ 0.2x
    else:
        slomo1_window = (5.0, 6.0)   # 1.0s physics -> 5.0s @ 0.2x (150 unique frames)
        slomo2_window = (9.5, 10.5)  # 1.0s physics -> 5.0s @ 0.2x (150 unique frames)

    main_stride = max(1, control_hz // args.fps)  # 60 // 30 = 2
    main_frames = []
    slomo1_frames = []
    slomo2_frames = []

    render_substeps = 2 if args.render_mode == "realtime" else 1
    substep_counter = 0

    for step in range(num_steps):
        t_now = step / control_hz
        # Command all 4 robots simultaneously
        for k, art in enumerate(robots):
            tgt = torch.as_tensor(traj_56[k, step, to_art], device=f"cuda:{args.gpu}")[None]
            art.set_joint_position_target(tgt)

        in_s1 = slomo1_window[0] <= t_now < slomo1_window[1]
        in_s2 = slomo2_window[0] <= t_now < slomo2_window[1]

        for sub in range(decimation):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(physics_dt)
            substep_counter += 1

            need_main = (sub == decimation - 1) and (step % main_stride == 0)
            need_s1 = in_s1 and (substep_counter % 2 == 0)
            need_s2 = in_s2 and (substep_counter % 2 == 0)
            if need_main or need_s1 or need_s2:
                for _ in range(render_substeps):
                    sim.render()
                if need_main:
                    main_frames.append(np.asarray(rgb_main.get_data())[..., :3].copy())
                if need_s1:
                    slomo1_frames.append(np.asarray(rgb_c1.get_data())[..., :3].copy())
                if need_s2:
                    slomo2_frames.append(np.asarray(rgb_c2.get_data())[..., :3].copy())

        # Save mid-action keyframes for visual QA
        if step in (num_steps // 3, (2 * num_steps) // 3, num_steps - 1):
            for tag, ann in (
                (f"step{step:04d}_overview", rgb_main),
                (f"step{step:04d}_close1", rgb_c1),
                (f"step{step:04d}_close2", rgb_c2),
            ):
                Image.fromarray(np.asarray(ann.get_data())[..., :3].copy()).save(
                    frames_dir / f"{tag}.jpg", quality=92
                )
            print(
                f"[Progress] step {step+1}/{num_steps} ({t_now:.1f}s/{duration:.1f}s) | "
                f"frames main={len(main_frames)} s1={len(slomo1_frames)} s2={len(slomo2_frames)} | "
                f"elapsed={time.time()-t0_wall:.1f}s",
                flush=True,
            )

    # Measure final tile displacement & flip statistics to verify real physical shuffling!
    tile_zs = []
    flipped_count = 0
    out_of_bounds = 0
    for tpath in tile_paths:
        prim = stage.GetPrimAtPath(tpath)
        xform_world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
        pos = xform_world.ExtractTranslation()
        rot_m = xform_world.ExtractRotationMatrix()
        # Local +Z in world coords: if < 0, tile is white-side-up (flipped)
        up_z = float(rot_m[2][2])
        tile_zs.append(float(pos[2]))
        if up_z < 0.0:
            flipped_count += 1
        if abs(float(pos[0])) > FELT_HALF + 0.05 or abs(float(pos[1])) > FELT_HALF + 0.05 or float(pos[2]) < TABLE_TOP_Z - 0.05:
            out_of_bounds += 1

    # Encode combined final video: Overview (1.0x) -> Close-up Contact (0.2x) -> Two-Hand Contact (0.2x)
    video_path = out_dir / "revotron_mahjong_demo.mp4"
    with imageio.get_writer(
        video_path,
        fps=args.fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_params=["-crf", "17", "-pix_fmt", "yuv420p", "-threads", "4", "-movflags", "+faststart"],
    ) as writer:
        for fr in main_frames:
            writer.append_data(fr)
        for fr in slomo1_frames:
            writer.append_data(_add_badge(fr, "接触回放 · 0.2× 慢放", args.font))
        for fr in slomo2_frames:
            writer.append_data(_add_badge(fr, "双手接触 · 0.2× 慢放", args.font))

    # Also save an overview-only clip
    overview_path = out_dir / "overview_only.mp4"
    with imageio.get_writer(
        overview_path,
        fps=args.fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p", "-threads", "4", "-movflags", "+faststart"],
    ) as writer:
        for fr in main_frames:
            writer.append_data(fr)

    report = dict(
        pilot=args.pilot,
        duration_s=duration,
        fps=args.fps,
        resolution=[w, h],
        render_mode=args.render_mode,
        num_robots=4,
        num_tiles=len(tile_paths),
        tiles_flipped_white_up=flipped_count,
        tiles_out_of_bounds=out_of_bounds,
        tile_z_min_m=min(tile_zs),
        tile_z_max_m=max(tile_zs),
        frames_main=len(main_frames),
        frames_slomo1=len(slomo1_frames),
        frames_slomo2=len(slomo2_frames),
        total_video_duration_s=(len(main_frames) + len(slomo1_frames) + len(slomo2_frames)) / args.fps,
        wall_time_s=round(time.time() - t0_wall, 2),
        diagnostics=diag,
        video=str(video_path),
    )
    (out_dir / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("[DONE]", json.dumps(report, indent=2, ensure_ascii=False), flush=True)

    for ann in (rgb_main, rgb_c1, rgb_c2):
        ann.detach()
    for prod in (prod_main, prod_c1, prod_c2):
        prod.destroy()
    sim.clear_all_callbacks()
    sim.clear_instance()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--num-tiles", type=int, default=144)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render-mode", choices=("realtime", "pathtracing"), default="realtime")
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--font", type=str, default=None)
    args = parser.parse_args()

    if args.duration is None:
        args.duration = 3.0 if args.pilot else 18.0
    if args.width is None:
        args.width = 854 if args.pilot else 1280
    if args.height is None:
        args.height = 480 if args.pilot else 720

    args.output.mkdir(parents=True, exist_ok=False)

    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        device=f"cuda:{args.gpu}",
        kit_args=(
            f"--/renderer/multiGpu/enabled=false --/renderer/activeGpu={args.gpu} "
            "--/plugins/carb.tasking.plugin/threadCount=8 --enable omni.usd.schema.omni_lens_distortion"
        ),
    ).app
    try:
        run_demo(args)
    except Exception:
        import traceback

        (args.output / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        app.close()
        os._exit(0)
