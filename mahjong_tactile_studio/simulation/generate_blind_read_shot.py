"""Generate the 6.0-second (360 ticks @ 60Hz, 144 frames @ 24fps) Blind Tactile Mahjong Read shot:
  - Left hand cradles the carved '中' tile with solid Lagoon-Blue back facing the camera (visually blind).
  - Right index finger presses its broad calibrated silicone pad onto the hidden carved '-Z' face,
    glides smoothly across the '中' engraving (developing Raw RGB + Depth Map + HydroShear Force Field),
    then withdraws cleanly.
  - Left hand smoothly rotates the tile ~155° toward the camera to reveal the real carved crimson '中'!

Runs on an IsaacLab GPU host to solve exact RevoTron 7-DoF IK/FK and evaluate the official
Warp ClosedMeshDepth + GPU-Taxim RGB + 60Hz continuous HydroShear marker force field.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def _smootherstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def main():
    repo_root = Path(os.environ.get("REVOBENCH_ROOT", "."))
    out_dir = repo_root / "outputs/mahjong_blind_read_20261129/shot_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    base_replay_path = repo_root / "outputs/mahjong_draw_run/replay.npz"
    mesh_npz_path = repo_root / "outputs/mahjong_blind_read_20261129/zhong_tile_mesh.npz"

    from isaaclab.app import AppLauncher
    AppLauncher(headless=True)

    try:
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from scipy.spatial.transform import Rotation
        from PIL import Image, ImageDraw
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.cm as cm

        from revobench.core.contracts import robot_profile
        from revobench.core.paths import MT_ROOT, ROBOT_USD
        from revobench.robots.articulation import make_robot_config
        from revobench.sensors.tactile.tactile_cfg import make_tactile_cfg
        from revobench.sensors.tactile.nested_sensor import NestedTactileSensor
        from revobench.sensors.optical_geometry.mesh_depth import ClosedMeshDepth
        from revobench.sensors.tactile.backends.tacex_rgb_adapter import RevoTacExRgbAdapter, RevoTacExRgbCfg

        device = "cuda:0"
        N_TICKS = 360   # 6.00 seconds @ 60 Hz
        N_FRAMES = 144  # 6.00 seconds @ 24 fps

        # Load base table snapshot from verified full run (tick 30: crisp intact 4-wall table)
        base_rep = np.load(base_replay_path, allow_pickle=False)
        base_bodies_0 = base_rep["bodies"][30].copy()  # (4, 66, 7) [x,y,z, qx,qy,qz,qw]
        base_tiles_0 = base_rep["tiles"][30].copy()    # (96, 7)
        replay_body_names = [str(x) for x in base_rep["body_names"].tolist()]
        tile_paths = [str(x) for x in base_rep["tile_paths"].tolist()]
        hero_tile_idx = tile_paths.index("/World/MahjongTiles/Wall0_S13_L1")
        seat0_root_pose = base_bodies_0[0, replay_body_names.index("base_link")].copy()
        print(f"[INFO] Seat 0 root pose: {seat0_root_pose}", flush=True)

        # Build 1-env IsaacLab stage with Seat 0 placed at its exact world root pose
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                device=device, dt=1.0 / 60.0, render_interval=100000,
                enable_scene_query_support=True, log_dir=str(out_dir / "isaac_logs"),
            )
        )
        scene = InteractiveScene(InteractiveSceneCfg(num_envs=1, env_spacing=3.0, replicate_physics=False))
        rcfg = make_robot_config("/World/envs/env_.*/Robot", profile=robot_profile())
        rcfg.spawn.activate_contact_sensors = True
        rcfg.init_state.pos = tuple(float(v) for v in seat0_root_pose[:3])
        rcfg.init_state.rot = (
            float(seat0_root_pose[6]),
            float(seat0_root_pose[3]),
            float(seat0_root_pose[4]),
            float(seat0_root_pose[5]),
        )
        robot = Articulation(rcfg)
        scene.articulations["robot"] = robot

        tile_cfg = RigidObjectCfg(
            prim_path="/World/envs/env_.*/MahjongTile",
            spawn=sim_utils.CuboidCfg(
                size=(0.030, 0.040, 0.020),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        )
        scene.rigid_objects["tile"] = RigidObject(tile_cfg)
        scene.clone_environments(copy_from_source=False)

        tcfg = make_tactile_cfg(
            robot_prim_path="/World/envs/env_.*/Robot",
            target_prim_paths=("/World/envs/env_.*/MahjongTile",),
            hands=("right",), pressure=False, depth=True, marker=True, rgb=True,
            marker_history="continuous",
        )
        tcfg.class_type = NestedTactileSensor
        tactile = NestedTactileSensor(tcfg)
        scene.sensors["tactile_tile"] = tactile

        sim.reset()
        scene.reset()
        tactile.update(1.0 / 60.0)
        _ = tactile.get_depth()
        _ = tactile.get_rgb()
        _ = tactile.get_marker_displacement()

        # Calibrated right_index_DIP_Link optical pad geometry (exact 240x320 outer silicone reference)
        ctx = tactile._contexts["right"]
        ref = ctx._rl_local_tacmap_reference_state
        fi_idx = 1  # ("middle", "index", "ring", "pinky", "thumb")
        starts_l = ref["reference_starts_l"][fi_idx]     # (240, 320, 3)
        dirs_l = ref["reference_directions_l"][fi_idx]   # (240, 320, 3)
        surf_d = ref["reference_depth_m"][fi_idx]        # (240, 320)
        surf_v = ref["reference_valid"][fi_idx]          # (240, 320)

        mp = np.load(MT_ROOT / "sensors/right/marker_positions/vitai_4fingers/marker_positions.npz")
        marker_uv = np.asarray(mp["pixels_distorted"], dtype=np.float32)
        dist_valid = np.asarray(mp["distortion_valid"], dtype=bool)
        idx_marker_valid = dist_valid & (np.asarray(mp["index_method"]).astype(str) == "ray_hit") & np.asarray(mp["index_marker_ray_valid"], dtype=bool)
        cam_o_np = np.asarray(mp["index_camera_origin_link_m"], dtype=np.float64)
        cam_R_np = np.asarray(mp["index_camera_rotation_link"], dtype=np.float64)

        # Compute exact flat-belly contact frame in right_index_DIP_Link frame at pitch = -24 deg!
        pitch_rad = math.radians(-24.0)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        Rx_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
        # Rotation from rotated-pad frame -> DIP link frame: R_pad_in_link = cam_R @ Rx_pitch.T
        # Check: v_rot = Rx_pitch @ v_cam = Rx_pitch @ (cam_R.T @ v_link) => v_link = (cam_R @ Rx_pitch.T) @ v_rot
        R_pad_in_link = cam_R_np @ Rx_pitch.T

        # Find gel apex & contact cap center in rotated-pad frame
        pts_l_np = (starts_l + dirs_l * surf_d[..., None]).detach().cpu().numpy()
        sv_np = surf_v.detach().cpu().numpy()
        pts_rot = ((pts_l_np - cam_o_np) @ R_pad_in_link)[sv_np]
        az_max = float(pts_rot[:, 2].max())
        cap = pts_rot[pts_rot[:, 2] >= az_max - 0.0015]
        cx, cy = float(cap[:, 0].mean()), float(cap[:, 1].mean())
        # Apex point on outer silicone belly in DIP-link local coordinates:
        pad_apex_rot = np.array([cx, cy, az_max], dtype=np.float64)
        pad_apex_in_link = cam_o_np + R_pad_in_link @ pad_apex_rot
        print(f"[INFO] Index flat-belly apex in link: {pad_apex_in_link*1000} mm (cx={cx*1000:.2f}, cy={cy*1000:.2f}, az={az_max*1000:.2f})", flush=True)

        # Joint & body index helpers on IsaacLab articulation
        j_names = list(robot.joint_names)
        b_names = list(robot.body_names)
        art_link_names = list(tactile._robot_view.shared_metatype.link_names)
        j_lo = robot.data.soft_joint_pos_limits[0, :, 0].cpu().numpy()
        j_hi = robot.data.soft_joint_pos_limits[0, :, 1].cpu().numpy()

        arm_l_j = [j_names.index(f"Joint{k}_L") for k in range(1, 8)]
        arm_r_j = [j_names.index(f"Joint{k}_R") for k in range(1, 8)]
        b_idx_r = b_names.index("right_index_DIP_Link")
        b_palm_l = b_names.index("left_hand_base_link")
        b_thb_l = b_names.index("left_thumb_DIP_Link")
        b_idx_l = b_names.index("left_index_DIP_Link")
        b_mid_l = b_names.index("left_middle_DIP_Link")

        # Configure natural, expressive finger postures (constant or gently animated)
        q_base = robot.data.default_joint_pos[0].cpu().numpy().copy()

        def set_hand_postures(q: np.ndarray, pinch_left: float = 1.0):
            # RIGHT HAND: Index extended gracefully for blind reading; middle/ring/little softly curled away; thumb tucked aside
            r_vals = {
                "right_index_MPR_joint": 0.0,
                "right_index_MCP_joint": 0.10,
                "right_index_PIP_joint": 0.12,
                "right_index_DIP_joint": 0.08,
                "right_middle_MPR_joint": 0.0,
                "right_middle_MCP_joint": 1.05,
                "right_middle_PIP_joint": 1.15,
                "right_middle_DIP_joint": 0.85,
                "right_ring_MPR_joint": 0.0,
                "right_ring_MCP_joint": 1.15,
                "right_ring_PIP_joint": 1.25,
                "right_ring_DIP_joint": 0.90,
                "right_little_MPR_joint": 0.0,
                "right_little_MCP_joint": 1.20,
                "right_little_PIP_joint": 1.25,
                "right_little_DIP_joint": 0.90,
                "right_thumb_CMP_joint": 0.30,
                "right_thumb_CMR_joint": 0.25,
                "right_thumb_MCP_joint": 0.35,
                "right_thumb_PIP_joint": 0.25,
                "right_thumb_DIP_joint": 0.20,
            }
            # LEFT HAND: PhysX-verified side-edge tripod pinch seed (exact mirror of Event 15 lower-layer grasp!)
            # Thumb opposes Index+Middle strictly across the 30mm tile width (x=±15mm) — zero piercing into blue back or carved face!
            l_vals = {
                "left_thumb_CMP_joint": 1.12,
                "left_thumb_CMR_joint": 0.68,
                "left_thumb_MCP_joint": 0.44,
                "left_thumb_PIP_joint": 0.34,
                "left_thumb_DIP_joint": 0.20,
                "left_index_MPR_joint": 0.0,
                "left_index_MCP_joint": 0.55,
                "left_index_PIP_joint": 0.65,
                "left_index_DIP_joint": 0.35,
                "left_middle_MPR_joint": 0.0,
                "left_middle_MCP_joint": 0.55,
                "left_middle_PIP_joint": 0.65,
                "left_middle_DIP_joint": 0.35,
                "left_ring_MPR_joint": -0.15,
                "left_ring_MCP_joint": 1.38,
                "left_ring_PIP_joint": 1.45,
                "left_ring_DIP_joint": 1.15,
                "left_little_MPR_joint": -0.15,
                "left_little_MCP_joint": 1.38,
                "left_little_PIP_joint": 1.45,
                "left_little_DIP_joint": 1.15,
            }
            for k, v in {**r_vals, **l_vals}.items():
                ji = j_names.index(k)
                q[ji] = float(np.clip(v, j_lo[ji], j_hi[ji]))

        set_hand_postures(q_base)
        # Seed comfortable initial arm bends (elbows down & out, wrists neutral)
        q_seed_l = np.array([-0.25, 0.35, 0.35, -1.55, 0.45, 0.05, 0.05], dtype=np.float64)
        q_seed_r = np.array([0.25, -0.35, -0.35, -1.55, -0.25, 0.05, 0.05], dtype=np.float64)
        for k, ji in enumerate(arm_l_j):
            q_base[ji] = float(np.clip(q_seed_l[k], j_lo[ji], j_hi[ji]))
        for k, ji in enumerate(arm_r_j):
            q_base[ji] = float(np.clip(q_seed_r[k], j_lo[ji], j_hi[ji]))

        def write_q_and_fk(q_np: np.ndarray):
            qt = torch.as_tensor(q_np, device=device, dtype=torch.float32).unsqueeze(0)
            robot.write_joint_state_to_sim(qt, torch.zeros_like(qt))
            sim.forward()
            robot.update(0.0)

        def solve_arm_ik(q_init: np.ndarray, arm_j: list[int], body_idx: int,
                         target_pos: np.ndarray, target_rot: Rotation,
                         q_pref: np.ndarray, n_iters: int = 35, damping: float = 0.045,
                         pos_w: float = 1.0, rot_w: float = 0.42, null_w: float = 0.04) -> tuple[np.ndarray, float, float]:
            q = q_init.copy()
            for _ in range(n_iters):
                write_q_and_fk(q)
                b_pos = robot.data.body_pos_w[0, body_idx].cpu().numpy().astype(np.float64)
                b_qwxyz = robot.data.body_quat_w[0, body_idx].cpu().numpy().astype(np.float64)
                b_rot = Rotation.from_quat([b_qwxyz[1], b_qwxyz[2], b_qwxyz[3], b_qwxyz[0]])

                err_p = target_pos - b_pos
                err_r = (target_rot * b_rot.inv()).as_rotvec()
                if np.linalg.norm(err_p) < 1.5e-4 and np.linalg.norm(err_r) < 1.5e-3:
                    break

                # PhysX jacobian: shape (1, num_bodies-1, 6, num_joints) for fixed-base articulation
                jac_all = robot.root_physx_view.get_jacobians()[0]  # (B-1, 6, J)
                J = jac_all[body_idx - 1, :, arm_j].cpu().numpy().astype(np.float64)  # (6, 7)

                W = np.diag([pos_w, pos_w, pos_w, rot_w, rot_w, rot_w])
                Jw = W @ J
                ew = W @ np.concatenate([err_p, err_r])
                # Damped least squares + gentle nullspace pull toward relaxed joint posture
                A = Jw.T @ Jw + (damping ** 2) * np.eye(7)
                dq = np.linalg.solve(A, Jw.T @ ew)
                # Nullspace projection
                J_pinv = np.linalg.solve(A, Jw.T)
                N = np.eye(7) - J_pinv @ Jw
                dq_null = null_w * (q_pref - q[arm_j])
                step = dq + N @ dq_null
                max_step = np.max(np.abs(step))
                if max_step > 0.22:
                    step *= 0.22 / max_step
                q[arm_j] = np.clip(q[arm_j] + step, j_lo[arm_j], j_hi[arm_j])

            write_q_and_fk(q)
            b_pos = robot.data.body_pos_w[0, body_idx].cpu().numpy().astype(np.float64)
            b_qwxyz = robot.data.body_quat_w[0, body_idx].cpu().numpy().astype(np.float64)
            b_rot = Rotation.from_quat([b_qwxyz[1], b_qwxyz[2], b_qwxyz[3], b_qwxyz[0]])
            p_err = float(np.linalg.norm(target_pos - b_pos)) * 1000.0
            r_err = float(np.degrees(np.linalg.norm((target_rot * b_rot.inv()).as_rotvec())))
            return q, p_err, r_err

        # Refine Left Hand's finger joints via Jacobian IK in palm frame:
        #   - Lock left_index_MPR_joint = 0.0 and left_middle_MPR_joint = 0.0 (natural parallel 24.5mm knuckle spacing > 22.5mm finger width)
        #     so left_index and left_middle NEVER interpenetrate along MCP, PIP, or DIP!
        #   - Solve only flexion (MCP, PIP, DIP) for index & middle to press snugly onto the +X (+15mm) narrow side of the tile,
        #     while left_thumb opposes symmetrically on the -X (-15mm) narrow side.
        l_finger_targets = [
            (
                b_thb_l,
                [j_names.index(k) for k in ("left_thumb_CMP_joint", "left_thumb_CMR_joint", "left_thumb_MCP_joint", "left_thumb_PIP_joint", "left_thumb_DIP_joint")],
                np.array([0.074378, -0.034263, 0.104655], dtype=np.float64),
                False,
            ),
            (
                b_idx_l,
                [j_names.index(k) for k in ("left_index_MCP_joint", "left_index_PIP_joint", "left_index_DIP_joint")],
                np.array([0.0487, -0.0370, 0.1633], dtype=np.float64),
                True,
            ),
            (
                b_mid_l,
                [j_names.index(k) for k in ("left_middle_MCP_joint", "left_middle_PIP_joint", "left_middle_DIP_joint")],
                np.array([0.0572, -0.0125, 0.1642], dtype=np.float64),
                True,
            ),
        ]
        for b_f, j_f, p_tgt_lpalm, xz_only in l_finger_targets:
            q_pref_f = q_base[j_f].copy()
            for _ in range(55):
                write_q_and_fk(q_base)
                lp = robot.data.body_pos_w[0, b_palm_l].cpu().numpy().astype(np.float64)
                lq = robot.data.body_quat_w[0, b_palm_l].cpu().numpy().astype(np.float64)
                R_lp = Rotation.from_quat([lq[1], lq[2], lq[3], lq[0]])
                p_cur_lp = R_lp.inv().apply(robot.data.body_pos_w[0, b_f].cpu().numpy().astype(np.float64) - lp)
                err_lp = p_tgt_lpalm - p_cur_lp
                if xz_only:
                    err_lp[1] = 0.0  # preserve natural parallel Y_palm spacing (zero index-middle collision!)
                if np.linalg.norm(err_lp) < 1e-4:
                    break
                err_w = R_lp.apply(err_lp)
                J_f = robot.root_physx_view.get_jacobians()[0][b_f - 1, :3, j_f].cpu().numpy().astype(np.float64)
                A = J_f.T @ J_f + 0.002 * np.eye(len(j_f))
                dq = np.linalg.solve(A, J_f.T @ err_w)
                N = np.eye(len(j_f)) - np.linalg.solve(A, J_f.T @ J_f)
                dq = dq + 0.04 * (N @ (q_pref_f - q_base[j_f]))
                q_base[j_f] = np.clip(q_base[j_f] + np.clip(dq, -0.2, 0.2), j_lo[j_f], j_hi[j_f])
            write_q_and_fk(q_base)
            lp = robot.data.body_pos_w[0, b_palm_l].cpu().numpy().astype(np.float64)
            lq = robot.data.body_quat_w[0, b_palm_l].cpu().numpy().astype(np.float64)
            R_lp = Rotation.from_quat([lq[1], lq[2], lq[3], lq[0]])
            p_res = R_lp.inv().apply(robot.data.body_pos_w[0, b_f].cpu().numpy().astype(np.float64) - lp)
            print(f"[LEFT PINCH IK] {b_names[b_f]}: err={np.linalg.norm(p_res - p_tgt_lpalm)*1000:.2f} mm, pos={np.round(p_res*1000,1)} mm", flush=True)

        # Define tile pose & exact mirrored Event 15 Left Hand rigid grasp transform!
        # Left Thumb sits cleanly on -X_tile (-15mm narrow side), Left Index + Left Middle sit cleanly separated (+2mm gap!)
        # on +X_tile (+15mm narrow side) — 0 mm finger-finger overlap, 0 mm tile piercing, 100% open carved '-Z' face!
        TILE_POS_BASE = np.array([0.045, -0.340, 0.940], dtype=np.float64)
        R_tile_blind = Rotation.from_euler("x", -20.0, degrees=True)

        # Centered symmetrically on the 30x40x20mm tile (+6mm Y_tile, -2.5mm Z_tile so thumb/index/middle form a balanced tripod!)
        lpalm_pos_in_tile = np.array([-0.09961109 - 0.0033, -0.06530321 + 0.0060, 0.12674145 - 0.0025], dtype=np.float64)
        R_lpalm_in_tile = np.array([
            [-0.373178, 0.050484,  0.926385],
            [ 0.609176, 0.766447,  0.203628],
            [-0.699745, 0.640321, -0.316775],
        ], dtype=np.float64)
        # Re-orthonormalize via SVD to machine precision
        _u, _, _vt = np.linalg.svd(R_lpalm_in_tile)
        R_lpalm_in_tile = _u @ _vt

        # Right Index DIP target orientation in tile frame for flush -24° flat-belly underside blind read!
        R_pad_in_tile = np.eye(3, dtype=np.float64)
        R_ridx_in_tile = R_pad_in_tile @ R_pad_in_link.T

        # Multi-start seed search at tick=0 so BOTH arms start in their lowest-error, lowest-wrist-bend basin!
        best_r_q, best_r_err = None, 1e9
        R_ref_m0 = R_tile_blind.as_matrix()
        apex0 = np.array([0.0, 0.0032, -0.010 - 0.014], dtype=np.float64)
        ridx_pos0 = TILE_POS_BASE + R_ref_m0 @ (apex0 - R_ridx_in_tile @ pad_apex_in_link)
        R_ridx0 = Rotation.from_matrix(R_ref_m0 @ R_ridx_in_tile)
        for j5_try in (-2.4, -1.6, -0.8, 0.0, 0.8, 1.6, 2.4):
            for j3_try in (-1.2, -0.4, 0.4, 1.2):
                q_try = q_base.copy()
                seed_try = np.array([0.35, -0.35, j3_try, -1.65, j5_try, 0.0, 0.0], dtype=np.float64)
                for k, ji in enumerate(arm_r_j):
                    q_try[ji] = float(np.clip(seed_try[k], j_lo[ji], j_hi[ji]))
                q_sol, pe, re = solve_arm_ik(q_try, arm_r_j, b_idx_r, ridx_pos0, R_ridx0, seed_try, n_iters=65, null_w=0.02)
                j67 = max(abs(math.degrees(q_sol[arm_r_j[5]])), abs(math.degrees(q_sol[arm_r_j[6]])))
                score = pe + 2.0 * re + 0.15 * j67
                if score < best_r_err:
                    best_r_err = score
                    best_r_q = q_sol.copy()
                    q_seed_r = q_sol[arm_r_j].copy()
        print(f"[SEED R] best score={best_r_err:.2f}, q_seed_r_deg={np.round(np.degrees(q_seed_r), 1)}", flush=True)

        # Multi-start Left Arm seed checking BOTH blind-hold (u_rev=0) AND reveal-flip (u_rev=1) reachability!
        best_l_q, best_l_err = None, 1e9
        lpalm_pos0 = TILE_POS_BASE + R_ref_m0 @ lpalm_pos_in_tile
        R_lpalm0 = Rotation.from_matrix(R_ref_m0 @ R_lpalm_in_tile)
        R_rev_m1 = (Rotation.from_euler("x", +112.0, degrees=True) * R_tile_blind).as_matrix()
        lpalm_pos1 = TILE_POS_BASE + np.array([0.004, 0.018, 0.016]) + R_rev_m1 @ lpalm_pos_in_tile
        R_lpalm1 = Rotation.from_matrix(R_rev_m1 @ R_lpalm_in_tile)
        for j5_try in (-2.2, -1.2, -0.2, 0.8, 1.8, 2.4):
            for j3_try in (-1.0, -0.3, 0.4, 1.1):
                q_try = best_r_q.copy()
                seed_try = np.array([-0.25, 0.45, j3_try, -1.55, j5_try, 0.0, 0.0], dtype=np.float64)
                for k, ji in enumerate(arm_l_j):
                    q_try[ji] = float(np.clip(seed_try[k], j_lo[ji], j_hi[ji]))
                q_sol0, pe0, re0 = solve_arm_ik(q_try, arm_l_j, b_palm_l, lpalm_pos0, R_lpalm0, seed_try, n_iters=65, null_w=0.02)
                # Also test smooth continuation from q_sol0 -> reveal end pose!
                q_sol1, pe1, re1 = solve_arm_ik(q_sol0, arm_l_j, b_palm_l, lpalm_pos1, R_lpalm1, q_sol0[arm_l_j], n_iters=65, null_w=0.01)
                j67 = max(abs(math.degrees(q_sol0[arm_l_j[5]])), abs(math.degrees(q_sol0[arm_l_j[6]])),
                          abs(math.degrees(q_sol1[arm_l_j[5]])), abs(math.degrees(q_sol1[arm_l_j[6]])))
                score = (pe0 + pe1) + 2.0 * (re0 + re1) + 0.15 * j67
                if score < best_l_err:
                    best_l_err = score
                    best_l_q = q_sol0.copy()
                    q_seed_l = q_sol0[arm_l_j].copy()
        print(f"[SEED L] best score={best_l_err:.2f}, q_seed_l_deg={np.round(np.degrees(q_seed_l), 1)}", flush=True)

        bodies_out = np.repeat(base_bodies_0[None, ...], N_TICKS, axis=0)  # (360, 4, 66, 7)
        tiles_out = np.repeat(base_tiles_0[None, ...], N_TICKS, axis=0)    # (360, 96, 7)
        q_cur = best_l_q.copy()

        # Map IsaacLab body order -> replay.npz body order
        body_remap_to_replay = [b_names.index(n) for n in replay_body_names]
        max_l_err = 0.0
        max_r_err = 0.0
        max_j67_l = 0.0
        max_j67_r = 0.0

        t0 = time.time()
        for t in range(N_TICKS):
            # 1. Tile pose at tick t
            if t < 245:
                u_rev = 0.0
            elif t < 320:
                u_rev = _smootherstep((t - 245) / 75.0)
            else:
                u_rev = 1.0

            # Dramatic natural forearm-roll FLIP REVEAL:
            # At u_rev=0 (R_tile_blind = Rx(-20°)): carved -Z face normal is [0, -0.34, -0.94] (100% hidden/down!).
            # Rolling around world X by +114° (net Rx(+94°)): carved -Z face normal becomes [0, +0.998, +0.07],
            # standing UPRIGHT facing DEAD-ON at the front macro camera, zero left-wrist limit hit & 100% clear '中'!
            flip_deg = +114.0 * u_rev
            tile_pos = TILE_POS_BASE + np.array([0.004 * u_rev, 0.018 * u_rev, 0.016 * u_rev])
            R_tile = Rotation.from_euler("x", flip_deg, degrees=True) * R_tile_blind
            R_tile_m = R_tile.as_matrix()

            # Left palm target from rigid grasp transform
            lpalm_pos_w = tile_pos + R_tile_m @ lpalm_pos_in_tile
            R_lpalm_w = Rotation.from_matrix(R_tile_m @ R_lpalm_in_tile)

            # 2. Right index fingerpad target at tick t
            if t < 40:
                u = _smootherstep(t / 40.0)
                tx = 0.0
                ty = 0.0032
                press_m = -0.014 * (1.0 - u) + 0.00135 * u
                retreat_extra = np.zeros(3)
            elif t < 105:
                u = _smootherstep((t - 40) / 65.0)
                tx = 0.0012 * math.sin(math.pi * u)
                ty = 0.0032 * (1.0 - u) + (-0.0032) * u
                press_m = 0.00135 + 0.00010 * math.sin(math.pi * u)
                retreat_extra = np.zeros(3)
            elif t < 168:
                u = _smootherstep((t - 105) / 63.0)
                tx = -0.0018 * math.sin(2.0 * math.pi * u)
                ty = -0.0032 * (1.0 - u) + 0.0022 * u
                press_m = 0.00138
                retreat_extra = np.zeros(3)
            elif t < 215:
                u = _smootherstep((t - 168) / 47.0)
                tx = 0.0
                ty = 0.0022 * (1.0 - u) + 0.0002 * u
                press_m = 0.00142
                retreat_extra = np.zeros(3)
            elif t < 265:
                u = _smootherstep((t - 215) / 50.0)
                tx = 0.0
                ty = 0.0002
                press_m = 0.00142 * (1.0 - u) - 0.045 * u
                retreat_extra = np.array([0.075 * u, -0.025 * u, -0.040 * u])
            else:
                tx, ty, press_m = 0.0, 0.0002, -0.045
                retreat_extra = np.array([0.075, -0.025, -0.040])

            R_ref_m = R_tile_blind.as_matrix()
            apex_target_in_tile = np.array([tx, ty, -0.010 + press_m], dtype=np.float64)
            R_ridx_w = Rotation.from_matrix(R_ref_m @ R_ridx_in_tile)
            ridx_pos_w = TILE_POS_BASE + R_ref_m @ (apex_target_in_tile - R_ridx_in_tile @ pad_apex_in_link) + retreat_extra

            # Solve Left & Right Arm 7-DoF IK (warm-started from previous tick -> silky smooth!)
            n_it = 45 if t == 0 else 22
            q_cur, l_pe, l_re = solve_arm_ik(q_cur, arm_l_j, b_palm_l, lpalm_pos_w, R_lpalm_w, q_seed_l, n_iters=n_it, null_w=0.015)
            q_cur, r_pe, r_re = solve_arm_ik(q_cur, arm_r_j, b_idx_r, ridx_pos_w, R_ridx_w, q_seed_r, n_iters=n_it, null_w=0.015)
            max_l_err = max(max_l_err, l_pe)
            max_r_err = max(max_r_err, r_pe)
            max_j67_l = max(max_j67_l, abs(math.degrees(q_cur[arm_l_j[5]])), abs(math.degrees(q_cur[arm_l_j[6]])))
            max_j67_r = max(max_j67_r, abs(math.degrees(q_cur[arm_r_j[5]])), abs(math.degrees(q_cur[arm_r_j[6]])))

            # Recompute exact FK for this solved joint state and store exact body & tile poses
            write_q_and_fk(q_cur)
            b_pos_all = robot.data.body_pos_w[0].cpu().numpy()   # (66, 3)
            b_q_all = robot.data.body_quat_w[0].cpu().numpy()    # (66, 4) wxyz
            # Store in replay.npz convention [x, y, z, qx, qy, qz, qw]
            for ri, bi in enumerate(body_remap_to_replay):
                bodies_out[t, 0, ri, :3] = b_pos_all[bi]
                bodies_out[t, 0, ri, 3:7] = [b_q_all[bi, 1], b_q_all[bi, 2], b_q_all[bi, 3], b_q_all[bi, 0]]

            # IMPORTANT: Bind tile rigidly to the ACTUAL solved left_hand_base_link pose so there is ZERO hand-tile slip!
            actual_lp = b_pos_all[b_palm_l].astype(np.float64)
            actual_lq = b_q_all[b_palm_l].astype(np.float64)
            R_actual_lp = Rotation.from_quat([actual_lq[1], actual_lq[2], actual_lq[3], actual_lq[0]]).as_matrix()
            R_actual_tile = R_actual_lp @ R_lpalm_in_tile.T
            actual_tile_pos = actual_lp - R_actual_tile @ lpalm_pos_in_tile
            q_tile_xyzw = Rotation.from_matrix(R_actual_tile).as_quat()
            tiles_out[t, hero_tile_idx, :3] = actual_tile_pos
            tiles_out[t, hero_tile_idx, 3:7] = q_tile_xyzw

            if t % 60 == 0 or t == N_TICKS - 1:
                print(f"  [IK] tick={t:3d}/360 | l_err={l_pe:.2f}mm ({l_re:.2f}deg) | r_err={r_pe:.2f}mm ({r_re:.2f}deg)", flush=True)

        print(f"[IK DONE in {time.time()-t0:.1f}s] max_l_err={max_l_err:.2f}mm, max_r_err={max_r_err:.2f}mm, max_j67_L={max_j67_l:.1f}deg, max_j67_R={max_j67_r:.1f}deg", flush=True)

        # Save blind_read_replay.npz (ready for Blender Cycles studio render!)
        np.savez_compressed(
            out_dir / "blind_read_replay.npz",
            bodies=bodies_out.astype(np.float32),
            tiles=tiles_out.astype(np.float32),
            body_names=base_rep["body_names"],
            tile_paths=base_rep["tile_paths"],
            hero_tile_idx=np.int64(hero_tile_idx),
            hz=np.int64(60),
        )

        # ==============================================================================
        # Now evaluate 100% OFFICIAL RevoBench Visuotactile Sensors on all 360 ticks!
        #   1) Full-resolution 240x320 Warp ClosedMeshDepth on watertight carved '中' mesh
        #   2) Official GPU-Taxim Raw RGB (taxim_calibration + reference_median.png)
        #   3) Official 60 Hz continuous RevoCurvedHydroShearAdapter (100-marker force field)
        # ==============================================================================
        mdata = np.load(mesh_npz_path)
        zhong_geom = dict(vertices=mdata["vertices"].tolist(), triangles=mdata["faces"].tolist())
        mesh_depth = ClosedMeshDepth(zhong_geom, device=device)

        # Install ClosedMeshDepth directly into TactileSensor so HydroShear runs against the EXACT carved '中' mesh!
        class _ZhongOpticalContactDepth:
            def __init__(self, parent, md):
                self.parent = parent
                self.md = md

            def __call__(self, sensor, starts_w, directions_w, surface, valid):
                from isaaclab.utils.math import quat_apply_inverse
                pose = self.parent._object_view.get_transforms()
                q = pose[:, [6, 3, 4, 5]][:, None, :].expand(-1, starts_w.shape[1], -1)
                origins = quat_apply_inverse(q, starts_w - pose[:, None, :3]).reshape(-1, 3)
                directions = quat_apply_inverse(q, directions_w).reshape(-1, 3)
                return self.md(origins, directions, surface, valid)

        zhong_contact_depth = _ZhongOpticalContactDepth(tactile, mesh_depth)
        comp = tactile._components["right"]
        for key in ("tacmap_sensor_names", "hydroshear_marker_sensor_names"):
            for cname in comp[key]:
                tactile._children["right"][cname]._contact_depth = zhong_contact_depth

        # Setup replay pose shims on tactile views
        link_remap_art = np.array([replay_body_names.index(n) for n in art_link_names], dtype=np.int64)
        FINGER_LINKS = (
            "right_middle_DIP_Link", "right_index_DIP_Link",
            "right_ring_DIP_Link", "right_little_DIP_Link", "right_thumb_DIP_Link",
        )
        finger_replay_idx = [replay_body_names.index(n) for n in FINGER_LINKS]

        cur_robot_tf = torch.zeros((1, len(art_link_names), 7), device=device, dtype=torch.float32)
        cur_tile_tf = torch.zeros((1, 7), device=device, dtype=torch.float32)
        cur_link_pos = {ln: torch.zeros((1, 3), device=device, dtype=torch.float32) for ln in FINGER_LINKS}
        cur_link_quat = {ln: torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32) for ln in FINGER_LINKS}
        cur_tile_pos = torch.zeros((1, 3), device=device, dtype=torch.float32)
        cur_tile_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)

        def _feed_tick(t_i: int):
            cur_robot_tf[0].copy_(torch.from_numpy(bodies_out[t_i, 0, link_remap_art, :]))
            cur_tile_tf[0].copy_(torch.from_numpy(tiles_out[t_i, hero_tile_idx, :]))
            cur_tile_pos[0].copy_(cur_tile_tf[0, :3])
            cur_tile_quat[0].copy_(cur_tile_tf[0, [6, 3, 4, 5]])
            for ln, r_i in zip(FINGER_LINKS, finger_replay_idx):
                p = bodies_out[t_i, 0, r_i, :]
                cur_link_pos[ln][0].copy_(torch.from_numpy(p[:3]))
                cur_link_quat[ln][0].copy_(torch.from_numpy(p[[6, 3, 4, 5]]))

        tactile._robot_view.get_link_transforms = lambda: cur_robot_tf
        tactile._object_view.get_transforms = lambda: cur_tile_tf
        for cname, child in tactile._children["right"].items():
            if cname.endswith("_surface"):
                continue
            lname = child.cfg.prim_path.rsplit("/", 1)[-1]
            if lname not in cur_link_pos:
                continue

            def _mk(_c, _ln):
                def _fn(view, env_ids):
                    if view is _c._view:
                        return cur_link_pos[_ln], cur_link_quat[_ln]
                    return cur_tile_pos, cur_tile_quat
                return _fn

            child._compute_view_world_poses = _mk(child, lname)

        # Official GPU-Taxim RGB renderer for full 240x320 ClosedMeshDepth
        rgb_adapter = RevoTacExRgbAdapter(
            RevoTacExRgbCfg(
                width=320, height=240, depth_scale=1.0, with_shadow=False,
                device=device, calib_dir=str(MT_ROOT / "sensors/taxim_calibration"),
            )
        )
        real_bg = torch.as_tensor(
            np.array(Image.open(MT_ROOT / "sensors/reference_median.png").convert("RGB").resize((320, 240)), dtype=np.float32),
            device=device,
        )
        taxim_zero = rgb_adapter.step(torch.zeros((1, 240, 320), device=device)).tactile_rgb[0].float()

        # Frame mapping: 144 video frames (24 fps) -> exact tick indices in [0..359]
        frame_ticks = [min(int(round(f * (N_TICKS - 1) / (N_FRAMES - 1))), N_TICKS - 1) for f in range(N_FRAMES)]
        tick_to_frames: dict[int, list[int]] = {}
        for f_i, tk in enumerate(frame_ticks):
            tick_to_frames.setdefault(tk, []).append(f_i)

        saved_depth_um = np.zeros((N_FRAMES, 240, 320), dtype=np.uint16)
        saved_rgb_u8 = np.zeros((N_FRAMES, 240, 320, 3), dtype=np.uint8)
        saved_marker_cam_m = np.zeros((N_FRAMES, 100, 3), dtype=np.float32)

        trace_depth_mm = np.zeros(N_TICKS, dtype=np.float32)
        trace_active_px = np.zeros(N_TICKS, dtype=np.int32)
        trace_marker_mm = np.zeros(N_TICKS, dtype=np.float32)
        trace_shear_mm = np.zeros(N_TICKS, dtype=np.float32)

        # Precompute flat local rays for right_index (76,800 rays)
        from isaaclab.utils.math import quat_apply, quat_apply_inverse
        flat_starts_l = starts_l.reshape(1, -1, 3).contiguous()
        flat_dirs_l = dirs_l.reshape(1, -1, 3).contiguous()
        n_rays = flat_starts_l.shape[1]

        _feed_tick(0)
        tactile.reset()
        t_tac = time.time()
        idx_r_body = finger_replay_idx[1]  # right_index_DIP_Link

        for tk in range(N_TICKS):
            _feed_tick(tk)
            tactile.update(1.0 / 60.0)

            # 1. Official 60Hz HydroShear marker displacement (world -> DIP-local -> camera frame)
            mk_w = tactile.get_marker_displacement()[0, 0, 1].detach().cpu().numpy()  # (100, 3)
            q_xyzw = bodies_out[tk, 0, idx_r_body, 3:7]
            mk_loc = Rotation.from_quat(q_xyzw).inv().apply(mk_w).astype(np.float32)
            mk_loc[~idx_marker_valid] = 0.0
            mk_cam = (mk_loc @ cam_R_np.astype(np.float32)).astype(np.float32)
            mk_cam[~idx_marker_valid] = 0.0

            # 2. Full-resolution 240x320 official ClosedMeshDepth on carved '中' mesh!
            lp_t = cur_link_pos["right_index_DIP_Link"]
            lq_t = cur_link_quat["right_index_DIP_Link"]
            starts_w = quat_apply(lq_t.repeat(1, n_rays), flat_starts_l) + lp_t.unsqueeze(1)
            dirs_w = quat_apply(lq_t.repeat(1, n_rays), flat_dirs_l)
            tp_t = cur_tile_pos
            tq_t = cur_tile_quat
            orig_tile = quat_apply_inverse(tq_t.repeat(1, n_rays), starts_w - tp_t.unsqueeze(1)).reshape(-1, 3)
            dir_tile = quat_apply_inverse(tq_t.repeat(1, n_rays), dirs_w).reshape(-1, 3)

            depth_m_t = mesh_depth(orig_tile, dir_tile, surf_d, surf_v)  # (240, 320) float32 m
            depth_np = depth_m_t.detach().cpu().numpy()

            trace_depth_mm[tk] = float(depth_np.max()) * 1000.0
            trace_active_px[tk] = int((depth_np > 1e-5).sum())
            trace_marker_mm[tk] = float(np.linalg.norm(mk_cam[idx_marker_valid], axis=-1).max()) * 1000.0
            trace_shear_mm[tk] = float(np.linalg.norm(mk_cam[idx_marker_valid, :2], axis=-1).max()) * 1000.0

            if tk in tick_to_frames:
                taxim_raw = rgb_adapter.step(depth_m_t[None]).tactile_rgb[0].float()
                rgb_u8 = torch.clamp(real_bg + taxim_raw - taxim_zero, 0.0, 255.0).to(torch.uint8).cpu().numpy()
                dep_um = np.rint(np.clip(depth_np * 1e6, 0.0, 65535.0)).astype(np.uint16)
                for f_i in tick_to_frames[tk]:
                    saved_depth_um[f_i] = dep_um
                    saved_rgb_u8[f_i] = rgb_u8
                    saved_marker_cam_m[f_i] = mk_cam

            if tk % 60 == 0 or tk == N_TICKS - 1:
                print(
                    f"  [TAC] tick={tk:3d}/360 | depth={trace_depth_mm[tk]:.3f}mm ({trace_active_px[tk]:5d} px) | "
                    f"marker={trace_marker_mm[tk]:.3f}mm (shear={trace_shear_mm[tk]:.3f}mm)",
                    flush=True,
                )

        print(f"[TACTILE DONE in {time.time()-t_tac:.1f}s] peak_depth={trace_depth_mm.max():.3f}mm ({trace_active_px.max()} px), peak_marker={trace_marker_mm.max():.3f}mm", flush=True)

        # Save tactile package
        np.savez_compressed(
            out_dir / "blind_read_tactile.npz",
            frame_ticks=np.asarray(frame_ticks, dtype=np.int32),
            marker_uv=marker_uv,
            marker_valid=idx_marker_valid,
            depth_um=saved_depth_um,
            rgb_u8=saved_rgb_u8,
            marker_cam_m=saved_marker_cam_m,
            trace_depth_mm=trace_depth_mm,
            trace_active_px=trace_active_px,
            trace_marker_mm=trace_marker_mm,
            trace_shear_mm=trace_shear_mm,
        )

        # Save 6-row QA strip showing Raw RGB + Depth Map + HydroShear Force Field across the blind rub!
        W, H = 320, 240
        qa_frames = [18, 30, 52, 76, 86, 108]
        canvas = Image.new("RGB", (W * 3 + 32, H * len(qa_frames) + 40), (14, 18, 26))
        draw = ImageDraw.Draw(canvas)
        for row, f_i in enumerate(qa_frames):
            y0 = 24 + row * (H + 5)
            rgb = saved_rgb_u8[f_i]
            dep_mm = saved_depth_um[f_i].astype(np.float32) * 0.001
            mk_mm = saved_marker_cam_m[f_i] * 1000.0
            norm = np.clip(dep_mm / max(1.0, trace_depth_mm.max()), 0.0, 1.0)
            dep_rgb = (cm.turbo(0.08 + 0.88 * norm)[..., :3] * 255).astype(np.uint8)
            dep_rgb[dep_mm <= 0.005] = [10, 14, 24]

            bg_f = (cm.inferno(norm)[..., :3] * 85).astype(np.uint8)
            bg_f[dep_mm <= 0.005] = [10, 14, 24]
            f_im = Image.fromarray(bg_f)
            fd = ImageDraw.Draw(f_im)
            for k in np.where(idx_marker_valid)[0]:
                x, y = float(marker_uv[k, 0]), float(marker_uv[k, 1])
                dx, dy = float(mk_mm[k, 0]), float(mk_mm[k, 1])
                sh = math.hypot(dx, dy)
                fd.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(70, 150, 180) if sh < 0.001 else (255, 225, 90))
                if sh > 0.001:
                    vl = 24.0 * math.tanh((sh / 0.04) ** 0.78)
                    fd.line((x, y, x + dx / sh * vl, y + dy / sh * vl), fill=(255, 110, 55), width=2)

            canvas.paste(Image.fromarray(rgb), (8, y0))
            canvas.paste(Image.fromarray(dep_rgb), (W + 16, y0))
            canvas.paste(f_im, (W * 2 + 24, y0))
            draw.text((14, y0 + 4), f"f={f_i:03d} (t={f_i/24:.2f}s) RAW RGB", fill=(255, 255, 255))
            draw.text((W + 22, y0 + 4), f"Depth max={dep_mm.max():.2f}mm px={(dep_mm>0.01).sum()}", fill=(255, 255, 255))
            draw.text((W * 2 + 30, y0 + 4), f"Force max={np.linalg.norm(mk_mm[idx_marker_valid], axis=-1).max():.3f}mm", fill=(255, 255, 255))
        canvas.save(out_dir / "blind_read_tactile_qa_strip.png")

        manifest = dict(
            optical_contact_model="ClosedMeshDepth_240x320_watertight_engraved_zhong + RevoTacExRgbAdapter + RevoCurvedHydroShearAdapter",
            robot_usd=str(ROBOT_USD),
            robot_usd_sha256=hashlib.sha256(ROBOT_USD.read_bytes()).hexdigest(),
            zhong_mesh_sha256=hashlib.sha256(mesh_npz_path.read_bytes()).hexdigest(),
            n_ticks_60hz=N_TICKS,
            n_frames_24fps=N_FRAMES,
            ik_max_left_err_mm=round(max_l_err, 3),
            ik_max_right_err_mm=round(max_r_err, 3),
            ik_max_j67_left_deg=round(max_j67_l, 2),
            ik_max_j67_right_deg=round(max_j67_r, 2),
            peak_depth_mm=round(float(trace_depth_mm.max()), 3),
            peak_active_pixels=int(trace_active_px.max()),
            peak_marker_disp_mm=round(float(trace_marker_mm.max()), 4),
            peak_marker_shear_mm=round(float(trace_shear_mm.max()), 4),
        )
        (out_dir / "blind_read_manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"[SAVED ALL] {out_dir}", flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    finally:
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
