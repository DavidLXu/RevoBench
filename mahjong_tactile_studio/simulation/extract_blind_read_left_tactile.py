"""Extract official RevoBench LEFT-HAND visuotactile streams (L-MIDDLE, L-INDEX, L-THUMB)
for the 6.0-second Blind Tactile Mahjong Read shot using unmodified NestedTactileSensor + optical_geometry
with the exact zero-error replay pose shim from extract_tactile_replay.py.

Run on an IsaacLab GPU host:
  OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$REVOBENCH_ROOT/src \
      $ISAACLAB_PYTHON mahjong_tactile_studio/simulation/extract_blind_read_left_tactile.py
"""
from __future__ import annotations

import os
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FINGERS = ("middle", "index", "ring", "pinky", "thumb")
FINGER_LINKS = (
    "left_middle_DIP_Link",
    "left_index_DIP_Link",
    "left_ring_DIP_Link",
    "left_little_DIP_Link",
    "left_thumb_DIP_Link",
)
KEEP = ("middle", "index", "thumb")
KEEP_IDX = [FINGERS.index(f) for f in KEEP]


def main():
    repo_root = Path(os.environ.get("REVOBENCH_ROOT", "."))
    out_dir = repo_root / "outputs/mahjong_blind_read_20261129/shot_data"
    replay_path = out_dir / "blind_read_replay.npz"
    tac_r_path = out_dir / "blind_read_tactile.npz"

    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher(headless=True)
    _sim_app = app_launcher.app

    try:
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

        from scipy.spatial.transform import Rotation
        from revobench.core.contracts import robot_profile
        from revobench.core.paths import MT_ROOT
        from revobench.robots.articulation import make_robot_config
        from revobench.sensors.tactile.tactile_cfg import make_tactile_cfg
        from revobench.sensors.tactile.nested_sensor import NestedTactileSensor
        from revobench.sensors.optical_geometry.install import install as install_optical_geometry

        device = "cuda:0"
        shadow_root = repo_root / "outputs/mahjong_tactile_studio_20261129/thumb_fixed_asset_root"
        active_asset_root = shadow_root if shadow_root.exists() else MT_ROOT
        rep = np.load(replay_path, allow_pickle=True)
        tac_r = np.load(tac_r_path, allow_pickle=True)
        bodies = rep["bodies"]                      # (360, 4, 66, 7) [x,y,z,qx,qy,qz,qw]
        tiles = rep["tiles"]                        # (360, 96, 7)
        rep_bnames = [str(x) for x in rep["body_names"].tolist()]
        hero_tile_idx = int(rep["hero_tile_idx"])
        frame_ticks = tac_r["frame_ticks"].astype(np.int32)  # (144,)
        N_TICKS = bodies.shape[0]

        mp_l = np.load(active_asset_root / "sensors/left/marker_positions/vitai_4fingers/marker_positions.npz", allow_pickle=False)
        marker_uv = np.asarray(mp_l["pixels_distorted"], dtype=np.float32)  # (100, 2)
        dist_valid = np.asarray(mp_l["distortion_valid"], dtype=bool)
        marker_valid = np.zeros((3, 100), dtype=bool)
        cam_rot_link = np.zeros((3, 3, 3), dtype=np.float32)
        for j, fn in enumerate(KEEP):
            methods = np.asarray(mp_l[f"{fn}_method"]).astype(str)
            mray = np.asarray(mp_l[f"{fn}_marker_ray_valid"], dtype=bool)
            marker_valid[j] = dist_valid & (methods == "ray_hit") & mray
            cam_rot_link[j] = np.asarray(mp_l[f"{fn}_camera_rotation_link"], dtype=np.float32)

        sim_cfg = sim_utils.SimulationCfg(
            device=device,
            dt=1.0 / 60.0,
            render_interval=100000,
            enable_scene_query_support=True,
            log_dir=str(out_dir / "isaac_logs"),
        )
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(InteractiveSceneCfg(num_envs=1, env_spacing=3.0, replicate_physics=False))

        robot_cfg = make_robot_config("/World/envs/env_.*/Robot", profile=robot_profile())
        robot_cfg.spawn.activate_contact_sensors = True
        robot = Articulation(robot_cfg)
        scene.articulations["robot"] = robot

        tile_cfg = RigidObjectCfg(
            prim_path="/World/envs/env_.*/MahjongTile",
            spawn=sim_utils.CuboidCfg(
                size=(0.030, 0.040, 0.020),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
        )
        tile_obj = RigidObject(tile_cfg)
        scene.rigid_objects["tile"] = tile_obj
        scene.clone_environments(copy_from_source=False)

        tactile_cfg = make_tactile_cfg(
            robot_prim_path="/World/envs/env_.*/Robot",
            target_prim_paths=("/World/envs/env_.*/MahjongTile",),
            hands=("left",),
            pressure=False,
            depth=True,
            marker=True,
            rgb=True,
            marker_history="continuous",
            asset_root=str(active_asset_root),
        )
        tactile_cfg.class_type = NestedTactileSensor
        tactile = NestedTactileSensor(tactile_cfg)
        scene.sensors["tactile_tile"] = tactile

        import shutil
        opt_tmp = out_dir / "left_opt_tmp"
        if opt_tmp.exists():
            shutil.rmtree(opt_tmp)
        opt_tmp.mkdir(parents=True, exist_ok=True)
        env_stub = SimpleNamespace(
            sim=sim,
            scene=scene,
            device=device,
            output_dir=opt_tmp,
            tactile_sensors={"mahjong_tile": tactile},
        )
        sim.reset()
        scene.reset()
        install_optical_geometry(env_stub)

        tactile.update(1.0 / 60.0)
        _ = tactile.get_depth()
        _ = tactile.get_rgb()
        _ = tactile.get_marker_displacement()

        art_link_names = list(tactile._robot_view.shared_metatype.link_names)
        link_remap = np.array([rep_bnames.index(n) for n in art_link_names], dtype=np.int64)
        finger_replay_indices = [rep_bnames.index(n) for n in FINGER_LINKS]

        cur_robot_transforms = torch.zeros((1, len(art_link_names), 7), device=device, dtype=torch.float32)
        cur_tile_transform = torch.zeros((1, 7), device=device, dtype=torch.float32)
        cur_link_pos_w = {ln: torch.zeros((1, 3), device=device, dtype=torch.float32) for ln in FINGER_LINKS}
        cur_link_quat_wxyz = {ln: torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32) for ln in FINGER_LINKS}
        cur_tile_pos_w = torch.zeros((1, 3), device=device, dtype=torch.float32)
        cur_tile_quat_wxyz = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)

        def _set_frame(tk: int):
            b_np = bodies[tk, 0, link_remap, :]
            t_np = tiles[tk, hero_tile_idx, :]
            cur_robot_transforms[0].copy_(torch.from_numpy(b_np))
            cur_tile_transform[0].copy_(torch.from_numpy(t_np))
            cur_tile_pos_w[0].copy_(cur_tile_transform[0, :3])
            cur_tile_quat_wxyz[0].copy_(cur_tile_transform[0, [6, 3, 4, 5]])
            for ln, r_idx in zip(FINGER_LINKS, finger_replay_indices):
                p = bodies[tk, 0, r_idx, :]
                cur_link_pos_w[ln][0].copy_(torch.from_numpy(p[:3]))
                cur_link_quat_wxyz[ln][0].copy_(torch.from_numpy(p[[6, 3, 4, 5]]))

        tactile._robot_view.get_link_transforms = lambda: cur_robot_transforms
        tactile._object_view.get_transforms = lambda: cur_tile_transform

        for child_name, child in tactile._children["left"].items():
            if child_name.endswith("_surface"):
                continue
            link_name = child.cfg.prim_path.rsplit("/", 1)[-1]
            if link_name not in cur_link_pos_w:
                continue

            def _make_pose_fn(_child, _lname):
                def _pose_fn(view, env_ids):
                    if view is _child._view:
                        return cur_link_pos_w[_lname], cur_link_quat_wxyz[_lname]
                    return cur_tile_pos_w, cur_tile_quat_wxyz
                return _pose_fn

            child._compute_view_world_poses = _make_pose_fn(child, link_name)

        frame_map = {}
        for f_i, tk in enumerate(frame_ticks):
            frame_map.setdefault(int(tk), []).append(f_i)

        depth_um_out = np.zeros((144, 3, 240, 320), dtype=np.uint16)
        rgb_u8_out = np.zeros((144, 3, 240, 320, 3), dtype=np.uint8)
        marker_cam_out = np.zeros((144, 3, 100, 3), dtype=np.float32)

        trace_depth_mm = np.zeros((N_TICKS, 3), dtype=np.float32)
        trace_marker_mm = np.zeros((N_TICKS, 3), dtype=np.float32)
        trace_shear_mm = np.zeros((N_TICKS, 3), dtype=np.float32)

        # Reset HydroShear history cleanly on tick 0 pose!
        _set_frame(0)
        tactile.reset()
        t0 = time.time()

        for tk in range(N_TICKS):
            _set_frame(tk)
            tactile.update(1.0 / 60.0)
            dep_t = tactile.get_depth()                # (1, 1, 5, 240, 320) m
            mk_t = tactile.get_marker_displacement()   # (1, 1, 5, 100, 3) m link frame
            dep_np = dep_t[0, 0].cpu().numpy()
            mk_np = mk_t[0, 0].cpu().numpy()

            need_rgb = tk in frame_map
            rgb_np = tactile.get_rgb()[0, 0].cpu().numpy() if need_rgb else None

            for j, fi in enumerate(KEEP_IDX):
                d_mm = np.clip(dep_np[fi] * 1000.0, 0.0, 65.0)
                q_xyzw = bodies[tk, 0, finger_replay_indices[fi], 3:7]
                mk_loc = Rotation.from_quat(q_xyzw).inv().apply(mk_np[fi]).astype(np.float32)
                mv = marker_valid[j]
                mk_loc[~mv] = 0.0
                mk_cam = (mk_loc @ cam_rot_link[j]).astype(np.float32)
                mk_cam[~mv] = 0.0
                mag_mm = np.linalg.norm(mk_cam[mv] * 1000.0, axis=-1)
                sh_mm = np.linalg.norm(mk_cam[mv, :2] * 1000.0, axis=-1)
                trace_depth_mm[tk, j] = float(d_mm.max())
                trace_marker_mm[tk, j] = float(mag_mm.max()) if len(mag_mm) else 0.0
                trace_shear_mm[tk, j] = float(sh_mm.max()) if len(sh_mm) else 0.0

                if need_rgb:
                    r_img = rgb_np[fi]
                    if r_img.ndim == 3 and r_img.shape[0] == 3:
                        r_img = np.transpose(r_img, (1, 2, 0))
                    if r_img.dtype != np.uint8:
                        r_img = np.clip(r_img * (255.0 if r_img.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
                    for f_i in frame_map[tk]:
                        depth_um_out[f_i, j] = np.clip(np.rint(dep_np[fi] * 1e6), 0, 65535).astype(np.uint16)
                        rgb_u8_out[f_i, j] = r_img
                        marker_cam_out[f_i, j] = mk_cam.astype(np.float32)

            if tk % 60 == 0 or tk == N_TICKS - 1:
                print(
                    f"  [L-TAC] tk={tk:3d}/360 | "
                    f"MID={trace_depth_mm[tk,0]:.3f}mm/{trace_marker_mm[tk,0]:.3f}mm | "
                    f"IDX={trace_depth_mm[tk,1]:.3f}mm/{trace_marker_mm[tk,1]:.3f}mm | "
                    f"THB={trace_depth_mm[tk,2]:.3f}mm/{trace_marker_mm[tk,2]:.3f}mm",
                    flush=True,
                )

        out_npz = out_dir / "blind_read_left_tactile.npz"
        np.savez_compressed(
            out_npz,
            fingers=np.array(KEEP),
            frame_ticks=frame_ticks,
            marker_uv=marker_uv,
            marker_valid=marker_valid,
            depth_um=depth_um_out,
            rgb_u8=rgb_u8_out,
            marker_cam_m=marker_cam_out,
            trace_depth_mm=trace_depth_mm,
            trace_marker_mm=trace_marker_mm,
            trace_shear_mm=trace_shear_mm,
        )
        print(f"[SAVED LEFT TACTILE] {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB in {time.time() - t0:.1f}s)", flush=True)
    except Exception:
        traceback.print_exc()
        os._exit(1)
    finally:
        os._exit(0)


if __name__ == "__main__":
    main()
