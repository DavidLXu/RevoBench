"""Extract official RevoBench visuotactile streams (RGB, Depth, HydroShear Marker Force Field)
from the verified 60 Hz Mahjong rigid-body replay using unmodified TactileSensor + optical_geometry.

Usage (on an IsaacLab GPU host):
  CUDA_VISIBLE_DEVICES=0 $ISAACLAB_PYTHON extract_tactile_replay.py \
      --replay $REVOBENCH_ROOT/outputs/mahjong_draw_run/replay.npz \
      --manifest $REVOBENCH_ROOT/outputs/mahjong_draw_run/manifest.json \
      --output $REVOBENCH_ROOT/outputs/mahjong_tactile_studio_20261129/pilot_ev0 \
      --events 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--replay", required=True, help="Path to replay.npz")
    p.add_argument("--manifest", required=True, help="Path to manifest.json")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--events", default="0,1,6,11,15", help="Comma-separated event indices to evaluate")
    p.add_argument("--shots-json", default="", help="Optional JSON defining film frames to save full images for")
    p.add_argument("--asset-root", default="", help="Optional override asset_root for tactile sensor calibration")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


# Exact 30-second studio film shot table (must match outputs/mahjong_studio_guard_escort_v2_20261129/timeline.py)
DEFAULT_SHOTS = [
    ("orbit", 84, 0, 0, 190),
    ("rub", 98, 0, 191, 427),
    ("turn", 88, 0, 428, 840),
    ("east", 65, 1, 406, 740),
    ("lower", 91, 6, 72, 259),
    ("west", 90, 11, 385, 666),
    ("line", 121, 15, 188, 504),
    ("rise", 83, 15, 504, 546),
]

TILE_W = 0.030
TILE_L = 0.040
TILE_H = 0.020
FINGERS_BACKEND = ("middle", "index", "ring", "pinky", "thumb")
FINGER_LINKS = (
    "right_middle_DIP_Link",
    "right_index_DIP_Link",
    "right_ring_DIP_Link",
    "right_little_DIP_Link",
    "right_thumb_DIP_Link",
)


def main():
    args = _parse_args()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    event_ids = [int(x.strip()) for x in args.events.split(",") if x.strip()]

    # Boot IsaacSim headless before importing isaaclab / revobench sensors
    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher(headless=True)
    simulation_app = app_launcher.app

    try:
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from scipy.spatial.transform import Rotation

        from revobench.core.contracts import robot_profile
        from revobench.core.paths import MT_ROOT, ROBOT_USD
        from revobench.robots.articulation import make_robot_config
        from revobench.sensors.tactile.tactile_cfg import make_tactile_cfg
        from revobench.sensors.tactile.nested_sensor import NestedTactileSensor
        from revobench.sensors.optical_geometry.install import install as install_optical_geometry

        device = args.device
        replay_path = Path(args.replay).resolve()
        manifest_path = Path(args.manifest).resolve()
        replay = np.load(replay_path, allow_pickle=False)
        manifest = json.loads(manifest_path.read_text())

        bodies = replay["bodies"]  # (T, 4, 66, 7) [x,y,z, qx,qy,qz,qw]
        tiles = replay["tiles"]    # (T, 96, 7) [x,y,z, qx,qy,qz,qw]
        replay_body_names = [str(x) for x in replay["body_names"].tolist()]
        tile_paths = [str(x) for x in replay["tile_paths"].tolist()]
        events = replay["events"]  # (16, 4) [seat, round, start, end]
        targets = [tile_paths.index(p) for p in manifest["specified_draw_order"]]

        # Load calibrated marker layout (camera rotations + valid masks + pixel UVs)
        active_asset_root = Path(args.asset_root).resolve() if args.asset_root else MT_ROOT
        marker_npz_path = active_asset_root / "sensors/right/marker_positions/vitai_4fingers/marker_positions.npz"
        mp = np.load(marker_npz_path, allow_pickle=False)
        marker_uv = np.asarray(mp["pixels_distorted"], dtype=np.float32)  # (100, 2)
        dist_valid = np.asarray(mp["distortion_valid"], dtype=bool)
        marker_valid = np.zeros((5, 100), dtype=bool)
        cam_rot_link = np.zeros((5, 3, 3), dtype=np.float32)
        for fi, fname in enumerate(FINGERS_BACKEND):
            methods = np.asarray(mp[f"{fname}_method"]).astype(str)
            mray_valid = np.asarray(mp[f"{fname}_marker_ray_valid"], dtype=bool)
            marker_valid[fi] = dist_valid & (methods == "ray_hit") & mray_valid
            cam_rot_link[fi] = np.asarray(mp[f"{fname}_camera_rotation_link"], dtype=np.float32)

        # Build minimal 1-env IsaacLab stage with official RevoTron + exact MahjongTile collider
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

        # Exact authored collision box of a mahjong tile (TILE_W=0.030, TILE_L=0.040, TILE_H=0.020)
        tile_cfg = RigidObjectCfg(
            prim_path="/World/envs/env_.*/MahjongTile",
            spawn=sim_utils.CuboidCfg(
                size=(TILE_W, TILE_L, TILE_H),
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
            hands=("right",),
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

        env_stub = SimpleNamespace(
            sim=sim,
            scene=scene,
            device=device,
            output_dir=out_dir,
            tactile_sensors={"mahjong_tile": tactile},
        )

        print("[STEP] Calling sim.reset()...", flush=True)
        sim.reset()
        print("[STEP] sim.reset() done. Calling scene.reset()...", flush=True)
        scene.reset()
        print("[STEP] scene.reset() done. Calling install_optical_geometry()...", flush=True)
        install_optical_geometry(env_stub)
        print("[STEP] install_optical_geometry() done. Running warmup...", flush=True)

        # Warmup one tick on the initialized stage so silicone surface references & object point cloud cache cleanly
        tactile.update(1.0 / 60.0)
        print("[STEP] warmup update done. get_depth()...", flush=True)
        _ = tactile.get_depth()
        print("[STEP] warmup get_depth done. get_rgb()...", flush=True)
        _ = tactile.get_rgb()
        print("[STEP] warmup get_rgb done. get_marker_displacement()...", flush=True)
        _ = tactile.get_marker_displacement()
        print("[STEP] warmup all done!", flush=True)

        # Map replay body names -> articulation link order
        art_link_names = list(tactile._robot_view.shared_metatype.link_names)
        link_remap = np.array([replay_body_names.index(n) for n in art_link_names], dtype=np.int64)
        finger_replay_indices = [replay_body_names.index(n) for n in FINGER_LINKS]
        print(f"[INFO] Mapped {len(art_link_names)} articulation links from replay.npz")

        # Live replay pose state (GPU tensors updated before each tick)
        cur_robot_transforms = torch.zeros((1, len(art_link_names), 7), device=device, dtype=torch.float32)
        cur_tile_transform = torch.zeros((1, 7), device=device, dtype=torch.float32)
        cur_link_pos_w: dict[str, torch.Tensor] = {}
        cur_link_quat_wxyz: dict[str, torch.Tensor] = {}
        for lname in FINGER_LINKS:
            cur_link_pos_w[lname] = torch.zeros((1, 3), device=device, dtype=torch.float32)
            cur_link_quat_wxyz[lname] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
        cur_tile_pos_w = torch.zeros((1, 3), device=device, dtype=torch.float32)
        cur_tile_quat_wxyz = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)

        def _set_replay_frame(t_idx: int, seat: int, tile_idx: int):
            b_np = bodies[t_idx, seat, link_remap, :]  # (B, 7) [x,y,z, qx,qy,qz,qw]
            t_np = tiles[t_idx, tile_idx, :]           # (7,)   [x,y,z, qx,qy,qz,qw]
            cur_robot_transforms[0].copy_(torch.from_numpy(b_np))
            cur_tile_transform[0].copy_(torch.from_numpy(t_np))
            cur_tile_pos_w[0].copy_(cur_tile_transform[0, :3])
            cur_tile_quat_wxyz[0].copy_(cur_tile_transform[0, [6, 3, 4, 5]])
            for lname, r_idx in zip(FINGER_LINKS, finger_replay_indices):
                p = bodies[t_idx, seat, r_idx, :]
                cur_link_pos_w[lname][0].copy_(torch.from_numpy(p[:3]))
                cur_link_quat_wxyz[lname][0].copy_(torch.from_numpy(p[[6, 3, 4, 5]]))

        # Attach replay pose shims to robot_view, object_view, and child ray-caster object sensors
        tactile._robot_view.get_link_transforms = lambda: cur_robot_transforms
        tactile._object_view.get_transforms = lambda: cur_tile_transform

        for child_name, child in tactile._children["right"].items():
            if child_name.endswith("_surface"):
                continue  # static local-frame silicone reference already cached!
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

        # Build set of physics ticks needed for film frames (so we save full 240x320 images for those frames!)
        shots = json.loads(Path(args.shots_json).read_text()) if args.shots_json else DEFAULT_SHOTS
        film_frame_map: dict[tuple[int, int], list[int]] = {}  # (ev, t) -> [film_frame_idx, ...]
        film_meta = []
        f_cursor = 0
        for s_name, n_frames, s_ev, first_lf, last_lf in shots:
            seat, rnd, s_start, s_end = [int(x) for x in events[s_ev]]
            for local_i in range(n_frames):
                u = local_i / (n_frames - 1) if n_frames > 1 else 0.0
                t_idx = min(s_start + int(round(first_lf + (last_lf - first_lf) * u)), len(bodies) - 1)
                film_frame_map.setdefault((int(s_ev), int(t_idx)), []).append(f_cursor)
                film_meta.append(
                    dict(
                        film_frame=f_cursor,
                        shot=s_name,
                        event=int(s_ev),
                        seat=seat,
                        round=rnd,
                        tick=int(t_idx),
                        local_tick=int(t_idx - s_start),
                        target_tile=tile_paths[targets[s_ev]],
                    )
                )
                f_cursor += 1

        n_film_frames = f_cursor
        saved_depth = np.zeros((n_film_frames, 5, 240, 320), dtype=np.float32)
        saved_rgb = np.zeros((n_film_frames, 5, 240, 320, 3), dtype=np.uint8)
        saved_marker_local = np.zeros((n_film_frames, 5, 100, 3), dtype=np.float32)
        saved_marker_cam = np.zeros((n_film_frames, 5, 100, 3), dtype=np.float32)
        saved_mask = np.zeros((n_film_frames,), dtype=bool)

        event_reports = {}
        traces_60hz = {}

        t0 = time.time()
        for ev in event_ids:
            seat, rnd, s_start, s_end = [int(x) for x in events[ev]]
            s_end = min(s_end, len(bodies))
            ti = targets[ev]
            tpath = tile_paths[ti]
            n_ticks = s_end - s_start
            print(f"\n[EVENT {ev}] seat={seat} round={rnd} ticks={s_start}..{s_end} ({n_ticks} @ 60Hz) target={tpath}")

            # Reset HydroShear history cleanly at event start
            _set_replay_frame(s_start, seat, ti)
            tactile.reset()

            # Per-tick 60 Hz summary arrays (5 fingers)
            max_depth_mm_trace = np.zeros((n_ticks, 5), dtype=np.float32)
            active_px_trace = np.zeros((n_ticks, 5), dtype=np.int32)
            max_marker_mm_trace = np.zeros((n_ticks, 5), dtype=np.float32)
            max_shear_mm_trace = np.zeros((n_ticks, 5), dtype=np.float32)
            max_normal_mm_trace = np.zeros((n_ticks, 5), dtype=np.float32)

            ev_t0 = time.time()
            for lf in range(n_ticks):
                t_idx = s_start + lf
                _set_replay_frame(t_idx, seat, ti)
                tactile.update(1.0 / 60.0)

                depth_t = tactile.get_depth()[0, 0]                # (5, 240, 320) float32 m
                marker_w_t = tactile.get_marker_displacement()[0, 0]  # (5, 100, 3) float32 world m

                depth_np = depth_t.detach().cpu().numpy()
                marker_w_np = marker_w_t.detach().cpu().numpy()

                # Rotate world marker displacement into DIP-link local frame & camera frame
                marker_loc = np.zeros_like(marker_w_np)
                marker_cam = np.zeros_like(marker_w_np)
                for fi, r_idx in enumerate(finger_replay_indices):
                    q_xyzw = bodies[t_idx, seat, r_idx, 3:7]
                    rot_inv = Rotation.from_quat(q_xyzw).inv()
                    loc = rot_inv.apply(marker_w_np[fi]).astype(np.float32)
                    loc[~marker_valid[fi]] = 0.0
                    marker_loc[fi] = loc
                    cam = (loc @ cam_rot_link[fi]).astype(np.float32)
                    cam[~marker_valid[fi]] = 0.0
                    marker_cam[fi] = cam

                # Record 60 Hz traces
                max_depth_mm_trace[lf] = depth_np.max(axis=(1, 2)) * 1000.0
                active_px_trace[lf] = (depth_np > 1e-6).sum(axis=(1, 2))
                disp_norm = np.linalg.norm(marker_cam, axis=-1) * 1000.0  # (5, 100) mm
                shear_norm = np.linalg.norm(marker_cam[..., :2], axis=-1) * 1000.0
                normal_abs = np.abs(marker_cam[..., 2]) * 1000.0
                max_marker_mm_trace[lf] = disp_norm.max(axis=1)
                max_shear_mm_trace[lf] = shear_norm.max(axis=1)
                max_normal_mm_trace[lf] = normal_abs.max(axis=1)

                # Only render/store full Taxim RGB on frames used in the film (or if no film frame, every 10th)
                film_indices = film_frame_map.get((ev, t_idx))
                if film_indices:
                    rgb_t = tactile.get_rgb()[0, 0]  # (5, 3, 240, 320) [0, 1]
                    rgb_np = np.clip(np.rint(rgb_t.detach().cpu().numpy().transpose(0, 2, 3, 1) * 255.0), 0, 255).astype(np.uint8)
                    for ff in film_indices:
                        saved_depth[ff] = depth_np
                        saved_rgb[ff] = rgb_np
                        saved_marker_local[ff] = marker_loc
                        saved_marker_cam[ff] = marker_cam
                        saved_mask[ff] = True

                if lf % 200 == 0 or lf == n_ticks - 1:
                    print(
                        f"  lf={lf:4d}/{n_ticks} | depth_mm(mid/idx/thb)="
                        f"{max_depth_mm_trace[lf,0]:.2f}/{max_depth_mm_trace[lf,1]:.2f}/{max_depth_mm_trace[lf,4]:.2f} | "
                        f"marker_mm(mid/idx/thb)="
                        f"{max_marker_mm_trace[lf,0]:.2f}/{max_marker_mm_trace[lf,1]:.2f}/{max_marker_mm_trace[lf,4]:.2f}",
                        flush=True,
                    )

            ev_dt = time.time() - ev_t0
            finger_summary = {}
            for fi, fname in enumerate(FINGERS_BACKEND):
                finger_summary[fname] = dict(
                    contact_ticks=int((max_depth_mm_trace[:, fi] > 0.02).sum()),
                    max_depth_mm=float(max_depth_mm_trace[:, fi].max()),
                    peak_depth_local_tick=int(np.argmax(max_depth_mm_trace[:, fi])),
                    max_active_pixels=int(active_px_trace[:, fi].max()),
                    max_marker_disp_mm=float(max_marker_mm_trace[:, fi].max()),
                    max_marker_shear_mm=float(max_shear_mm_trace[:, fi].max()),
                    max_marker_normal_mm=float(max_normal_mm_trace[:, fi].max()),
                    peak_marker_local_tick=int(np.argmax(max_marker_mm_trace[:, fi])),
                    valid_markers=int(marker_valid[fi].sum()),
                )
            event_reports[str(ev)] = dict(
                event=ev,
                seat=seat,
                round=rnd,
                start_tick=s_start,
                end_tick=s_end,
                target_tile=tpath,
                elapsed_sec=round(ev_dt, 2),
                fingers=finger_summary,
            )
            traces_60hz[f"ev{ev}_max_depth_mm"] = max_depth_mm_trace
            traces_60hz[f"ev{ev}_active_px"] = active_px_trace
            traces_60hz[f"ev{ev}_max_marker_mm"] = max_marker_mm_trace
            traces_60hz[f"ev{ev}_max_shear_mm"] = max_shear_mm_trace
            traces_60hz[f"ev{ev}_max_normal_mm"] = max_normal_mm_trace

            print(f"[EVENT {ev} DONE in {ev_dt:.1f}s]")
            for fname in ("thumb", "index", "middle"):
                fs = finger_summary[fname]
                print(
                    f"  {fname:6s}: ticks={fs['contact_ticks']:4d}, max_depth={fs['max_depth_mm']:.3f}mm "
                    f"({fs['max_active_pixels']} px @ lf={fs['peak_depth_local_tick']}), "
                    f"max_marker={fs['max_marker_disp_mm']:.3f}mm (shear={fs['max_marker_shear_mm']:.3f}mm, "
                    f"normal={fs['max_marker_normal_mm']:.3f}mm @ lf={fs['peak_marker_local_tick']})"
                )

        # Save compact lossless-precision outputs (3 active fingers: middle=0, index=1, thumb=4)
        active_fi = np.array([0, 1, 4], dtype=np.int64)
        active_fingers = np.array([FINGERS_BACKEND[i] for i in active_fi])
        depth_3 = saved_depth[:, active_fi]          # (720, 3, 240, 320) float32 m
        rgb_3 = saved_rgb[:, active_fi]              # (720, 3, 240, 320, 3) uint8
        mk_loc_3 = saved_marker_local[:, active_fi]  # (720, 3, 100, 3) float32 m
        mk_cam_3 = saved_marker_cam[:, active_fi]    # (720, 3, 100, 3) float32 m
        mk_val_3 = marker_valid[active_fi]           # (3, 100) bool

        # Depth in micrometers uint16 (0.001 mm precision, up to 65.535 mm)
        depth_um_3 = np.rint(np.clip(depth_3 * 1e6, 0.0, 65535.0)).astype(np.uint16)

        # Store one idle RGB frame + only active-contact RGB frames to keep archive super compact
        idle_rgb_t = tactile.get_rgb()[0, 0]  # fallback; also compute true zero-depth RGB below
        # Grab any zero-depth frame per finger as canonical idle RGB
        rgb_active = (depth_um_3.max(axis=(2, 3)) > 0) & saved_mask[:, None]
        rgb_idle = np.zeros((3, 240, 320, 3), dtype=np.uint8)
        for j in range(3):
            idle_idxs = np.where((~rgb_active[:, j]) & saved_mask)[0]
            if len(idle_idxs) > 0:
                rgb_idle[j] = rgb_3[idle_idxs[0], j]
            else:
                rgb_idle[j] = rgb_3[0, j]
        act_f, act_j = np.where(rgb_active)
        rgb_active_frames = rgb_3[act_f, act_j]  # (K, 240, 320, 3) uint8

        np.savez_compressed(
            out_dir / "tactile_film_frames_compact.npz",
            fingers=active_fingers,
            marker_uv=marker_uv,
            marker_valid=mk_val_3,
            cam_rot_link=cam_rot_link[active_fi],
            saved_mask=saved_mask,
            depth_um=depth_um_3,
            rgb_idle_u8=rgb_idle,
            rgb_active_f=act_f.astype(np.int32),
            rgb_active_j=act_j.astype(np.int32),
            rgb_active_u8=rgb_active_frames,
            marker_local_m=mk_loc_3,
            marker_cam_m=mk_cam_3,
        )
        np.savez_compressed(out_dir / "tactile_traces_60hz.npz", fingers=np.array(FINGERS_BACKEND), **traces_60hz)

        report = dict(
            optical_contact_model=env_stub.optical_contact_model,
            robot_usd=str(ROBOT_USD),
            robot_usd_sha256=hashlib.sha256(ROBOT_USD.read_bytes()).hexdigest(),
            marker_layout=str(marker_npz_path),
            marker_layout_sha256=hashlib.sha256(marker_npz_path.read_bytes()).hexdigest(),
            replay_source=str(replay_path),
            tile_dimensions_m=[TILE_W, TILE_L, TILE_H],
            finger_order=list(FINGERS_BACKEND),
            events_processed=event_ids,
            film_frames_saved=int(saved_mask.sum()),
            total_elapsed_sec=round(time.time() - t0, 2),
            events=event_reports,
            film_meta=film_meta,
        )
        (out_dir / "tactile_manifest.json").write_text(json.dumps(report, indent=2))
        print(f"\n[SAVED] {out_dir} ({int(saved_mask.sum())} film frames, total {time.time() - t0:.1f}s)", flush=True)

    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        import os
        os._exit(1)
    finally:
        import os
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
