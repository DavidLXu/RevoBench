"""Render the 6.0-second (144 frames @ 24fps) Blind Tactile Mahjong Read shot in Blender Cycles,
matching the exact studio lighting, materials, felt table, and RevoTron meshes of studio.py,
while replacing the hero tile with our real 3D watertight carved crimson '中' mesh.

Usage:
  blender --background --python render_blind_read_blender.py -- --frames 0,30,76,114,136 --out qa_blender
  blender --background --python render_blind_read_blender.py -- --frames 0-143 --out frames
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

REPO_ROOT = Path(os.environ.get("REVOBENCH_ROOT", "."))
BLIND_ROOT = REPO_ROOT / "outputs/mahjong_blind_read_20261129"
STUDIO_ROOT = REPO_ROOT / "outputs/mahjong_studio_guard_escort_v2_20261129"
sys.path.insert(0, str(STUDIO_ROOT.parents[1] / "tools"))
import demo_mahjong_draw as demo

# Load blind-read 60Hz replay + 144-frame tick map + watertight carved '中' mesh
rep = np.load(BLIND_ROOT / "blind_read_replay.npz")
bodies = rep["bodies"]          # (360, 4, 66, 7)
tiles = rep["tiles"]            # (360, 96, 7)
links = rep["body_names"].tolist()
paths = rep["tile_paths"].tolist()
hero_tile_idx = int(rep["hero_tile_idx"])

tac = np.load(BLIND_ROOT / "blind_read_tactile.npz")
frame_ticks = tac["frame_ticks"].tolist()  # length 144

zhong_npz = np.load(BLIND_ROOT / "zhong_tile_mesh.npz")
z_verts = zhong_npz["vertices"]            # (V, 3)
z_faces = zhong_npz["faces"]               # (F, 3)
z_mats = zhong_npz["face_materials"]       # (F,) 0=ivory, 1=blue, 2=vermilion

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def override(m, **settings):
    b = m.node_tree.nodes.get("Principled BSDF")
    for name, val in settings.items():
        b.inputs[name].default_value = val


def mat(name, color, rough=0.4, metal=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    override(m, **{"Base Color": (*color, 1), "Roughness": rough, "Metallic": metal, "Coat Weight": coat, "Coat Roughness": 0.14})
    return m


def noise(m, scale, distance, strength):
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 2
    tex = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tex.outputs["Object"], n.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = distance
    bump.inputs["Strength"].default_value = strength
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])


folder = STUDIO_ROOT / "mesh"
info = json.loads((folder / "scene.json").read_text())
mats = {}
for name, spec in info["materials"].items():
    c = spec.get("diffuseColor", [0.3, 0.35, 0.36])
    rough = spec.get("roughness", 0.45)
    metal = spec.get("metallic", 0.0)
    m = mat(name, c, rough, metal)
    mats[name] = m
    if spec.get("texture"):
        img = bpy.data.images.load(str(folder / spec["texture"]), check_existing=True)
        tex = m.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = img
        m.node_tree.links.new(tex.outputs["Color"], m.node_tree.nodes.get("Principled BSDF").inputs["Base Color"])
    if "silver_10077" in name:
        override(m, **{"Base Color": (0.60, 0.66, 0.70, 1), "Metallic": 0.54, "Roughness": 0.29, "Coat Weight": 0.21})
    if "black_pc" in name:
        override(m, **{"Base Color": (0.009, 0.017, 0.023, 1), "Roughness": 0.27, "Coat Weight": 0.38})
    if "display_white" in name:
        override(m, **{"Emission Color": (0.73, 0.89, 1, 1), "Emission Strength": 0.6})

mats.update(
    CamelFelt=mat("Pool green | wool", (0.012, 0.078, 0.057), 0.89),
    MatteBlackRim=mat("Graphite edge", (0.025, 0.036, 0.041), 0.29, 0.45, 0.22),
    WalnutApron=mat("Smoked walnut", (0.14, 0.059, 0.028), 0.37, 0.06, 0.16),
    RoomFloor=mat("Midnight studio", (0.033, 0.049, 0.056), 0.52, 0.08),
    ConsoleChrome=mat("Brushed nickel", (0.50, 0.53, 0.49), 0.23, 0.85),
    ConsoleDark=mat("Console enamel", (0.015, 0.022, 0.024), 0.26, 0.32, 0.35),
)
noise(mats["CamelFelt"], 1800, 0.00010, 0.18)
override(mats["CamelFelt"], **{"Sheen Weight": 0.07})
felt = mats["CamelFelt"]
nodes = felt.node_tree.nodes
edges = felt.node_tree.links
fiber = nodes.new("ShaderNodeTexNoise")
fiber.inputs["Scale"].default_value = 940
fiber.inputs["Detail"].default_value = 1.8
coord = nodes.new("ShaderNodeTexCoord")
edges.new(coord.outputs["Object"], fiber.inputs["Vector"])
ramp = nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.009, 0.057, 0.041, 1)
ramp.color_ramp.elements[1].color = (0.023, 0.103, 0.077, 1)
edges.new(fiber.outputs["Fac"], ramp.inputs[0])
edges.new(ramp.outputs[0], nodes.get("Principled BSDF").inputs["Base Color"])

wood = mats["WalnutApron"]
nt = wood.node_tree
tex = nt.nodes.new("ShaderNodeTexCoord")
grain = nt.nodes.new("ShaderNodeVectorMath")
grain.operation = "MULTIPLY"
grain.inputs[1].default_value = (10, 13, 170)
nt.links.new(tex.outputs["Object"], grain.inputs[0])
wnoise = nt.nodes.new("ShaderNodeTexNoise")
nt.links.new(grain.outputs[0], wnoise.inputs[0])
tint = nt.nodes.new("ShaderNodeValToRGB")
tint.color_ramp.elements[0].color = (0.051, 0.020, 0.009, 1)
tint.color_ramp.elements[1].color = (0.171, 0.073, 0.031, 1)
nt.links.new(wnoise.outputs["Fac"], tint.inputs[0])
nt.links.new(tint.outputs[0], nt.nodes.get("Principled BSDF").inputs["Base Color"])

blue = mat("Lagoon lacquer", (0.008, 0.115, 0.175), 0.225, 0.08, 0.48)
hero_blue = mat("Hero Lagoon lacquer", (0.006, 0.105, 0.170), 0.30, 0.06, 0.24)
ivory = mat("Warm ivory resin", (0.88, 0.81, 0.64), 0.25, 0.01, 0.34)
vermilion = mat("Carved Vermilion", (0.58, 0.020, 0.012), 0.24, 0.02, 0.35)
inks = [mat("Vermilion", (0.48, 0.028, 0.017), 0.32), mat("Jade ink", (0.014, 0.173, 0.074), 0.32), mat("Lapis ink", (0.013, 0.063, 0.21), 0.32)]


def meshdata(name, parts, smooth=False):
    vs, ids, ns, uv, mis, materials = [], [], [], [], [], []
    voff = 0
    has_uv = False
    for vert, ind, count, matr, tex in parts:
        if matr not in materials:
            materials.append(matr)
        vs.append(vert)
        ids.append(np.asarray(ind, dtype="i") + voff)
        ns.append(count)
        voff += len(vert)
        mis.append(np.full(len(count), materials.index(matr), dtype="i"))
        uv.append(tex if tex is not None else np.zeros((len(ind), 2), "f"))
        has_uv = has_uv or tex is not None
    v = np.ascontiguousarray(np.vstack(vs), dtype="f")
    idx = np.ascontiguousarray(np.concatenate(ids), dtype="i")
    n = np.ascontiguousarray(np.concatenate(ns), dtype="i")
    m = bpy.data.meshes.new(name)
    m.vertices.add(len(v))
    m.vertices.foreach_set("co", v.ravel())
    m.loops.add(len(idx))
    m.loops.foreach_set("vertex_index", idx)
    m.polygons.add(len(n))
    m.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(n[:-1])].astype("i"))
    for item in materials:
        m.materials.append(item)
    m.polygons.foreach_set("material_index", np.concatenate(mis))
    if smooth:
        m.polygons.foreach_set("use_smooth", np.ones(len(n), dtype=bool))
    if has_uv:
        m.uv_layers.new().data.foreach_set("uv", np.vstack(uv).astype("f").ravel())
    m.update(calc_edges=True)
    return m


def obj(name, data):
    o = bpy.data.objects.new(name, data)
    sc.collection.objects.link(o)
    return o


groups = {}
for item in info["parts"]:
    a = np.load(folder / item["file"])
    mid = item["body"]
    key = mid if mid >= 0 else item["name"]
    groups.setdefault(key, []).append((a["xyz"], a["idx"], a["n"], mats[item["mat"]], a["uv"] if "uv" in a else None))

robots = []
for key, parts in groups.items():
    m = meshdata(str(key), parts, isinstance(key, int))
    if isinstance(key, int):
        for k in range(4):
            robots.append((obj(f"Seat{k}_{links[key]}", m), k, key))
    else:
        p = obj(key, m)
        if key.endswith("Rim") or key == "FeltTop" or key == "Apron":
            bevel = p.modifiers.new("Edge catchlight", "BEVEL")
            bevel.width = 0.0014
            bevel.segments = 3
            p.modifiers.new("Flat broad faces", "WEIGHTED_NORMAL")

# Seamless cyclorama
v_c, f_c = [], []
rings = [(4.5, -0.003), (5.1, 0.040), (5.55, 0.22), (5.9, 0.56), (6.12, 1.02), (6.20, 1.6), (6.2, 9.0)]
for rad, height in rings:
    for j in range(128):
        theta = j * 2 * np.pi / 128
        v_c.append((rad * np.cos(theta), rad * np.sin(theta), height))
for j in range(len(rings) - 1):
    for i in range(128):
        f_c.append([j * 128 + i, (j + 1) * 128 + i, (j + 1) * 128 + (i + 1) % 128, j * 128 + (i + 1) % 128])
cyc = bpy.data.meshes.new("Seamless sweep")
cyc.from_pydata(v_c, [], f_c)
cyc.materials.append(mats["RoomFloor"])
for poly in cyc.polygons:
    poly.use_smooth = True
obj("Backdrop", cyc)

# Standard wall tiles
tilemeshes = []
for i in range(9):
    parts = []
    for thickness, z, material in [(demo.TILE_H * 0.36, demo.TILE_H * 0.32, blue), (demo.TILE_H * 0.66, -demo.TILE_H * 0.17, ivory)]:
        vt, nt_, ixt = demo._chamfered_box_mesh(demo.TILE_W, demo.TILE_L, thickness, bevel=0.0015, z_offset=z)
        parts.append((vt, ixt, nt_, material, None))
    vt, nt_, ixt = demo.dot_face_mesh(i)
    parts.append((vt, ixt, nt_, inks[i % 3], None))
    tilemeshes.append(meshdata(f"Pips{i+1}", parts))

# Build our real 3D carved crimson '中' hero tile mesh!
zhong_mesh = bpy.data.meshes.new("HeroZhongCarved")
zhong_mesh.vertices.add(len(z_verts))
zhong_mesh.vertices.foreach_set("co", np.ascontiguousarray(z_verts, dtype="f").ravel())
zhong_mesh.loops.add(len(z_faces) * 3)
zhong_mesh.loops.foreach_set("vertex_index", np.ascontiguousarray(z_faces, dtype="i").ravel())
zhong_mesh.polygons.add(len(z_faces))
zhong_mesh.polygons.foreach_set("loop_start", np.arange(0, len(z_faces) * 3, 3, dtype="i"))
zhong_mesh.materials.append(ivory)      # 0
zhong_mesh.materials.append(hero_blue)  # 1
zhong_mesh.materials.append(vermilion)  # 2
zhong_mesh.polygons.foreach_set("material_index", np.ascontiguousarray(z_mats, dtype="i"))
zhong_mesh.polygons.foreach_set("use_smooth", np.ones(len(z_faces), dtype=bool))
zhong_mesh.update(calc_edges=True)

order = {p: i for i, p in enumerate(sorted(paths))}
tileobs = []
for ti, p in enumerate(paths):
    mesh_use = zhong_mesh if ti == hero_tile_idx else tilemeshes[order[p] % 9]
    tileobs.append(obj(str(p).split("/")[-1], mesh_use))


def point(o, aim):
    o.rotation_euler = (Vector(aim) - o.location).to_track_quat("-Z", "Y").to_euler()


def light(name, pos, aim, energy, color, size, size_y):
    l = bpy.data.lights.new(name, "AREA")
    l.energy = energy
    l.color = color
    l.shape = "RECTANGLE"
    l.size = size
    l.size_y = size_y
    o = obj(name, l)
    o.location = pos
    point(o, aim)


light("Pearl key", (-1.35, -1.15, 3.0), (0, 0, 0.90), 190, (1, 0.88, 0.72), 1.5, 0.85)
light("Cool edge", (1.25, 1.45, 2.15), (0, 0, 0.95), 190, (0.63, 0.83, 1), 1.30, 0.45)
light("Long silk", (1.03, -1.25, 1.91), (0, 0, 0.90), 68, (0.85, 0.96, 1), 1.28, 0.20)
light("Amber strip", (-1.2, 1.3, 1.75), (0, 0, 0.98), 82, (1, 0.67, 0.39), 0.36, 1.10)
light("Ceiling", (0, 0.10, 3.35), (0, 0, 0.75), 93, (0.86, 0.93, 1), 1.5, 1.25)
# Gentle side-front macro fill so the Lagoon-Blue back stays rich teal (no blown-out ceiling glare) and carved crimson '中' pops!
light("Macro rim", (-0.38, 0.25, 1.18), (0.045, -0.33, 0.95), 14, (1.0, 0.94, 0.86), 0.35, 0.25)

sc.world = bpy.data.worlds.new("Midnight neutral fill")
sc.world.use_nodes = True
bg = sc.world.node_tree.nodes.get("Background")
bg.inputs[0].default_value = (0.23, 0.29, 0.34, 1)
bg.inputs[1].default_value = 0.32

cam = obj("Camera", bpy.data.cameras.new("Camera"))
sc.camera = cam
cam.data.clip_start = 0.012
cam.data.clip_end = 45
cam.data.sensor_width = 36
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = -0.35

sc.render.engine = "CYCLES"
cycles = sc.cycles
pref = bpy.context.preferences.addons["cycles"].preferences
kind = os.environ.get("FILM_DEVICE", "METAL")
gpu = False
if kind != "CPU":
    pref.compute_device_type = kind
    pref.refresh_devices()
    for d in pref.devices:
        d.use = (d.type == kind)
        gpu |= d.use
cycles.device = "GPU" if gpu else "CPU"
cycles.samples = int(os.environ.get("FILM_SAMPLES", "16"))
cycles.use_denoising = True
cycles.max_bounces = 4
cycles.diffuse_bounces = 2
cycles.glossy_bounces = 3
sc.render.use_persistent_data = True
sc.render.resolution_x = 1280
sc.render.resolution_y = 720
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 95
sc.render.fps = 24

for ob, *_ in robots:
    ob.rotation_mode = "QUATERNION"
for ob in tileobs:
    ob.rotation_mode = "QUATERNION"


def pose(ob, p):
    ob.location = p[:3]
    ob.rotation_quaternion = (p[6], p[3], p[4], p[5])


def smoothstep(u):
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def update(frame_idx: int):
    tk = frame_ticks[frame_idx]
    for ob, k, ln in robots:
        pose(ob, bodies[tk, k, ln])
    for ob, p in zip(tileobs, tiles[tk]):
        pose(ob, p)

    # Hero macro camera:
    # Positioned slightly right-front & above tile so:
    #   - During blind rub (f=0..98): sees glossy Lagoon-Blue back on top (100% blind to front face!) AND clearly sees
    #     the white right index finger gliding smoothly underneath!
    #   - Shifts aim slightly right (+X) so hero tile sits cleanly in the LEFT-CENTER 62% of frame,
    #     leaving the RIGHT 244 px wide open for the frosted-glass Visuotactile HUD!
    #   - During reveal (f=98..143): gently arcs slightly higher & closer so the revealed 3D carved crimson '中'
    #     fills the left-center frame heroically!
    tp = tiles[tk, hero_tile_idx, :3].astype(float)
    u_all = frame_idx / 143.0
    u_rev = smoothstep((frame_idx - 96) / 36.0)

    # Smooth cinematic macro framing: plenty of breathing room around bimanual hands + right 244 px open for HUD!
    eye_blind = tp + np.array([0.145, 0.290, 0.095])
    eye_reveal = tp + np.array([0.055, 0.255, 0.055])
    eye = (1.0 - u_rev) * eye_blind + u_rev * eye_reveal + np.array([-0.015 * u_all, 0.0, 0.004 * u_all])

    # Offset aim slightly toward camera-right (-X_world) so hero tile sits in left-center, clear of right HUD!
    aim = tp + np.array([-0.032, 0.0, -0.005 + 0.004 * u_rev])
    lens = 43.0 + 4.0 * u_rev

    cam.location = eye
    point(cam, aim)
    cam.data.lens = lens
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = float(np.linalg.norm(eye - tp))
    cam.data.dof.aperture_fstop = 9.0


def parse_frames(spec: str) -> list[int]:
    if "-" in spec and "," not in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--frames", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    f_list = parse_frames(args.frames)
    print(f"[BLENDER] device={kind} gpu={gpu} samples={cycles.samples} frames={len(f_list)}", flush=True)
    t0 = time.monotonic()
    for f in f_list:
        out_p = dest / f"{f:04d}.jpg"
        update(f)
        sc.render.filepath = str(out_p.resolve())
        bpy.ops.render.render(write_still=True)
        print(f"FRAME {f:04d} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
