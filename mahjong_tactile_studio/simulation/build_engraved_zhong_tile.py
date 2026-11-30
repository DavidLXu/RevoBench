"""Generate a 100% watertight 3D carved '中' (Red Dragon) mahjong tile mesh
for RevoBench official optical ClosedMeshDepth + Blender Cycles rendering.

Tile frame matches demo_mahjong_draw.py & studio.py:
  X: width  = 0.030 m ([-0.015, +0.015])
  Y: length = 0.040 m ([-0.020, +0.020])
  Z: height = 0.020 m ([-0.010, +0.010]), Blue back at +Z, Carved ivory face at -Z.
"""
from __future__ import annotations
import os

from pathlib import Path
import numpy as np
import trimesh
from PIL import Image

OUT = Path(os.environ.get("REVOBENCH_ROOT", ".")) / "outputs/mahjong_blind_read_20261129"
OUT.mkdir(parents=True, exist_ok=True)

TILE_W = 0.030
TILE_L = 0.040
TILE_H = 0.020
CARVE_DEPTH_M = 0.00075  # 0.75 mm authentic mahjong engraving depth
BEVEL_WALL_M = 0.00045   # 0.45 mm smooth chamfered groove wall for crisp photometric normals


def _sd_rounded_box(px: np.ndarray, py: np.ndarray, cx: float, cy: float, hx: float, hy: float, r: float) -> np.ndarray:
    qx = np.abs(px - cx) - (hx - r)
    qy = np.abs(py - cy) - (hy - r)
    out = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return out + inside - r


def _sd_capsule(px: np.ndarray, py: np.ndarray, ax: float, ay: float, bx: float, by: float, r: float) -> np.ndarray:
    pax, pay = px - ax, py - ay
    bax, bay = bx - ax, by - ay
    h = np.clip((pax * bax + pay * bay) / (bax * bax + bay * bay + 1e-12), 0.0, 1.0)
    return np.hypot(pax - bax * h, pay - bay * h) - r


def zhong_carve_depth_m(x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
    """Return recessed carving depth in meters (>= 0) on the -Z face of the tile.

    Coordinates (x_m, y_m) are in tile local frame (meters).
    Note: When looking directly at the -Z face (from -Z toward +Z) with +Y up,
    +X is to the viewer's left -> '中' is horizontally symmetric, so it reads identically either way!
    Sized to ~14.4 mm x 19.6 mm so it fits crisply inside the calibrated ~23x18 mm optical pad!
    """
    # Scale in mm for readability (compact authentic 12.6 x 17.0 mm proportions so full '中' fits inside index optical dome!)
    x = x_m * 1000.0
    y = y_m * 1000.0

    # 1. Outer '口' frame of '中' (classic mahjong Songti/Kaishu proportions)
    cy_box = 0.6
    taper = 1.0 + 0.045 * np.clip((y - cy_box) / 4.2, -1.0, 1.0)
    xt = x / taper
    # Outer boundary of box: ~12.6 mm wide x 7.8 mm tall
    sd_outer = _sd_rounded_box(xt, y, 0.0, cy_box, 6.3, 3.9, 1.05)
    # Inner cutout of box: ~8.4 mm wide x 3.8 mm tall -> crisp 2.0-2.1 mm carved grooves
    sd_inner = _sd_rounded_box(xt, y, 0.0, cy_box, 4.2, 1.9, 0.45)
    sd_ring = np.maximum(sd_outer, -sd_inner)

    # 2. Central vertical stem '丨' (clean smooth calligraphic vertical stroke, ~16.8 mm tall)
    sd_stem = _sd_capsule(x, y, 0.0, -8.2, 0.0, 8.2, 1.05)

    # Union of all strokes (negative inside carved glyph)
    sd = np.minimum(sd_ring, sd_stem)

    # Convert signed distance (mm) to smooth beveled recessed carving depth (meters)
    wall_mm = BEVEL_WALL_M * 1000.0
    u = np.clip(-sd / wall_mm, 0.0, 1.0)
    # Smoothstep profile gives realistic curved V-bevel walls for rich Taxim gradients
    smooth = u * u * (3.0 - 2.0 * u)
    return (smooth * CARVE_DEPTH_M).astype(np.float64)


def build_watertight_tile(nx: int = 121, ny: int = 161):
    """Construct a closed watertight mesh of the 30x40x20 mm tile with 0.75 mm carved '中' on -Z."""
    hx, hy, hz = TILE_W * 0.5, TILE_L * 0.5, TILE_H * 0.5
    xs = np.linspace(-hx, hx, nx)
    ys = np.linspace(-hy, hy, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")  # (ny, nx)

    carve = zhong_carve_depth_m(xx, yy)  # (ny, nx) >= 0

    # Slight perimeter chamfer on the ivory face edges (1.0 mm) to match visual chamfered tile
    edge_dist = np.minimum(hx - np.abs(xx), hy - np.abs(yy))
    chamfer_w = 0.0012
    chamfer_u = np.clip(1.0 - edge_dist / chamfer_w, 0.0, 1.0)
    edge_lift = 0.0008 * (chamfer_u * chamfer_u)

    # Bottom (-Z) carved surface vertices: z = -hz + carve + edge_lift
    z_bot = -hz + carve + edge_lift
    # Top (+Z) blue back surface vertices: z = +hz - edge_lift
    z_top = hz - edge_lift

    # Vertex indexing:
    # 0 .. ny*nx - 1           : bottom (-Z) grid [j * nx + i]
    # ny*nx .. 2*ny*nx - 1     : top (+Z) grid    [offset + j * nx + i]
    v_bot = np.stack([xx, yy, z_bot], axis=-1).reshape(-1, 3)
    v_top = np.stack([xx, yy, z_top], axis=-1).reshape(-1, 3)
    verts = np.vstack([v_bot, v_top]).astype(np.float64)
    off = ny * nx

    faces = []
    face_mats = []  # 0=ivory, 1=blue_back, 2=vermilion_ink

    # 1. Bottom (-Z) face: outward normal is -Z -> clockwise when viewed from +Z
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = j * nx + (i + 1)
            c = (j + 1) * nx + (i + 1)
            d = (j + 1) * nx + i
            faces.append([a, d, c])
            faces.append([a, c, b])
            # Ink material if cell center is inside carved groove (> 25% depth)
            cell_carve = 0.25 * (carve[j, i] + carve[j, i + 1] + carve[j + 1, i + 1] + carve[j + 1, i])
            m = 2 if cell_carve > 0.22 * CARVE_DEPTH_M else 0
            face_mats.extend([m, m])

    # 2. Top (+Z) face: outward normal is +Z -> counter-clockwise when viewed from +Z
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = off + j * nx + i
            b = off + j * nx + (i + 1)
            c = off + (j + 1) * nx + (i + 1)
            d = off + (j + 1) * nx + i
            faces.append([a, b, c])
            faces.append([a, c, d])
            face_mats.extend([1, 1])

    # 3. Four side walls stitched cleanly along the exact boundary rings (watertight!)
    # Split each side wall at z_split = +0.0028 m (blue top 36%, ivory bottom 64%)
    # Actually add one intermediate ring at z_split so blue/ivory horizontal seam is razor-sharp!
    z_split = hz - TILE_H * 0.36  # +0.0028 m

    # Build boundary loop indices in CCW order around XY perimeter:
    # bottom edge (j=0, i=0..nx-1), right edge (i=nx-1, j=1..ny-1),
    # top edge (j=ny-1, i=nx-2..0), left edge (i=0, j=ny-2..1)
    ring_xy_idx = []
    for i in range(nx):
        ring_xy_idx.append((0, i))
    for j in range(1, ny):
        ring_xy_idx.append((j, nx - 1))
    for i in range(nx - 2, -1, -1):
        ring_xy_idx.append((ny - 1, i))
    for j in range(ny - 2, 0, -1):
        ring_xy_idx.append((j, 0))

    n_ring = len(ring_xy_idx)
    mid_verts = np.zeros((n_ring, 3), dtype=np.float64)
    for k, (j, i) in enumerate(ring_xy_idx):
        mid_verts[k] = [xx[j, i], yy[j, i], z_split]

    mid_off = len(verts)
    verts = np.vstack([verts, mid_verts])

    for k in range(n_ring):
        kn = (k + 1) % n_ring
        j0, i0 = ring_xy_idx[k]
        j1, i1 = ring_xy_idx[kn]
        b0 = j0 * nx + i0
        b1 = j1 * nx + i1
        m0 = mid_off + k
        m1 = mid_off + kn
        t0 = off + b0
        t1 = off + b1
        # Outward normal on CCW perimeter: (b0 -> b1 -> m1 -> m0) is outward!
        faces.append([b0, b1, m1])
        faces.append([b0, m1, m0])
        face_mats.extend([0, 0])  # ivory lower wall
        faces.append([m0, m1, t1])
        faces.append([m0, t1, t0])
        face_mats.extend([1, 1])  # blue upper wall

    faces_arr = np.asarray(faces, dtype=np.int32)
    mats_arr = np.asarray(face_mats, dtype=np.int32)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces_arr, process=False)
    print(f"Mesh built: verts={len(mesh.vertices)}, faces={len(mesh.faces)}")
    print(f"  is_watertight={mesh.is_watertight}, is_winding_consistent={mesh.is_winding_consistent}, volume={mesh.volume*1e6:.3f} cm^3")
    if mesh.volume < 0:
        mesh.invert()
        faces_arr = mesh.faces.copy()
        print(f"  Inverted winding -> volume={mesh.volume*1e6:.3f} cm^3")
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0, "Tile mesh must be closed & outward!"

    # Save watertight OBJ + compact NPZ (for both Warp ClosedMeshDepth and Blender)
    mesh.export(OUT / "zhong_tile_watertight.obj")
    np.savez_compressed(
        OUT / "zhong_tile_mesh.npz",
        vertices=mesh.vertices.astype(np.float32),
        faces=faces_arr.astype(np.int32),
        face_materials=mats_arr.astype(np.int32),
    )

    # Save crisp 2D preview of the carved heightfield + normal shading for immediate visual QA
    gx, gy = np.gradient(carve, xs[1] - xs[0], ys[1] - ys[0])
    # Flip Y so +Y is up in preview image
    carve_vis = carve[::-1] / CARVE_DEPTH_M
    gx_vis, gy_vis = gx[::-1], gy[::-1]
    # Ivory face with vermilion groove + specular shading
    shade = np.clip(0.85 + 0.25 * gx_vis - 0.25 * gy_vis, 0.3, 1.1)
    img_rgb = np.zeros((ny, nx, 3), dtype=np.float32)
    ivory_col = np.array([232, 218, 190], dtype=np.float32)
    ink_col = np.array([185, 28, 28], dtype=np.float32)
    w = np.clip((carve_vis - 0.15) / 0.25, 0.0, 1.0)[..., None]
    img_rgb = (ivory_col * (1.0 - w) + ink_col * w) * shade[..., None]
    im = Image.fromarray(np.clip(img_rgb, 0, 255).astype(np.uint8)).resize((nx * 3, ny * 3), Image.Resampling.LANCZOS)
    im.save(OUT / "zhong_carving_preview.png")
    print(f"Saved: {OUT / 'zhong_tile_mesh.npz'} and {OUT / 'zhong_carving_preview.png'}")


if __name__ == "__main__":
    build_watertight_tile()
