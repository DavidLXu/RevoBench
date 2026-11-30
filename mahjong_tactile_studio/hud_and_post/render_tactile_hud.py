"""Composite an Adaptive Sliding 1-to-3 Column Official RevoBench Visuotactile HUD onto the 30s HD Mahjong Studio Film.

Behavior:
  - ZERO HUD when no finger has real tactile readings (100% unobstructed cinema!).
  - Smooth right-edge slide-in animation whenever 1, 2, or 3 fingers make physical contact.
  - Dynamically expands/contracts between 1, 2, and 3 columns (R-INDEX, R-MIDDLE, R-THUMB)
    with per-column ease-in/out & anti-flicker hysteresis — never showing empty idle columns!

Usage:
  python3 render_tactile_hud.py --keyframes
  python3 render_tactile_hud.py --all --workers 10
"""
from __future__ import annotations
import os

import argparse
import json
import math
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(os.environ.get("REVOBENCH_ROOT", "."))
ROOT = REPO_ROOT / "outputs/mahjong_tactile_studio_20261129"
DATA_DIR = ROOT / "full_film_tactile_thumb_fix"
STUDIO_DIR = REPO_ROOT / "outputs/mahjong_studio_guard_escort_v2_20261129"
FRAMES_IN = STUDIO_DIR / "frames"
FRAMES_OUT = ROOT / "hud_frames"
QA_OUT = ROOT / "qa_keyframes_adaptive"

FONT_SANS = "/System/Library/Fonts/SFNS.ttf"
FONT_MONO = "/System/Library/Fonts/SFNSMono.ttf"

DEPTH_MAX_MM = 0.65
SHEAR_WAVE_MAX_MM = 0.22

# Display column order (compact indices: 1=R-INDEX, 0=R-MIDDLE, 2=R-THUMB)
DISPLAY_ORDER = (1, 0, 2)
COMPACT_TO_TRACE = {0: 0, 1: 1, 2: 4}
FINGER_LABELS = {0: "R-MIDDLE", 1: "R-INDEX", 2: "R-THUMB"}
FINGER_SHORT = {0: "MID", 1: "IDX", 2: "THB"}
FINGER_ACCENTS = {
    1: (56, 189, 248, 255),   # R-INDEX  = Sky Cyan
    0: (168, 85, 247, 255),   # R-MIDDLE = Electric Violet
    2: (52, 211, 153, 255),   # R-THUMB  = Emerald
}
SEAT_NAMES = {0: "SOUTH", 1: "EAST", 2: "NORTH", 3: "WEST"}

# Compact 1/2/3-column panel geometry (exact 4:3, fits cleanly inside 1280x720 even at 3 cols!)
PANEL_W, PANEL_H = 144, 108
COL_GAP = 7
PAD_X = 10
HEADER_H = 38
COL_HDR_H = 19
ROW_GAP = 6
WAV_GAP = 8
WAV_H = 68
BOT_PAD = 10
DOCK_H = HEADER_H + COL_HDR_H + PANEL_H * 3 + ROW_GAP * 2 + WAV_GAP + WAV_H + BOT_PAD  # 479 px
DOCK_Y = (720 - DOCK_H) // 2  # 120 px (sleek vertically-centered floating glass card)
RIGHT_MARGIN = 16


def _build_turbo_lut() -> np.ndarray:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.cm as cm

    x = np.linspace(0.0, 1.0, 256)
    rgb = (cm.turbo(0.08 + 0.88 * x)[:, :3] * 255.0).astype(np.uint8)
    rgb[0] = [10, 14, 24]
    return rgb


def _build_amber_lut() -> np.ndarray:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.cm as cm

    x = np.linspace(0.0, 1.0, 256)
    rgb = (cm.inferno(x)[:, :3] * 255.0).astype(np.uint8)
    rgb[0] = [10, 14, 24]
    return rgb


TURBO_LUT = _build_turbo_lut()
AMBER_LUT = _build_amber_lut()


def _rounded_mask(w: int, h: int, r: int) -> Image.Image:
    w = max(2, int(w))
    h = max(2, int(h))
    mask = Image.new("L", (w * 2, h * 2), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), radius=min(r * 2, w, h), fill=255)
    return mask.resize((w, h), Image.Resampling.LANCZOS)


PANEL_MASK = _rounded_mask(PANEL_W, PANEL_H, 6)


def _load_fonts():
    return {
        "title": ImageFont.truetype(FONT_SANS, 11),
        "col": ImageFont.truetype(FONT_MONO, 9),
        "sub": ImageFont.truetype(FONT_MONO, 9),
        "tag": ImageFont.truetype(FONT_SANS, 8),
        "val": ImageFont.truetype(FONT_MONO, 9),
        "tiny": ImageFont.truetype(FONT_MONO, 8),
    }


def _compute_smooth_envelopes(raw_act: np.ndarray, shot_ids: list[str], ramp_in: int = 7, hold_out: int = 4, ramp_out: int = 7) -> np.ndarray:
    """Compute smooth [0, 1] per-finger visibility envelopes with gap-bridging and shot-boundary isolation."""
    T, N = raw_act.shape
    bridged = raw_act.copy()

    # 1. Bridge micro-gaps <= 6 frames within the same camera shot (prevents mid-grasp flicker)
    for j in range(N):
        i = 0
        while i < T:
            if not bridged[i, j]:
                s = i
                while i < T and not bridged[i, j]:
                    i += 1
                gap_len = i - s
                if s > 0 and i < T and gap_len <= 6 and shot_ids[s - 1] == shot_ids[i]:
                    if all(shot_ids[k] == shot_ids[s - 1] for k in range(s, i)):
                        bridged[s:i, j] = True
            else:
                i += 1

    # 2. Drop tiny isolated 1-2 frame noise blips
    for j in range(N):
        i = 0
        while i < T:
            if bridged[i, j]:
                s = i
                while i < T and bridged[i, j] and shot_ids[i] == shot_ids[s]:
                    i += 1
                if (i - s) <= 2:
                    bridged[s:i, j] = False
            else:
                i += 1

    # 3. Extend hold-out tail by hold_out frames within the same shot
    held = bridged.copy()
    for j in range(N):
        for f in range(T):
            if bridged[f, j]:
                for k in range(1, hold_out + 1):
                    if f + k < T and shot_ids[f + k] == shot_ids[f]:
                        held[f + k, j] = True

    # 4. Asymmetric smooth ramp-in / ramp-out (resets cleanly on camera shot cuts!)
    env = np.zeros((T, N), dtype=np.float32)
    step_up = 1.0 / max(1, ramp_in)
    step_dn = 1.0 / max(1, ramp_out)
    for j in range(N):
        v = 0.0
        for f in range(T):
            if f > 0 and shot_ids[f] != shot_ids[f - 1]:
                # On a shot cut, start at 0 if inactive, or fast glide-in from 0.25 if already active in the new shot
                v = 0.25 if held[f, j] else 0.0
            else:
                if held[f, j]:
                    v = min(1.0, v + step_up)
                else:
                    v = max(0.0, v - step_dn)
            # Cubic ease-in-out shaping for silky motion
            env[f, j] = v * v * (3.0 - 2.0 * v)
    return env


def _draw_panel_badges(
    draw: ImageDraw.ImageDraw,
    fonts: dict,
    *,
    left_tag: str,
    right_val: str,
    active: bool,
    accent: tuple[int, int, int, int],
    bottom_left: str = "",
    bottom_right: str = "",
):
    draw.rectangle((0, 0, PANEL_W, 16), fill=(8, 12, 20, 182))
    draw.rectangle((4, 3, 6, 12), fill=accent if active else (100, 116, 139, 175))
    draw.text((10, 3), left_tag, font=fonts["tag"], fill=(226, 232, 240, 240))
    bbox = draw.textbbox((0, 0), right_val, font=fonts["val"])
    rw = bbox[2] - bbox[0]
    val_col = accent if active else (148, 163, 184, 175)
    draw.text((PANEL_W - rw - 5, 2), right_val, font=fonts["val"], fill=val_col)

    if bottom_left or bottom_right:
        draw.rectangle((0, PANEL_H - 12, PANEL_W, PANEL_H), fill=(8, 12, 20, 150))
        if bottom_left:
            draw.text((5, PANEL_H - 10), bottom_left, font=fonts["tiny"], fill=(148, 163, 184, 215))
        if bottom_right:
            bb = draw.textbbox((0, 0), bottom_right, font=fonts["tiny"])
            bw = bb[2] - bb[0]
            draw.text((PANEL_W - bw - 5, PANEL_H - 10), bottom_right, font=fonts["tiny"], fill=(148, 163, 184, 195))


def _render_rgb_panel(rgb_u8: np.ndarray, active: bool, fonts: dict, accent: tuple[int, int, int, int]) -> Image.Image:
    img = Image.fromarray(rgb_u8, mode="RGB").resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    _draw_panel_badges(draw, fonts, left_tag="RAW RGB", right_val="320×240", active=active, accent=accent)
    return img


def _render_depth_panel(depth_mm: np.ndarray, fonts: dict) -> Image.Image:
    norm = np.clip(depth_mm / DEPTH_MAX_MM, 0.0, 1.0)
    idx = np.rint(norm * 255.0).astype(np.uint8)
    idx[depth_mm <= 0.002] = 0
    rgb = TURBO_LUT[idx]

    img = Image.fromarray(rgb, mode="RGB").resize((PANEL_W, PANEL_H), Image.Resampling.BILINEAR).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((4, 4, PANEL_W - 16, PANEL_H - 4), outline=(148, 163, 184, 26), width=1)

    bar_x0, bar_x1 = PANEL_W - 8, PANEL_W - 4
    bar_y0, bar_y1 = 20, PANEL_H - 14
    bar_h = bar_y1 - bar_y0
    for dy in range(bar_h):
        c_idx = int(255 * (1.0 - dy / max(1, bar_h - 1)))
        col = tuple(int(v) for v in TURBO_LUT[max(1, c_idx)]) + (215,)
        draw.line((bar_x0, bar_y0 + dy, bar_x1, bar_y0 + dy), fill=col)
    draw.rectangle((bar_x0 - 1, bar_y0 - 1, bar_x1 + 1, bar_y1 + 1), outline=(255, 255, 255, 44), width=1)

    max_d = float(depth_mm.max())
    active_px = int((depth_mm > 0.005).sum())
    _draw_panel_badges(
        draw,
        fonts,
        left_tag="DEPTH",
        right_val=f"{max_d:.3f}mm",
        active=max_d > 0.01,
        accent=(56, 189, 248, 255),
        bottom_left=f"{active_px:,} px" if active_px > 0 else "0 px",
        bottom_right=f"0–{DEPTH_MAX_MM:.2f}mm",
    )
    return img


def _render_force_panel(
    depth_mm: np.ndarray,
    marker_uv: np.ndarray,
    marker_valid: np.ndarray,
    marker_cam_mm: np.ndarray,
    fonts: dict,
) -> Image.Image:
    norm = np.clip(depth_mm / DEPTH_MAX_MM, 0.0, 1.0)
    idx = np.rint(norm * 255.0).astype(np.uint8)
    idx[depth_mm <= 0.002] = 0
    bg_rgb = (AMBER_LUT[idx].astype(np.float32) * 0.42 + np.array([10, 14, 24], dtype=np.float32) * 0.58).astype(np.uint8)
    bg_rgb[depth_mm <= 0.002] = [10, 14, 24]

    S = 2
    W2, H2 = PANEL_W * S, PANEL_H * S
    img2 = Image.fromarray(bg_rgb, mode="RGB").resize((W2, H2), Image.Resampling.BILINEAR).convert("RGBA")
    draw = ImageDraw.Draw(img2, "RGBA")
    draw.ellipse((5 * S, 5 * S, W2 - 5 * S, H2 - 5 * S), outline=(148, 163, 184, 28), width=S)

    sx = W2 / 320.0
    sy = H2 / 240.0
    val_idx = np.where(marker_valid)[0]
    mags = np.linalg.norm(marker_cam_mm[val_idx], axis=-1) if len(val_idx) else np.zeros(1)
    max_mk = float(mags.max()) if len(mags) else 0.0

    for k in val_idx:
        x0 = float(marker_uv[k, 0]) * sx
        y0 = float(marker_uv[k, 1]) * sy
        dx = float(marker_cam_mm[k, 0])
        dy = float(marker_cam_mm[k, 1])
        shear_mm = math.hypot(dx, dy)

        if shear_mm < 0.0008:
            r = 1.6 * S
            draw.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=(68, 138, 172, 160))
        else:
            vec_len = 15.0 * S * math.tanh((shear_mm / 0.032) ** 0.78)
            ux, uy = dx / shear_mm, dy / shear_mm
            x1 = x0 + ux * vec_len
            y1 = y0 + uy * vec_len
            t = min(1.0, (shear_mm / 0.11) ** 0.8)
            line_col = (255, int(220 - 135 * t), int(85 - 25 * t), 245)

            rb = 1.8 * S
            draw.ellipse((x0 - rb, y0 - rb, x0 + rb, y0 + rb), fill=(254, 240, 138, 230))
            draw.line((x0, y0, x1, y1), fill=line_col, width=max(2, int(1.3 * S)))
            if vec_len >= 3.2 * S:
                head_len = min(4.4 * S, vec_len * 0.42)
                head_w = head_len * 0.52
                px, py = -uy, ux
                bx, by = x1 - ux * head_len, y1 - uy * head_len
                draw.polygon([(x1, y1), (bx + px * head_w, by + py * head_w), (bx - px * head_w, by - py * head_w)], fill=line_col)

    img = img2.resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)
    draw1 = ImageDraw.Draw(img, "RGBA")
    active_mk = int((mags > 0.001).sum())
    _draw_panel_badges(
        draw1,
        fonts,
        left_tag="FORCE",
        right_val=f"{max_mk:.3f}mm",
        active=max_mk > 0.002,
        accent=(251, 146, 60, 255),
        bottom_left=f"{active_mk}/{len(val_idx)} mk",
        bottom_right="HydroShear",
    )
    return img


def _render_multi_waveform(
    wav_w: int,
    ev: int,
    active_fingers: list[tuple[int, float]],
    cur_lf: int,
    fonts: dict,
) -> Image.Image:
    W, H = max(PANEL_W, int(wav_w)), WAV_H
    S = 2
    img2 = Image.new("RGB", (W * S, H * S), (10, 14, 24))
    draw = ImageDraw.Draw(img2, "RGBA")
    win = 180
    x0, x1 = 7 * S, (W - 7) * S
    y0, y1 = 19 * S, (H - 7) * S
    pw, ph = x1 - x0, y1 - y0
    for frac in (0.0, 0.5, 1.0):
        gy = int(y1 - frac * ph)
        draw.line((x0, gy, x1, gy), fill=(148, 163, 184, 34), width=1)

    for fi, vis_w in active_fingers:
        tr_i = COMPACT_TO_TRACE[fi]
        d_tr = _G["traces"][f"ev{ev}_max_depth_mm"][:, tr_i]
        m_tr = _G["traces"][f"ev{ev}_max_marker_mm"][:, tr_i]
        n_tot = len(d_tr)
        pts = []
        for i in range(win):
            idx = cur_lf - (win - 1 - i)
            val = 0.0
            if 0 <= idx < n_tot:
                val = max(float(d_tr[idx]) / DEPTH_MAX_MM, 0.70 * float(m_tr[idx]) / SHEAR_WAVE_MAX_MM)
            px = x0 + (i / (win - 1)) * pw
            pts.append((px, y1 - min(1.0, val) * ph))
        r_c, g_c, b_c, _ = FINGER_ACCENTS[fi]
        a_fill = int(34 * vis_w)
        a_line = int(235 * vis_w)
        draw.polygon([(x0, y1)] + pts + [(x1, y1)], fill=(r_c, g_c, b_c, a_fill))
        draw.line(pts, fill=(r_c, g_c, b_c, a_line), width=int(1.7 * S))
        rad = 2.6 * S
        draw.ellipse((pts[-1][0] - rad, pts[-1][1] - rad, pts[-1][0] + rad, pts[-1][1] + rad), fill=(r_c, g_c, b_c, a_line))

    draw.line((x1, y0, x1, y1), fill=(255, 255, 255, 85), width=S)
    img = img2.resize((W, H), Image.Resampling.LANCZOS).convert("RGBA")
    d1 = ImageDraw.Draw(img, "RGBA")
    title = "60Hz" if W < 210 else "60 Hz LIVE"
    d1.text((7, 4), title, font=fonts["tiny"], fill=(203, 213, 225, 230))
    # Right-aligned legend strictly for currently visible fingers
    cx = W - 6
    for fi, _ in reversed(active_fingers):
        lbl = FINGER_SHORT[fi]
        bb = d1.textbbox((0, 0), lbl, font=fonts["tiny"])
        lw = bb[2] - bb[0]
        cx -= lw
        r_c, g_c, b_c, _ = FINGER_ACCENTS[fi]
        d1.text((cx, 4), lbl, font=fonts["tiny"], fill=(r_c, g_c, b_c, 235))
        cx -= 10
        d1.rectangle((cx, 6, cx + 6, 9), fill=(r_c, g_c, b_c, 255))
        cx -= 6
    return img


def _render_finger_column(film_frame: int, fi: int, fonts: dict) -> Image.Image:
    """Render one complete 144 x (COL_HDR_H + 3*PANEL_H + 2*ROW_GAP) vertical sensor column."""
    col_h = COL_HDR_H + PANEL_H * 3 + ROW_GAP * 2
    col = Image.new("RGBA", (PANEL_W, col_h), (0, 0, 0, 0))
    dd = ImageDraw.Draw(col, "RGBA")

    depth_mm = _G["depth_um"][film_frame, fi].astype(np.float32) * 0.001
    marker_cam_mm = _G["marker_cam_m"][film_frame, fi].astype(np.float32) * 1000.0
    rgb_idx = _G["rgb_map"].get((film_frame, fi))
    rgb_u8 = _G["rgb_active_u8"][rgb_idx] if rgb_idx is not None else _G["rgb_idle_u8"][fi]
    mv = _G["marker_valid"][fi]
    max_d = float(depth_mm.max())
    max_m = float(np.linalg.norm(marker_cam_mm[mv], axis=-1).max()) if mv.any() else 0.0
    in_c = (max_d > 0.01) or (max_m > 0.002)

    acc = FINGER_ACCENTS[fi]
    dd.ellipse((2, 6, 8, 12), fill=acc if in_c else (100, 116, 139, 180))
    dd.text((12, 3), FINGER_LABELS[fi], font=fonts["col"], fill=(241, 245, 249, 245))
    tag = "LIVE" if in_c else "HOLD"
    tb = dd.textbbox((0, 0), tag, font=fonts["tiny"])
    dd.text((PANEL_W - (tb[2] - tb[0]) - 2, 4), tag, font=fonts["tiny"], fill=acc if in_c else (148, 163, 184, 190))

    p_rgb = _render_rgb_panel(rgb_u8, in_c, fonts, acc)
    p_dep = _render_depth_panel(depth_mm, fonts)
    p_frc = _render_force_panel(depth_mm, _G["marker_uv"], mv, marker_cam_mm, fonts)

    yc = COL_HDR_H
    for panel in (p_rgb, p_dep, p_frc):
        col.paste(panel, (0, yc), PANEL_MASK)
        dd.rounded_rectangle((0, yc, PANEL_W - 1, yc + PANEL_H - 1), radius=6, outline=(255, 255, 255, 36), width=1)
        yc += PANEL_H + ROW_GAP
    return col


_G = {}


def _init_worker():
    _G["fonts"] = _load_fonts()
    manifest = json.loads((DATA_DIR / "tactile_manifest.json").read_text())
    _G["manifest"] = manifest
    _G["traces"] = dict(np.load(DATA_DIR / "tactile_traces_60hz.npz"))
    raw = np.load(DATA_DIR / "tactile_film_frames_compact.npz")
    _G["marker_uv"] = raw["marker_uv"]
    _G["marker_valid"] = raw["marker_valid"]
    _G["depth_um"] = raw["depth_um"]
    _G["marker_cam_m"] = raw["marker_cam_m"]
    _G["rgb_idle_u8"] = raw["rgb_idle_u8"]
    act_f = raw["rgb_active_f"]
    act_j = raw["rgb_active_j"]
    _G["rgb_active_u8"] = raw["rgb_active_u8"]
    _G["rgb_map"] = {(int(f), int(j)): idx for idx, (f, j) in enumerate(zip(act_f, act_j))}

    # Precompute smooth per-finger visibility envelopes across all 720 frames!
    dep_max = raw["depth_um"].max(axis=(2, 3)) * 0.001  # (720, 3)
    mk_all = np.linalg.norm(raw["marker_cam_m"] * 1000.0, axis=-1)
    mk_max = np.zeros((720, 3), dtype=np.float32)
    for j in range(3):
        mk_max[:, j] = mk_all[:, j, raw["marker_valid"][j]].max(axis=1)
    raw_act = (dep_max > 0.015) | (mk_max > 0.004)
    shot_ids = [m["shot"] for m in manifest["film_meta"]]
    # Keep Shot 8 (rise, f>=637) 100% clean for RevoBench title!
    raw_act[637:, :] = False
    _G["vis_env"] = _compute_smooth_envelopes(raw_act, shot_ids, ramp_in=7, hold_out=4, ramp_out=7)


def _compose_frame(film_frame: int, out_path: Path):
    base = Image.open(FRAMES_IN / f"{film_frame:04d}.jpg").convert("RGBA")
    vis = _G["vis_env"][film_frame]  # (3,) for compact 0=MID, 1=IDX, 2=THB
    dock_vis = float(vis.max())
    if dock_vis <= 0.01:
        base.convert("RGB").save(out_path, quality=95)
        return

    fonts = _G["fonts"]
    meta = _G["manifest"]["film_meta"][film_frame]
    ev = int(meta["event"])
    seat = int(meta["seat"])
    lf = int(meta["local_tick"])

    # Determine active columns in canonical order (R-INDEX, R-MIDDLE, R-THUMB)
    active_cols = [(fi, float(vis[fi])) for fi in DISPLAY_ORDER if vis[fi] > 0.015]
    if not active_cols:
        base.convert("RGB").save(out_path, quality=95)
        return

    # Smoothly animated dock width! (1 col = 164px, 2 cols = 315px, 3 cols = 466px)
    # First column always anchors at full PANEL_W so the dock glides smoothly from the right without squashing!
    n_cols = len(active_cols)
    inner_w_f = 0.0
    for idx_c, (_, w_v) in enumerate(active_cols):
        if idx_c == 0:
            inner_w_f += PANEL_W
        else:
            inner_w_f += (PANEL_W + COL_GAP) * w_v
    inner_w = max(PANEL_W, int(round(inner_w_f)))
    dock_w = PAD_X * 2 + inner_w

    # Smooth horizontal slide-in from the right edge (+110px -> 0px)
    slide_ease = 1.0 - (1.0 - dock_vis) ** 3
    slide_px = int(round((1.0 - slide_ease) * 110.0))
    dock_x = 1280 - dock_w - RIGHT_MARGIN + slide_px

    # Crop backdrop safely even when dock is partially off-screen to the right during slide-in!
    vis_x0 = max(0, dock_x)
    vis_x1 = min(1280, dock_x + dock_w)
    if vis_x1 <= vis_x0:
        base.convert("RGB").save(out_path, quality=95)
        return

    backdrop = Image.new("RGBA", (dock_w, DOCK_H), (12, 16, 24, 255))
    crop = base.crop((vis_x0, DOCK_Y, vis_x1, DOCK_Y + DOCK_H)).filter(ImageFilter.GaussianBlur(radius=12))
    backdrop.paste(crop, (vis_x0 - dock_x, 0))
    glass = Image.new("RGBA", (dock_w, DOCK_H), (10, 14, 22, 210))
    dock = Image.alpha_composite(backdrop, glass)
    dd = ImageDraw.Draw(dock, "RGBA")

    # Adaptive header bar
    dd.ellipse((9, 10, 19, 20), fill=(52, 211, 153, 68))
    dd.ellipse((11, 12, 17, 18), fill=(52, 211, 153, 255))
    if dock_w < 220:
        hdr_title = "TACTILE"
    elif dock_w < 370:
        hdr_title = "DUAL TACTILE"
    else:
        hdr_title = "MULTI-FINGER VISUOTACTILE"
    dd.text((22, 8), hdr_title, font=fonts["title"], fill=(241, 245, 249, 252))
    sub_str = f"{SEAT_NAMES[seat]} · {n_cols}CH" if dock_w < 220 else f"{SEAT_NAMES[seat]} · " + " + ".join(FINGER_SHORT[fi] for fi, _ in active_cols)
    dd.text((11, 23), sub_str, font=fonts["sub"], fill=(148, 163, 184, 230))
    dd.line((PAD_X, HEADER_H - 1, dock_w - PAD_X, HEADER_H - 1), fill=(255, 255, 255, 24), width=1)

    # Composite each visible column smoothly into a clipped column canvas
    col_area_h = COL_HDR_H + PANEL_H * 3 + ROW_GAP * 2
    col_canvas = Image.new("RGBA", (inner_w, col_area_h), (0, 0, 0, 0))
    x_cursor = 0.0
    for idx_c, (fi, w_v) in enumerate(active_cols):
        col_img = _render_finger_column(film_frame, fi, fonts)
        # Scale column alpha by w_v and add gentle 18px rightward glide when entering!
        col_a = 1.0 if idx_c == 0 else w_v
        if col_a < 0.999:
            r_, g_, b_, a_ = col_img.split()
            col_img = Image.merge("RGBA", (r_, g_, b_, a_.point(lambda v: int(v * col_a))))
        glide_x = 0 if idx_c == 0 else int(round((1.0 - w_v) * 18.0))
        col_canvas.alpha_composite(col_img, (int(round(x_cursor)) + glide_x, 0))
        if idx_c == 0:
            x_cursor += PANEL_W + COL_GAP
        else:
            x_cursor += (PANEL_W + COL_GAP) * w_v

    dock.alpha_composite(col_canvas, (PAD_X, HEADER_H))

    # Adaptive bottom 60Hz live waveform
    p_wav = _render_multi_waveform(inner_w, ev, active_cols, lf, fonts)
    wy = HEADER_H + col_area_h + WAV_GAP
    wav_mask = _rounded_mask(inner_w, WAV_H, 6)
    dock.paste(p_wav, (PAD_X, wy), wav_mask)
    dd.rounded_rectangle((PAD_X, wy, PAD_X + inner_w - 1, wy + WAV_H - 1), radius=6, outline=(255, 255, 255, 32), width=1)
    dd.rounded_rectangle((0, 0, dock_w - 1, DOCK_H - 1), radius=14, outline=(255, 255, 255, 44), width=1)

    # Apply rounded dock mask + smooth overall slide alpha, then clip onto 1280x720 frame
    dock_mask = _rounded_mask(dock_w, DOCK_H, 14)
    if slide_ease < 0.999:
        dock_mask = dock_mask.point(lambda v: int(v * slide_ease))
    # Paste only the on-screen slice [vis_x0 .. vis_x1]
    sx0 = vis_x0 - dock_x
    sx1 = vis_x1 - dock_x
    base.paste(dock.crop((sx0, 0, sx1, DOCK_H)), (vis_x0, DOCK_Y), dock_mask.crop((sx0, 0, sx1, DOCK_H)))
    base.convert("RGB").save(out_path, quality=95)


def _worker_task(args):
    film_frame, out_str = args
    _compose_frame(film_frame, Path(out_str))
    return film_frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keyframes", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    if args.keyframes:
        QA_OUT.mkdir(parents=True, exist_ok=True)
        _init_worker()
        picks = [
            (30,  "01_0col_clean_intro"),
            (72,  "02_1col_idx_orbit"),
            (184, "03_slide_in_2col"),
            (300, "04_2col_idx_thb_east"),
            (555, "05_3col_idx_mid_thb_line"),
            (615, "06_0col_clean_standup"),
        ]
        for f_i, tag in picks:
            out_p = QA_OUT / f"qa_adap_{tag}_f{f_i:04d}.jpg"
            _compose_frame(f_i, out_p)
            print(f"[QA ADAP 30s] {out_p.name}")
        return

    if args.all:
        t0 = time.time()
        FRAMES_OUT.mkdir(parents=True, exist_ok=True)
        tasks = [(f_i, str(FRAMES_OUT / f"{f_i:04d}.jpg")) for f_i in range(720)]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
            for done_i, _ in enumerate(ex.map(_worker_task, tasks, chunksize=12), 1):
                if done_i % 180 == 0 or done_i == 720:
                    print(f"[HUD 30s ADAP] Composited {done_i}/720 frames ({time.time() - t0:.1f}s)", flush=True)

        out_mp4 = ROOT / "RevoTron_Mahjong_Tactile_Studio_30s.mp4"
        foley = STUDIO_DIR / "contact_foley.wav"
        # Apply cinematic rack-focus bokeh + centered large RevoBench outro onto Shot 8 (frames 637..719)
        subprocess.run(
            ["python3", str(Path(__file__).with_name("render_cinema_outro.py")), "--apply"],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-framerate", "24", "-i", str(FRAMES_OUT / "%04d.jpg"),
                "-i", str(foley),
                "-map", "0:v", "-map", "1:a",
                "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-t", "30.0",
                str(out_mp4),
            ],
            check=True,
        )
        print(f"[SAVED 30s ADAP] {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB in {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
