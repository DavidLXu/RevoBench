"""Composite the Adaptive Sliding 2-to-3 Column Official RevoBench Visuotactile HUD onto the 6.0s Blind Tactile Read shot
AND splice seamlessly into the 36.0s Director's Cut.

Behavior (matching render_tactile_hud.py 100%):
  - f=0..12   (approach):   Smooth right-edge slide-in of 2 active holding columns (L-THUMB | L-INDEX).
  - f=13..88  (blind read): R-INDEX · READ glides smoothly in -> 3 COLUMNS (R-INDEX | L-THUMB | L-INDEX) ALL LIVE!
  - f=89..143 (reveal):     R-INDEX glides cleanly away when it lifts off -> 2 LIVE COLUMNS (L-THUMB | L-INDEX) holding '中'!

Audio preserves our clean velocity-gated soft velvet glide (zero hum, zero >1.2kHz hiss).
"""
from __future__ import annotations
import os

import argparse
import math
import subprocess
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(os.environ.get("REVOBENCH_ROOT", "."))
BLIND_ROOT = REPO_ROOT / "outputs/mahjong_blind_read_20261129"
TACTILE_30S_ROOT = REPO_ROOT / "outputs/mahjong_tactile_studio_20261129"
STUDIO_30S_ROOT = REPO_ROOT / "outputs/mahjong_studio_guard_escort_v2_20261129"
FRAMES_IN = BLIND_ROOT / "frames"
FRAMES_OUT = BLIND_ROOT / "hud_frames"
QA_OUT = BLIND_ROOT / "qa_hud_adaptive"

FONT_SANS = "/System/Library/Fonts/SFNS.ttf"
FONT_MONO = "/System/Library/Fonts/SFNSMono.ttf"

DEPTH_MAX_R_MM = 1.60
DEPTH_MAX_LTH_MM = 1.45
DEPTH_MAX_LIX_MM = 0.85

# Exact same compact 1/2/3-column geometry as 30s studio film!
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
DOCK_Y = (720 - DOCK_H) // 2  # 120 px
RIGHT_MARGIN = 16

ACC_RIDX = (56, 189, 248, 255)   # Sky Cyan
ACC_LTHB = (52, 211, 153, 255)   # Emerald
ACC_LIDX = (168, 85, 247, 255)   # Violet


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


def _render_depth_panel(depth_mm: np.ndarray, depth_max_mm: float, fonts: dict, is_engraved: bool = False) -> Image.Image:
    if is_engraved:
        norm = np.zeros_like(depth_mm, dtype=np.float32)
        m_act = depth_mm > 0.005
        if np.any(m_act):
            norm[m_act] = np.clip((depth_mm[m_act] - 0.15) / (depth_max_mm - 0.15), 0.04, 1.0)
    else:
        norm = np.clip(depth_mm / depth_max_mm, 0.0, 1.0)

    idx = np.rint(norm * 255.0).astype(np.uint8)
    idx[depth_mm <= 0.005] = 0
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
        bottom_right=f"0–{depth_max_mm:.2f}mm",
    )
    return img


def _render_force_panel(
    depth_mm: np.ndarray,
    depth_max_mm: float,
    marker_uv: np.ndarray,
    marker_valid: np.ndarray,
    marker_cam_mm: np.ndarray,
    fonts: dict,
    shear_scale: float = 0.25,
) -> Image.Image:
    norm = np.clip(depth_mm / depth_max_mm, 0.0, 1.0)
    idx = np.rint(norm * 255.0).astype(np.uint8)
    idx[depth_mm <= 0.005] = 0
    bg_rgb = (AMBER_LUT[idx].astype(np.float32) * 0.42 + np.array([10, 14, 24], dtype=np.float32) * 0.58).astype(np.uint8)
    bg_rgb[depth_mm <= 0.005] = [10, 14, 24]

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

        if shear_mm < 0.002:
            r = 1.6 * S
            draw.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=(68, 138, 172, 160))
        else:
            vec_len = 15.0 * S * math.tanh((shear_mm / shear_scale) ** 0.72)
            ux, uy = dx / shear_mm, dy / shear_mm
            x1 = x0 + ux * vec_len
            y1 = y0 + uy * vec_len
            t = min(1.0, (shear_mm / (shear_scale * 3.0)) ** 0.75)
            line_col = (255, int(222 - 135 * t), int(85 - 25 * t), 245)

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
    active_mk = int((mags > 0.004).sum())
    _draw_panel_badges(
        draw1,
        fonts,
        left_tag="FORCE",
        right_val=f"{max_mk:.3f}mm",
        active=max_mk > 0.005,
        accent=(251, 146, 60, 255),
        bottom_left=f"{active_mk}/{len(val_idx)} mk",
        bottom_right="HydroShear",
    )
    return img


def _render_col_strip(title: str, tag: str, acc: tuple[int, int, int, int], p_rgb, p_dep, p_frc, fonts: dict) -> Image.Image:
    col_h = COL_HDR_H + PANEL_H * 3 + ROW_GAP * 2
    col = Image.new("RGBA", (PANEL_W, col_h), (0, 0, 0, 0))
    dd = ImageDraw.Draw(col, "RGBA")
    dd.ellipse((2, 6, 8, 12), fill=acc)
    dd.text((12, 3), title, font=fonts["col"], fill=(241, 245, 249, 248))
    tb = dd.textbbox((0, 0), tag, font=fonts["tiny"])
    dd.text((PANEL_W - (tb[2] - tb[0]) - 2, 4), tag, font=fonts["tiny"], fill=acc)
    yc = COL_HDR_H
    for panel in (p_rgb, p_dep, p_frc):
        col.paste(panel, (0, yc), PANEL_MASK)
        dd.rounded_rectangle((0, yc, PANEL_W - 1, yc + PANEL_H - 1), radius=6, outline=(255, 255, 255, 36), width=1)
        yc += PANEL_H + ROW_GAP
    return col


def _render_bimanual_waveform(wav_w: int, channels: list[tuple[str, np.ndarray, float, tuple[int, int, int, int], float]], cur_tk: int, fonts: dict) -> Image.Image:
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

    for _, trace, scale, acc, vis_w in channels:
        n_tot = len(trace)
        pts = []
        for i in range(win):
            idx = cur_tk - (win - 1 - i)
            v = float(trace[idx]) / scale if (0 <= idx < n_tot) else 0.0
            px = x0 + (i / (win - 1)) * pw
            pts.append((px, y1 - min(1.0, v) * ph))
        rc, gc, bc, _ = acc
        draw.polygon([(x0, y1)] + pts + [(x1, y1)], fill=(rc, gc, bc, int(30 * vis_w)))
        draw.line(pts, fill=(rc, gc, bc, int(235 * vis_w)), width=int(1.7 * S))
        rad = 2.6 * S
        draw.ellipse((pts[-1][0] - rad, pts[-1][1] - rad, pts[-1][0] + rad, pts[-1][1] + rad), fill=(rc, gc, bc, int(235 * vis_w)))

    draw.line((x1, y0, x1, y1), fill=(255, 255, 255, 85), width=S)
    img = img2.resize((W, H), Image.Resampling.LANCZOS).convert("RGBA")
    d1 = ImageDraw.Draw(img, "RGBA")
    d1.text((7, 4), "60 Hz BIMANUAL", font=fonts["tiny"], fill=(203, 213, 225, 230))
    cx = W - 6
    for lbl, _, _, acc, _ in reversed(channels):
        bb = d1.textbbox((0, 0), lbl, font=fonts["tiny"])
        lw = bb[2] - bb[0]
        cx -= lw
        rc, gc, bc, _ = acc
        d1.text((cx, 4), lbl, font=fonts["tiny"], fill=(rc, gc, bc, 235))
        cx -= 10
        d1.rectangle((cx, 6, cx + 6, 9), fill=(rc, gc, bc, 255))
        cx -= 6
    return img


_G = {}


def _smooth_ramp(arr_bool: np.ndarray, ramp_in: int = 8, hold_out: int = 4, ramp_out: int = 8) -> np.ndarray:
    T = len(arr_bool)
    held = arr_bool.copy()
    for f in range(T):
        if arr_bool[f]:
            held[f : min(T, f + hold_out + 1)] = True
    env = np.zeros(T, dtype=np.float32)
    v = 0.0
    for f in range(T):
        v = min(1.0, v + 1.0 / ramp_in) if held[f] else max(0.0, v - 1.0 / ramp_out)
        env[f] = v * v * (3.0 - 2.0 * v)
    return env


def _init_worker():
    _G["fonts"] = _load_fonts()
    raw_r = np.load(BLIND_ROOT / "blind_read_tactile.npz")
    _G["frame_ticks"] = raw_r["frame_ticks"]
    _G["r_marker_uv"] = raw_r["marker_uv"]
    _G["r_marker_valid"] = raw_r["marker_valid"]
    _G["r_depth_um"] = raw_r["depth_um"]
    _G["r_rgb_u8"] = raw_r["rgb_u8"]
    _G["r_marker_cam_m"] = raw_r["marker_cam_m"]
    _G["r_trace_depth_mm"] = raw_r["trace_depth_mm"]

    raw_l = np.load(BLIND_ROOT / "blind_read_left_tactile.npz")
    _G["l_marker_uv"] = raw_l["marker_uv"]
    _G["l_marker_valid"] = raw_l["marker_valid"]
    _G["l_depth_um"] = raw_l["depth_um"]
    _G["l_rgb_u8"] = raw_l["rgb_u8"]
    _G["l_marker_cam_m"] = raw_l["marker_cam_m"]
    _G["l_trace_depth_mm"] = raw_l["trace_depth_mm"]

    # Smooth slide-in for the whole dock at shot start (f=0..9) + smooth R-INDEX entry (f=13..20) & exit (f=89..99)!
    r_act = (raw_r["depth_um"].max(axis=(1, 2)) * 0.001) > 0.015
    _G["r_vis"] = _smooth_ramp(r_act, ramp_in=7, hold_out=4, ramp_out=8)
    l_act = np.ones(144, dtype=bool)
    l_act[:2] = False  # clean 2-frame lead-in so the dock glides smoothly in from the right edge!
    _G["l_vis"] = _smooth_ramp(l_act, ramp_in=8, hold_out=0, ramp_out=8)


def _compose_frame(f_idx: int, out_path: Path):
    base = Image.open(FRAMES_IN / f"{f_idx:04d}.jpg").convert("RGBA")
    rv = float(_G["r_vis"][f_idx])
    lv = float(_G["l_vis"][f_idx])
    dock_vis = max(rv, lv)
    if dock_vis <= 0.01:
        base.convert("RGB").save(out_path, quality=95)
        return

    fonts = _G["fonts"]
    tk = int(_G["frame_ticks"][f_idx])
    is_reveal = tk >= 245

    # Build active column list:
    #   - Always L-THUMB (col A) & L-INDEX (col B) while holding (lv > 0.01)
    #   - Smoothly inserts R-INDEX · READ on the left during blind tactile reading (rv > 0.015 -> 3 columns!)
    #     and glides R-INDEX out when it lifts off (back to 2 clean columns during reveal!)
    cols = []
    if rv > 0.015:
        rd = _G["r_depth_um"][f_idx].astype(np.float32) * 0.001
        rr = _G["r_rgb_u8"][f_idx]
        rm = _G["r_marker_cam_m"][f_idx].astype(np.float32) * 1000.0
        rmv = _G["r_marker_valid"]
        c_img = _render_col_strip(
            "R-INDEX", "READ", ACC_RIDX,
            _render_rgb_panel(rr, True, fonts, ACC_RIDX),
            _render_depth_panel(rd, DEPTH_MAX_R_MM, fonts, is_engraved=True),
            _render_force_panel(rd, DEPTH_MAX_R_MM, _G["r_marker_uv"], rmv, rm, fonts, shear_scale=0.35),
            fonts,
        )
        cols.append(("R-IX", c_img, rv, _G["r_trace_depth_mm"], DEPTH_MAX_R_MM, ACC_RIDX))

    if lv > 0.015:
        for li, lbl, short, dmax, acc, s_sc in [
            (2, "L-THUMB", "L-TH", DEPTH_MAX_LTH_MM, ACC_LTHB, 0.08),
            (1, "L-INDEX", "L-IX", DEPTH_MAX_LIX_MM, ACC_LIDX, 0.05),
        ]:
            ld = _G["l_depth_um"][f_idx, li].astype(np.float32) * 0.001
            lr = _G["l_rgb_u8"][f_idx, li]
            lm = _G["l_marker_cam_m"][f_idx, li].astype(np.float32) * 1000.0
            lmv = _G["l_marker_valid"][li]
            c_img = _render_col_strip(
                lbl, "HOLD", acc,
                _render_rgb_panel(lr, True, fonts, acc),
                _render_depth_panel(ld, dmax, fonts, is_engraved=False),
                _render_force_panel(ld, dmax, _G["l_marker_uv"], lmv, lm, fonts, shear_scale=s_sc),
                fonts,
            )
            cols.append((short, c_img, lv, _G["l_trace_depth_mm"][:, li], dmax, acc))

    # Smooth width calculation: L-THUMB + L-INDEX are base 2 cols (295px); R-INDEX smoothly expands to 3 cols (446px)!
    inner_w_f = 0.0
    for idx_c, (short, _, w_v, _, _, _) in enumerate(cols):
        if short == "R-IX":
            inner_w_f += (PANEL_W + COL_GAP) * w_v
        else:
            inner_w_f += PANEL_W if (idx_c == len(cols) - 1) else (PANEL_W + COL_GAP)
    inner_w = max(PANEL_W, int(round(inner_w_f)))
    dock_w = PAD_X * 2 + inner_w

    slide_ease = 1.0 - (1.0 - dock_vis) ** 3
    slide_px = int(round((1.0 - slide_ease) * 110.0))
    dock_x = 1280 - dock_w - RIGHT_MARGIN + slide_px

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

    # Header
    dd.ellipse((9, 10, 19, 20), fill=(52, 211, 153, 68))
    dd.ellipse((11, 12, 17, 18), fill=(52, 211, 153, 255))
    hdr = "MULTI-FINGER VISUOTACTILE" if dock_w >= 370 else "DUAL TACTILE"
    dd.text((22, 8), hdr, font=fonts["title"], fill=(241, 245, 249, 252))
    phase = "BLIND READ · " if not is_reveal else "REVEAL HOLD · "
    sub = phase + " + ".join(c[0] for c in cols)
    dd.text((11, 23), sub, font=fonts["sub"], fill=(148, 163, 184, 230))
    dd.line((PAD_X, HEADER_H - 1, dock_w - PAD_X, HEADER_H - 1), fill=(255, 255, 255, 24), width=1)

    col_area_h = COL_HDR_H + PANEL_H * 3 + ROW_GAP * 2
    col_canvas = Image.new("RGBA", (inner_w, col_area_h), (0, 0, 0, 0))
    x_cursor = 0.0
    for short, c_img, w_v, _, _, _ in cols:
        if short == "R-IX" and w_v < 0.999:
            r_, g_, b_, a_ = c_img.split()
            c_img = Image.merge("RGBA", (r_, g_, b_, a_.point(lambda v: int(v * w_v))))
            col_canvas.alpha_composite(c_img, (int(round(x_cursor - (1.0 - w_v) * 16.0)), 0))
            x_cursor += (PANEL_W + COL_GAP) * w_v
        else:
            col_canvas.alpha_composite(c_img, (int(round(x_cursor)), 0))
            x_cursor += PANEL_W + COL_GAP

    dock.alpha_composite(col_canvas, (PAD_X, HEADER_H))

    wav_ch = [(short, tr, dmax, acc, w_v) for short, _, w_v, tr, dmax, acc in cols]
    p_wav = _render_bimanual_waveform(inner_w, wav_ch, tk, fonts)
    wy = HEADER_H + col_area_h + WAV_GAP
    dock.paste(p_wav, (PAD_X, wy), _rounded_mask(inner_w, WAV_H, 6))
    dd.rounded_rectangle((PAD_X, wy, PAD_X + inner_w - 1, wy + WAV_H - 1), radius=6, outline=(255, 255, 255, 32), width=1)
    dd.rounded_rectangle((0, 0, dock_w - 1, DOCK_H - 1), radius=14, outline=(255, 255, 255, 44), width=1)

    dock_mask = _rounded_mask(dock_w, DOCK_H, 14)
    if slide_ease < 0.999:
        dock_mask = dock_mask.point(lambda v: int(v * slide_ease))
    sx0, sx1 = vis_x0 - dock_x, vis_x1 - dock_x
    base.paste(dock.crop((sx0, 0, sx1, DOCK_H)), (vis_x0, DOCK_Y), dock_mask.crop((sx0, 0, sx1, DOCK_H)))
    base.convert("RGB").save(out_path, quality=95)


def _worker_task(args):
    f_idx, out_str = args
    _compose_frame(f_idx, Path(out_str))
    return f_idx


def _generate_subtle_foley(wav_path: Path, sr: int = 48000, dur_s: float = 6.0):
    from scipy.signal import butter, sosfiltfilt

    raw = np.load(BLIND_ROOT / "blind_read_tactile.npz")
    dep = raw["trace_depth_mm"].astype(np.float64)
    rep = np.load(BLIND_ROOT / "blind_read_replay.npz", allow_pickle=True)
    bnames = list(rep["body_names"])
    r_idx = bnames.index("right_index_DIP_Link")
    p_r = rep["bodies"][:, 0, r_idx, :3].astype(np.float64)
    v_mm_s = np.linalg.norm(np.diff(p_r, axis=0, prepend=p_r[:1]), axis=1) * 60.0 * 1000.0

    n = int(round(sr * dur_s))
    t = np.arange(n, dtype=np.float64) / sr
    t60 = np.linspace(0.0, dur_s, len(dep))
    dep_48k = np.interp(t, t60, dep)
    vel_48k = np.interp(t, t60, v_mm_s)

    rng = np.random.default_rng(42)
    sos_room = butter(3, 200.0 / (0.5 * sr), btype="low", output="sos")
    room_air = sosfiltfilt(sos_room, rng.standard_normal(n))
    room_air = room_air / (np.sqrt(np.mean(room_air ** 2)) + 1e-12) * (10.0 ** (-57.0 / 20.0))

    in_contact = np.clip((dep_48k - 0.30) / 0.60, 0.0, 1.0)
    slide_gate = np.clip((vel_48k - 3.0) / 14.0, 0.0, 1.0) ** 1.35
    sos_env = butter(2, 10.0 / (0.5 * sr), btype="low", output="sos")
    glide_env = np.clip(sosfiltfilt(sos_env, in_contact * slide_gate), 0.0, 1.0)

    sos_velvet = butter(4, [220.0 / (0.5 * sr), 720.0 / (0.5 * sr)], btype="band", output="sos")
    velvet_tex = sosfiltfilt(sos_velvet, rng.standard_normal(n))
    velvet_tex = velvet_tex / (np.sqrt(np.mean(velvet_tex ** 2)) + 1e-12)
    rub = (10.0 ** (-41.5 / 20.0)) * velvet_tex * glide_env

    impulses = np.zeros(n, dtype=np.float64)
    contact_mask = dep > 0.25
    onsets = np.where(np.diff(contact_mask.astype(int), prepend=0) == 1)[0]
    releases = np.where(np.diff(contact_mask.astype(int), prepend=0) == -1)[0]

    for tk_on in onsets[:1]:
        i0 = int(round((tk_on / 60.0) * sr))
        m = min(int(0.060 * sr), n - i0)
        if m > 0:
            tau = np.arange(m, dtype=np.float64) / sr
            tap = (
                0.022 * np.exp(-tau / 0.011) * np.sin(2.0 * np.pi * 210.0 * tau)
                + 0.008 * np.exp(-tau / 0.0045) * np.sin(2.0 * np.pi * 980.0 * tau)
            )
            tap *= np.minimum(1.0, tau / 0.0015)
            impulses[i0 : i0 + m] += tap

    for tk_off in releases[:1]:
        i0 = int(round((tk_off / 60.0) * sr))
        m = min(int(0.045 * sr), n - i0)
        if m > 0:
            tau = np.arange(m, dtype=np.float64) / sr
            rel = 0.008 * np.exp(-tau / 0.009) * np.sin(2.0 * np.pi * 280.0 * tau)
            rel *= np.minimum(1.0, tau / 0.002)
            impulses[i0 : i0 + m] += rel

    sig = room_air + rub + impulses
    fade_n = int(0.12 * sr)
    sig[:fade_n] *= np.linspace(0.0, 1.0, fade_n)
    sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    stereo = np.stack([pcm, pcm], axis=-1)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keyframes", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    if args.keyframes:
        QA_OUT.mkdir(parents=True, exist_ok=True)
        _init_worker()
        for f_i, tag in [
            (6,   "01_slide_in_2col"),
            (16,  "02_expand_to_3col"),
            (76,  "03_3col_zhong_lock"),
            (136, "04_2col_zhong_reveal"),
        ]:
            out_p = QA_OUT / f"qa_adap_{tag}_f{f_i:04d}.jpg"
            _compose_frame(f_i, out_p)
            print(f"[QA ADAP 6s] {out_p.name}")
        return

    if args.all:
        t0 = time.time()
        FRAMES_OUT.mkdir(parents=True, exist_ok=True)
        tasks = [(f_i, str(FRAMES_OUT / f"{f_i:04d}.jpg")) for f_i in range(144)]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
            for _ in ex.map(_worker_task, tasks, chunksize=8):
                pass
        print(f"[HUD 6s ADAP] Composited 144/144 blind-read frames ({time.time() - t0:.1f}s)", flush=True)

        foley_6s = BLIND_ROOT / "blind_read_foley.wav"
        _generate_subtle_foley(foley_6s)

        out_6s = BLIND_ROOT / "RevoTron_Blind_Tactile_Read_Zhong_HUD_6s.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-framerate", "24", "-i", str(FRAMES_OUT / "%04d.jpg"),
                "-i", str(foley_6s),
                "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-t", "6.0",
                str(out_6s),
            ],
            check=True,
        )
        print(f"[SAVED 6s ADAP] {out_6s} ({out_6s.stat().st_size / 1e6:.2f} MB)", flush=True)

        splice_dir = BLIND_ROOT / "director_cut_frames"
        splice_dir.mkdir(parents=True, exist_ok=True)
        for p_old in splice_dir.glob("*.jpg"):
            p_old.unlink()

        src_30s = TACTILE_30S_ROOT / "hud_frames"
        idx = 0
        for f_i in range(637):
            (splice_dir / f"{idx:04d}.jpg").symlink_to((src_30s / f"{f_i:04d}.jpg").resolve())
            idx += 1
        for f_i in range(144):
            (splice_dir / f"{idx:04d}.jpg").symlink_to((FRAMES_OUT / f"{f_i:04d}.jpg").resolve())
            idx += 1
        for f_i in range(637, 720):
            (splice_dir / f"{idx:04d}.jpg").symlink_to((src_30s / f"{f_i:04d}.jpg").resolve())
            idx += 1
        assert idx == 864, f"Expected 864 frames (36.0s), got {idx}"

        orig_foley = STUDIO_30S_ROOT / "contact_foley.wav"
        out_36s = BLIND_ROOT / "RevoTron_Mahjong_Tactile_DirectorCut_36s.mp4"
        split_t = 637.0 / 24.0

        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-framerate", "24", "-i", str(splice_dir / "%04d.jpg"),
                "-i", str(orig_foley),
                "-i", str(foley_6s),
                "-filter_complex",
                f"[1:a]atrim=start=0:end={split_t:.6f},asetpts=PTS-STARTPTS[a1];"
                f"[2:a]atrim=start=0:end=6.0,asetpts=PTS-STARTPTS[a2];"
                f"[1:a]atrim=start={split_t:.6f}:end=30.0,asetpts=PTS-STARTPTS[a3];"
                f"[a1][a2][a3]concat=n=3:v=0:a=1[a]",
                "-map", "0:v", "-map", "[a]",
                "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-t", "36.0",
                str(out_36s),
            ],
            check=True,
        )
        print(f"[SAVED 36s ADAP] {out_36s} ({out_36s.stat().st_size / 1e6:.2f} MB, total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
