"""Render a cinematic rack-focus bokeh + centered large 'RevoBench' foreground-pop outro
onto the final Shot 8 rise frames (637..719) shared by both the 30s studio film and the 36s Director's Cut.

Effects:
  - Progressive optical rack-focus Gaussian bokeh blur (0 -> 15 px) pulling the background robots/table softly out of focus
  - Luxury midnight-slate radial studio vignette + subtle center optical separation scrim
  - Centered large 2x-supersampled 'RevoBench' (Avenir Next Demi Bold, 122 px) with:
      * deep soft contact shadow for 3D foreground lift
      * delicate sky-cyan rim halo glow matching the visuotactile HUD palette
      * pearl-silver vertical metallic gradient across the letterforms
      * gentle forward scale settle (0.93x -> 1.00x)
  - Luminous expanding cyan-white hairline divider + wide-tracked uppercase subtitle ('BIMANUAL VISUOTACTILE BENCHMARK')

Usage:
  python3 render_cinema_outro.py --keyframes
  python3 render_cinema_outro.py --apply
"""
from __future__ import annotations
import os

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(os.environ.get("REVOBENCH_ROOT", "."))
STUDIO_FRAMES = REPO_ROOT / "outputs/mahjong_studio_guard_escort_v2_20261129/frames"
HUD_FRAMES_30S = REPO_ROOT / "outputs/mahjong_tactile_studio_20261129/hud_frames"
QA_DIR = REPO_ROOT / "outputs/mahjong_blind_read_20261129/qa_outro"

FONT_AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
W, H = 1280, 720
START_F = 637
END_F = 719  # inclusive (83 frames = 3.458s)


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, float(x)))
    return 1.0 - (1.0 - x) ** 3


def _build_radial_scrim(w: int, h: int) -> np.ndarray:
    """Normalized radial mask in [0.38 center .. 0.62 edges] for cinematic foreground separation."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / (w * 0.52)
    ny = (yy - h * 0.48) / (h * 0.55)
    r2 = np.clip(nx * nx + ny * ny, 0.0, 2.0)
    # Soft studio darkening: gentle ~36% at center so blurred robots still glow through, ~60% vignette at corners
    return np.clip(0.35 + 0.25 * (r2 ** 0.85), 0.0, 0.68)


SCRIM_MASK = _build_radial_scrim(W, H)


def _render_tracked_text_mask(text: str, font: ImageFont.FreeTypeFont, tracking_px: float) -> tuple[Image.Image, int, int]:
    """Render crisp grayscale alpha mask of letter-spaced text."""
    dummy = Image.new("L", (1, 1), 0)
    d0 = ImageDraw.Draw(dummy)
    advances = [d0.textlength(ch, font=font) for ch in text]
    total_w = int(round(sum(advances) + tracking_px * max(0, len(text) - 1)))
    bbox = d0.textbbox((0, 0), text, font=font)
    ascent_top = bbox[1]
    text_h = bbox[3] - bbox[1]
    pad = 80
    img = Image.new("L", (total_w + pad * 2, text_h + pad * 2), 0)
    dr = ImageDraw.Draw(img)
    cx = float(pad)
    for ch, adv in zip(text, advances):
        dr.text((cx, pad - ascent_top), ch, font=font, fill=255)
        cx += adv + tracking_px
    return img, total_w, text_h


def _build_hero_title_layer() -> Image.Image:
    """Pre-render 2x-supersampled centered 'RevoBench' RGBA layer with metallic pearl fill, shadow & cyan rim glow."""
    S = 2
    font_main = ImageFont.truetype(FONT_AVENIR, 122 * S, index=2)  # Avenir Next Demi Bold
    mask_2x, tw_2x, th_2x = _render_tracked_text_mask("RevoBench", font_main, tracking_px=4.0 * S)

    mw, mh = mask_2x.size
    m_np = np.asarray(mask_2x, dtype=np.float32) / 255.0

    # Vertical silver-pearl luminance gradient on the letterforms (#FFFFFF top -> #D4E4F5 bottom)
    yy = np.linspace(0.0, 1.0, mh, dtype=np.float32)[:, None]
    r_g = (255.0 * (1.0 - yy) + 214.0 * yy)
    g_g = (255.0 * (1.0 - yy) + 230.0 * yy)
    b_g = (255.0 * (1.0 - yy) + 247.0 * yy)
    fill_rgba = np.zeros((mh, mw, 4), dtype=np.uint8)
    fill_rgba[..., 0] = np.clip(r_g, 0, 255).astype(np.uint8)
    fill_rgba[..., 1] = np.clip(g_g, 0, 255).astype(np.uint8)
    fill_rgba[..., 2] = np.clip(b_g, 0, 255).astype(np.uint8)
    fill_rgba[..., 3] = np.clip(m_np * 255.0, 0, 255).astype(np.uint8)
    fill_img = Image.fromarray(fill_rgba, mode="RGBA")

    # 1) Deep soft drop shadow for 3D depth separation
    sh_alpha = mask_2x.filter(ImageFilter.GaussianBlur(radius=26 * S)).point(lambda v: int(v * 0.72))
    shadow = Image.new("RGBA", (mw, mh), (3, 7, 16, 0))
    shadow.putalpha(sh_alpha)

    # 2) Subtle sky-cyan optical rim aura glow (ties into the visuotactile HUD palette)
    glow_alpha = mask_2x.filter(ImageFilter.GaussianBlur(radius=18 * S)).point(lambda v: int(v * 0.34))
    glow = Image.new("RGBA", (mw, mh), (96, 198, 255, 0))
    glow.putalpha(glow_alpha)

    # 3) Tight crisp white core bloom
    bloom_alpha = mask_2x.filter(ImageFilter.GaussianBlur(radius=4 * S)).point(lambda v: int(v * 0.28))
    bloom = Image.new("RGBA", (mw, mh), (235, 246, 255, 0))
    bloom.putalpha(bloom_alpha)

    comp = Image.new("RGBA", (mw, mh), (0, 0, 0, 0))
    comp.alpha_composite(shadow, (0, 9 * S))
    comp.alpha_composite(glow, (0, 0))
    comp.alpha_composite(bloom, (0, 0))
    comp.alpha_composite(fill_img, (0, 0))

    return comp.resize((mw // S, mh // S), Image.Resampling.LANCZOS)


def _build_subtitle_layer() -> Image.Image:
    """Pre-render crisp wide-tracked uppercase subtitle with soft depth shadow."""
    S = 2
    font_sub = ImageFont.truetype(FONT_AVENIR, 15 * S, index=5)  # Avenir Next Medium
    mask_2x, _, _ = _render_tracked_text_mask("BIMANUAL  VISUOTACTILE  BENCHMARK", font_sub, tracking_px=5.5 * S)
    mw, mh = mask_2x.size

    sh_a = mask_2x.filter(ImageFilter.GaussianBlur(radius=7 * S)).point(lambda v: int(v * 0.70))
    shadow = Image.new("RGBA", (mw, mh), (3, 7, 16, 0))
    shadow.putalpha(sh_a)

    fill = Image.new("RGBA", (mw, mh), (220, 234, 248, 0))
    fill.putalpha(mask_2x.point(lambda v: int(v * 0.90)))

    comp = Image.new("RGBA", (mw, mh), (0, 0, 0, 0))
    comp.alpha_composite(shadow, (0, 3 * S))
    comp.alpha_composite(fill, (0, 0))
    return comp.resize((mw // S, mh // S), Image.Resampling.LANCZOS)


HERO_TITLE = _build_hero_title_layer()
HERO_SUB = _build_subtitle_layer()


def render_outro_frame(frame_idx: int, out_path: Path):
    u = (frame_idx - START_F) / max(1, (END_F - START_F))  # 0.0 -> 1.0 across Shot 8 (3.46s)

    base = Image.open(STUDIO_FRAMES / f"{frame_idx:04d}.jpg").convert("RGB")

    # 1. Progressive rack-focus background bokeh blur (0 -> 15 px) + soft dark radial studio spotlight scrim
    b_prog = _smoothstep((u - 0.10) / 0.48)
    if b_prog > 0.002:
        blur_r = 15.0 * b_prog
        blurred = base.filter(ImageFilter.GaussianBlur(radius=blur_r))
        # Blend sharp -> blurred smoothly for zero quantization step at tiny radii
        arr_sharp = np.asarray(base, dtype=np.float32)
        arr_blur = np.asarray(blurred, dtype=np.float32)
        mix = min(1.0, b_prog * 2.2)
        arr = arr_sharp * (1.0 - mix) + arr_blur * mix

        # Apply subtle cool midnight-slate radial scrim so glowing foreground text pops cleanly
        scrim_a = (SCRIM_MASK * b_prog)[..., None]
        scrim_col = np.array([7.0, 12.0, 22.0], dtype=np.float32)
        arr = arr * (1.0 - scrim_a) + scrim_col * scrim_a
        canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    else:
        canvas = base.convert("RGBA")

    # 2. Hero centered 'RevoBench' title with gentle forward settle (0.93x -> 1.00x)
    a_title = _ease_out_cubic((u - 0.16) / 0.42)
    if a_title > 0.005:
        scale = 0.93 + 0.07 * a_title
        tw, th = HERO_TITLE.size
        sw, sh = max(2, int(round(tw * scale))), max(2, int(round(th * scale)))
        t_img = HERO_TITLE.resize((sw, sh), Image.Resampling.LANCZOS) if abs(scale - 1.0) > 1e-3 else HERO_TITLE.copy()
        if a_title < 0.999:
            r_, g_, b_, a_ = t_img.split()
            t_img = Image.merge("RGBA", (r_, g_, b_, a_.point(lambda v: int(v * a_title))))
        tx = (W - sw) // 2
        ty = int(round(H * 0.465 - sh / 2))
        canvas.alpha_composite(t_img, (tx, ty))

    # 3. Expanding luminous hairline accent rule + wide-tracked subtitle
    a_sub = _smoothstep((u - 0.34) / 0.36)
    if a_sub > 0.005:
        # Glowing cyan-white centered hairline expanding 0 -> 260 px
        line_w = int(round(260.0 * _ease_out_cubic((u - 0.30) / 0.36)))
        if line_w >= 4:
            line_layer = Image.new("RGBA", (W, 24), (0, 0, 0, 0))
            lx0 = (W - line_w) // 2
            xs = np.linspace(-1.0, 1.0, line_w, dtype=np.float32)
            falloff = np.clip(1.0 - xs * xs, 0.0, 1.0) ** 1.6
            # Core 2px line + soft glow
            arr_l = np.zeros((24, W, 4), dtype=np.uint8)
            for dy, mult in [(-1, 0.35), (0, 1.0), (1, 0.35)]:
                y_row = 12 + dy
                # Cyan outer -> pure ice-white center
                arr_l[y_row, lx0 : lx0 + line_w, 0] = np.clip(105 + 150 * falloff, 0, 255).astype(np.uint8)
                arr_l[y_row, lx0 : lx0 + line_w, 1] = np.clip(205 + 50 * falloff, 0, 255).astype(np.uint8)
                arr_l[y_row, lx0 : lx0 + line_w, 2] = 255
                arr_l[y_row, lx0 : lx0 + line_w, 3] = np.clip(235 * falloff * mult * a_sub, 0, 255).astype(np.uint8)
            line_img = Image.fromarray(arr_l, mode="RGBA")
            line_glow = line_img.filter(ImageFilter.GaussianBlur(radius=4))
            canvas.alpha_composite(line_glow, (0, 405))
            canvas.alpha_composite(line_img, (0, 405))

        # Subtitle floating smoothly up 6px as it fades in
        sw, sh = HERO_SUB.size
        s_img = HERO_SUB.copy()
        if a_sub < 0.999:
            r_, g_, b_, a_ = s_img.split()
            s_img = Image.merge("RGBA", (r_, g_, b_, a_.point(lambda v: int(v * a_sub))))
        sx = (W - sw) // 2
        sy = int(round(442 - sh / 2 + (1.0 - a_sub) * 6.0))
        canvas.alpha_composite(s_img, (sx, sy))

    canvas.convert("RGB").save(out_path, quality=95)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keyframes", action="store_true")
    p.add_argument("--apply", action="store_true")
    args = p.parse_args()

    if args.keyframes:
        QA_DIR.mkdir(parents=True, exist_ok=True)
        for fi, tag in [(648, "01_start_blur"), (668, "02_title_pop"), (690, "03_full_lockup"), (715, "04_final_hold")]:
            out_p = QA_DIR / f"qa_outro_{tag}_f{fi:04d}.jpg"
            render_outro_frame(fi, out_p)
            print(f"[QA OUTRO] {out_p.name}")

    if args.apply:
        for fi in range(START_F, END_F + 1):
            render_outro_frame(fi, HUD_FRAMES_30S / f"{fi:04d}.jpg")
        print(f"[OUTRO APPLIED] Updated frames {START_F}..{END_F} in {HUD_FRAMES_30S}")


if __name__ == "__main__":
    main()
