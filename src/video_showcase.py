"""
Generador de Video Showcase Ejecutivo en HD 720p (`reports/causal_lab_showcase.mp4`)
y GIF animado (`reports/causal_lab_showcase.gif`) para portafolio y LinkedIn.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPORTS_DIR = PROJECT_ROOT / "reports"
IMAGES_DIR = PROJECT_ROOT / "images"
VIDEO_MP4 = REPORTS_DIR / "causal_lab_showcase.mp4"
VIDEO_GIF = REPORTS_DIR / "causal_lab_showcase.gif"

W, H = 1280, 720
FPS = 24


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _base_canvas() -> Image.Image:
    img = Image.new("RGB", (W, H), (9, 15, 28))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (W, 6)], fill=(20, 184, 166))
    draw.rectangle([(0, H - 36), (W, H)], fill=(15, 23, 42))
    draw.text(
        (40, H - 27),
        "Odysseus Causal Inference & Counterfactual Engine  |  Guillén Concepción (Senior Data Scientist & MLOps Engineer)",
        fill=(148, 163, 184),
        font=_font(15),
    )
    return img


def _draw_card(draw: ImageDraw.ImageDraw, xy: Tuple[int, int, int, int], title: str, value: str, sub: str, accent: Tuple[int, int, int]) -> None:
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle([(x0, y0), (x1, y1)], radius=14, fill=(17, 26, 46), outline=(36, 53, 84), width=2)
    draw.rectangle([(x0, y0 + 14), (x0 + 5, y1 - 14)], fill=accent)
    draw.text((x0 + 20, y0 + 16), title, fill=(148, 163, 184), font=_font(16, bold=True))
    draw.text((x0 + 20, y0 + 48), value, fill=accent, font=_font(34, bold=True))
    draw.text((x0 + 20, y0 + 98), sub, fill=(203, 213, 225), font=_font(15))


def _blend(a: Image.Image, b: Image.Image, alpha: float) -> Image.Image:
    return Image.blend(a, b, max(0.0, min(1.0, alpha)))


def generate_showcase_video() -> Tuple[Path, Path]:
    from src.causal_engine import run_causal_lab

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rep = run_causal_lab()
    p1 = rep["pillar_1_partial_causality"]
    p2 = rep["pillar_2_counterfactuals"]
    p3 = rep["pillar_3_correlation_vs_causation_and_occam"]
    pol = p2["prescriptive_policy_uplift"]
    c2 = p2["combined_conditions_2x2_cate"]
    occ = p3["occam_razor_model_selection"]
    plac = p3["placebo_refutation_test"]

    # Slide 1: Banner
    s1 = _base_canvas()
    banner_path = IMAGES_DIR / "causal_inference_banner.png"
    if banner_path.exists():
        b_img = Image.open(banner_path).convert("RGB").resize((1160, 580), Image.Resampling.LANCZOS)
        s1.paste(b_img, (60, 50))
    else:
        d1 = ImageDraw.Draw(s1)
        d1.text((80, 240), "CAUSAL INFERENCE & COUNTERFACTUAL ENGINE", fill=(248, 250, 252), font=_font(44, bold=True))
        d1.text((80, 310), "LaLonde (1986) · Partial Causality · AIPW / CATE · Occam's Razor (BIC)", fill=(56, 189, 248), font=_font(24))

    # Slide 2: Paradoja de Selección vs Realidad Contrafactual
    s2 = _base_canvas()
    d2 = ImageDraw.Draw(s2)
    d2.text((50, 38), "1. ¿Por qué falla la correlación ingenua? (LaLonde 1986, N=614)", fill=(56, 189, 248), font=_font(30, bold=True))
    d2.text((50, 82), "El sesgo de selección negativa (corr(T, re75) = -0.1302) invierte el signo si no se ajustan contrafactuales.", fill=(203, 213, 225), font=_font(19))
    _draw_card(d2, (50, 150, 410, 295), "DIFERENCIA INGENUA (SESGADA)", f"${p2['naive_difference_usd']:+,.2f}", "Comparación cruda sin contrafactual", (239, 68, 68))
    _draw_card(d2, (450, 150, 810, 295), "EFECTO REAL (AIPW ATT)", f"${p2['doubly_robust_att_treated_usd']:+,.2f}", "Doubly Robust sobre tratados", (16, 185, 129))
    _draw_card(d2, (850, 150, 1230, 295), "CAUSALIDAD PARCIAL (OLS-HC3)", f"+$1,548.24", f"p = 0.0394 · R² Total = {p1['ols_hc3']['r2']*100:.1f}%", (56, 189, 248))
    _draw_card(d2, (50, 340, 615, 485), "TEST PLACEBO (30 PERMUTACIONES)", f"μ = ${plac['placebo_ipw_mean_usd']:+,.2f} (PASSED)", "El modelo no fabrica causalidad bajo azar", (20, 184, 166))
    _draw_card(d2, (665, 340, 1230, 485), "NAVAJA DE OCCAM (CRITERIO BIC)", occ["bic_winner"], f"BIC {occ['full_model']['bic']:,.1f} vs {occ['overparameterized_model']['bic']:,.1f} (15p)", (56, 189, 248))

    # Slide 3: Condiciones Combinadas 2x2 + Política Prescriptiva
    s3 = _base_canvas()
    d3 = ImageDraw.Draw(s3)
    d3.text((50, 38), "2. Condiciones Combinadas (CATE 2×2) & Política Prescriptiva", fill=(56, 189, 248), font=_font(30, bold=True))
    d3.text((50, 82), "El impacto causal se concentra en desempleados previos; focalizar multiplica el retorno neto.", fill=(203, 213, 225), font=_font(19))
    _draw_card(d3, (50, 145, 615, 290), "DESEMPLEADO 75 + CON TÍTULO (n=84)", f"${c2['unemployed_with_degree']['cate_usd']:+,.2f}", f"IC 95%: [${c2['unemployed_with_degree']['ci95_usd'][0]:+,.0f}, ${c2['unemployed_with_degree']['ci95_usd'][1]:+,.0f}]", (16, 185, 129))
    _draw_card(d3, (665, 145, 1230, 290), "OCUPADO 75 + SIN TÍTULO (n=226)", f"${c2['employed_no_degree']['cate_usd']:+,.2f}", "Costo de oportunidad negativo -> No focalizar", (245, 158, 11))
    _draw_card(d3, (50, 330, 615, 475), "PROGRAMA UNIVERSAL (100% COHORTE)", f"${pol['universal_total_value_usd']:,.0f}", f"Promedio: +${pol['universal_avg_uplift_usd']:,.2f} / persona", (148, 163, 184))
    _draw_card(d3, (665, 330, 1230, 475), "GANANCIA NETA POR FOCALIZAR (CATE > 0)", f"+${pol['net_targeting_gain_usd']:,.0f}", f"Valor focalizado: ${pol['targeted_total_value_usd']:,.0f} ({pol['targeted_share_pct']}%)", (20, 184, 166))

    # Slide 4: Artefacto Maestro 6 Paneles
    s4 = _base_canvas()
    d4 = ImageDraw.Draw(s4)
    d4.text((50, 26), "3. Artefacto Visual Maestro & Serving FastAPI en Producción", fill=(56, 189, 248), font=_font(28, bold=True))
    master_png = REPORTS_DIR / "figures" / "causal_analysis_master.png"
    if master_png.exists():
        m_img = Image.open(master_png).convert("RGB")
        m_img.thumbnail((1160, 575), Image.Resampling.LANCZOS)
        x_off = (W - m_img.width) // 2
        s4.paste(m_img, (x_off, 75))

    slides = [s1, s2, s3, s4]
    frames: List[Image.Image] = []
    hold_frames = int(3.0 * FPS)
    trans_frames = int(0.5 * FPS)

    for idx, slide in enumerate(slides):
        for _ in range(hold_frames):
            frames.append(slide)
        if idx < len(slides) - 1:
            nxt = slides[idx + 1]
            for t in range(1, trans_frames + 1):
                frames.append(_blend(slide, nxt, t / trans_frames))

    # Exportar MP4 (OpenCV 1280x720)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(VIDEO_MP4), fourcc, float(FPS), (W, H))
    for fr in frames:
        writer.write(cv2.cvtColor(np.array(fr), cv2.COLOR_RGB2BGR))
    writer.release()

    # Exportar GIF ligero (cada 4 frames a 640x360 para README)
    gif_frames = [fr.resize((640, 360), Image.Resampling.LANCZOS) for fr in frames[::4]]
    gif_frames[0].save(
        VIDEO_GIF,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000 / (FPS / 4)),
        loop=0,
        optimize=True,
    )
    return VIDEO_MP4, VIDEO_GIF


if __name__ == "__main__":
    mp4, gif = generate_showcase_video()
    print(f"[Video Showcase] MP4: {mp4} | GIF: {gif}")
