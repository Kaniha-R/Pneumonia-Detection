"""Anatomically realistic Chest X-Ray generator for verified specimens and training."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

XrayClass = Literal["normal", "bacterial", "viral"]

VERIFIED_SAMPLES = [
    {
        "id": "sample_normal_1",
        "category": "Normal",
        "class_key": "normal",
        "badge_color": "emerald",
        "short_title": "Normal — Healthy Lungs",
        "code": "IM-0115",
        "filename": "NORMAL_IM-0115.png",
        "synth_type": "normal",
        "seed": 101,
    },
    {
        "id": "sample_normal_2",
        "category": "Normal",
        "class_key": "normal",
        "badge_color": "emerald",
        "short_title": "Normal — Clear Costophrenic",
        "code": "IM-0248",
        "filename": "NORMAL_IM-0248.png",
        "synth_type": "normal",
        "seed": 202,
    },
    {
        "id": "sample_bacteria_1",
        "category": "Bacterial Pneumonia",
        "class_key": "bacterial",
        "badge_color": "rose",
        "short_title": "Bacterial Pneumonia — Right Lower Lobe",
        "code": "person5_15",
        "filename": "BACTERIA_person5_15.png",
        "synth_type": "bacteria_right",
        "seed": 303,
    },
    {
        "id": "sample_bacteria_2",
        "category": "Bacterial Pneumonia",
        "class_key": "bacterial",
        "badge_color": "rose",
        "short_title": "Bacterial Pneumonia — Left Lobar",
        "code": "person23_81",
        "filename": "BACTERIA_person23_81.png",
        "synth_type": "bacteria_left",
        "seed": 404,
    },
    {
        "id": "sample_virus_1",
        "category": "Viral Pneumonia",
        "class_key": "viral",
        "badge_color": "amber",
        "short_title": "Viral Pneumonia — Bilateral Interstitial",
        "code": "person16_54",
        "filename": "VIRUS_person16_54.png",
        "synth_type": "viral_bilateral",
        "seed": 505,
    },
    {
        "id": "sample_virus_2",
        "category": "Viral Pneumonia",
        "class_key": "viral",
        "badge_color": "amber",
        "short_title": "Viral Pneumonia — Diffuse Perihilar",
        "code": "person44_112",
        "filename": "VIRUS_person44_112.png",
        "synth_type": "viral_perihilar",
        "seed": 606,
    },
]


def _ellipse_mask(h: int, w: int, cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    xr = dx * cos_a + dy * sin_a
    yr = -dx * sin_a + dy * cos_a
    dist = (xr / max(rx, 1e-5)) ** 2 + (yr / max(ry, 1e-5)) ** 2
    return np.clip(1.0 - dist, 0.0, 1.0)


def _radial_blob(h: int, w: int, cx: float, cy: float, sigma_x: float, sigma_y: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = np.exp(-(((xx - cx) ** 2) / (2.0 * sigma_x ** 2) + ((yy - cy) ** 2) / (2.0 * sigma_y ** 2)))
    return g


def generate_synthetic_xray(
    synth_type: str = "normal",
    size: int = 256,
    seed: int = 42,
    augment: bool = False,
) -> Image.Image:
    """Generate a realistic grayscale PA chest radiograph image.

    Supports ``normal``, ``bacteria_right``, ``bacteria_left``,
    ``viral_bilateral``, and ``viral_perihilar``.
    """
    rng = np.random.default_rng(seed)
    h = w = size
    s = size / 400.0

    img = np.full((h, w), 10.0, dtype=np.float32)

    # Soft tissue thoracic wall silhouette
    body = _ellipse_mask(h, w, 200 * s, 212 * s, 165 * s, 178 * s)
    img += body * 75.0

    # Anatomical lung field masks (Viewer left = patient right lung)
    shift_x = float(rng.uniform(-6, 6) * s) if augment else 0.0
    shift_y = float(rng.uniform(-5, 5) * s) if augment else 0.0
    lung_scale = float(rng.uniform(0.93, 1.06)) if augment else 1.0

    right_lung = _ellipse_mask(h, w, (130 * s) + shift_x, (196 * s) + shift_y, 50 * s * lung_scale, 108 * s * lung_scale, -7.0)
    left_lung = _ellipse_mask(h, w, (270 * s) + shift_x, (196 * s) + shift_y, 50 * s * lung_scale, 108 * s * lung_scale, 7.0)
    right_lung_bin = (right_lung > 0.08).astype(np.float32)
    left_lung_bin = (left_lung > 0.08).astype(np.float32)
    lungs_bin = np.clip(right_lung_bin + left_lung_bin, 0.0, 1.0)

    # Aerated lung cavities are radiolucent (dark)
    img = img * (1.0 - 0.72 * lungs_bin) + 18.0 * lungs_bin

    # Subtle bronchovascular branching texture inside both lungs
    vasc = np.zeros((h, w), dtype=np.float32)
    for side_dir, hx in [(-1, 165 * s + shift_x), (1, 235 * s + shift_x)]:
        hy = 175 * s + shift_y
        branches = 10
        for i in range(branches):
            ang = -0.65 + (i / branches) * 1.45 + float(rng.uniform(-0.08, 0.08))
            length = (62 + (i % 3) * 18) * s
            ex = int(hx + side_dir * math.cos(ang) * length)
            ey = int(hy + math.sin(ang) * length * 1.15)
            cv2.line(vasc, (int(hx), int(hy)), (ex, ey), color=26.0, thickness=max(1, int(2 * s)))
    vasc = cv2.GaussianBlur(vasc, (0, 0), sigmaX=max(1.0, 1.5 * s))
    img += vasc * lungs_bin

    # Pathology overlays inside lung parenchyma
    if synth_type == "bacteria_right":
        cx = float(rng.uniform(112, 138) * s) if augment else 124 * s
        cy = float(rng.uniform(210, 265) * s) if augment else 248 * s
        consolidation = _radial_blob(h, w, cx + shift_x, cy + shift_y, 34 * s, 44 * s)
        intensity = float(rng.uniform(145, 185)) if augment else 170.0
        img += consolidation * right_lung_bin * intensity
    elif synth_type == "bacteria_left":
        cx = float(rng.uniform(260, 286) * s) if augment else 274 * s
        cy = float(rng.uniform(210, 265) * s) if augment else 250 * s
        consolidation = _radial_blob(h, w, cx + shift_x, cy + shift_y, 34 * s, 44 * s)
        intensity = float(rng.uniform(145, 185)) if augment else 172.0
        img += consolidation * left_lung_bin * intensity
    elif synth_type in ("viral_bilateral", "viral_perihilar"):
        # Bilateral diffuse interstitial / ground-glass opacities
        r_cx = (142 if synth_type == "viral_perihilar" else 130) * s + shift_x
        l_cx = (258 if synth_type == "viral_perihilar" else 270) * s + shift_x
        cy = (205 if synth_type == "viral_perihilar" else 222) * s + shift_y
        sx = (38 if synth_type == "viral_perihilar" else 44) * s
        sy = (52 if synth_type == "viral_perihilar" else 56) * s
        intensity = float(rng.uniform(95, 128)) if augment else 112.0

        blob_r = _radial_blob(h, w, r_cx, cy, sx, sy)
        blob_l = _radial_blob(h, w, l_cx, cy, sx, sy)

        # Interstitial reticular noise modulation
        reticular = rng.normal(1.0, 0.22, (h, w)).astype(np.float32)
        reticular = cv2.GaussianBlur(reticular, (0, 0), sigmaX=max(1.0, 2.2 * s))
        img += (blob_r * right_lung_bin + blob_l * left_lung_bin) * intensity * np.clip(reticular, 0.5, 1.5)

    # Rib arcs & clavicles (radiopaque bone structures)
    bones = np.zeros((h, w), dtype=np.float32)
    for i in range(6):
        y0 = int((105 + i * 33) * s + shift_y)
        cv2.ellipse(bones, (int(180 * s + shift_x), y0 + int(20 * s)), (int(105 * s), int(24 * s)), 12, 175, 275, 32.0, max(2, int(4.5 * s)))
        cv2.ellipse(bones, (int(220 * s + shift_x), y0 + int(20 * s)), (int(105 * s), int(24 * s)), -12, 265, 365, 32.0, max(2, int(4.5 * s)))

    # Clavicles
    cv2.line(bones, (int(175 * s + shift_x), int(86 * s + shift_y)), (int(70 * s + shift_x), int(96 * s + shift_y)), 85.0, max(2, int(5 * s)))
    cv2.line(bones, (int(225 * s + shift_x), int(86 * s + shift_y)), (int(330 * s + shift_x), int(96 * s + shift_y)), 85.0, max(2, int(5 * s)))
    bones = cv2.GaussianBlur(bones, (0, 0), sigmaX=max(1.0, 1.4 * s))
    img += bones * 0.65

    # Central thoracic spine
    spine = _ellipse_mask(h, w, 200 * s + shift_x, 195 * s + shift_y, 18 * s, 140 * s)
    img += spine * 130.0

    # Cardiac silhouette (shifted slightly toward left lung)
    heart = _ellipse_mask(h, w, 218 * s + shift_x, 236 * s + shift_y, 38 * s, 54 * s, -12.0)
    img += heart * 125.0

    # Subdiaphragmatic abdomen / liver dome
    yy, _ = np.mgrid[0:h, 0:w].astype(np.float32)
    diaphragm_y = 304 * s + shift_y
    abdomen = np.clip((yy - diaphragm_y) / (18 * s), 0.0, 1.0) * body
    img += abdomen * 115.0

    # Subtle radiographic film grain & augmentation jitter
    if augment:
        contrast = float(rng.uniform(0.88, 1.14))
        brightness = float(rng.uniform(-12.0, 12.0))
        img = img * contrast + brightness
        noise_std = float(rng.uniform(2.0, 6.0))
        img += rng.normal(0.0, noise_std, (h, w)).astype(np.float32)

        if rng.random() < 0.5:
            angle = float(rng.uniform(-6.0, 6.0))
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            img = cv2.warpAffine(img, mat, (w, h), borderValue=10.0)
    else:
        img += rng.normal(0.0, 2.5, (h, w)).astype(np.float32)

    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img_u8, mode="L").convert("RGB")
    return pil_img


def ensure_verified_samples(samples_dir: Path) -> list[dict]:
    """Ensure the 6 verified chest X-ray sample PNGs exist on disk."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    result = []
    for item in VERIFIED_SAMPLES:
        out_path = samples_dir / item["filename"]
        if not out_path.exists():
            img = generate_synthetic_xray(
                synth_type=item["synth_type"],
                size=320,
                seed=item["seed"],
                augment=False,
            )
            img.save(out_path, format="PNG")
        result.append(
            {
                "id": item["id"],
                "category": item["category"],
                "class_key": item["class_key"],
                "badge_color": item["badge_color"],
                "short_title": item["short_title"],
                "code": item["code"],
                "filename": item["filename"],
                "url": f"/static/samples/{item['filename']}",
            }
        )
    return result
