"""PyTorch CNN model, Grad-CAM explainability, and radiomic inference engine."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

CLASS_NAMES = ["normal", "bacterial", "viral"]
CLASS_LABELS = {
    "normal": "Normal",
    "bacterial": "Bacterial Pneumonia",
    "viral": "Viral Pneumonia",
}

CLINICAL_PROFILES = {
    "normal": {
        "banner_title": "NORMAL",
        "theme": "emerald",
        "findings": (
            "Clear bilateral radiolucent lung parenchyma with sharp costophrenic and "
            "cardiophrenic angles. Normal cardiothoracic ratio (<0.50) and intact "
            "diaphragmatic contours without focal consolidation."
        ),
        "causes": (
            "No acute infectious infiltrate, alveolar exudate, or pleural effusion "
            "identified on posteroanterior thoracic projection."
        ),
        "next_steps": (
            "Routine clinical correlation. No empiric antimicrobial therapy indicated "
            "based solely on thoracic imaging findings."
        ),
        "prevention": (
            "Maintain routine immunization schedule (pneumococcal & annual influenza "
            "vaccines), hand hygiene, and smoke-free respiratory care."
        ),
    },
    "bacterial": {
        "banner_title": "BACTERIAL PNEUMONIA",
        "theme": "rose",
        "findings": (
            "Dense, homogeneous lobar/segmental alveolar consolidation with air "
            "bronchograms and marked unilateral parenchymal radio-opacity."
        ),
        "causes": (
            "Commonly associated with Streptococcus pneumoniae, Haemophilus influenzae, "
            "or Staphylococcus aureus causing exudative alveolar filling."
        ),
        "next_steps": (
            "Urgent clinical evaluation, pulse oximetry, CBC/CRP labs, sputum culture, "
            "and prompt empiric guideline-directed antibiotic therapy."
        ),
        "prevention": (
            "PCV15/PCV20 pneumococcal vaccination, smoking cessation, pulmonary hygiene, "
            "and early medical review for persistent productive fever."
        ),
    },
    "viral": {
        "banner_title": "VIRAL PNEUMONIA",
        "theme": "amber",
        "findings": (
            "Diffuse bilateral perihilar and interstitial ground-glass opacities with "
            "accentuated bronchovascular markings and symmetrical attenuation."
        ),
        "causes": (
            "Typically driven by Respiratory Syncytial Virus (RSV), Influenza A/B, "
            "Parainfluenza, or SARS-CoV-2 interstitial inflammation."
        ),
        "next_steps": (
            "Assess oxygen saturation, respiratory rate, and hydration status; consider "
            "multiplex viral PCR panel and targeted antiviral/supportive care."
        ),
        "prevention": (
            "Annual influenza and respiratory viral immunization, droplet precautions "
            "during symptomatic illness, and indoor air ventilation."
        ),
    },
}


class PneumoCNN(nn.Module):
    """4-stage 2D Convolutional Neural Network for Chest X-Ray classification."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)
        return self.classifier(x)


def _tensor_to_tinted_png_data_url(
    feat_map: torch.Tensor,
    rgb_tint: tuple[int, int, int],
    out_size: int = 112,
) -> str:
    """Convert a 2D activation tensor into a base64 tinted PNG data URL."""
    arr = feat_map.detach().cpu().numpy().astype(np.float32)
    min_v, max_v = float(arr.min()), float(arr.max())
    norm = (arr - min_v) / max(max_v - min_v, 1e-5)
    norm = cv2.resize(norm, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

    rgb = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.clip(norm * rgb_tint[0], 0, 255).astype(np.uint8)
    rgb[:, :, 1] = np.clip(norm * rgb_tint[1], 0, 255).astype(np.uint8)
    rgb[:, :, 2] = np.clip(norm * rgb_tint[2], 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _encode_pil_png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_gradcam_rgba_data_url(cam_2d: np.ndarray, class_key: str, out_size: int = 320) -> str:
    """Apply thoracic lung mask & Jet colormap to a 2D Grad-CAM map and return RGBA PNG URL."""
    cam = np.maximum(cam_2d, 0.0).astype(np.float32)
    cam_max = float(cam.max())
    if cam_max > 1e-6:
        cam = cam / cam_max

    cam_resized = cv2.resize(cam, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    cam_resized = cv2.GaussianBlur(cam_resized, (0, 0), sigmaX=7.0)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)

    # Gentle scaling for normal class so healthy radiographs don't look alarmingly red
    if class_key == "normal":
        cam_resized = cam_resized * 0.38
    else:
        cam_resized = np.power(cam_resized, 1.15)

    cam_u8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)
    jet_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)

    alpha = np.where(cam_resized < 0.14, 0.0, np.clip(cam_resized * 240.0, 0.0, 230.0)).astype(np.uint8)
    rgba = np.dstack([jet_rgb, alpha])
    return _encode_pil_png_data_url(Image.fromarray(rgba, mode="RGBA"))


class PneumoniaPredictor:
    """Wraps PneumoCNN weights, preprocessing, Grad-CAM, and radiomic biomarkers."""

    def __init__(self, model_path: Path, metrics_path: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = PneumoCNN(num_classes=len(CLASS_NAMES)).to(self.device)
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.metrics: dict[str, Any] = {}
        self.weights_loaded = False

        self.transform = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.48], std=[0.24]),
            ]
        )

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if self.model_path.exists():
            state = torch.load(self.model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.weights_loaded = True
        self.model.eval()

        if self.metrics_path.exists():
            with open(self.metrics_path, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)

    def get_model_info(self) -> dict[str, Any]:
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "architecture": "PneumoCNN (4-Block 2D ConvNet + BatchNorm + GAP)",
            "framework": f"PyTorch {torch.__version__.split('+')[0]}",
            "device": str(self.device).upper(),
            "input_shape": [1, 1, 224, 224],
            "classes": [CLASS_LABELS[c] for c in CLASS_NAMES],
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "weights_loaded": self.weights_loaded,
            "metrics": self.metrics,
        }

    def predict(self, image_bytes: bytes, filename: str = "radiograph.png") -> dict[str, Any]:
        t0 = time.perf_counter()

        pil_rgb = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # Standardized 320x320 letterboxed preview for consistent UI & Grad-CAM alignment
        preview_img = self._make_square_preview(pil_rgb, size=320)

        # Preprocess from the 320x320 letterboxed radiograph so Grad-CAM aligns pixel-for-pixel
        tensor_x = self.transform(preview_img).unsqueeze(0).to(self.device)
        tensor_x.requires_grad_(True)

        activations: dict[str, torch.Tensor] = {}
        gradients: dict[str, torch.Tensor] = {}

        def _save_act(name: str):
            def hook(_module, _inp, output):
                activations[name] = output

            return hook

        def _save_grad(_module, _grad_in, grad_out):
            gradients["block4"] = grad_out[0]

        handles = [
            self.model.block1.register_forward_hook(_save_act("block1")),
            self.model.block2.register_forward_hook(_save_act("block2")),
            self.model.block3.register_forward_hook(_save_act("block3")),
            self.model.block4.register_forward_hook(_save_act("block4")),
            self.model.block4.register_full_backward_hook(_save_grad),
        ]

        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(tensor_x)
            probs = F.softmax(logits, dim=1)[0]
            pred_idx = int(torch.argmax(probs).item())

            # Backpropagate top class score for Grad-CAM gradients
            logits[0, pred_idx].backward()

            # Compute Grad-CAM from block4 activations and gradients
            act4 = activations["block4"][0]  # [C, H, W]
            grad4 = gradients["block4"][0]  # [C, H, W]
            weights = grad4.mean(dim=(1, 2))  # [C]
            cam = torch.sum(weights[:, None, None] * act4, dim=0)
            cam_np = F.relu(cam).detach().cpu().numpy()

            # Intermediate convolutional feature maps (mean across channels)
            fmap1_url = _tensor_to_tinted_png_data_url(activations["block1"][0].mean(dim=0), (10, 210, 235))
            fmap2_url = _tensor_to_tinted_png_data_url(activations["block2"][0].mean(dim=0), (20, 184, 166))
            fmap3_url = _tensor_to_tinted_png_data_url(activations["block3"][0].mean(dim=0), (245, 158, 11))
        finally:
            for h in handles:
                h.remove()

        p_normal = float(probs[0].item())
        p_bacterial = float(probs[1].item())
        p_viral = float(probs[2].item())
        pred_key = CLASS_NAMES[pred_idx]
        top_conf = float(probs[pred_idx].item())

        gradcam_url = _build_gradcam_rgba_data_url(cam_np, pred_key, out_size=320)
        preview_url = _encode_pil_png_data_url(preview_img)

        # Radiomic opacity biomarkers on the 320x320 grayscale radiograph
        gray_np = np.asarray(preview_img.convert("L"), dtype=np.float32) / 255.0
        right_roi = gray_np[68:234, 54:142]
        left_roi = gray_np[68:234, 178:266]
        right_mean = float(right_roi.mean())
        left_mean = float(left_roi.mean())
        max_op = max(right_mean, left_mean, 1e-5)
        asym_ratio = abs(right_mean - left_mean) / max_op

        latency_ms = max(1, round((time.perf_counter() - t0) * 1000))
        profile = CLINICAL_PROFILES[pred_key]

        return {
            "filename": filename,
            "predicted_class": pred_key,
            "classification": CLASS_LABELS[pred_key],
            "confidence": round(top_conf, 4),
            "probabilities": {
                "normal": round(p_normal, 4),
                "bacterial": round(p_bacterial, 4),
                "viral": round(p_viral, 4),
            },
            "biomarkers": {
                "right_opacity": round(min(0.99, right_mean * 1.95), 2),
                "left_opacity": round(min(0.99, left_mean * 1.95), 2),
                "asymmetry_pct": f"{asym_ratio * 100:.1f}%",
            },
            "clinical_report": profile,
            "visuals": {
                "preview_data_url": preview_url,
                "gradcam_data_url": gradcam_url,
                "feature_maps": [
                    {"title": "Conv2D Block 1", "subtitle": "Edges / Ribs", "data_url": fmap1_url},
                    {"title": "Conv2D Block 2", "subtitle": "Parenchyma", "data_url": fmap2_url},
                    {"title": "Conv2D Block 3", "subtitle": "Consolidation", "data_url": fmap3_url},
                ],
            },
            "latency_ms": latency_ms,
        }

    @staticmethod
    def _make_square_preview(img: Image.Image, size: int = 320) -> Image.Image:
        canvas = Image.new("RGB", (size, size), (7, 9, 13))
        scale = min(size / img.width, size / img.height)
        new_w = max(1, int(round(img.width * scale)))
        new_h = max(1, int(round(img.height * scale)))
        resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        offset_x = (size - new_w) // 2
        offset_y = (size - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return canvas
