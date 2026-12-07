"""FastAPI web application for PneumoVision AI — Chest X-Ray Pneumonia Detection."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError
from pydantic import BaseModel, Field

from app.database import Database
from app.model import CLINICAL_PROFILES, PneumoniaPredictor
from app.synth_xray import VERIFIED_SAMPLES, ensure_verified_samples

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
STATIC_DIR = ROOT_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"
DATA_DIR = ROOT_DIR / "data"

MAX_UPLOAD_BYTES = 16 * 1024 * 1024  # 16 MB


class ContactRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    email: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    message: str = Field(..., min_length=2, max_length=4000)


def create_app() -> FastAPI:
    app = FastAPI(
        title="PneumoVision AI",
        description="Chest X-Ray Pneumonia Detection Web Application using PyTorch CNN & Grad-CAM",
        version="2.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    ensure_verified_samples(SAMPLES_DIR)

    predictor = PneumoniaPredictor(
        model_path=MODELS_DIR / "pneumo_cnn.pt",
        metrics_path=MODELS_DIR / "metrics.json",
    )
    db = Database(DATA_DIR / "pneumovision.db")

    app.state.predictor = predictor
    app.state.db = db

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(ROOT_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict:
        info = app.state.predictor.get_model_info()
        return {
            "status": "ok",
            "weights_loaded": info["weights_loaded"],
            "framework": info["framework"],
            "device": info["device"],
            "val_accuracy": info["metrics"].get("best_val_accuracy"),
        }

    @app.get("/api/model-info")
    def model_info() -> dict:
        return app.state.predictor.get_model_info()

    @app.get("/api/samples")
    def list_samples() -> dict:
        return {"samples": ensure_verified_samples(SAMPLES_DIR)}

    @app.post("/api/predict")
    def predict_xray(
        file: UploadFile = File(...),
        sample_id: Optional[str] = Form(None),
    ) -> dict:
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file must be an image (JPG, PNG, WEBP).")

        raw_bytes = file.file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds the 16 MB maximum limit.")

        filename = file.filename or "radiograph.png"
        try:
            result = app.state.predictor.predict(raw_bytes, filename=filename)
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Unable to decode image file: {exc}") from exc

        scan_id = app.state.db.insert_scan(result, sample_id=sample_id)
        result["scan_id"] = scan_id
        return result

    @app.post("/api/predict-sample/{sample_id}")
    def predict_sample(sample_id: str) -> dict:
        sample = next((s for s in VERIFIED_SAMPLES if s["id"] == sample_id), None)
        if not sample:
            raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

        ensure_verified_samples(SAMPLES_DIR)
        sample_path = SAMPLES_DIR / sample["filename"]
        raw_bytes = sample_path.read_bytes()
        result = app.state.predictor.predict(raw_bytes, filename=sample["filename"])
        scan_id = app.state.db.insert_scan(result, sample_id=sample_id)
        result["scan_id"] = scan_id
        result["sample_id"] = sample_id
        return result

    @app.get("/api/history")
    def get_history(limit: int = 50) -> dict:
        return app.state.db.list_scans(limit=min(max(limit, 1), 200))

    @app.get("/api/history/{scan_id}")
    def get_history_item(scan_id: int) -> dict:
        row = app.state.db.get_scan(scan_id)
        if not row:
            raise HTTPException(status_code=404, detail="Scan record not found.")

        pred_key = row["predicted_class"]
        return {
            "scan_id": row["id"],
            "created_at": row["created_at"],
            "filename": row["filename"],
            "sample_id": row["sample_id"],
            "predicted_class": pred_key,
            "classification": row["classification"],
            "confidence": row["confidence"],
            "probabilities": {
                "normal": row["prob_normal"],
                "bacterial": row["prob_bacterial"],
                "viral": row["prob_viral"],
            },
            "biomarkers": {
                "right_opacity": row["right_opacity"],
                "left_opacity": row["left_opacity"],
                "asymmetry_pct": row["asymmetry_pct"],
            },
            "clinical_report": CLINICAL_PROFILES[pred_key],
            "visuals": {
                "preview_data_url": row["preview_data_url"],
                "gradcam_data_url": row["gradcam_data_url"],
                "feature_maps": [
                    {"title": "Conv2D Block 1", "subtitle": "Edges / Ribs", "data_url": row["fmap1_url"]},
                    {"title": "Conv2D Block 2", "subtitle": "Parenchyma", "data_url": row["fmap2_url"]},
                    {"title": "Conv2D Block 3", "subtitle": "Consolidation", "data_url": row["fmap3_url"]},
                ],
            },
            "latency_ms": row["latency_ms"],
        }

    @app.delete("/api/history")
    def clear_history() -> dict:
        app.state.db.clear_scans()
        return {"status": "cleared"}

    @app.post("/api/contact")
    def submit_contact(payload: ContactRequest) -> dict:
        msg_id = app.state.db.insert_contact(payload.name.strip(), payload.email, payload.message.strip())
        return {"status": "received", "id": msg_id}

    return app


app = create_app()
