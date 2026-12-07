"""Automated integration tests for PneumoVision AI FastAPI + PyTorch CNN app."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

from app.database import Database
from app.main import ContactRequest, app
from app.synth_xray import generate_synthetic_xray


def _get_endpoint(path: str, method: str = "GET"):
    for route in app.routes:
        if getattr(route, "path", None) == path and method.upper() in getattr(route, "methods", set()):
            return route.endpoint
    raise KeyError(f"Route {method} {path} not found")


class PneumoVisionIntegrationTests(unittest.TestCase):
    tmp_dir: tempfile.TemporaryDirectory
    original_db: Database

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.original_db = app.state.db
        app.state.db = Database(Path(cls.tmp_dir.name) / "test_pneumovision.db")

    @classmethod
    def tearDownClass(cls) -> None:
        app.state.db = cls.original_db
        cls.tmp_dir.cleanup()

    def test_01_index_and_static_assets(self) -> None:
        serve_index = _get_endpoint("/", "GET")
        resp = serve_index()
        html = Path(resp.path).read_text(encoding="utf-8")
        self.assertIn("PneumoVision", html)
        self.assertIn("/static/app.js", html)
        self.assertIn("/static/samples/BACTERIA_person5_15.png", html)

        js_text = Path("static/app.js").read_text(encoding="utf-8")
        self.assertIn("/api/predict", js_text)
        self.assertIn("/api/history", js_text)

    def test_02_health_and_model_info(self) -> None:
        health = _get_endpoint("/api/health", "GET")()
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["weights_loaded"])

        info = _get_endpoint("/api/model-info", "GET")()
        self.assertTrue(info["weights_loaded"])
        self.assertGreater(info["total_parameters"], 10000)
        self.assertEqual(len(info["classes"]), 3)
        self.assertGreaterEqual(info["metrics"]["best_val_accuracy"], 0.85)

    def test_03_samples_and_verified_predictions(self) -> None:
        samples = _get_endpoint("/api/samples", "GET")()["samples"]
        self.assertEqual(len(samples), 6)

        predict_sample = _get_endpoint("/api/predict-sample/{sample_id}", "POST")
        expected = {
            "sample_normal_1": "normal",
            "sample_normal_2": "normal",
            "sample_bacteria_1": "bacterial",
            "sample_bacteria_2": "bacterial",
            "sample_virus_1": "viral",
            "sample_virus_2": "viral",
        }
        for sample_id, expected_class in expected.items():
            body = predict_sample(sample_id)
            self.assertEqual(body["predicted_class"], expected_class)
            self.assertGreaterEqual(body["confidence"], 0.60)
            probs = body["probabilities"]
            self.assertLess(abs(probs["normal"] + probs["bacterial"] + probs["viral"] - 1.0), 0.01)
            self.assertTrue(body["visuals"]["gradcam_data_url"].startswith("data:image/png;base64,"))
            self.assertEqual(len(body["visuals"]["feature_maps"]), 3)

    def test_04_upload_predict_and_history_lifecycle(self) -> None:
        clear_history = _get_endpoint("/api/history", "DELETE")
        get_history = _get_endpoint("/api/history", "GET")
        get_history_item = _get_endpoint("/api/history/{scan_id}", "GET")
        predict_xray = _get_endpoint("/api/predict", "POST")

        clear_history()

        img = generate_synthetic_xray("bacteria_left", size=256, seed=777)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        upload = UploadFile(
            file=buf,
            filename="test_left_lobar.png",
            headers=Headers({"content-type": "image/png"}),
        )
        data = predict_xray(file=upload, sample_id=None)
        self.assertEqual(data["predicted_class"], "bacterial")
        scan_id = data["scan_id"]

        hist = get_history()
        self.assertEqual(hist["kpis"]["total"], 1)
        self.assertEqual(hist["kpis"]["pneumonia"], 1)

        item = get_history_item(scan_id)
        self.assertEqual(item["filename"], "test_left_lobar.png")
        self.assertTrue(item["visuals"]["preview_data_url"].startswith("data:image/png;base64,"))

        self.assertEqual(clear_history()["status"], "cleared")
        self.assertEqual(get_history()["kpis"]["total"], 0)

    def test_05_invalid_upload_rejected(self) -> None:
        predict_xray = _get_endpoint("/api/predict", "POST")
        bad_upload = UploadFile(
            file=io.BytesIO(b"not an image"),
            filename="notes.txt",
            headers=Headers({"content-type": "text/plain"}),
        )
        with self.assertRaises(HTTPException) as ctx:
            predict_xray(file=bad_upload, sample_id=None)
        self.assertEqual(ctx.exception.status_code, 400)

    def test_06_contact_submission(self) -> None:
        submit_contact = _get_endpoint("/api/contact", "POST")
        payload = ContactRequest(
            name="Dr. Priya Nair",
            email="priya.nair@hospital.org",
            message="Interested in evaluating PneumoCNN on our pediatric cohort.",
        )
        res = submit_contact(payload)
        self.assertEqual(res["status"], "received")


if __name__ == "__main__":
    unittest.main(verbosity=2)
