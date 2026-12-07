"""SQLite persistence layer for scan history, KPIs, and contact messages."""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional


class Database:
    """Lightweight SQLite repository for PneumoVision AI."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    prob_normal REAL NOT NULL,
                    prob_bacterial REAL NOT NULL,
                    prob_viral REAL NOT NULL,
                    right_opacity REAL NOT NULL,
                    left_opacity REAL NOT NULL,
                    asymmetry_pct TEXT NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    sample_id TEXT,
                    preview_data_url TEXT NOT NULL,
                    gradcam_data_url TEXT NOT NULL,
                    fmap1_url TEXT NOT NULL,
                    fmap2_url TEXT NOT NULL,
                    fmap3_url TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contact_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    message TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def insert_scan(self, result: dict[str, Any], sample_id: Optional[str] = None) -> int:
        now = datetime.now().strftime("%b %d • %I:%M:%S %p")
        probs = result["probabilities"]
        bio = result["biomarkers"]
        vis = result["visuals"]
        fmaps = vis["feature_maps"]

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scan_history (
                    created_at, filename, predicted_class, classification, confidence,
                    prob_normal, prob_bacterial, prob_viral,
                    right_opacity, left_opacity, asymmetry_pct, latency_ms,
                    sample_id, preview_data_url, gradcam_data_url,
                    fmap1_url, fmap2_url, fmap3_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    result["filename"],
                    result["predicted_class"],
                    result["classification"],
                    float(result["confidence"]),
                    float(probs["normal"]),
                    float(probs["bacterial"]),
                    float(probs["viral"]),
                    float(bio["right_opacity"]),
                    float(bio["left_opacity"]),
                    str(bio["asymmetry_pct"]),
                    int(result["latency_ms"]),
                    sample_id,
                    vis["preview_data_url"],
                    vis["gradcam_data_url"],
                    fmaps[0]["data_url"],
                    fmaps[1]["data_url"],
                    fmaps[2]["data_url"],
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_scans(self, limit: int = 50) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, filename, predicted_class, classification,
                       confidence, right_opacity, left_opacity, asymmetry_pct,
                       latency_ms, sample_id
                FROM scan_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN predicted_class = 'normal' THEN 1 ELSE 0 END) AS normal_count,
                    SUM(CASE WHEN predicted_class != 'normal' THEN 1 ELSE 0 END) AS pneumonia_count,
                    AVG(confidence) AS avg_confidence
                FROM scan_history
                """
            ).fetchone()

        total = int(agg["total"] or 0)
        normal_count = int(agg["normal_count"] or 0)
        pneumonia_count = int(agg["pneumonia_count"] or 0)
        avg_conf = float(agg["avg_confidence"] or 0.0) if total > 0 else None

        items = [dict(r) for r in rows]
        return {
            "kpis": {
                "total": total,
                "normal": normal_count,
                "pneumonia": pneumonia_count,
                "avg_confidence": round(avg_conf, 4) if avg_conf is not None else None,
            },
            "items": items,
        }

    def get_scan(self, scan_id: int) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM scan_history WHERE id = ?", (scan_id,)).fetchone()
        return dict(row) if row else None

    def clear_scans(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM scan_history")
            conn.commit()

    def insert_contact(self, name: str, email: str, message: str) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO contact_messages (created_at, name, email, message) VALUES (?, ?, ?, ?)",
                (now, name, email, message),
            )
            conn.commit()
            return int(cur.lastrowid)
