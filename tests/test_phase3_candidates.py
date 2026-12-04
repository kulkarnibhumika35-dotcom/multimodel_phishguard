"""
Phase 3 Candidate Model Compatibility & Regression Verification Tests.

Verifies candidate v3 artifacts saved in ``ml/models_v3_candidate/`` work cleanly
with ModelManager, feature_version v3 pinning, DecisionArbiter (malware preemption,
URL-only fallback, multimodal full mode, and disagreement policy), TreeSHAP
explainer, FastAPI /analyze + GET /analyses/{id}, SQLite persistence, Streamlit
dataframe conversion, and extension payload expectations — without touching
production ``ml/models/*``.
"""

from __future__ import annotations

import base64
import json
import os
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.database.session import create_db_engine, get_db, init_db
from backend.main import app
from backend.services import analyzer as analyzer_mod
from dashboard.app import records_to_dataframe
from ml.features.url_features import URL_FEATURE_VERSION_V3

CANDIDATE_DIR = os.path.join(PROJECT_ROOT, "ml", "models_v3_candidate")


@pytest.fixture()
def v3_candidate_test_client(tmp_path, monkeypatch):
    """Point ModelManager temporarily at candidate v3 models with isolated SQLite DB."""
    db_file = tmp_path / "phase3_cand_test.db"
    engine = create_db_engine(str(db_file))
    init_db(engine_override=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    # Swap candidate model paths & class mappings cleanly for this test only
    monkeypatch.setenv("PHISHGUARD_URL_MODEL_PATH", os.path.join(CANDIDATE_DIR, "url_model.joblib"))
    monkeypatch.setenv("PHISHGUARD_VISUAL_MODEL_PATH", os.path.join(CANDIDATE_DIR, "visual_model.joblib"))
    monkeypatch.setenv("PHISHGUARD_MULTIMODAL_MODEL_PATH", os.path.join(CANDIDATE_DIR, "multimodal_model.joblib"))
    monkeypatch.setattr(analyzer_mod, "DEFAULT_URL_CLASS_MAPPING_PATH", os.path.join(CANDIDATE_DIR, "class_mapping.json"))
    monkeypatch.setattr(analyzer_mod, "DEFAULT_VISUAL_CLASS_MAPPING_PATH", os.path.join(CANDIDATE_DIR, "visual_class_mapping.json"))
    monkeypatch.setattr(analyzer_mod, "DEFAULT_MULTIMODAL_CLASS_MAPPING_PATH", os.path.join(CANDIDATE_DIR, "multimodal_class_mapping.json"))

    mgr = analyzer_mod.get_model_manager()
    mgr.load_all()

    with TestClient(app) as client:
        yield client, mgr

    app.dependency_overrides.clear()
    monkeypatch.undo()
    mgr.load_all()
    engine.dispose()


def _make_sample_png_base64() -> str:
    rng = np.random.default_rng(7)
    img = rng.integers(40, 220, size=(360, 640, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class TestPhase3CandidateCompatibility:
    def test_feature_version_and_class_mappings_loaded(self, v3_candidate_test_client):
        _, mgr = v3_candidate_test_client
        assert mgr.get_url_feature_version() == URL_FEATURE_VERSION_V3
        assert mgr.get_multimodal_feature_version() == URL_FEATURE_VERSION_V3
        _, _, u_cmap = mgr.get_url_model_and_explainer()
        _, v_cmap = mgr.get_visual_model()
        _, m_cmap = mgr.get_multimodal_model()
        assert u_cmap == {0: "legitimate", 1: "phishing", 2: "malware_distribution"}
        assert v_cmap == {0: "legitimate", 1: "phishing"}
        assert m_cmap == {0: "legitimate", 1: "phishing"}

    def test_url_only_fallback_benign_holdouts_and_shap(self, v3_candidate_test_client):
        client, _ = v3_candidate_test_client
        for url in ("https://claude.ai/", "https://github.com/"):
            res = client.post("/analyze", json={"url": url})
            assert res.status_code == 200
            data = res.json()
            assert data["threat_category"] == "legitimate"
            assert data["model_routing"] == "url_model_fallback"
            assert data["visual_status"] == "not_provided"
            assert len(data["top_features"]) > 0
            assert data["explanation"]["explainer_model"] == "url_model"

    def test_malware_preemption_preserved_with_screenshot(self, v3_candidate_test_client):
        client, _ = v3_candidate_test_client
        b64 = _make_sample_png_base64()
        res = client.post("/analyze", json={"url": "http://192.0.2.10:8080/drop/payload.exe", "screenshot_base64": b64})
        assert res.status_code == 200
        data = res.json()
        assert data["threat_category"] == "malware_distribution"
        assert data["prediction"] == 2
        assert data["model_routing"] == "url_malware_preempted"
        assert data["visual_status"] == "extracted"

    def test_multimodal_roundtrip_api_sqlite_and_dashboard(self, v3_candidate_test_client):
        client, _ = v3_candidate_test_client
        b64 = _make_sample_png_base64()
        res = client.post("/analyze", json={"url": "https://example.org/login", "screenshot_base64": b64})
        assert res.status_code == 200
        created = res.json()
        assert created["model_routing"] in ("multimodal_full", "multimodal_disagreement_review")
        assert created["visual_status"] == "extracted"
        assert created["visual_features"] is not None
        assert created["visual_features"]["width"] == 640

        # Retrieve from SQLite via GET /analyses/{id}
        fetched = client.get(f"/analyses/{created['id']}")
        assert fetched.status_code == 200
        rec = fetched.json()
        assert rec["id"] == created["id"]
        assert rec["threat_category"] == created["threat_category"]

        # Dashboard formatter compatibility
        df = records_to_dataframe([rec])
        assert len(df) == 1
        assert "Shadow Mode" in df.columns
        assert df.iloc[0]["Shadow Mode"] == "Active 🛡️"

    def test_extension_screenshot_preview_code_preserved(self):
        popup_js = open(os.path.join(PROJECT_ROOT, "extension", "popup.js"), "r", encoding="utf-8").read()
        popup_html = open(os.path.join(PROJECT_ROOT, "extension", "popup.html"), "r", encoding="utf-8").read()
        assert "captureVisibleTab" in popup_js
        assert "screenshot_base64" in popup_js
        assert "Screenshot captured for visual analysis" in popup_js or "Screenshot captured for visual analysis" in popup_html
        assert "screenshot-preview" in popup_html
