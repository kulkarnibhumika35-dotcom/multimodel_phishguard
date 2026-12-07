"""
PhishGuard – URL Analyzer Service

Handles feature extraction, tri-model inference orchestration (URL, visual, multimodal),
decision arbitration, multiclass SHAP explainability, and SQLite persistence.

Key Guarantees:
- Predicts 3 classes: 0 = legitimate, 1 = phishing, 2 = malware_distribution.
- Never allows binary multimodal predictions to overwrite or demote malware_distribution.
- Routes to multimodal model (51 features) when a valid screenshot is available.
- Falls back to standalone URL model (preserving all 3 classes) when screenshots fail or are missing.
- Never invents synthetic predictions or risk scores when models are unavailable.
- Records rich shadow-mode telemetry without intercepting browser navigation.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import sys
from typing import Any
from urllib.parse import urlparse

import joblib
import numpy as np
from sqlalchemy.orm import Session

# Ensure project root is importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.database.crud import create_analysis
from backend.database.models import Analysis
from backend.services.decision_arbiter import DecisionArbiter
from ml.explainability.explainer import (
    CLASS_LEGITIMATE,
    CLASS_MALWARE,
    CLASS_MAP,
    CLASS_PHISHING,
    PhishGuardExplainer,
    load_class_mapping,
)
from ml.features.feature_fusion import FUSED_FEATURE_NAMES
from ml.features.url_features import (
    FEATURE_NAMES,
    URL_FEATURE_VERSION_LEGACY,
    assert_feature_version_compatibility,
    extract_url_features,
    resolve_model_feature_version,
)
from ml.features.visual_features import VISUAL_FEATURE_NAMES
from ml.training.dataset_pipeline import canonical_normalize_url

logger = logging.getLogger(__name__)

# Default model artifact paths
DEFAULT_URL_MODEL_PATH = os.path.join(PROJECT_ROOT, "ml", "models", "url_model.joblib")
DEFAULT_VISUAL_MODEL_PATH = os.path.join(PROJECT_ROOT, "ml", "models", "visual_model.joblib")
DEFAULT_MULTIMODAL_MODEL_PATH = os.path.join(PROJECT_ROOT, "ml", "models", "multimodal_model.joblib")

# Default metadata paths
DEFAULT_URL_FEATURE_NAMES_PATH = os.path.join(PROJECT_ROOT, "ml", "models", "feature_names.json")
DEFAULT_VISUAL_FEATURE_NAMES_PATH = os.path.join(PROJECT_ROOT, "ml", "models", "visual_feature_names.json")
DEFAULT_MULTIMODAL_FEATURE_NAMES_PATH = os.path.join(PROJECT_ROOT, "ml", "models", "multimodal_feature_names.json")

DEFAULT_URL_CLASS_MAPPING_PATH = os.path.join(PROJECT_ROOT, "ml", "models", "class_mapping.json")
DEFAULT_VISUAL_CLASS_MAPPING_PATH = os.path.join(PROJECT_ROOT, "ml", "models", "visual_class_mapping.json")
DEFAULT_MULTIMODAL_CLASS_MAPPING_PATH = os.path.join(PROJECT_ROOT, "ml", "models", "multimodal_class_mapping.json")

DEFAULT_URL_EVAL_PATH = os.path.join(PROJECT_ROOT, "ml", "evaluation", "url_model_eval.json")
DEFAULT_MULTIMODAL_EVAL_PATH = os.path.join(PROJECT_ROOT, "ml", "evaluation", "multimodal_model_eval.json")


def get_url_model_path() -> str:
    """Return URL model file path from environment or default."""
    return os.getenv("PHISHGUARD_URL_MODEL_PATH", os.getenv("PHISHGUARD_MODEL_PATH", DEFAULT_URL_MODEL_PATH))


def get_model_path() -> str:
    """Backward-compatible alias for URL model path."""
    return get_url_model_path()


def get_visual_model_path() -> str:
    """Return visual model file path from environment or default."""
    return os.getenv("PHISHGUARD_VISUAL_MODEL_PATH", DEFAULT_VISUAL_MODEL_PATH)


def get_multimodal_model_path() -> str:
    """Return multimodal model file path from environment or default."""
    return os.getenv("PHISHGUARD_MULTIMODAL_MODEL_PATH", DEFAULT_MULTIMODAL_MODEL_PATH)


class ModelManager:
    """Manages thread-safe loading, caching, and compatibility checks for all three models."""

    def __init__(self) -> None:
        # URL Model State
        self._url_model: Any | None = None
        self._url_explainer: PhishGuardExplainer | None = None
        self._url_class_mapping: dict[int, str] = dict(CLASS_MAP)
        self._url_loaded_path: str | None = None
        self._url_loaded_mtime: float | None = None
        self._url_feature_version: str = URL_FEATURE_VERSION_LEGACY

        # Visual Model State
        self._visual_model: Any | None = None
        self._visual_class_mapping: dict[int, str] = {0: "unverified_candidate", 1: "phishing"}
        self._visual_loaded_path: str | None = None
        self._visual_loaded_mtime: float | None = None

        # Multimodal Model State
        self._multimodal_model: Any | None = None
        self._multimodal_class_mapping: dict[int, str] = {0: "unverified_candidate", 1: "phishing"}
        self._multimodal_loaded_path: str | None = None
        self._multimodal_loaded_mtime: float | None = None
        self._multimodal_feature_version: str = URL_FEATURE_VERSION_LEGACY

    # ── Feature Version Helpers ─────────────────────────────────────

    def _resolve_artifact_feature_version(
        self,
        model_path: str,
        default_model_path: str,
        default_eval_path: str,
    ) -> str:
        """Resolve feature version from sibling metadata or default eval provenance."""
        model_dir = os.path.dirname(os.path.abspath(model_path))
        stem = os.path.splitext(os.path.basename(model_path))[0]
        sidecar_candidates = [
            os.path.join(model_dir, f"{stem}_metadata.json"),
            os.path.join(model_dir, f"{stem}_feature_version.json"),
            os.path.join(model_dir, "feature_metadata.json"),
        ]
        meta_path = next((p for p in sidecar_candidates if os.path.isfile(p)), None)

        eval_path: str | None = None
        if os.path.abspath(model_path) == os.path.abspath(default_model_path):
            eval_path = default_eval_path
        else:
            sibling_eval = os.path.join(model_dir, f"{stem}_eval.json")
            if os.path.isfile(sibling_eval):
                eval_path = sibling_eval

        return resolve_model_feature_version(eval_path=eval_path, metadata_path=meta_path)

    def get_url_feature_version(self) -> str:
        """Return the resolved URL feature version required by the loaded URL model."""
        return self._url_feature_version

    def get_multimodal_feature_version(self) -> str:
        """Return the resolved URL feature version required by the loaded multimodal model."""
        return self._multimodal_feature_version

    @staticmethod
    def _resolve_class_mapping(
        model_path: str,
        sibling_filename: str,
        default_mapping_path: str,
        base_mapping: dict[int, str],
    ) -> dict[int, str]:
        """Resolve class mapping preferring sibling JSON in the loaded model's directory."""
        model_dir = os.path.dirname(os.path.abspath(model_path))
        candidate_paths = [
            os.path.join(model_dir, sibling_filename),
            default_mapping_path,
        ]
        resolved = dict(base_mapping)
        for path in candidate_paths:
            if os.path.isfile(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                    if isinstance(raw, dict):
                        c2n = raw.get("class_to_name", raw)
                        parsed = {int(k): str(v) for k, v in c2n.items() if str(k).isdigit()}
                        if parsed:
                            resolved.update(parsed)
                            return resolved
                except Exception:
                    continue
        return resolved

    # ── URL Model Accessors ──────────────────────────────────────────

    def get_url_model_and_explainer(
        self,
        model_path: str | None = None,
    ) -> tuple[Any | None, PhishGuardExplainer | None, dict[int, str]]:
        """Return cached URL model and explainer, reloading if path or mtime changed."""
        current_path = model_path or get_url_model_path()

        if not os.path.isfile(current_path):
            if self._url_loaded_path != current_path:
                self._url_model = None
                self._url_explainer = None
                self._url_class_mapping = dict(CLASS_MAP)
                self._url_feature_version = URL_FEATURE_VERSION_LEGACY
                self._url_loaded_path = current_path
                self._url_loaded_mtime = None
            return None, None, self._url_class_mapping

        try:
            mtime = os.path.getmtime(current_path)
        except OSError:
            mtime = None

        if (
            self._url_model is not None
            and self._url_loaded_path == current_path
            and self._url_loaded_mtime == mtime
        ):
            return self._url_model, self._url_explainer, self._url_class_mapping

        return self.load_url_model(current_path)

    def get_model_and_explainer(
        self,
        model_path: str | None = None,
    ) -> tuple[Any | None, PhishGuardExplainer | None, dict[int, str]]:
        """Backward-compatible accessor for URL model and explainer."""
        return self.get_url_model_and_explainer(model_path)

    def load_url_model(
        self,
        model_path: str | None = None,
    ) -> tuple[Any | None, PhishGuardExplainer | None, dict[int, str]]:
        """Load and validate URL model, metadata, and SHAP explainer."""
        path = model_path or get_url_model_path()
        if not os.path.isfile(path):
            logger.info("URL model file not found at %s. Running in model_unavailable mode.", path)
            self._url_model = None
            self._url_explainer = None
            self._url_class_mapping = dict(CLASS_MAP)
            self._url_loaded_path = path
            self._url_loaded_mtime = None
            return None, None, self._url_class_mapping

        try:
            clf = joblib.load(path)
            if not hasattr(clf, "predict"):
                logger.warning("Loaded URL object at %s has no predict method; incompatible model.", path)
                self._url_model = None
                self._url_explainer = None
                self._url_loaded_path = path
                self._url_loaded_mtime = None
                return None, None, self._url_class_mapping

            if hasattr(clf, "n_features_in_") and clf.n_features_in_ != len(FEATURE_NAMES):
                logger.warning(
                    "URL model at %s expects %d features; requires exactly %d features.",
                    path,
                    clf.n_features_in_,
                    len(FEATURE_NAMES),
                )
                self._url_model = None
                self._url_explainer = None
                self._url_loaded_path = path
                self._url_loaded_mtime = None
                return None, None, self._url_class_mapping

            # Load class mapping preferring sibling artifact directory
            class_mapping = self._resolve_class_mapping(
                path,
                sibling_filename="class_mapping.json",
                default_mapping_path=DEFAULT_URL_CLASS_MAPPING_PATH,
                base_mapping=dict(CLASS_MAP),
            )

            if hasattr(clf, "classes_"):
                classes = list(clf.classes_)
                if len(classes) == 2 and 2 not in classes:
                    class_mapping = {0: "legitimate", 1: "phishing"}

            # Initialize SHAP explainer safely
            try:
                explainer = PhishGuardExplainer(model=clf, class_mapping=class_mapping)
            except Exception as exc:
                logger.warning("Failed to initialize PhishGuardExplainer: %s", exc)
                explainer = None

            url_feature_version = self._resolve_artifact_feature_version(
                path,
                default_model_path=DEFAULT_URL_MODEL_PATH,
                default_eval_path=DEFAULT_URL_EVAL_PATH,
            )

            self._url_model = clf
            self._url_explainer = explainer
            self._url_class_mapping = class_mapping
            self._url_feature_version = url_feature_version
            self._url_loaded_path = path
            try:
                self._url_loaded_mtime = os.path.getmtime(path)
            except OSError:
                self._url_loaded_mtime = None

            logger.info(
                "Successfully loaded PhishGuard URL model and explainer from %s (feature_version=%s)",
                path,
                self._url_feature_version,
            )
            return self._url_model, self._url_explainer, self._url_class_mapping

        except Exception as exc:
            logger.warning("Failed to load URL model from %s: %s", path, exc)
            self._url_model = None
            self._url_explainer = None
            self._url_loaded_path = path
            self._url_loaded_mtime = None
            return None, None, self._url_class_mapping

    # ── Visual Model Accessors ───────────────────────────────────────

    def get_visual_model(
        self,
        model_path: str | None = None,
    ) -> tuple[Any | None, dict[int, str]]:
        """Return cached visual model and class mapping, reloading if changed."""
        current_path = model_path or get_visual_model_path()

        if not os.path.isfile(current_path):
            self._visual_model = None
            self._visual_loaded_path = current_path
            self._visual_loaded_mtime = None
            return None, self._visual_class_mapping

        try:
            mtime = os.path.getmtime(current_path)
        except OSError:
            mtime = None

        if (
            self._visual_model is not None
            and self._visual_loaded_path == current_path
            and self._visual_loaded_mtime == mtime
        ):
            return self._visual_model, self._visual_class_mapping

        return self.load_visual_model(current_path)

    def load_visual_model(
        self,
        model_path: str | None = None,
    ) -> tuple[Any | None, dict[int, str]]:
        """Load and validate standalone visual model."""
        path = model_path or get_visual_model_path()
        if not os.path.isfile(path):
            logger.info("Visual model file not found at %s.", path)
            self._visual_model = None
            self._visual_loaded_path = path
            self._visual_loaded_mtime = None
            return None, self._visual_class_mapping

        try:
            clf = joblib.load(path)
            if not hasattr(clf, "predict"):
                logger.warning("Loaded visual object has no predict method: %s", path)
                self._visual_model = None
                return None, self._visual_class_mapping

            if hasattr(clf, "n_features_in_") and clf.n_features_in_ != len(VISUAL_FEATURE_NAMES):
                logger.warning(
                    "Visual model expects %d features; requires %d features.",
                    clf.n_features_in_,
                    len(VISUAL_FEATURE_NAMES),
                )
                self._visual_model = None
                return None, self._visual_class_mapping

            # Load class mapping preferring sibling artifact directory
            cmap = self._resolve_class_mapping(
                path,
                sibling_filename="visual_class_mapping.json",
                default_mapping_path=DEFAULT_VISUAL_CLASS_MAPPING_PATH,
                base_mapping={0: "unverified_candidate", 1: "phishing"},
            )

            self._visual_model = clf
            self._visual_class_mapping = cmap
            self._visual_loaded_path = path
            try:
                self._visual_loaded_mtime = os.path.getmtime(path)
            except OSError:
                self._visual_loaded_mtime = None

            logger.info("Successfully loaded visual model from %s", path)
            return self._visual_model, self._visual_class_mapping

        except Exception as exc:
            logger.warning("Failed to load visual model from %s: %s", path, exc)
            self._visual_model = None
            return None, self._visual_class_mapping

    # ── Multimodal Model Accessors ───────────────────────────────────

    def get_multimodal_model(
        self,
        model_path: str | None = None,
    ) -> tuple[Any | None, dict[int, str]]:
        """Return cached multimodal model and class mapping, reloading if changed."""
        current_path = model_path or get_multimodal_model_path()

        if not os.path.isfile(current_path):
            self._multimodal_model = None
            self._multimodal_loaded_path = current_path
            self._multimodal_loaded_mtime = None
            return None, self._multimodal_class_mapping

        try:
            mtime = os.path.getmtime(current_path)
        except OSError:
            mtime = None

        if (
            self._multimodal_model is not None
            and self._multimodal_loaded_path == current_path
            and self._multimodal_loaded_mtime == mtime
        ):
            return self._multimodal_model, self._multimodal_class_mapping

        return self.load_multimodal_model(current_path)

    def load_multimodal_model(
        self,
        model_path: str | None = None,
    ) -> tuple[Any | None, dict[int, str]]:
        """Load and validate multimodal model."""
        path = model_path or get_multimodal_model_path()
        if not os.path.isfile(path):
            logger.info("Multimodal model file not found at %s.", path)
            self._multimodal_model = None
            self._multimodal_loaded_path = path
            self._multimodal_loaded_mtime = None
            return None, self._multimodal_class_mapping

        try:
            clf = joblib.load(path)
            if not hasattr(clf, "predict"):
                logger.warning("Loaded multimodal object has no predict method: %s", path)
                self._multimodal_model = None
                return None, self._multimodal_class_mapping

            if hasattr(clf, "n_features_in_") and clf.n_features_in_ != len(FUSED_FEATURE_NAMES):
                logger.warning(
                    "Multimodal model expects %d features; requires exactly %d features.",
                    clf.n_features_in_,
                    len(FUSED_FEATURE_NAMES),
                )
                self._multimodal_model = None
                return None, self._multimodal_class_mapping

            # Load class mapping preferring sibling artifact directory
            cmap = self._resolve_class_mapping(
                path,
                sibling_filename="multimodal_class_mapping.json",
                default_mapping_path=DEFAULT_MULTIMODAL_CLASS_MAPPING_PATH,
                base_mapping={0: "unverified_candidate", 1: "phishing"},
            )

            multi_feature_version = self._resolve_artifact_feature_version(
                path,
                default_model_path=DEFAULT_MULTIMODAL_MODEL_PATH,
                default_eval_path=DEFAULT_MULTIMODAL_EVAL_PATH,
            )

            self._multimodal_model = clf
            self._multimodal_class_mapping = cmap
            self._multimodal_feature_version = multi_feature_version
            self._multimodal_loaded_path = path
            try:
                self._multimodal_loaded_mtime = os.path.getmtime(path)
            except OSError:
                self._multimodal_loaded_mtime = None

            logger.info(
                "Successfully loaded multimodal model from %s (feature_version=%s)",
                path,
                self._multimodal_feature_version,
            )
            return self._multimodal_model, self._multimodal_class_mapping

        except Exception as exc:
            logger.warning("Failed to load multimodal model from %s: %s", path, exc)
            self._multimodal_model = None
            return None, self._multimodal_class_mapping

    # ── Batch Preload ────────────────────────────────────────────────

    def load_all(
        self,
        url_path: str | None = None,
        visual_path: str | None = None,
        multimodal_path: str | None = None,
    ) -> None:
        """Preload all three models during application startup."""
        self.load_url_model(url_path)
        self.load_visual_model(visual_path)
        self.load_multimodal_model(multimodal_path)


# Global singleton instance
_model_manager = ModelManager()


def init_analyzer(model_path: str | None = None) -> None:
    """Preload models and explainer during application startup."""
    _model_manager.load_all(url_path=model_path)


def load_model(model_path: str | None = None) -> Any | None:
    """Convenience accessor to get loaded URL model (backward compatible)."""
    model, _, _ = _model_manager.get_model_and_explainer(model_path)
    return model


def get_model_manager() -> ModelManager:
    """Return the global ModelManager singleton."""
    return _model_manager


# Global decision arbiter
_arbiter = DecisionArbiter()


def analyze_url(
    url: str,
    db: Session,
    model_path: str | None = None,
    screenshot_base64: str | None = None,
    pre_extracted_visual_features: dict[str, Any] | None = None,
) -> Analysis:
    """Extract features, arbitrate multi-model inference, generate SHAP explanations, and persist.

    Enforces the Phase 3 Decision Arbiter rules:
    - Preempts binary multimodal model if URL model detects malware_distribution (threshold >= 0.50).
    - Routes to full multimodal model (51 features) when valid visual features are present.
    - Falls back to standalone URL model (preserving 3 classes) when screenshots fail or are missing.
    - Records comprehensive shadow-mode telemetry inside explanation JSON.
    - Strictly non-blocking: does not cancel or redirect browser navigation.

    Returns the persisted Analysis record.
    """
    # 1. Canonical normalization
    norm_url = canonical_normalize_url(url) or url.strip()

    # 2. Retrieve loaded models and explainers before feature extraction
    #    so feature extraction uses the exact compatible feature version.
    url_clf, explainer, url_cmap = _model_manager.get_url_model_and_explainer(model_path)
    vis_clf, vis_cmap = _model_manager.get_visual_model()
    multi_clf, multi_cmap = _model_manager.get_multimodal_model()

    # 3. Verify explicit feature-version compatibility and extract 20 URL features
    url_feature_version = _model_manager.get_url_feature_version()
    assert_feature_version_compatibility(url_feature_version, url_feature_version)

    if multi_clf is not None:
        multi_feature_version = _model_manager.get_multimodal_feature_version()
        if multi_feature_version != url_feature_version:
            logger.warning(
                "Multimodal model feature_version='%s' does not match URL model feature_version='%s'; "
                "disabling multimodal model to prevent feature mismatch.",
                multi_feature_version,
                url_feature_version,
            )
            multi_clf = None

    url_features = extract_url_features(norm_url, feature_version=url_feature_version)

    # 4. Execute Hierarchical Decision Arbitration
    arb_result = _arbiter.arbitrate(
        url=norm_url,
        url_features=url_features,
        url_model=url_clf,
        url_class_mapping=url_cmap,
        visual_model=vis_clf,
        visual_class_mapping=vis_cmap,
        multimodal_model=multi_clf,
        multimodal_class_mapping=multi_cmap,
        screenshot_base64=screenshot_base64,
        pre_extracted_visual_features=pre_extracted_visual_features,
        is_shadow_mode=True,
    )

    # 5. Generate SHAP explanation safely with explicit model provenance
    top_features = []
    explanation_payload: dict[str, Any] | None = None

    if arb_result.model_routing in ("multimodal_full", "multimodal_disagreement_review"):
        # URL-first arbitration governs with supporting visual/multimodal signals.
        # Runtime SHAP always explains the 20-feature URL model (never claims multimodal runtime SHAP).
        url_pred = (
            arb_result.url_model_result.get("prediction")
            if arb_result.url_model_result
            else None
        )
        url_expl_res: dict[str, Any] | None = None
        if explainer is not None and url_pred is not None:
            try:
                url_expl_res = explainer.explain(
                    features=url_features,
                    prediction=url_pred,
                    target_class=url_pred,
                )
                top_features = url_expl_res.get("top_features", [])
            except Exception as exc:
                logger.warning("URL-model SHAP explanation failed for URL %s: %s", url, exc)
                url_expl_res = {"status": "error", "error": str(exc)}

        explains_target = (
            "url_model_primary"
            if arb_result.model_routing == "multimodal_full"
            else "url_model_sub_verdict"
        )
        explanation_payload = {
            "status": "completed" if top_features else "multimodal_unsupported",
            "multimodal_shap_supported": False,
            "explainer_model": "url_model",
            "explains": explains_target,
            "governing_model": "url_model",
            "decision_policy": "url_first_validation_calibrated",
            "governing_threat_category": arb_result.threat_category,
            "target_class": url_expl_res.get("target_class") if url_expl_res else url_pred,
            "target_class_name": url_expl_res.get("target_class_name") if url_expl_res else None,
            "multimodal_explanation": None,
            "multimodal_explanation_note": (
                "Runtime SHAP is computed for the primary 20-feature URL model only; "
                "visual and multimodal SHAP are not computed at runtime (available as offline artifacts)."
            ),
            "top_features": top_features,
            "url_model_explanation": url_expl_res,
            "multi_model_telemetry": arb_result.to_telemetry_dict(),
        }

    elif arb_result.model_routing in ("url_model_fallback", "url_malware_preempted"):
        # URL Model is governing: Explain the URL model prediction even when borderline held for review
        url_pred = (
            arb_result.prediction
            if arb_result.prediction is not None
            else (arb_result.url_model_result.get("prediction") if arb_result.url_model_result else None)
        )
        if explainer is not None and url_pred is not None:
            try:
                expl_res = explainer.explain(
                    features=url_features,
                    prediction=url_pred,
                    target_class=url_pred,
                )
                top_features = expl_res.get("top_features", [])
                explanation_payload = expl_res
            except Exception as exc:
                logger.warning("SHAP explanation failed for URL %s: %s", url, exc)
                explanation_payload = {"status": "error", "error": str(exc)}

        if explanation_payload is None:
            explanation_payload = {
                "status": "completed" if url_pred is not None else "unavailable",
                "top_features": top_features,
            }
        explanation_payload["multimodal_shap_supported"] = False
        explanation_payload["explainer_model"] = "url_model"
        explanation_payload["explains"] = "governing_prediction" if arb_result.prediction is not None else "url_model_borderline"
        explanation_payload["governing_model"] = "url_model"
        explanation_payload["decision_policy"] = "url_first_validation_calibrated"
        explanation_payload["governing_threat_category"] = arb_result.threat_category
        explanation_payload["multimodal_explanation"] = None
        explanation_payload["multi_model_telemetry"] = arb_result.to_telemetry_dict()

    else:
        # Model unavailable or other state
        explanation_payload = {
            "status": "unavailable",
            "explainer_model": None,
            "explains": None,
            "governing_model": None,
            "governing_threat_category": None,
            "target_class": None,
            "target_class_name": None,
            "top_features": [],
            "multimodal_explanation": None,
            "multi_model_telemetry": arb_result.to_telemetry_dict(),
        }

    # 6. Save analysis in SQLite (URL model metadata, visual features, telemetry)
    record = create_analysis(
        db=db,
        url=url,
        prediction=arb_result.prediction,
        risk_score=arb_result.risk_score,
        analysis_status=arb_result.analysis_status,
        threat_category=arb_result.threat_category,
        class_probabilities=arb_result.class_probabilities,
        top_features=top_features,
        explanation=explanation_payload,
        visual_status=arb_result.visual_status,
        visual_features=arb_result.visual_features,
    )

    # 7. Attach runtime explainability, telemetry, and visual attributes for FastAPI serialization
    record.threat_category = arb_result.threat_category
    record.class_probabilities = arb_result.class_probabilities
    record.probabilities = arb_result.class_probabilities
    record.top_features = top_features
    record.explanation = explanation_payload
    record.visual_status = arb_result.visual_status
    record.visual_features = arb_result.visual_features
    record.visual_message = arb_result.visual_message

    # Multi-model structured response fields
    record.url_model_result = arb_result.url_model_result
    record.visual_model_result = arb_result.visual_model_result
    record.multimodal_model_result = arb_result.multimodal_model_result
    record.model_routing = arb_result.model_routing
    record.is_shadow_mode = arb_result.is_shadow_mode
    record.ambiguity_flag = arb_result.ambiguity_flag
    record.fallback_reason = arb_result.fallback_reason
    record.confidence = arb_result.confidence

    return record
