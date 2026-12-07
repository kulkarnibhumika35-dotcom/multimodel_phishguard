"""
PhishGuard – Decision Arbiter Service

Arbitrates classification decisions across URL, visual, and multimodal models
using a conservative URL-first policy calibrated strictly on v3 validation data:
- Unchanged malware preemption: URL malware_distribution (pred == 2 or P >= 0.50)
  always wins immediately.
- Primary classifier: Standalone 20-feature URL Random Forest model.
- Supporting evidence: Visual (30-feature) and Multimodal (51-feature) Random
  Forests run whenever a valid screenshot is available. Weak visual noise never
  unconditionally overrides URL predictions; strong cross-model disagreement
  escalates to ``suspicious_model_disagreement`` (uncertain review).
- Borderline guard: Low-confidence or ambiguous URL predictions (below
  validation-selected clarity thresholds) never pass as confident legitimate;
  they escalate to ``unverified_candidate`` (uncertain review, ``prediction=None``)
  unless corroborated upward into ``phishing``.
- Semantics resolution: Supports both v3 ``{0: "legitimate", 1: "phishing"}`` and
  legacy v1 ``{0: "unverified_candidate", 1: "phishing"}`` auxiliary mappings,
  while never treating model-predicted legitimacy as independent safety proof.
- URL-only fallback remains fully operational when screenshots are missing or fail.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import logging
from typing import Any, Mapping

import cv2
import numpy as np

from ml.features.feature_fusion import FUSED_FEATURE_NAMES, fuse_features
from ml.features.url_features import FEATURE_NAMES as URL_FEATURE_NAMES
from ml.features.visual_features import VISUAL_FEATURE_NAMES, extract_visual_features

logger = logging.getLogger(__name__)

# Unchanged malware preemption threshold
DEFAULT_MALWARE_THRESHOLD = 0.50

# Validation-selected URL-first policy thresholds (calibrated on url_v3_val & multimodal_v3_val)
URL_CLEAR_LEGIT_THRESHOLD = 0.65
URL_HIGH_PHISHING_THRESHOLD = 0.70
SUPPORTING_MM_OVERRIDE_THRESHOLD = 0.75
SUPPORTING_VIS_DISAGREE_THRESHOLD = 0.50
SUPPORTING_MM_CONFIRM_FLOOR = 0.25
SUPPORTING_MM_BORDERLINE_REFUTE_FLOOR = 0.35


@dataclass
class ArbiterResult:
    """Encapsulates the complete decision arbitration outcome and multi-model telemetry."""

    prediction: int | None
    threat_category: str | None
    risk_score: float | None
    confidence: float | None
    class_probabilities: dict[str, float] | None
    url_model_result: dict[str, Any] | None
    visual_model_result: dict[str, Any] | None
    multimodal_model_result: dict[str, Any] | None
    model_routing: str
    visual_status: str
    visual_features: dict[str, Any] | None
    visual_message: str | None
    fallback_reason: str | None
    is_shadow_mode: bool = True
    ambiguity_flag: bool = False
    decision_margin: float | None = None
    analysis_status: str = "completed"

    def to_telemetry_dict(self) -> dict[str, Any]:
        """Convert multi-model telemetry to a JSON-serializable dictionary."""
        return {
            "url_model_result": self.url_model_result,
            "visual_model_result": self.visual_model_result,
            "multimodal_model_result": self.multimodal_model_result,
            "model_routing": self.model_routing,
            "visual_status": self.visual_status,
            "is_shadow_mode": self.is_shadow_mode,
            "fallback_reason": self.fallback_reason,
            "confidence": self.confidence,
            "ambiguity_flag": self.ambiguity_flag,
            "decision_margin": self.decision_margin,
        }


class DecisionArbiter:
    """Conservative URL-first arbiter managing tri-model inference and fallback."""

    def __init__(
        self,
        malware_threshold: float = DEFAULT_MALWARE_THRESHOLD,
        url_clear_legit_threshold: float = URL_CLEAR_LEGIT_THRESHOLD,
        url_high_phishing_threshold: float = URL_HIGH_PHISHING_THRESHOLD,
        supporting_mm_override_threshold: float = SUPPORTING_MM_OVERRIDE_THRESHOLD,
        supporting_vis_disagree_threshold: float = SUPPORTING_VIS_DISAGREE_THRESHOLD,
        supporting_mm_confirm_floor: float = SUPPORTING_MM_CONFIRM_FLOOR,
    ) -> None:
        self.malware_threshold = float(malware_threshold)
        self.url_clear_legit_threshold = float(url_clear_legit_threshold)
        self.url_high_phishing_threshold = float(url_high_phishing_threshold)
        self.supporting_mm_override_threshold = float(supporting_mm_override_threshold)
        self.supporting_vis_disagree_threshold = float(supporting_vis_disagree_threshold)
        self.supporting_mm_confirm_floor = float(supporting_mm_confirm_floor)

    def arbitrate(
        self,
        url: str,
        url_features: Mapping[str, float | int],
        url_model: Any | None,
        url_class_mapping: dict[int, str] | None = None,
        visual_model: Any | None = None,
        visual_class_mapping: dict[int, str] | None = None,
        multimodal_model: Any | None = None,
        multimodal_class_mapping: dict[int, str] | None = None,
        screenshot_base64: str | None = None,
        pre_extracted_visual_features: dict[str, Any] | None = None,
        is_shadow_mode: bool = True,
    ) -> ArbiterResult:
        """Arbitrate between URL (primary) and Visual/Multimodal (supporting) models."""
        url_result = self._evaluate_url_model(
            url_features=url_features,
            url_model=url_model,
            class_mapping=url_class_mapping,
        )

        vis_features, vis_status, vis_msg = self._process_visual_input(
            screenshot_base64=screenshot_base64,
            pre_extracted=pre_extracted_visual_features,
        )

        if url_result["status"] != "completed":
            return ArbiterResult(
                prediction=None,
                threat_category=None,
                risk_score=None,
                confidence=None,
                class_probabilities=None,
                url_model_result=url_result,
                visual_model_result={"status": "skipped", "reason": "URL model unavailable"},
                multimodal_model_result={"status": "skipped", "reason": "URL model unavailable"},
                model_routing="model_unavailable",
                visual_status=vis_status,
                visual_features=vis_features,
                visual_message=vis_msg,
                fallback_reason="Primary URL model is unavailable.",
                is_shadow_mode=is_shadow_mode,
                analysis_status="model_unavailable",
            )

        # ── 1. Unchanged Malware Safeguard Preemption ─────────────────
        p_mal = float(url_result["probabilities"].get("malware_distribution", 0.0))
        if url_result["prediction"] == 2 or p_mal >= self.malware_threshold:
            p_legit = float(url_result["probabilities"].get("legitimate", 0.0))
            raw_threat_risk = round(1.0 - p_legit, 4)

            if vis_status == "extracted" and multimodal_model is not None:
                multi_result: dict[str, Any] | None = {
                    "status": "overridden",
                    "reason": "Multimodal classification preempted by URL malware detection.",
                }
            elif vis_status != "extracted":
                multi_result = {"status": "skipped", "reason": f"Screenshot unavailable ({vis_status})"}
            else:
                multi_result = None

            return ArbiterResult(
                prediction=2,
                threat_category="malware_distribution",
                risk_score=raw_threat_risk,
                confidence=round(p_mal, 4),
                class_probabilities=dict(url_result["probabilities"]),
                url_model_result=url_result,
                visual_model_result=None,
                multimodal_model_result=multi_result,
                model_routing="url_malware_preempted",
                visual_status=vis_status,
                visual_features=vis_features,
                visual_message=vis_msg,
                fallback_reason="Malware distribution detected by URL model; multimodal classification preempted.",
                is_shadow_mode=is_shadow_mode,
                analysis_status="completed",
            )

        # ── 2. Tri-Model Supporting Route vs URL-Only Fallback ────────
        if vis_status == "extracted" and multimodal_model is not None and vis_features is not None:
            return self._arbitrate_url_first_with_multimodal(
                url_features=url_features,
                visual_features=vis_features,
                multimodal_model=multimodal_model,
                multimodal_class_mapping=multimodal_class_mapping,
                visual_model=visual_model,
                visual_class_mapping=visual_class_mapping,
                url_result=url_result,
                vis_status=vis_status,
                vis_msg=vis_msg,
                is_shadow_mode=is_shadow_mode,
            )

        return self._arbitrate_url_fallback(
            url_result=url_result,
            multimodal_model=multimodal_model,
            vis_status=vis_status,
            vis_features=vis_features,
            vis_msg=vis_msg,
            is_shadow_mode=is_shadow_mode,
        )

    # ── Internal Evaluation Helpers ──────────────────────────────────

    def _evaluate_url_model(
        self,
        url_features: Mapping[str, float | int],
        url_model: Any | None,
        class_mapping: dict[int, str] | None,
    ) -> dict[str, Any]:
        """Evaluate the 20-feature URL classifier."""
        if url_model is None:
            return {"status": "unavailable", "prediction": None, "probabilities": None}

        try:
            X_url = np.array(
                [[float(url_features[name]) for name in URL_FEATURE_NAMES]],
                dtype=np.float64,
            )
            pred = int(url_model.predict(X_url)[0])

            if hasattr(url_model, "predict_proba"):
                proba = url_model.predict_proba(X_url)[0]
                probs = {
                    "legitimate": round(float(proba[0]), 4),
                    "phishing": round(float(proba[1]), 4) if len(proba) > 1 else 0.0,
                    "malware_distribution": round(float(proba[2]), 4) if len(proba) > 2 else 0.0,
                }
            else:
                probs = {
                    "legitimate": 1.0 if pred == 0 else 0.0,
                    "phishing": 1.0 if pred == 1 else 0.0,
                    "malware_distribution": 1.0 if pred == 2 else 0.0,
                }

            cmap = class_mapping or {0: "legitimate", 1: "phishing", 2: "malware_distribution"}
            threat_cat = cmap.get(
                pred,
                "legitimate" if pred == 0 else ("phishing" if pred == 1 else "malware_distribution"),
            )

            return {
                "status": "completed",
                "prediction": pred,
                "threat_category": threat_cat,
                "probabilities": probs,
            }
        except Exception as exc:
            logger.warning("Error evaluating URL model: %s", exc)
            return {"status": "error", "error": str(exc), "prediction": None, "probabilities": None}

    def _process_visual_input(
        self,
        screenshot_base64: str | None,
        pre_extracted: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, str, str | None]:
        """Decode screenshot and extract 30 visual features."""
        if pre_extracted is not None:
            if pre_extracted.get("width", 0) > 0 and pre_extracted.get("height", 0) > 0:
                return (
                    pre_extracted,
                    "extracted",
                    "Visual features provided directly (30 features).",
                )
            return None, "invalid_image", "Pre-extracted visual features have invalid dimensions."

        if not screenshot_base64 or not str(screenshot_base64).strip():
            return None, "not_provided", None

        try:
            payload_data = screenshot_base64.strip()
            if payload_data.startswith("data:") and ";base64," in payload_data:
                _, payload_data = payload_data.split(";base64,", 1)
            clean_b64 = "".join(payload_data.split())
            raw_bytes = base64.b64decode(clean_b64, validate=True)

            if not raw_bytes:
                return None, "invalid_image", "Decoded screenshot payload is empty."

            nparr = np.frombuffer(raw_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None or img.shape[0] <= 0 or img.shape[1] <= 0:
                return None, "invalid_image", "Failed to decode screenshot as valid image."

            extracted = extract_visual_features(raw_bytes)
            if extracted and extracted.get("width", 0) > 0 and extracted.get("height", 0) > 0:
                return (
                    extracted,
                    "extracted",
                    "Visual features extracted successfully (30 features).",
                )
            return None, "extraction_failed", "Failed to compute visual features from decoded image."

        except Exception as exc:
            logger.warning("Visual input processing exception: %s", exc)
            return None, "invalid_image", f"Error processing screenshot payload: {exc}"

    @staticmethod
    def _evaluate_binary_model(
        model: Any,
        X: np.ndarray,
        class_mapping: dict[int, str] | None,
        extra_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate a binary auxiliary model while preserving its exact class-0 semantics."""
        cmap = class_mapping or {0: "unverified_candidate", 1: "phishing"}
        class0_label = str(cmap.get(0, "unverified_candidate"))
        class1_label = str(cmap.get(1, "phishing"))

        pred = int(model.predict(X)[0])
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            p_c0 = round(float(proba[0]), 4)
            p_c1 = round(float(proba[1]), 4) if len(proba) > 1 else round(1.0 - p_c0, 4)
        else:
            p_c0 = 1.0 if pred == 0 else 0.0
            p_c1 = 1.0 if pred == 1 else 0.0

        margin = round(abs(p_c1 - 0.50), 4)
        res = {
            "status": "completed",
            "prediction": pred,
            "threat_category": class1_label if pred == 1 else class0_label,
            "class_0_semantics": class0_label,
            "probabilities": {
                class0_label: p_c0,
                class1_label: p_c1,
            },
            "decision_margin": margin,
            "ambiguous": bool(0.35 <= p_c1 <= 0.65),
        }
        if extra_fields:
            res.update(extra_fields)
        return res

    def _arbitrate_url_first_with_multimodal(
        self,
        url_features: Mapping[str, float | int],
        visual_features: dict[str, Any],
        multimodal_model: Any,
        multimodal_class_mapping: dict[int, str] | None,
        visual_model: Any | None,
        visual_class_mapping: dict[int, str] | None,
        url_result: dict[str, Any],
        vis_status: str,
        vis_msg: str | None,
        is_shadow_mode: bool,
    ) -> ArbiterResult:
        """Run all three models and apply conservative URL-first arbitration."""
        try:
            fused_dict = fuse_features(url_features, visual_features)
            X_fused = np.array(
                [[float(fused_dict[name]) for name in FUSED_FEATURE_NAMES]],
                dtype=np.float64,
            )
            if X_fused.shape != (1, 51):
                raise ValueError(f"Fused vector dimension mismatch: expected (1, 51), got {X_fused.shape}")
            if fused_dict.get("has_visual_features") != 1.0:
                raise ValueError("Multimodal full mode requires has_visual_features == 1.0")

            multi_result = self._evaluate_binary_model(
                multimodal_model,
                X_fused,
                multimodal_class_mapping,
                extra_fields={
                    "malware_status": "not_scored",
                    "malware_note": "Not scored by the multimodal model",
                },
            )
            vis_result = self._evaluate_visual_model(visual_features, visual_model, visual_class_mapping)

            url_probs = dict(url_result["probabilities"])
            pred_url = int(url_result["prediction"])
            p_u_leg = float(url_probs.get("legitimate", 0.0))
            p_u_phi = float(url_probs.get("phishing", 0.0))
            url_risk = round(1.0 - p_u_leg, 4)
            url_margin = round(abs(p_u_phi - p_u_leg), 4)

            pred_multi = int(multi_result["prediction"])
            p_m_phi = float(multi_result["probabilities"].get("phishing", 0.0))
            mm_class0_semantics = str(multi_result.get("class_0_semantics", "unverified_candidate"))

            p_v_phi = (
                float((vis_result.get("probabilities") or {}).get("phishing", 0.0))
                if isinstance(vis_result, dict) and vis_result.get("status") == "completed"
                else 0.0
            )
            strong_supporting_threat = (
                p_m_phi >= self.supporting_mm_override_threshold
                and p_v_phi >= self.supporting_vis_disagree_threshold
            )

            # Decision Outcome Categories (URL-first):
            # 1. Strong URL phishing (P_url_phish >= 0.70)
            if p_u_phi >= self.url_high_phishing_threshold:
                if p_m_phi >= self.supporting_mm_confirm_floor or p_v_phi >= self.supporting_vis_disagree_threshold:
                    return ArbiterResult(
                        prediction=1,
                        threat_category="phishing",
                        risk_score=url_risk,
                        confidence=round(p_u_phi, 4),
                        class_probabilities=url_probs,
                        url_model_result=url_result,
                        visual_model_result=vis_result,
                        multimodal_model_result=multi_result,
                        model_routing="multimodal_full",
                        visual_status=vis_status,
                        visual_features=visual_features,
                        visual_message=vis_msg,
                        fallback_reason=None,
                        is_shadow_mode=is_shadow_mode,
                        ambiguity_flag=False,
                        decision_margin=url_margin,
                        analysis_status="completed",
                    )

                reason = (
                    f"URL-first disagreement: URL model flagged phishing ({p_u_phi:.1%}) "
                    f"while supporting multimodal ({p_m_phi:.1%}) and visual ({p_v_phi:.1%}) models scored benign."
                )
                return ArbiterResult(
                    prediction=None,
                    threat_category="suspicious_model_disagreement",
                    risk_score=url_risk,
                    confidence=round(max(p_u_phi, 1.0 - p_m_phi), 4),
                    class_probabilities=url_probs,
                    url_model_result=url_result,
                    visual_model_result=vis_result,
                    multimodal_model_result=multi_result,
                    model_routing="multimodal_disagreement_review",
                    visual_status=vis_status,
                    visual_features=visual_features,
                    visual_message=vis_msg,
                    fallback_reason=reason,
                    is_shadow_mode=is_shadow_mode,
                    ambiguity_flag=True,
                    decision_margin=url_margin,
                    analysis_status="completed",
                )

            # 2. Clear URL legitimate (pred_url == 0 and P_url_leg >= 0.65)
            if pred_url == 0 and p_u_leg >= self.url_clear_legit_threshold:
                if strong_supporting_threat:
                    reason = (
                        f"URL-first disagreement: URL model predicted legitimate ({p_u_leg:.1%}), "
                        f"but both supporting multimodal ({p_m_phi:.1%}) and visual ({p_v_phi:.1%}) models flagged strong phishing risk."
                    )
                    return ArbiterResult(
                        prediction=None,
                        threat_category="suspicious_model_disagreement",
                        risk_score=round(max(url_risk, p_m_phi), 4),
                        confidence=round(p_u_leg, 4),
                        class_probabilities=url_probs,
                        url_model_result=url_result,
                        visual_model_result=vis_result,
                        multimodal_model_result=multi_result,
                        model_routing="multimodal_disagreement_review",
                        visual_status=vis_status,
                        visual_features=visual_features,
                        visual_message=vis_msg,
                        fallback_reason=reason,
                        is_shadow_mode=is_shadow_mode,
                        ambiguity_flag=True,
                        decision_margin=url_margin,
                        analysis_status="completed",
                    )

                # Benign classification: respect explicit v3 'legitimate' vs legacy 'unverified_candidate' semantics
                resolved_category = "unverified_candidate" if mm_class0_semantics == "unverified_candidate" else "legitimate"
                return ArbiterResult(
                    prediction=0,
                    threat_category=resolved_category,
                    risk_score=url_risk,
                    confidence=round(p_u_leg, 4),
                    class_probabilities=url_probs,
                    url_model_result=url_result,
                    visual_model_result=vis_result,
                    multimodal_model_result=multi_result,
                    model_routing="multimodal_full",
                    visual_status=vis_status,
                    visual_features=visual_features,
                    visual_message=vis_msg,
                    fallback_reason=None,
                    is_shadow_mode=is_shadow_mode,
                    ambiguity_flag=False,
                    decision_margin=url_margin,
                    analysis_status="completed",
                )

            # 3. Borderline / Low-confidence URL prediction (never auto-presented as verified safe)
            if strong_supporting_threat:
                return ArbiterResult(
                    prediction=1,
                    threat_category="phishing",
                    risk_score=round(max(url_risk, p_m_phi), 4),
                    confidence=round(p_m_phi, 4),
                    class_probabilities=url_probs,
                    url_model_result=url_result,
                    visual_model_result=vis_result,
                    multimodal_model_result=multi_result,
                    model_routing="multimodal_full",
                    visual_status=vis_status,
                    visual_features=visual_features,
                    visual_message=vis_msg,
                    fallback_reason="Borderline URL risk corroborated into phishing by strong visual and multimodal evidence.",
                    is_shadow_mode=is_shadow_mode,
                    ambiguity_flag=False,
                    decision_margin=url_margin,
                    analysis_status="completed",
                )

            models_conflict = (pred_url == 1 and p_m_phi < SUPPORTING_MM_BORDERLINE_REFUTE_FLOOR) or (
                pred_url == 0 and pred_multi == 1
            )
            if models_conflict:
                reason = (
                    f"Borderline URL confidence (legit={p_u_leg:.1%}, phish={p_u_phi:.1%}) "
                    f"conflicts with supporting multimodal risk ({p_m_phi:.1%}); escalated for review."
                )
                return ArbiterResult(
                    prediction=None,
                    threat_category="suspicious_model_disagreement",
                    risk_score=url_risk,
                    confidence=round(max(p_u_leg, p_u_phi), 4),
                    class_probabilities=url_probs,
                    url_model_result=url_result,
                    visual_model_result=vis_result,
                    multimodal_model_result=multi_result,
                    model_routing="multimodal_disagreement_review",
                    visual_status=vis_status,
                    visual_features=visual_features,
                    visual_message=vis_msg,
                    fallback_reason=reason,
                    is_shadow_mode=is_shadow_mode,
                    ambiguity_flag=True,
                    decision_margin=url_margin,
                    analysis_status="completed",
                )

            reason = (
                f"Borderline URL prediction (legit={p_u_leg:.1%}, phish={p_u_phi:.1%}) "
                f"below clarity threshold ({self.url_clear_legit_threshold:.0%}); held as unverified candidate."
            )
            return ArbiterResult(
                prediction=None,
                threat_category="unverified_candidate",
                risk_score=url_risk,
                confidence=round(max(p_u_leg, p_u_phi), 4),
                class_probabilities=url_probs,
                url_model_result=url_result,
                visual_model_result=vis_result,
                multimodal_model_result=multi_result,
                model_routing="multimodal_full",
                visual_status=vis_status,
                visual_features=visual_features,
                visual_message=vis_msg,
                fallback_reason=reason,
                is_shadow_mode=is_shadow_mode,
                ambiguity_flag=True,
                decision_margin=url_margin,
                analysis_status="completed",
            )

        except Exception as exc:
            logger.warning("Error during multimodal inference: %s. Falling back to URL model.", exc)
            return self._arbitrate_url_fallback(
                url_result=url_result,
                multimodal_model=multimodal_model,
                vis_status="extraction_failed",
                vis_features=None,
                vis_msg=f"Multimodal inference error: {exc}",
                is_shadow_mode=is_shadow_mode,
                explicit_reason=f"Multimodal inference error: {exc}; fell back to standalone URL model.",
            )

    def _evaluate_visual_model(
        self,
        visual_features: dict[str, Any],
        visual_model: Any | None,
        class_mapping: dict[int, str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate the 30-feature standalone visual classifier as supporting evidence."""
        if visual_model is None:
            return {"status": "unavailable"}

        try:
            X_vis = np.array(
                [[float(visual_features[name]) for name in VISUAL_FEATURE_NAMES]],
                dtype=np.float64,
            )
            return self._evaluate_binary_model(visual_model, X_vis, class_mapping)
        except Exception as exc:
            logger.warning("Error evaluating visual model: %s", exc)
            return {"status": "error", "error": str(exc)}

    def _arbitrate_url_fallback(
        self,
        url_result: dict[str, Any],
        multimodal_model: Any | None,
        vis_status: str,
        vis_features: dict[str, Any] | None,
        vis_msg: str | None,
        is_shadow_mode: bool,
        explicit_reason: str | None = None,
    ) -> ArbiterResult:
        """Fallback to the standalone URL model when screenshots or multimodal models are unavailable."""
        if url_result["status"] == "completed":
            pred = int(url_result["prediction"])
            probs = dict(url_result["probabilities"])
            p_legit = float(probs.get("legitimate", 0.0))
            p_phish = float(probs.get("phishing", 0.0))
            risk = round(1.0 - p_legit, 4)
            margin = round(abs(p_phish - p_legit), 4)

            if explicit_reason:
                base_reason = explicit_reason
            elif vis_status == "not_provided":
                base_reason = "Screenshot not provided; evaluated with standalone URL model."
            elif vis_status in ("invalid_image", "extraction_failed"):
                base_reason = f"Screenshot capture/extraction failed ({vis_status}); fell back to standalone URL model."
            elif multimodal_model is None:
                base_reason = "Multimodal model unavailable; fell back to standalone URL model."
            else:
                base_reason = "Evaluated with standalone URL model."

            # Enforce conservative borderline guard in URL-only fallback as well
            if p_phish >= self.url_high_phishing_threshold:
                final_pred: int | None = 1
                final_threat = "phishing"
                ambiguity = False
                conf = round(p_phish, 4)
                reason = base_reason
            elif pred == 0 and p_legit >= self.url_clear_legit_threshold:
                final_pred = 0
                final_threat = "legitimate"
                ambiguity = False
                conf = round(p_legit, 4)
                reason = base_reason
            else:
                final_pred = None
                final_threat = "unverified_candidate"
                ambiguity = True
                conf = round(max(p_legit, p_phish), 4)
                reason = (
                    f"{base_reason} Borderline URL confidence (legit={p_legit:.1%}, phish={p_phish:.1%}); "
                    "held as unverified candidate rather than verified safe."
                )

            return ArbiterResult(
                prediction=final_pred,
                threat_category=final_threat,
                risk_score=risk,
                confidence=conf,
                class_probabilities=probs,
                url_model_result=url_result,
                visual_model_result={"status": "skipped", "reason": reason},
                multimodal_model_result={"status": "skipped", "reason": reason},
                model_routing="url_model_fallback",
                visual_status=vis_status,
                visual_features=vis_features,
                visual_message=vis_msg,
                fallback_reason=reason,
                is_shadow_mode=is_shadow_mode,
                ambiguity_flag=ambiguity,
                decision_margin=margin,
                analysis_status="completed",
            )

        reason = explicit_reason or "All classification models are unavailable."
        return ArbiterResult(
            prediction=None,
            threat_category=None,
            risk_score=None,
            confidence=None,
            class_probabilities=None,
            url_model_result=url_result,
            visual_model_result={"status": "unavailable"},
            multimodal_model_result={"status": "unavailable"},
            model_routing="model_unavailable",
            visual_status=vis_status,
            visual_features=vis_features,
            visual_message=vis_msg,
            fallback_reason=reason,
            is_shadow_mode=is_shadow_mode,
            analysis_status="model_unavailable",
        )
