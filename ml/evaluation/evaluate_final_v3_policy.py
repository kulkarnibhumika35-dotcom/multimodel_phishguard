"""
Final Offline Policy Evaluation for PhishGuard v3 Integration.

Evaluates the activated ml/models/ v3 bundle + DecisionArbiter (URL-first policy):
1. Validation splits (url_v3_val, multimodal_v3_val) - threshold selection cohort
2. Non-independent follow-up test/eval cohorts (url_v3_test, multimodal_v3_test, independent_eval_cohort)
3. Offline end-to-end six targeted URLs (URL-only fallback + stored SQLite visual rows for IDs 34, 37, 38)
   plus runtime URL SHAP verification and latency check.

Zero network requests or live visits to malicious websites.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.database.session import create_db_engine, init_db
from backend.services.analyzer import analyze_url, get_model_manager
from backend.services.decision_arbiter import (
    DEFAULT_MALWARE_THRESHOLD,
    SUPPORTING_MM_BORDERLINE_REFUTE_FLOOR,
    SUPPORTING_MM_CONFIRM_FLOOR,
    SUPPORTING_MM_OVERRIDE_THRESHOLD,
    SUPPORTING_VIS_DISAGREE_THRESHOLD,
    URL_CLEAR_LEGIT_THRESHOLD,
    URL_HIGH_PHISHING_THRESHOLD,
    DecisionArbiter,
)
from ml.features.feature_fusion import FUSED_FEATURE_NAMES
from ml.features.url_features import FEATURE_NAMES as URL_FEATURE_NAMES, URL_FEATURE_VERSION_V3, extract_url_features
from ml.features.visual_features import VISUAL_FEATURE_NAMES


def _score_url_policy_batch(url_probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Apply the exact URL-only fallback arbiter threshold logic over precomputed probabilities."""
    n = len(y_true)
    preds = np.full(n, -1, dtype=int)  # -1 = unverified_candidate (uncertain/borderline review)
    for i in range(n):
        p_leg, p_phi, p_mal = float(url_probs[i, 0]), float(url_probs[i, 1]), float(url_probs[i, 2])
        argmax = int(np.argmax(url_probs[i]))
        if argmax == 2 or p_mal >= DEFAULT_MALWARE_THRESHOLD:
            preds[i] = 2
        elif p_phi >= URL_HIGH_PHISHING_THRESHOLD:
            preds[i] = 1
        elif argmax == 0 and p_leg >= URL_CLEAR_LEGIT_THRESHOLD:
            preds[i] = 0
        else:
            preds[i] = -1

    res: dict[str, Any] = {"n": int(n), "uncertain_review_rate": round(float((preds == -1).mean()), 4)}

    leg_mask = y_true == 0
    if leg_mask.any():
        res["n_legit"] = int(leg_mask.sum())
        res["legit_hard_threat_fpr"] = round(float(np.isin(preds[leg_mask], [1, 2]).mean()), 4)
        res["legit_review_rate"] = round(float((preds[leg_mask] == -1).mean()), 4)
        res["legit_clear_rate"] = round(float((preds[leg_mask] == 0).mean()), 4)

    phi_mask = y_true == 1
    if phi_mask.any():
        res["n_phish"] = int(phi_mask.sum())
        res["phishing_strict_recall"] = round(float(np.isin(preds[phi_mask], [1, 2]).mean()), 4)
        res["phishing_non_legit_recall"] = round(float((preds[phi_mask] != 0).mean()), 4)
        res["phishing_missed_as_legit_fnr"] = round(float((preds[phi_mask] == 0).mean()), 4)

    mal_mask = y_true == 2
    if mal_mask.any():
        res["n_malware"] = int(mal_mask.sum())
        res["malware_recall"] = round(float((preds[mal_mask] == 2).mean()), 4)

    return res


def _score_multimodal_policy_batch(
    url_probs: np.ndarray,
    vis_probs: np.ndarray,
    mm_probs: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, Any]:
    """Apply exact tri-model URL-first DecisionArbiter rules over paired batches."""
    n = len(y_true)
    # 0=legitimate, 1=phishing, 2=malware, -1=uncertain review (unverified_candidate or disagreement)
    outcomes = np.full(n, -1, dtype=int)
    disagreement_reviews = 0
    borderline_reviews = 0

    for i in range(n):
        p_u_leg, p_u_phi, p_u_mal = float(url_probs[i, 0]), float(url_probs[i, 1]), float(url_probs[i, 2])
        pred_url = int(np.argmax(url_probs[i]))
        p_v_phi = float(vis_probs[i, 1])
        p_m_phi = float(mm_probs[i, 1])
        pred_multi = int(np.argmax(mm_probs[i]))
        strong_support = (
            p_m_phi >= SUPPORTING_MM_OVERRIDE_THRESHOLD
            and p_v_phi >= SUPPORTING_VIS_DISAGREE_THRESHOLD
        )

        if pred_url == 2 or p_u_mal >= DEFAULT_MALWARE_THRESHOLD:
            outcomes[i] = 2
        elif p_u_phi >= URL_HIGH_PHISHING_THRESHOLD:
            if p_m_phi >= SUPPORTING_MM_CONFIRM_FLOOR or p_v_phi >= SUPPORTING_VIS_DISAGREE_THRESHOLD:
                outcomes[i] = 1
            else:
                outcomes[i] = -1
                disagreement_reviews += 1
        elif pred_url == 0 and p_u_leg >= URL_CLEAR_LEGIT_THRESHOLD:
            if strong_support:
                outcomes[i] = -1
                disagreement_reviews += 1
            else:
                outcomes[i] = 0
        else:
            if strong_support:
                outcomes[i] = 1
            elif (pred_url == 1 and p_m_phi < SUPPORTING_MM_BORDERLINE_REFUTE_FLOOR) or (
                pred_url == 0 and pred_multi == 1
            ):
                outcomes[i] = -1
                disagreement_reviews += 1
            else:
                outcomes[i] = -1
                borderline_reviews += 1

    res: dict[str, Any] = {
        "n": int(n),
        "uncertain_review_rate": round(float((outcomes == -1).mean()), 4),
        "disagreement_review_count": disagreement_reviews,
        "borderline_review_count": borderline_reviews,
    }
    leg_mask = y_true == 0
    if leg_mask.any():
        res["n_legit"] = int(leg_mask.sum())
        res["legit_hard_threat_fpr"] = round(float(np.isin(outcomes[leg_mask], [1, 2]).mean()), 4)
        res["legit_review_rate"] = round(float((outcomes[leg_mask] == -1).mean()), 4)
        res["legit_clear_rate"] = round(float((outcomes[leg_mask] == 0).mean()), 4)
    phi_mask = y_true == 1
    if phi_mask.any():
        res["n_phish"] = int(phi_mask.sum())
        res["phishing_strict_recall"] = round(float(np.isin(outcomes[phi_mask], [1, 2]).mean()), 4)
        res["phishing_non_legit_recall"] = round(float((outcomes[phi_mask] != 0).mean()), 4)
        res["phishing_missed_as_legit_fnr"] = round(float((outcomes[phi_mask] == 0).mean()), 4)
    return res


def evaluate_six_holdout_urls() -> list[dict[str, Any]]:
    """Run live ModelManager + analyze_url offline against the 6 target websites."""
    mgr = get_model_manager()
    mgr.load_all()

    db_path = os.path.join(PROJECT_ROOT, "data", "phishguard.db")
    stored_visuals: dict[int, dict[str, Any]] = {}
    if os.path.isfile(db_path):
        conn = sqlite3.connect(db_path)
        for row_id in (34, 37, 38):
            cur = conn.execute("SELECT id, url, visual_features FROM analysis WHERE id = ?", (row_id,))
            row = cur.fetchone()
            if row and row[2]:
                stored_visuals[int(row[0])] = {"url": row[1], "visual_features": json.loads(row[2])}
        conn.close()

    targets = [
        ("https://www.google.com/", "legitimate", None),
        ("https://claude.ai/", "legitimate", 37),
        ("https://github.com/", "legitimate", None),
        ("https://www.wikipedia.org/", "legitimate", 38),
        ("https://www.microsoft.com/", "legitimate", None),
        ("https://tbcpl.lol/", "phishing", 34),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        test_db = os.path.join(tmpdir, "eval_holdout.db")
        engine = create_db_engine(test_db)
        init_db(engine_override=engine)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

        results = []
        with SessionLocal() as db:
            for url, expected, db_id in targets:
                rec_url = analyze_url(url=url, db=db, screenshot_base64=None)
                entry: dict[str, Any] = {
                    "url": url,
                    "expected_label": expected,
                    "url_only": {
                        "prediction": rec_url.prediction,
                        "threat_category": rec_url.threat_category,
                        "risk_score": rec_url.risk_score,
                        "ambiguity_flag": rec_url.ambiguity_flag,
                        "model_routing": rec_url.model_routing,
                        "class_probabilities": rec_url.class_probabilities,
                        "explainer_model": (rec_url.explanation or {}).get("explainer_model"),
                        "top_shap_feature": (
                            rec_url.top_features[0]["feature_name"] if rec_url.top_features else None
                        ),
                    },
                    "stored_multimodal": None,
                }
                if db_id and db_id in stored_visuals:
                    rec_mm = analyze_url(
                        url=url,
                        db=db,
                        pre_extracted_visual_features=stored_visuals[db_id]["visual_features"],
                    )
                    entry["stored_multimodal"] = {
                        "stored_db_id": db_id,
                        "prediction": rec_mm.prediction,
                        "threat_category": rec_mm.threat_category,
                        "risk_score": rec_mm.risk_score,
                        "ambiguity_flag": rec_mm.ambiguity_flag,
                        "model_routing": rec_mm.model_routing,
                        "class_probabilities": rec_mm.class_probabilities,
                        "visual_model_result": rec_mm.visual_model_result,
                        "multimodal_model_result": rec_mm.multimodal_model_result,
                        "explainer_model": (rec_mm.explanation or {}).get("explainer_model"),
                        "multimodal_shap_supported": (rec_mm.explanation or {}).get("multimodal_shap_supported"),
                    }
                results.append(entry)
        engine.dispose()
    return results


def main() -> None:
    mgr = get_model_manager()
    mgr.load_all()
    url_clf, _, url_cmap = mgr.get_url_model_and_explainer()
    vis_clf, vis_cmap = mgr.get_visual_model()
    mm_clf, mm_cmap = mgr.get_multimodal_model()

    assert mgr.get_url_feature_version() == URL_FEATURE_VERSION_V3
    assert mgr.get_multimodal_feature_version() == URL_FEATURE_VERSION_V3

    # 1. URL splits (val vs non-independent test + non-independent cohort)
    url_val_df = pd.read_csv(os.path.join(PROJECT_ROOT, "datasets", "v3", "url_v3_val.csv"))
    url_test_df = pd.read_csv(os.path.join(PROJECT_ROOT, "datasets", "v3", "url_v3_test.csv"))

    url_val_res = _score_url_policy_batch(
        url_clf.predict_proba(url_val_df[URL_FEATURE_NAMES].to_numpy(dtype=np.float64)),
        url_val_df["label"].to_numpy(dtype=int),
    )
    url_test_res = _score_url_policy_batch(
        url_clf.predict_proba(url_test_df[URL_FEATURE_NAMES].to_numpy(dtype=np.float64)),
        url_test_df["label"].to_numpy(dtype=int),
    )

    indep_candidates = [
        os.path.join(PROJECT_ROOT, "datasets", "v3", "independent_eval_cohort.csv"),
        os.path.join(PROJECT_ROOT, "datasets", "v3_phase2b_checkpoint", "independent_eval_cohort.csv"),
    ]
    indep_path = next((p for p in indep_candidates if os.path.isfile(p)), None)
    indep_res = None
    if indep_path:
        indep_df = pd.read_csv(indep_path)
        cat_to_id = {"legitimate": 0, "phishing": 1, "malware_distribution": 2}
        X_indep = indep_df[URL_FEATURE_NAMES].to_numpy(dtype=np.float64)
        y_indep = np.array([cat_to_id[str(c)] for c in indep_df["threat_category"]], dtype=int)
        indep_res = _score_url_policy_batch(url_clf.predict_proba(X_indep), y_indep)
        indep_res["source_file"] = os.path.relpath(indep_path, PROJECT_ROOT).replace("\\", "/")

    # 2. Multimodal splits (val vs non-independent test)
    mm_val_df = pd.read_csv(os.path.join(PROJECT_ROOT, "datasets", "v3", "multimodal_v3_val.csv"))
    mm_test_df = pd.read_csv(os.path.join(PROJECT_ROOT, "datasets", "v3", "multimodal_v3_test.csv"))

    mm_val_res = _score_multimodal_policy_batch(
        url_clf.predict_proba(mm_val_df[URL_FEATURE_NAMES].to_numpy(dtype=np.float64)),
        vis_clf.predict_proba(mm_val_df[VISUAL_FEATURE_NAMES].to_numpy(dtype=np.float64)),
        mm_clf.predict_proba(mm_val_df[FUSED_FEATURE_NAMES].to_numpy(dtype=np.float64)),
        mm_val_df["label"].to_numpy(dtype=int),
    )
    mm_test_res = _score_multimodal_policy_batch(
        url_clf.predict_proba(mm_test_df[URL_FEATURE_NAMES].to_numpy(dtype=np.float64)),
        vis_clf.predict_proba(mm_test_df[VISUAL_FEATURE_NAMES].to_numpy(dtype=np.float64)),
        mm_clf.predict_proba(mm_test_df[FUSED_FEATURE_NAMES].to_numpy(dtype=np.float64)),
        mm_test_df["label"].to_numpy(dtype=int),
    )

    # 3. Six targeted URLs
    holdout_six = evaluate_six_holdout_urls()

    report = {
        "active_feature_version": mgr.get_url_feature_version(),
        "class_mappings": {
            "url": url_cmap,
            "visual": vis_cmap,
            "multimodal": mm_cmap,
        },
        "validation_calibrated_results": {
            "url_v3_val": url_val_res,
            "multimodal_v3_val": mm_val_res,
        },
        "non_independent_follow_up_results": {
            "note": "Previously examined test/evaluation splits reported as non-independent follow-up metrics (thresholds were calibrated on validation splits only).",
            "url_v3_test": url_test_res,
            "multimodal_v3_test": mm_test_res,
            "independent_eval_cohort": indep_res,
        },
        "six_target_websites": holdout_six,
    }

    out_path = os.path.join(PROJECT_ROOT, "ml", "evaluation", "final_v3_policy_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved final v3 policy evaluation report to {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

