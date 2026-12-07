"""
Validation-only threshold calibration for PhishGuard URL-first Decision Arbiter (v3).

Strictly evaluates existing validation partitions:
- datasets/v3/url_v3_val.csv (N = 12,223)
- datasets/v3/multimodal_v3_val.csv (N = 91)

Does NOT touch test partitions, independent cohorts, or targeted holdout domains.
Outputs validation trade-off tables and recommended thresholds to
ml/evaluation/v3_validation_calibration.json.
"""

from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.features.feature_fusion import FUSED_FEATURE_NAMES
from ml.features.url_features import FEATURE_NAMES as URL_FEATURE_NAMES
from ml.features.visual_features import VISUAL_FEATURE_NAMES


def evaluate_url_only_thresholds(url_probs: np.ndarray, y_true: np.ndarray) -> list[dict]:
    """Sweep URL legitimate-confidence / ambiguity thresholds on url_v3_val."""
    rows = []
    p_leg = url_probs[:, 0]
    p_phi = url_probs[:, 1]
    p_mal = url_probs[:, 2]
    argmax_pred = np.argmax(url_probs, axis=1)

    for t_leg_clear in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        for t_phish_high in [0.65, 0.70, 0.75, 0.80]:
            if t_phish_high < (1.0 - t_leg_clear):
                continue
            # Simulated URL-only policy categories:
            # 2 = malware_distribution (p_mal >= 0.50 or argmax == 2)
            # 1 = phishing (not malware and p_phi >= t_phish_high)
            # 0 = legitimate (not malware and argmax == 0 and p_leg >= t_leg_clear)
            # -1 = uncertain/borderline review (neither clear legit nor clear threat)
            preds = np.full(len(y_true), -1, dtype=int)
            is_mal = (argmax_pred == 2) | (p_mal >= 0.50)
            is_phish = (~is_mal) & (p_phi >= t_phish_high)
            is_leg = (~is_mal) & (~is_phish) & (argmax_pred == 0) & (p_leg >= t_leg_clear)
            preds[is_mal] = 2
            preds[is_phish] = 1
            preds[is_leg] = 0

            n_leg = int((y_true == 0).sum())
            n_phi = int((y_true == 1).sum())
            n_mal = int((y_true == 2).sum())

            # Hard errors (confident wrong calls, excluding uncertain review -1)
            leg_fp_threat = int(((y_true == 0) & np.isin(preds, [1, 2])).sum())
            leg_review = int(((y_true == 0) & (preds == -1)).sum())
            leg_pass = int(((y_true == 0) & (preds == 0)).sum())

            phi_recall_strict = int(((y_true == 1) & np.isin(preds, [1, 2])).sum()) / n_phi
            phi_flagged_or_review = int(((y_true == 1) & (preds != 0)).sum()) / n_phi
            phi_missed_as_legit = int(((y_true == 1) & (preds == 0)).sum()) / n_phi
            mal_recall = int(((y_true == 2) & (preds == 2)).sum()) / n_mal
            review_rate = float((preds == -1).mean())

            rows.append({
                "t_leg_clear": t_leg_clear,
                "t_phish_high": t_phish_high,
                "legit_pass_rate": round(leg_pass / n_leg, 4),
                "legit_hard_fpr": round(leg_fp_threat / n_leg, 4),
                "legit_review_rate": round(leg_review / n_leg, 4),
                "phish_strict_recall": round(phi_recall_strict, 4),
                "phish_non_legit_recall": round(phi_flagged_or_review, 4),
                "phish_missed_as_legit_fnr": round(phi_missed_as_legit, 4),
                "malware_recall": round(mal_recall, 4),
                "overall_uncertain_rate": round(review_rate, 4),
            })
    return rows


def evaluate_multimodal_url_first(
    url_probs: np.ndarray,
    vis_probs: np.ndarray,
    mm_probs: np.ndarray,
    y_true: np.ndarray,
    t_leg_clear: float,
    t_phish_high: float,
) -> list[dict]:
    """Sweep supporting visual/multimodal disagreement thresholds on multimodal_v3_val."""
    rows = []
    p_u_leg = url_probs[:, 0]
    p_u_phi = url_probs[:, 1]
    p_u_mal = url_probs[:, 2]
    p_v_phi = vis_probs[:, 1]
    p_m_phi = mm_probs[:, 1]

    for t_mm_override_alert in [0.70, 0.75, 0.80, 0.85, 0.90]:
        for t_mm_confirm_low in [0.15, 0.25, 0.35]:
            # Outcome codes:
            # 0 = legitimate (clear URL legit + MM does not strongly disagree)
            # 1 = phishing (confident phishing OR borderline/corroborated threat)
            # 2 = malware_distribution
            # -1 = suspicious_model_disagreement / uncertain_review
            outcomes = []
            for i in range(len(y_true)):
                u_l, u_p, u_m = float(p_u_leg[i]), float(p_u_phi[i]), float(p_u_mal[i])
                m_p, v_p = float(p_m_phi[i]), float(p_v_phi[i])

                if u_m >= 0.50 or np.argmax(url_probs[i]) == 2:
                    outcomes.append(2)
                elif u_p >= t_phish_high:
                    if m_p >= t_mm_confirm_low or v_p >= 0.50:
                        outcomes.append(1)
                    else:
                        outcomes.append(-1)  # strong URL phishing vs benign MM -> disagreement review
                elif u_l >= t_leg_clear:
                    if m_p >= t_mm_override_alert and v_p >= 0.50:
                        outcomes.append(-1)  # strong visual+MM threat vs benign URL -> disagreement review
                    else:
                        outcomes.append(0)
                else:
                    # Borderline URL prediction (neither confident legit nor high phishing)
                    if m_p >= t_mm_override_alert and v_p >= 0.50:
                        outcomes.append(1)
                    elif m_p < 0.20 and u_l >= 0.50 and v_p < 0.50:
                        outcomes.append(-1)  # borderline URL stays uncertain/unverified rather than verified safe
                    else:
                        outcomes.append(-1)

            arr = np.array(outcomes, dtype=int)
            n_leg = int((y_true == 0).sum())
            n_phi = int((y_true == 1).sum())
            rows.append({
                "t_mm_override_alert": t_mm_override_alert,
                "t_mm_confirm_low": t_mm_confirm_low,
                "legit_correct_rate": round(float(((y_true == 0) & (arr == 0)).sum()) / n_leg, 4),
                "legit_hard_fp_phish": round(float(((y_true == 0) & (arr == 1)).sum()) / n_leg, 4),
                "legit_review_rate": round(float(((y_true == 0) & (arr == -1)).sum()) / n_leg, 4),
                "phish_strict_recall": round(float(((y_true == 1) & (arr == 1)).sum()) / n_phi, 4),
                "phish_non_legit_recall": round(float(((y_true == 1) & (arr != 0)).sum()) / n_phi, 4),
                "phish_missed_as_legit_fnr": round(float(((y_true == 1) & (arr == 0)).sum()) / n_phi, 4),
                "overall_uncertain_rate": round(float((arr == -1).mean()), 4),
            })
    return rows


def main() -> None:
    cand_dir = os.path.join(PROJECT_ROOT, "ml", "models_v3_candidate")
    url_model = joblib.load(os.path.join(cand_dir, "url_model.joblib"))
    vis_model = joblib.load(os.path.join(cand_dir, "visual_model.joblib"))
    mm_model = joblib.load(os.path.join(cand_dir, "multimodal_model.joblib"))

    url_val_df = pd.read_csv(os.path.join(PROJECT_ROOT, "datasets", "v3", "url_v3_val.csv"))
    mm_val_df = pd.read_csv(os.path.join(PROJECT_ROOT, "datasets", "v3", "multimodal_v3_val.csv"))

    X_url_val = url_val_df[URL_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_url_val = url_val_df["label"].to_numpy(dtype=int)
    p_url_val = url_model.predict_proba(X_url_val)

    url_sweep = evaluate_url_only_thresholds(p_url_val, y_url_val)

    X_mm_u = mm_val_df[URL_FEATURE_NAMES].to_numpy(dtype=np.float64)
    X_mm_v = mm_val_df[VISUAL_FEATURE_NAMES].to_numpy(dtype=np.float64)
    X_mm_f = mm_val_df[FUSED_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_mm_val = mm_val_df["label"].to_numpy(dtype=int)

    p_mm_url = url_model.predict_proba(X_mm_u)
    p_mm_vis = vis_model.predict_proba(X_mm_v)
    p_mm_multi = mm_model.predict_proba(X_mm_f)

    # Check baseline standalone URL vs Multimodal on mm_val (N=91)
    baseline_url_mmval = {
        "n": int(len(y_mm_val)),
        "url_only_acc": round(float((np.argmax(p_mm_url, axis=1) == y_mm_val).mean()), 4),
        "url_only_fpr_legit": round(float(((y_mm_val == 0) & (np.argmax(p_mm_url, axis=1) != 0)).sum() / (y_mm_val == 0).sum()), 4),
        "url_only_phish_recall": round(float(((y_mm_val == 1) & (np.argmax(p_mm_url, axis=1) != 0)).sum() / (y_mm_val == 1).sum()), 4),
        "mm_only_acc": round(float((np.argmax(p_mm_multi, axis=1) == y_mm_val).mean()), 4),
        "mm_only_fpr_legit": round(float(((y_mm_val == 0) & (np.argmax(p_mm_multi, axis=1) == 1)).sum() / (y_mm_val == 0).sum()), 4),
        "mm_only_phish_recall": round(float(((y_mm_val == 1) & (np.argmax(p_mm_multi, axis=1) == 1)).sum() / (y_mm_val == 1).sum()), 4),
    }

    mm_sweeps = {}
    for t_leg, t_phi in [(0.60, 0.70), (0.65, 0.70), (0.65, 0.75), (0.70, 0.75)]:
        key = f"leg_{t_leg:.2f}_phi_{t_phi:.2f}"
        mm_sweeps[key] = evaluate_multimodal_url_first(
            p_mm_url, p_mm_vis, p_mm_multi, y_mm_val,
            t_leg_clear=t_leg, t_phish_high=t_phi,
        )

    out = {
        "url_v3_val_n": int(len(y_url_val)),
        "multimodal_v3_val_n": int(len(y_mm_val)),
        "baseline_on_mm_val": baseline_url_mmval,
        "url_val_threshold_sweep": url_sweep,
        "mm_val_threshold_sweep": mm_sweeps,
    }

    out_path = os.path.join(PROJECT_ROOT, "ml", "evaluation", "v3_validation_calibration.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved validation calibration to {out_path}")
    print("Baseline on mm_val:", json.dumps(baseline_url_mmval, indent=2))
    print("\nSelected URL val sweep highlights:")
    for r in url_sweep:
        if r["t_leg_clear"] in (0.60, 0.65, 0.70) and r["t_phish_high"] in (0.70, 0.75, 0.80):
            print(r)
    print("\nMultimodal val sweep (leg_0.65_phi_0.75):")
    for r in mm_sweeps["leg_0.65_phi_0.75"]:
        print(r)


if __name__ == "__main__":
    main()

