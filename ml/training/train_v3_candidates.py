"""
PhishGuard – Phase 3 Accelerated Candidate Retraining, Uncontaminated Comparison,
TreeSHAP Explainability & Paper Artifact Generation

Trains three candidate Random Forest models on the completed Phase 2C ``v3``
datasets (``datasets/v3/``), saving all artifacts strictly inside
``ml/models_v3_candidate/`` while preserving original production models in
``ml/models/`` untouched.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.services.decision_arbiter import DecisionArbiter
from ml.explainability.explainer import PhishGuardExplainer
from ml.features.feature_fusion import FUSED_FEATURE_NAMES, fuse_features
from ml.features.public_suffix import extract_registered_domain_psl
from ml.features.url_features import (
    FEATURE_NAMES as URL_FEATURE_NAMES,
    URL_FEATURE_VERSION_LEGACY,
    URL_FEATURE_VERSION_V3,
    extract_url_features,
)
from ml.features.visual_features import VISUAL_FEATURE_NAMES
from ml.training.dataset_pipeline import canonical_normalize_url, extract_registered_domain
from ml.training.train_multimodal_model import tune_multimodal_hyperparameters

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phishguard.train_v3_candidates")

V3_DIR = os.path.join(PROJECT_ROOT, "datasets", "v3")
CANDIDATE_DIR = os.path.join(PROJECT_ROOT, "ml", "models_v3_candidate")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "docs", "paper_artifacts")
PROD_DIR = os.path.join(PROJECT_ROOT, "ml", "models")

URL_CLASSES = ["legitimate", "phishing", "malware_distribution"]
URL_CLASS_MAP = {0: "legitimate", 1: "phishing", 2: "malware_distribution"}
URL_LABEL_TO_INT = {v: k for k, v in URL_CLASS_MAP.items()}

BIN_CLASS_MAP = {0: "legitimate", 1: "phishing"}
BIN_LABEL_TO_INT = {"legitimate": 0, "unverified_candidate": 0, "0": 0, "phishing": 1, "1": 1}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _load_csv(path: str) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _extract_matrix(
    rows: list[dict[str, Any]],
    feat_names: list[str],
    label_map: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([[float(r[fn]) for fn in feat_names] for r in rows], dtype=np.float64)
    y = np.array(
        [label_map[str(r.get("threat_category") or r.get("label")).strip().lower()] for r in rows],
        dtype=np.int64,
    )
    return X, y


def _compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    per_class: dict[str, dict[str, float | int]] = {}
    fprs: list[float] = []
    aucs: dict[str, float] = {}
    y_bin = label_binarize(y_true, classes=[0, 1, 2])

    for i, cname in enumerate(URL_CLASSES):
        tp = int(cm[i, i])
        fn = int(np.sum(cm[i, :]) - tp)
        fp = int(np.sum(cm[:, i]) - tp)
        tn = int(np.sum(cm) - tp - fn - fp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fprs.append(fpr)
        auc_c = float(roc_auc_score(y_bin[:, i], y_prob[:, i])) if len(np.unique(y_bin[:, i])) > 1 else 0.0
        aucs[cname] = round(auc_c, 4)
        per_class[cname] = {
            "support": int(np.sum(cm[i, :])),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
            "roc_auc_ovr": round(auc_c, 4),
        }

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc_ovr_macro": round(float(np.mean(list(aucs.values()))), 4),
        "fpr_macro": round(float(np.mean(fprs)), 4),
        "legitimate_as_threat_fpr": round(float((cm[0, 1] + cm[0, 2]) / max(int(np.sum(cm[0, :])), 1)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_pos: np.ndarray,
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    auc = float(roc_auc_score(y_true, y_prob_pos)) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _measure_single_latency(clf: Any, x_row: np.ndarray, runs: int = 50) -> dict[str, float]:
    # First un-warmed call inside already-loaded model, plus steady-state median/p95/mean
    t0 = time.perf_counter()
    _ = clf.predict_proba(x_row)
    first_ms = (time.perf_counter() - t0) * 1000.0

    times_ms: list[float] = []
    for _ in range(runs):
        ts = time.perf_counter()
        _ = clf.predict_proba(x_row)
        times_ms.append((time.perf_counter() - ts) * 1000.0)

    arr = np.array(times_ms)
    return {
        "first_call_ms": round(first_ms, 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _plot_cm(cm: np.ndarray, labels: list[str], title: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.6), dpi=220)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm.astype(float), np.maximum(row_sums, 1))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = norm[i, j] * 100.0
            color = "white" if norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_shap_bar(
    feat_names: list[str],
    mean_abs_by_class: dict[str, np.ndarray],
    title: str,
    out_path: str,
    top_k: int = 15,
) -> list[dict[str, Any]]:
    total = np.sum(np.vstack(list(mean_abs_by_class.values())), axis=0)
    order = np.argsort(total)[::-1][:top_k]
    ordered_feats = [feat_names[i] for i in order][::-1]

    fig, ax = plt.subplots(figsize=(8.0, 5.4), dpi=220)
    y_pos = np.arange(len(ordered_feats))
    left = np.zeros(len(ordered_feats))
    colors = ["#2b7bba", "#d95f02", "#7570b3"]
    for c_idx, (cname, vals) in enumerate(mean_abs_by_class.items()):
        sub_vals = np.array([vals[i] for i in order][::-1])
        ax.barh(y_pos, sub_vals, left=left, label=cname, color=colors[c_idx % len(colors)], alpha=0.9)
        left += sub_vals

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ordered_feats, fontsize=9)
    ax.set_xlabel("Mean |SHAP Value| (probability impact)")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

    top_list: list[dict[str, Any]] = []
    for idx in order:
        entry: dict[str, Any] = {"feature": feat_names[idx], "total_mean_abs_shap": round(float(total[idx]), 5)}
        for cname, vals in mean_abs_by_class.items():
            entry[f"mean_abs_{cname}"] = round(float(vals[idx]), 5)
        top_list.append(entry)
    return top_list


def _compute_mean_abs_shap(clf: Any, X: np.ndarray, class_names: list[str]) -> tuple[dict[str, np.ndarray], Any]:
    explainer = shap.TreeExplainer(clf)
    raw = explainer.shap_values(X)
    if isinstance(raw, list):
        arrs = [np.asarray(a, dtype=np.float64) for a in raw]
    else:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 3:
            arrs = [arr[:, :, c] for c in range(arr.shape[2])]
        else:
            arrs = [-arr, arr]
    out: dict[str, np.ndarray] = {}
    if len(class_names) == 2 and len(arrs) >= 2:
        # For binary models display phishing attribution magnitudes directly
        out[class_names[1]] = np.mean(np.abs(arrs[1]), axis=0)
    else:
        for i, cname in enumerate(class_names):
            if i < len(arrs):
                out[cname] = np.mean(np.abs(arrs[i]), axis=0)
    return out, explainer


def main() -> None:
    os.makedirs(CANDIDATE_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # ── 0. Verify Production SHA-256 Baseline ────────────────────────
    prod_hashes = {
        fn: sha256_file(os.path.join(PROD_DIR, fn))
        for fn in sorted(os.listdir(PROD_DIR))
        if os.path.isfile(os.path.join(PROD_DIR, fn))
    }

    # ── 1. Load Completed Phase 2C Datasets ──────────────────────────
    logger.info("Loading completed Phase 2C v3 datasets...")
    url_train = _load_csv(os.path.join(V3_DIR, "url_v3_train.csv"))
    url_val = _load_csv(os.path.join(V3_DIR, "url_v3_val.csv"))
    url_test = _load_csv(os.path.join(V3_DIR, "url_v3_test.csv"))

    vis_train = _load_csv(os.path.join(V3_DIR, "visual_v3_train.csv"))
    vis_val = _load_csv(os.path.join(V3_DIR, "visual_v3_val.csv"))
    vis_test = _load_csv(os.path.join(V3_DIR, "visual_v3_test.csv"))

    mm_train = _load_csv(os.path.join(V3_DIR, "multimodal_v3_train.csv"))
    mm_val = _load_csv(os.path.join(V3_DIR, "multimodal_v3_val.csv"))
    mm_test = _load_csv(os.path.join(V3_DIR, "multimodal_v3_test.csv"))

    X_url_tr, y_url_tr = _extract_matrix(url_train, URL_FEATURE_NAMES, URL_LABEL_TO_INT)
    X_url_va, y_url_va = _extract_matrix(url_val, URL_FEATURE_NAMES, URL_LABEL_TO_INT)
    X_url_te, y_url_te = _extract_matrix(url_test, URL_FEATURE_NAMES, URL_LABEL_TO_INT)

    X_vis_tr, y_vis_tr = _extract_matrix(vis_train, VISUAL_FEATURE_NAMES, BIN_LABEL_TO_INT)
    X_vis_va, y_vis_va = _extract_matrix(vis_val, VISUAL_FEATURE_NAMES, BIN_LABEL_TO_INT)
    X_vis_te, y_vis_te = _extract_matrix(vis_test, VISUAL_FEATURE_NAMES, BIN_LABEL_TO_INT)

    X_mm_tr, y_mm_tr = _extract_matrix(mm_train, FUSED_FEATURE_NAMES, BIN_LABEL_TO_INT)
    X_mm_va, y_mm_va = _extract_matrix(mm_val, FUSED_FEATURE_NAMES, BIN_LABEL_TO_INT)
    X_mm_te, y_mm_te = _extract_matrix(mm_test, FUSED_FEATURE_NAMES, BIN_LABEL_TO_INT)

    # ── 2. Retrain Candidate URL Model (20 v3 features, 3-class) ─────
    logger.info("Training candidate v3 URL RandomForestClassifier (N=%d)...", len(X_url_tr))
    t0 = time.perf_counter()
    url_clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    url_clf.fit(X_url_tr, y_url_tr)
    url_fit_sec = round(time.perf_counter() - t0, 2)
    # Single-thread inference preserves tree math identically while eliminating loky threadpool overhead
    probs_parallel = url_clf.predict_proba(X_url_va[:200])
    url_clf.n_jobs = 1
    probs_single = url_clf.predict_proba(X_url_va[:200])
    assert np.allclose(probs_parallel, probs_single), "Single-thread predict_proba must match identically!"

    url_val_metrics = _compute_multiclass_metrics(y_url_va, url_clf.predict(X_url_va), url_clf.predict_proba(X_url_va))
    url_test_metrics = _compute_multiclass_metrics(y_url_te, url_clf.predict(X_url_te), url_clf.predict_proba(X_url_te))

    url_model_p = os.path.join(CANDIDATE_DIR, "url_model.joblib")
    joblib.dump(url_clf, url_model_p)
    with open(os.path.join(CANDIDATE_DIR, "feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(URL_FEATURE_NAMES, f, indent=2)
    with open(os.path.join(CANDIDATE_DIR, "class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"class_to_name": {str(k): v for k, v in URL_CLASS_MAP.items()}, "name_to_class": URL_LABEL_TO_INT, "num_classes": 3}, f, indent=2)

    url_meta = {
        "model_role": "url_model_candidate_v3",
        "feature_version": URL_FEATURE_VERSION_V3,
        "feature_count": len(URL_FEATURE_NAMES),
        "n_estimators": 100,
        "random_state": 42,
        "fit_seconds": url_fit_sec,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_dataset_sha256": sha256_file(os.path.join(V3_DIR, "url_v3_train.csv")),
        "model_sha256": sha256_file(url_model_p),
    }
    with open(os.path.join(CANDIDATE_DIR, "url_model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(url_meta, f, indent=2)
    with open(os.path.join(CANDIDATE_DIR, "url_model_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": url_meta, "val_metrics": url_val_metrics, "test_metrics": url_test_metrics}, f, indent=2)

    # ── 3. Retrain Candidate Visual Model (30 features, binary) ──────
    logger.info("Training candidate v3 Visual RandomForestClassifier (N=%d)...", len(X_vis_tr))
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    vis_cv_f1 = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), X_vis_tr, y_vis_tr, cv=cv5, scoring="f1")
    t0 = time.perf_counter()
    vis_clf = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1)
    vis_clf.fit(X_vis_tr, y_vis_tr)
    vis_fit_sec = round(time.perf_counter() - t0, 2)
    vis_clf.n_jobs = 1

    vis_val_metrics = _compute_binary_metrics(y_vis_va, vis_clf.predict(X_vis_va), vis_clf.predict_proba(X_vis_va)[:, 1])
    vis_test_metrics = _compute_binary_metrics(y_vis_te, vis_clf.predict(X_vis_te), vis_clf.predict_proba(X_vis_te)[:, 1])

    vis_model_p = os.path.join(CANDIDATE_DIR, "visual_model.joblib")
    joblib.dump(vis_clf, vis_model_p)
    with open(os.path.join(CANDIDATE_DIR, "visual_feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(VISUAL_FEATURE_NAMES, f, indent=2)
    with open(os.path.join(CANDIDATE_DIR, "visual_class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in BIN_CLASS_MAP.items()}, f, indent=2)
    vis_meta = {
        "model_role": "visual_model_candidate_v3",
        "feature_count": len(VISUAL_FEATURE_NAMES),
        "n_estimators": 100,
        "random_state": 42,
        "fit_seconds": vis_fit_sec,
        "cv5_f1_mean": round(float(vis_cv_f1.mean()), 4),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_dataset_sha256": sha256_file(os.path.join(V3_DIR, "visual_v3_train.csv")),
        "model_sha256": sha256_file(vis_model_p),
    }
    with open(os.path.join(CANDIDATE_DIR, "visual_model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(vis_meta, f, indent=2)
    with open(os.path.join(CANDIDATE_DIR, "visual_model_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": vis_meta, "val_metrics": vis_val_metrics, "test_metrics": vis_test_metrics}, f, indent=2)

    # ── 4. Retrain Candidate Multimodal Model (51 features, binary) ──
    logger.info("Training candidate v3 Multimodal RandomForestClassifier (N=%d)...", len(X_mm_tr))
    best_mm_params, mm_cv_candidates = tune_multimodal_hyperparameters(X_mm_tr, y_mm_tr, random_state=42)
    mm_cv_f1 = cross_val_score(RandomForestClassifier(**best_mm_params, random_state=42, n_jobs=-1), X_mm_tr, y_mm_tr, cv=cv5, scoring="f1")
    t0 = time.perf_counter()
    mm_clf = RandomForestClassifier(**best_mm_params, random_state=42, n_jobs=-1)
    mm_clf.fit(X_mm_tr, y_mm_tr)
    mm_fit_sec = round(time.perf_counter() - t0, 2)
    mm_clf.n_jobs = 1

    mm_val_metrics = _compute_binary_metrics(y_mm_va, mm_clf.predict(X_mm_va), mm_clf.predict_proba(X_mm_va)[:, 1])
    mm_test_metrics = _compute_binary_metrics(y_mm_te, mm_clf.predict(X_mm_te), mm_clf.predict_proba(X_mm_te)[:, 1])

    mm_model_p = os.path.join(CANDIDATE_DIR, "multimodal_model.joblib")
    joblib.dump(mm_clf, mm_model_p)
    with open(os.path.join(CANDIDATE_DIR, "multimodal_feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(FUSED_FEATURE_NAMES, f, indent=2)
    with open(os.path.join(CANDIDATE_DIR, "multimodal_class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in BIN_CLASS_MAP.items()}, f, indent=2)
    mm_meta = {
        "model_role": "multimodal_model_candidate_v3",
        "feature_version": URL_FEATURE_VERSION_V3,
        "feature_count": len(FUSED_FEATURE_NAMES),
        "best_hyperparameters": best_mm_params,
        "random_state": 42,
        "fit_seconds": mm_fit_sec,
        "cv5_f1_mean": round(float(mm_cv_f1.mean()), 4),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_dataset_sha256": sha256_file(os.path.join(V3_DIR, "multimodal_v3_train.csv")),
        "model_sha256": sha256_file(mm_model_p),
    }
    with open(os.path.join(CANDIDATE_DIR, "multimodal_model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(mm_meta, f, indent=2)
    with open(os.path.join(CANDIDATE_DIR, "multimodal_model_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": mm_meta, "cv_tuning": mm_cv_candidates, "val_metrics": mm_val_metrics, "test_metrics": mm_test_metrics}, f, indent=2)

    # ── 5. Load Legacy Production v1 Models (Read-Only) ─────────────
    logger.info("Loading legacy v1 production models for fair side-by-side comparison...")
    v1_url_clf = joblib.load(os.path.join(PROD_DIR, "url_model.joblib"))
    v1_vis_clf = joblib.load(os.path.join(PROD_DIR, "visual_model.joblib"))
    v1_mm_clf = joblib.load(os.path.join(PROD_DIR, "multimodal_model.joblib"))

    # ── 6. Fair Uncontaminated Comparisons ───────────────────────────
    # 6a. Identify domains trained on in v1 and v3
    v1_url_test_rows = _load_csv(os.path.join(PROJECT_ROOT, "datasets", "processed", "url_test.csv"))
    v1_url_test_doms = {r.get("registered_domain") or extract_registered_domain(r.get("url", "")) for r in v1_url_test_rows}
    v1_all_proc_rows = _load_csv(os.path.join(PROJECT_ROOT, "datasets", "processed", "processed_urls.csv"))
    v1_all_doms = {r.get("registered_domain") or extract_registered_domain(r.get("url", "")) for r in v1_all_proc_rows}
    v1_url_train_doms = v1_all_doms - v1_url_test_doms

    v3_url_train_val_doms = {r["registered_domain"] for r in url_train + url_val}

    # Common cohort 1: Independent Eval Cohort (excluding any domain seen in v1 train or v3 train/val)
    indep_rows = _load_csv(os.path.join(V3_DIR, "independent_eval_cohort.csv"))
    indep_disjoint = [r for r in indep_rows if r["cohort_role"] == "independent_disjoint_eval"]
    indep_unseen_both = [
        r for r in indep_disjoint
        if r["registered_domain"] not in v1_url_train_doms and r["registered_domain"] not in v3_url_train_val_doms
    ]

    def _eval_url_cohort(rows: list[dict[str, str]]) -> dict[str, Any]:
        y_true = np.array([URL_LABEL_TO_INT[r["threat_category"]] for r in rows], dtype=np.int64)
        X_v1 = np.array(
            [[extract_url_features(r["url"], feature_version=URL_FEATURE_VERSION_LEGACY)[fn] for fn in URL_FEATURE_NAMES] for r in rows],
            dtype=np.float64,
        )
        X_v3 = np.array(
            [[extract_url_features(r["url"], feature_version=URL_FEATURE_VERSION_V3)[fn] for fn in URL_FEATURE_NAMES] for r in rows],
            dtype=np.float64,
        )
        return {
            "n_samples": len(rows),
            "class_counts": dict(Counter(r["threat_category"] for r in rows)),
            "v1_legacy": _compute_multiclass_metrics(y_true, v1_url_clf.predict(X_v1), v1_url_clf.predict_proba(X_v1)),
            "v3_candidate": _compute_multiclass_metrics(y_true, url_clf.predict(X_v3), url_clf.predict_proba(X_v3)),
        }

    comp_indep_both = _eval_url_cohort(indep_unseen_both)
    comp_indep_all130 = _eval_url_cohort(indep_disjoint)

    # Common cohort 2: v3 URL test unseen by v1 train
    v3_test_unseen_v1 = [r for r in url_test if r["registered_domain"] not in v1_url_train_doms]
    comp_v3_test_unseen_v1 = _eval_url_cohort(v3_test_unseen_v1)

    # Common cohort 3: Multimodal test unseen by BOTH v1 mm_train and v3 mm_train/val
    v1_mm_train_rows = _load_csv(os.path.join(PROJECT_ROOT, "datasets", "processed", "multimodal_train.csv"))
    v1_mm_train_doms = {r["registered_domain"] for r in v1_mm_train_rows}
    mm_test_unseen_both = [r for r in mm_test if r["registered_domain"] not in v1_mm_train_doms]

    def _eval_mm_cohort(rows: list[dict[str, str]]) -> dict[str, Any]:
        y_true = np.array([BIN_LABEL_TO_INT[r["threat_category"].strip().lower()] for r in rows], dtype=np.int64)
        X_vis = np.array([[float(r[fn]) for fn in VISUAL_FEATURE_NAMES] for r in rows], dtype=np.float64)
        X_mm_v1 = []
        X_mm_v3 = []
        for r in rows:
            v_dict = {fn: float(r[fn]) for fn in VISUAL_FEATURE_NAMES}
            u1 = extract_url_features(r["url"], feature_version=URL_FEATURE_VERSION_LEGACY)
            u3 = extract_url_features(r["url"], feature_version=URL_FEATURE_VERSION_V3)
            f1 = fuse_features(u1, v_dict)
            f3 = fuse_features(u3, v_dict)
            X_mm_v1.append([float(f1[fn]) for fn in FUSED_FEATURE_NAMES])
            X_mm_v3.append([float(f3[fn]) for fn in FUSED_FEATURE_NAMES])
        X_mm_v1_arr = np.array(X_mm_v1, dtype=np.float64)
        X_mm_v3_arr = np.array(X_mm_v3, dtype=np.float64)
        return {
            "n_samples": len(rows),
            "class_counts": dict(Counter(r["threat_category"] for r in rows)),
            "visual_v1_legacy": _compute_binary_metrics(y_true, v1_vis_clf.predict(X_vis), v1_vis_clf.predict_proba(X_vis)[:, 1]),
            "visual_v3_candidate": _compute_binary_metrics(y_true, vis_clf.predict(X_vis), vis_clf.predict_proba(X_vis)[:, 1]),
            "multimodal_v1_legacy": _compute_binary_metrics(y_true, v1_mm_clf.predict(X_mm_v1_arr), v1_mm_clf.predict_proba(X_mm_v1_arr)[:, 1]),
            "multimodal_v3_candidate": _compute_binary_metrics(y_true, mm_clf.predict(X_mm_v3_arr), mm_clf.predict_proba(X_mm_v3_arr)[:, 1]),
        }

    comp_mm_unseen_both = _eval_mm_cohort(mm_test_unseen_both)

    # ── 7. Evaluate 6 Targeted Holdouts Safely (Zero Malicious Visits) ──
    # Check if local DB has previously captured visual_features for any holdout (strictly offline DB read)
    stored_vis_by_dom: dict[str, dict[str, Any]] = {}
    for db_cand in (
        os.path.join(PROJECT_ROOT, "data", "phishguard.db"),
        os.path.join(PROJECT_ROOT, "phishguard.db"),
        os.path.join(PROJECT_ROOT, "backend", "phishguard.db"),
    ):
        if os.path.isfile(db_cand):
            conn = sqlite3.connect(db_cand)
            try:
                rows_db = conn.execute(
                    "SELECT id, url, visual_features FROM analyses WHERE visual_features IS NOT NULL ORDER BY id DESC"
                ).fetchall()
                for rid, rurl, rvjson in rows_db:
                    d = extract_registered_domain_psl(str(rurl))
                    if d in {"google.com", "claude.ai", "github.com", "wikipedia.org", "microsoft.com", "tbcpl.lol"} and d not in stored_vis_by_dom:
                        try:
                            vf = json.loads(rvjson) if isinstance(rvjson, str) else rvjson
                            if isinstance(vf, dict) and all(fn in vf for fn in VISUAL_FEATURE_NAMES):
                                stored_vis_by_dom[d] = {"db_id": rid, "url": rurl, "visual_features": vf}
                        except Exception:
                            pass
            finally:
                conn.close()

    arbiter = DecisionArbiter()
    v1_url_expl = PhishGuardExplainer(model=v1_url_clf, class_mapping=URL_CLASS_MAP)
    v3_url_expl = PhishGuardExplainer(model=url_clf, class_mapping=URL_CLASS_MAP)

    holdout_cases = [
        ("https://www.google.com/", "legitimate"),
        ("https://claude.ai/", "legitimate"),
        ("https://github.com/", "legitimate"),
        ("https://www.wikipedia.org/", "legitimate"),
        ("https://www.microsoft.com/", "legitimate"),
        ("https://tbcpl.lol/", "phishing"),
    ]
    holdout_results: list[dict[str, Any]] = []
    for hu, expected_cat in holdout_cases:
        norm_u = canonical_normalize_url(hu) or hu
        dom = extract_registered_domain_psl(norm_u)
        f_v1 = extract_url_features(norm_u, feature_version=URL_FEATURE_VERSION_LEGACY)
        f_v3 = extract_url_features(norm_u, feature_version=URL_FEATURE_VERSION_V3)

        stored = stored_vis_by_dom.get(dom)
        vis_feats_arg = stored["visual_features"] if stored else None

        arb_v1_url_only = arbiter.arbitrate(norm_u, f_v1, v1_url_clf, URL_CLASS_MAP)
        arb_v3_url_only = arbiter.arbitrate(norm_u, f_v3, url_clf, URL_CLASS_MAP)

        arb_v1_mm = arbiter.arbitrate(
            norm_u, f_v1, v1_url_clf, URL_CLASS_MAP, v1_vis_clf, BIN_CLASS_MAP, v1_mm_clf, BIN_CLASS_MAP,
            pre_extracted_visual_features=vis_feats_arg,
        ) if vis_feats_arg else None
        arb_v3_mm = arbiter.arbitrate(
            norm_u, f_v3, url_clf, URL_CLASS_MAP, vis_clf, BIN_CLASS_MAP, mm_clf, BIN_CLASS_MAP,
            pre_extracted_visual_features=vis_feats_arg,
        ) if vis_feats_arg else None

        expl_v1 = v1_url_expl.explain(f_v1, prediction=arb_v1_url_only.prediction, target_class=arb_v1_url_only.prediction)
        expl_v3 = v3_url_expl.explain(f_v3, prediction=arb_v3_url_only.prediction, target_class=arb_v3_url_only.prediction)

        holdout_results.append({
            "url": hu,
            "expected": expected_cat,
            "has_stored_db_visual": bool(stored),
            "stored_db_id": stored["db_id"] if stored else None,
            "v1_url_only": {
                "threat_category": arb_v1_url_only.threat_category,
                "risk_score": arb_v1_url_only.risk_score,
                "probabilities": arb_v1_url_only.class_probabilities,
                "top_shap": expl_v1.get("top_features", [])[:5],
            },
            "v3_url_only": {
                "threat_category": arb_v3_url_only.threat_category,
                "risk_score": arb_v3_url_only.risk_score,
                "probabilities": arb_v3_url_only.class_probabilities,
                "top_shap": expl_v3.get("top_features", [])[:5],
            },
            "v1_multimodal_stored": {
                "threat_category": arb_v1_mm.threat_category,
                "routing": arb_v1_mm.model_routing,
                "risk_score": arb_v1_mm.risk_score,
                "visual_probs": (arb_v1_mm.visual_model_result or {}).get("probabilities"),
                "multimodal_probs": (arb_v1_mm.multimodal_model_result or {}).get("probabilities"),
            } if arb_v1_mm else None,
            "v3_multimodal_stored": {
                "threat_category": arb_v3_mm.threat_category,
                "routing": arb_v3_mm.model_routing,
                "risk_score": arb_v3_mm.risk_score,
                "visual_probs": (arb_v3_mm.visual_model_result or {}).get("probabilities"),
                "multimodal_probs": (arb_v3_mm.multimodal_model_result or {}).get("probabilities"),
            } if arb_v3_mm else None,
        })

    # ── 8. Latency Comparison (v1 vs v3, cold + steady-state 50 runs) ──
    logger.info("Measuring v1 vs v3 single-sample inference latencies...")
    lat_url_v1 = _measure_single_latency(v1_url_clf, X_url_te[:1], runs=50)
    lat_url_v3 = _measure_single_latency(url_clf, X_url_te[:1], runs=50)
    lat_vis_v1 = _measure_single_latency(v1_vis_clf, X_vis_te[:1], runs=50)
    lat_vis_v3 = _measure_single_latency(vis_clf, X_vis_te[:1], runs=50)
    lat_mm_v1 = _measure_single_latency(v1_mm_clf, X_mm_te[:1], runs=50)
    lat_mm_v3 = _measure_single_latency(mm_clf, X_mm_te[:1], runs=50)

    latency_table = [
        {"model": "URL (20 feats)", "version": "v1_legacy", **lat_url_v1},
        {"model": "URL (20 feats)", "version": "v3_candidate", **lat_url_v3},
        {"model": "Visual (30 feats)", "version": "v1_legacy", **lat_vis_v1},
        {"model": "Visual (30 feats)", "version": "v3_candidate", **lat_vis_v3},
        {"model": "Multimodal (51 feats)", "version": "v1_legacy", **lat_mm_v1},
        {"model": "Multimodal (51 feats)", "version": "v3_candidate", **lat_mm_v3},
    ]

    # ── 9. TreeSHAP Global & Individual Explanations for ALL 3 Models ──
    logger.info("Computing TreeSHAP importances & plots for URL, Visual, Multimodal v3...")
    # Stratified 150-row sample from url_v3_test for fast exact TreeSHAP plot
    rng = np.random.default_rng(42)
    url_shap_idx: list[int] = []
    for c_id in (0, 1, 2):
        c_idxs = np.where(y_url_te == c_id)[0]
        take = min(50, len(c_idxs))
        url_shap_idx.extend(rng.choice(c_idxs, size=take, replace=False).tolist())
    X_url_shap = X_url_te[url_shap_idx]

    shap_url_abs, _ = _compute_mean_abs_shap(url_clf, X_url_shap, URL_CLASSES)
    shap_vis_abs, vis_shap_expl = _compute_mean_abs_shap(vis_clf, X_vis_te, ["legitimate", "phishing"])
    shap_mm_abs, mm_shap_expl = _compute_mean_abs_shap(mm_clf, X_mm_te, ["legitimate", "phishing"])

    top_shap_url = _plot_shap_bar(URL_FEATURE_NAMES, shap_url_abs, "URL v3 Model — Top 15 Features by Mean |SHAP Value|", os.path.join(ARTIFACTS_DIR, "shap_url_v3.png"))
    top_shap_vis = _plot_shap_bar(VISUAL_FEATURE_NAMES, shap_vis_abs, "Visual v3 Model — Top 15 Features by Mean |SHAP Value|", os.path.join(ARTIFACTS_DIR, "shap_visual_v3.png"))
    top_shap_mm = _plot_shap_bar(FUSED_FEATURE_NAMES, shap_mm_abs, "Multimodal v3 Model — Top 15 Features by Mean |SHAP Value|", os.path.join(ARTIFACTS_DIR, "shap_multimodal_v3.png"))

    # Individual local explanations across all three models
    def _single_local_shap(explainer_obj: Any, x1: np.ndarray, names: list[str], target_idx: int) -> list[dict[str, Any]]:
        sv = explainer_obj.shap_values(x1)
        if isinstance(sv, list):
            vec = np.asarray(sv[target_idx])[0]
        else:
            arr = np.asarray(sv)
            vec = arr[0, :, target_idx] if arr.ndim == 3 else arr[0]
        order = np.argsort(np.abs(vec))[::-1][:6]
        return [
            {"feature": names[i], "value": round(float(x1[0, i]), 4), "shap_contribution": round(float(vec[i]), 5)}
            for i in order
        ]

    # Pick representative test examples for URL, Visual, and Multimodal + holdouts
    indiv_explanations: dict[str, Any] = {"holdout_url_v3": [], "test_url_v3": [], "test_visual_v3": [], "test_multimodal_v3": []}
    for hr in holdout_results:
        indiv_explanations["holdout_url_v3"].append({
            "url": hr["url"],
            "predicted": hr["v3_url_only"]["threat_category"],
            "probabilities": hr["v3_url_only"]["probabilities"],
            "top_shap": hr["v3_url_only"]["top_shap"],
        })
    for c_id, cname in URL_CLASS_MAP.items():
        pos = int(np.where(y_url_te == c_id)[0][0])
        pred_c = int(url_clf.predict(X_url_te[pos : pos + 1])[0])
        pr_c = url_clf.predict_proba(X_url_te[pos : pos + 1])[0]
        ex_u = v3_url_expl.explain(url_test[pos]["url"], prediction=pred_c, target_class=pred_c)
        indiv_explanations["test_url_v3"].append({
            "url": url_test[pos]["url"],
            "true_label": cname,
            "predicted": URL_CLASS_MAP[pred_c],
            "probabilities": {URL_CLASS_MAP[k]: round(float(pr_c[k]), 4) for k in range(3)},
            "top_shap": ex_u.get("top_features", [])[:5],
        })
    for c_id, cname in BIN_CLASS_MAP.items():
        pos_v = int(np.where(y_vis_te == c_id)[0][0])
        pv_c = int(vis_clf.predict(X_vis_te[pos_v : pos_v + 1])[0])
        pr_v = vis_clf.predict_proba(X_vis_te[pos_v : pos_v + 1])[0]
        indiv_explanations["test_visual_v3"].append({
            "url": vis_test[pos_v]["url"],
            "true_label": cname,
            "predicted": BIN_CLASS_MAP[pv_c],
            "p_phishing": round(float(pr_v[1]), 4),
            "top_shap": _single_local_shap(vis_shap_expl, X_vis_te[pos_v : pos_v + 1], VISUAL_FEATURE_NAMES, pv_c),
        })
        pos_m = int(np.where(y_mm_te == c_id)[0][0])
        pm_c = int(mm_clf.predict(X_mm_te[pos_m : pos_m + 1])[0])
        pr_m = mm_clf.predict_proba(X_mm_te[pos_m : pos_m + 1])[0]
        indiv_explanations["test_multimodal_v3"].append({
            "url": mm_test[pos_m]["url"],
            "true_label": cname,
            "predicted": BIN_CLASS_MAP[pm_c],
            "p_phishing": round(float(pr_m[1]), 4),
            "top_shap": _single_local_shap(mm_shap_expl, X_mm_te[pos_m : pos_m + 1], FUSED_FEATURE_NAMES, pm_c),
        })

    with open(os.path.join(ARTIFACTS_DIR, "shap_individual_explanations.json"), "w", encoding="utf-8") as f:
        json.dump(indiv_explanations, f, indent=2)

    # ── 10. Generate Confusion Matrices, ROC Curves & Latency Plots ──
    _plot_cm(np.array(url_test_metrics["confusion_matrix"]), URL_CLASSES, "URL v3 Model — Test Confusion Matrix (N=12,224)", os.path.join(ARTIFACTS_DIR, "cm_url_v3.png"))
    _plot_cm(np.array(vis_test_metrics["confusion_matrix"]), ["legitimate", "phishing"], "Visual v3 Model — Test Confusion Matrix (N=90)", os.path.join(ARTIFACTS_DIR, "cm_visual_v3.png"))
    _plot_cm(np.array(mm_test_metrics["confusion_matrix"]), ["legitimate", "phishing"], "Multimodal v3 Model — Test Confusion Matrix (N=90)", os.path.join(ARTIFACTS_DIR, "cm_multimodal_v3.png"))

    # ROC Curves figure (left: URL v3 OvR; right: Visual v3 vs Multimodal v3)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=220)
    y_url_bin = label_binarize(y_url_te, classes=[0, 1, 2])
    y_url_prob = url_clf.predict_proba(X_url_te)
    for idx, cname in enumerate(URL_CLASSES):
        fpr_c, tpr_c, _ = roc_curve(y_url_bin[:, idx], y_url_prob[:, idx])
        axes[0].plot(fpr_c, tpr_c, lw=2, label=f"{cname} (AUC={url_test_metrics['per_class'][cname]['roc_auc_ovr']:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set(title="URL v3 Classifier (One-vs-Rest ROC, N=12,224)", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(alpha=0.25)

    y_vis_prob = vis_clf.predict_proba(X_vis_te)[:, 1]
    y_mm_prob = mm_clf.predict_proba(X_mm_te)[:, 1]
    fv, tv, _ = roc_curve(y_vis_te, y_vis_prob)
    fm, tm, _ = roc_curve(y_mm_te, y_mm_prob)
    axes[1].plot(fv, tv, lw=2, label=f"Visual v3 (AUC={vis_test_metrics['roc_auc']:.4f})")
    axes[1].plot(fm, tm, lw=2, label=f"Multimodal v3 (AUC={mm_test_metrics['roc_auc']:.4f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[1].set(title="Visual vs. Multimodal v3 ROC (Test N=90)", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8.5)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACTS_DIR, "roc_curves_v3.png"), dpi=220)
    plt.close(fig)

    # Latency comparison plot
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=220)
    labels_lat = ["URL (20)", "Visual (30)", "Multimodal (51)"]
    x_lat = np.arange(len(labels_lat))
    w_bar = 0.35
    v1_means = [lat_url_v1["mean_ms"], lat_vis_v1["mean_ms"], lat_mm_v1["mean_ms"]]
    v3_means = [lat_url_v3["mean_ms"], lat_vis_v3["mean_ms"], lat_mm_v3["mean_ms"]]
    ax.bar(x_lat - w_bar / 2, v1_means, w_bar, label="v1 Legacy (n_jobs=-1)", color="#8c96c6")
    ax.bar(x_lat + w_bar / 2, v3_means, w_bar, label="v3 Candidate (n_jobs=1)", color="#2ca25f")
    ax.axhline(150.0, color="#de2d26", linestyle="--", lw=1.2, label="150ms SLO Threshold")
    ax.set_xticks(x_lat)
    ax.set_xticklabels(labels_lat)
    ax.set_ylabel("Mean Inference Latency (ms / single sample)")
    ax.set_title("Single-Sample Random Forest Inference Latency (v1 vs. v3 Candidate)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACTS_DIR, "latency_comparison.png"), dpi=220)
    plt.close(fig)

    # Write Paper Tables (CSV + Markdown)
    with open(os.path.join(ARTIFACTS_DIR, "latency_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(latency_table[0].keys()))
        w.writeheader()
        w.writerows(latency_table)

    qg = json.load(open(os.path.join(V3_DIR, "quality_gate_report.json"), "r", encoding="utf-8"))
    ds_rows = [
        {"Dataset": "URL v3", "Train": len(url_train), "Val": len(url_val), "Test": len(url_test), "Total": len(url_train) + len(url_val) + len(url_test), "Classes": str(qg["url_dataset_summary"]["class_counts"])},
        {"Dataset": "Visual v3", "Train": len(vis_train), "Val": len(vis_val), "Test": len(vis_test), "Total": len(vis_train) + len(vis_val) + len(vis_test), "Classes": str(qg["multimodal_dataset_summary"]["class_counts"])},
        {"Dataset": "Multimodal v3", "Train": len(mm_train), "Val": len(mm_val), "Test": len(mm_test), "Total": len(mm_train) + len(mm_val) + len(mm_test), "Classes": str(qg["multimodal_dataset_summary"]["class_counts"])},
        {"Dataset": "Independent Eval Cohort", "Train": 0, "Val": 0, "Test": len(indep_rows), "Total": len(indep_rows), "Classes": str(qg["independent_eval_cohort"]["class_counts"])},
    ]
    with open(os.path.join(ARTIFACTS_DIR, "dataset_composition_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ds_rows[0].keys()))
        w.writeheader()
        w.writerows(ds_rows)

    perf_rows = [
        {
            "Model": "URL v3 Candidate (Test)",
            "N": url_test_metrics["n_samples"],
            "Accuracy": url_test_metrics["accuracy"],
            "Precision_Macro": url_test_metrics["precision_macro"],
            "Recall_Macro": url_test_metrics["recall_macro"],
            "F1_Macro": url_test_metrics["f1_macro"],
            "FPR_Legit_or_Pos": url_test_metrics["legitimate_as_threat_fpr"],
            "ROC_AUC": url_test_metrics["roc_auc_ovr_macro"],
            "Mean_Latency_ms": lat_url_v3["mean_ms"],
        },
        {
            "Model": "Visual v3 Candidate (Test)",
            "N": vis_test_metrics["n_samples"],
            "Accuracy": vis_test_metrics["accuracy"],
            "Precision_Macro": vis_test_metrics["precision"],
            "Recall_Macro": vis_test_metrics["recall"],
            "F1_Macro": vis_test_metrics["f1_score"],
            "FPR_Legit_or_Pos": vis_test_metrics["fpr"],
            "ROC_AUC": vis_test_metrics["roc_auc"],
            "Mean_Latency_ms": lat_vis_v3["mean_ms"],
        },
        {
            "Model": "Multimodal v3 Candidate (Test)",
            "N": mm_test_metrics["n_samples"],
            "Accuracy": mm_test_metrics["accuracy"],
            "Precision_Macro": mm_test_metrics["precision"],
            "Recall_Macro": mm_test_metrics["recall"],
            "F1_Macro": mm_test_metrics["f1_score"],
            "FPR_Legit_or_Pos": mm_test_metrics["fpr"],
            "ROC_AUC": mm_test_metrics["roc_auc"],
            "Mean_Latency_ms": lat_mm_v3["mean_ms"],
        },
        {
            "Model": "Common Uncontaminated URL (v1 Legacy)",
            "N": comp_indep_both["n_samples"],
            "Accuracy": comp_indep_both["v1_legacy"]["accuracy"],
            "Precision_Macro": comp_indep_both["v1_legacy"]["precision_macro"],
            "Recall_Macro": comp_indep_both["v1_legacy"]["recall_macro"],
            "F1_Macro": comp_indep_both["v1_legacy"]["f1_macro"],
            "FPR_Legit_or_Pos": comp_indep_both["v1_legacy"]["legitimate_as_threat_fpr"],
            "ROC_AUC": comp_indep_both["v1_legacy"]["roc_auc_ovr_macro"],
            "Mean_Latency_ms": lat_url_v1["mean_ms"],
        },
        {
            "Model": "Common Uncontaminated URL (v3 Candidate)",
            "N": comp_indep_both["n_samples"],
            "Accuracy": comp_indep_both["v3_candidate"]["accuracy"],
            "Precision_Macro": comp_indep_both["v3_candidate"]["precision_macro"],
            "Recall_Macro": comp_indep_both["v3_candidate"]["recall_macro"],
            "F1_Macro": comp_indep_both["v3_candidate"]["f1_macro"],
            "FPR_Legit_or_Pos": comp_indep_both["v3_candidate"]["legitimate_as_threat_fpr"],
            "ROC_AUC": comp_indep_both["v3_candidate"]["roc_auc_ovr_macro"],
            "Mean_Latency_ms": lat_url_v3["mean_ms"],
        },
        {
            "Model": "Common Uncontaminated Multimodal (v1 Legacy)",
            "N": comp_mm_unseen_both["n_samples"],
            "Accuracy": comp_mm_unseen_both["multimodal_v1_legacy"]["accuracy"],
            "Precision_Macro": comp_mm_unseen_both["multimodal_v1_legacy"]["precision"],
            "Recall_Macro": comp_mm_unseen_both["multimodal_v1_legacy"]["recall"],
            "F1_Macro": comp_mm_unseen_both["multimodal_v1_legacy"]["f1_score"],
            "FPR_Legit_or_Pos": comp_mm_unseen_both["multimodal_v1_legacy"]["fpr"],
            "ROC_AUC": comp_mm_unseen_both["multimodal_v1_legacy"]["roc_auc"],
            "Mean_Latency_ms": lat_mm_v1["mean_ms"],
        },
        {
            "Model": "Common Uncontaminated Multimodal (v3 Candidate)",
            "N": comp_mm_unseen_both["n_samples"],
            "Accuracy": comp_mm_unseen_both["multimodal_v3_candidate"]["accuracy"],
            "Precision_Macro": comp_mm_unseen_both["multimodal_v3_candidate"]["precision"],
            "Recall_Macro": comp_mm_unseen_both["multimodal_v3_candidate"]["recall"],
            "F1_Macro": comp_mm_unseen_both["multimodal_v3_candidate"]["f1_score"],
            "FPR_Legit_or_Pos": comp_mm_unseen_both["multimodal_v3_candidate"]["fpr"],
            "ROC_AUC": comp_mm_unseen_both["multimodal_v3_candidate"]["roc_auc"],
            "Mean_Latency_ms": lat_mm_v3["mean_ms"],
        },
    ]
    with open(os.path.join(ARTIFACTS_DIR, "model_performance_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(perf_rows[0].keys()))
        w.writeheader()
        w.writerows(perf_rows)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "production_hashes_preserved": prod_hashes,
        "v3_candidate_models": {
            "url": {"meta": url_meta, "val": url_val_metrics, "test": url_test_metrics},
            "visual": {"meta": vis_meta, "val": vis_val_metrics, "test": vis_test_metrics},
            "multimodal": {"meta": mm_meta, "val": mm_val_metrics, "test": mm_test_metrics},
        },
        "common_uncontaminated_comparisons": {
            "independent_eval_unseen_both": comp_indep_both,
            "independent_eval_all130": comp_indep_all130,
            "v3_url_test_unseen_v1": comp_v3_test_unseen_v1,
            "multimodal_v3_test_unseen_both": comp_mm_unseen_both,
        },
        "holdout_six_evaluation": holdout_results,
        "latency_comparison": latency_table,
        "top_shap_features": {
            "url_v3": top_shap_url,
            "visual_v3": top_shap_vis,
            "multimodal_v3": top_shap_mm,
        },
    }
    with open(os.path.join(ARTIFACTS_DIR, "phase3_evaluation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Phase 3 candidate retraining & evaluation complete! Summary written to docs/paper_artifacts/phase3_evaluation_summary.json")


if __name__ == "__main__":
    main()
