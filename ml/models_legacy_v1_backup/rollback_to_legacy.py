"""
Restore PhishGuard legacy v1 production model artifacts into ml/models/ and verify SHA-256 hashes.

Usage:
    python ml/models_legacy_v1_backup/rollback_to_legacy.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

BACKUP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BACKUP_DIR, "..", ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "ml", "models")
EVAL_DIR = os.path.join(PROJECT_ROOT, "ml", "evaluation")
MANIFEST_PATH = os.path.join(BACKUP_DIR, "legacy_sha256_manifest.json")

MODEL_FILES = [
    "url_model.joblib",
    "visual_model.joblib",
    "multimodal_model.joblib",
    "class_mapping.json",
    "visual_class_mapping.json",
    "multimodal_class_mapping.json",
    "feature_names.json",
    "visual_feature_names.json",
    "multimodal_feature_names.json",
]

EVAL_FILES = [
    "url_model_eval.json",
    "visual_model_eval.json",
    "multimodal_model_eval.json",
]

V3_EXTRA_MODEL_METADATA = [
    "url_model_metadata.json",
    "visual_model_metadata.json",
    "multimodal_model_metadata.json",
    "decision_policy_config.json",
]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rollback() -> None:
    if not os.path.isfile(MANIFEST_PATH):
        raise FileNotFoundError(f"Missing legacy manifest: {MANIFEST_PATH}")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Remove v3-only sidecar metadata so ModelManager resolves legacy v1 feature_version
    for extra in V3_EXTRA_MODEL_METADATA:
        target = os.path.join(MODELS_DIR, extra)
        if os.path.isfile(target):
            os.remove(target)

    for fname in MODEL_FILES:
        src = os.path.join(BACKUP_DIR, fname)
        dst = os.path.join(MODELS_DIR, fname)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing legacy backup file: {src}")
        shutil.copy2(src, dst)
        actual = _sha256(dst)
        expected = manifest["models"][fname]
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch on restored {fname}: {actual} != {expected}")

    eval_backup_dir = os.path.join(BACKUP_DIR, "evaluation")
    for fname in EVAL_FILES:
        src = os.path.join(eval_backup_dir, fname)
        if os.path.isfile(src):
            dst = os.path.join(EVAL_DIR, fname)
            shutil.copy2(src, dst)
            actual = _sha256(dst)
            expected = manifest["evaluation"][fname]
            if actual != expected:
                raise RuntimeError(f"SHA-256 mismatch on restored eval {fname}: {actual} != {expected}")

    print("Successfully rolled back ml/models/ and ml/evaluation/ to legacy v1 production artifacts.")


if __name__ == "__main__":
    try:
        rollback()
    except Exception as exc:
        print(f"Rollback failed: {exc}", file=sys.stderr)
        sys.exit(1)

