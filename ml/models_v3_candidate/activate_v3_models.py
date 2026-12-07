"""
Activate PhishGuard v3 candidate bundle into ml/models/ with SHA-256 verification.
Legacy v1 artifacts are preserved in ml/models_legacy_v1_backup/ for one-command rollback.

Usage:
    python ml/models_v3_candidate/activate_v3_models.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

CANDIDATE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CANDIDATE_DIR, "..", ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "ml", "models")
LEGACY_MANIFEST = os.path.join(PROJECT_ROOT, "ml", "models_legacy_v1_backup", "legacy_sha256_manifest.json")

BUNDLE_FILES = [
    "url_model.joblib",
    "visual_model.joblib",
    "multimodal_model.joblib",
    "class_mapping.json",
    "visual_class_mapping.json",
    "multimodal_class_mapping.json",
    "feature_names.json",
    "visual_feature_names.json",
    "multimodal_feature_names.json",
    "url_model_metadata.json",
    "visual_model_metadata.json",
    "multimodal_model_metadata.json",
    "url_model_eval.json",
    "visual_model_eval.json",
    "multimodal_model_eval.json",
    "decision_policy_config.json",
]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def activate() -> None:
    if not os.path.isfile(LEGACY_MANIFEST):
        raise FileNotFoundError(
            f"Refusing activation without preserved legacy backup manifest: {LEGACY_MANIFEST}"
        )

    for fname in BUNDLE_FILES:
        src = os.path.join(CANDIDATE_DIR, fname)
        dst = os.path.join(MODELS_DIR, fname)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing v3 bundle file: {src}")
        shutil.copy2(src, dst)
        if _sha256(src) != _sha256(dst):
            raise RuntimeError(f"SHA-256 verification failed after copying {fname}")

    print("Successfully activated PhishGuard v3 bundle into ml/models/ with SHA-256 verification.")


if __name__ == "__main__":
    try:
        activate()
    except Exception as exc:
        print(f"Activation failed: {exc}", file=sys.stderr)
        sys.exit(1)

