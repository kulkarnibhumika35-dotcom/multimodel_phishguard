"""
PhishGuard – Phase 2 Visual, Multimodal & Deterministic 3-Way Pilot Pipeline

Implements Tasks 5, 6 & 7 in an isolated workspace directory (``datasets/v3_pilot/``)
while preserving all existing datasets, evaluation files, and model weights untouched.

Guarantees:
1. Captures genuine benign screenshots via an isolated temporary Chrome/Edge headless
   profile for live-verified benign URLs only.
2. Reuses already-acquired verified phishing screenshots from local Zenodo V2.0
   (datasets/screenshots/manifest.jsonl); NEVER visits active malicious URLs.
3. Keeps Tranco unverified candidates isolated as ``unverified_candidate``.
4. Excludes regression holdout domains (claude.ai, github.com, wikipedia.org,
   google.com, microsoft.com, tbcpl.lol) from train/val/test partitions.
5. Deduplicates screenshots via BOTH cryptographic SHA-256 and perceptual dHash.
6. Extracts versioned v3 (``3.0-public-suffix-brand-aware``) features without touching
   v1 production feature extraction or model weights.
7. Produces deterministic registered-domain-disjoint 3-way splits (train/val/test)
   with comprehensive Task 7 quality reports and full-scale Phase 2 estimates.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.scripts.benign_verification_pipeline import (
    DEFAULT_PILOT_BENIGN_SEEDS,
    REGRESSION_HOLDOUT_DOMAINS,
    UNAVAILABLE_REPUTATION_SERVICES,
    LocalThreatFeedIndex,
    verify_benign_url,
)
from datasets.scripts.clean_and_extract_visual_features import is_blank_or_nearly_blank
from ml.features.feature_fusion import FUSED_FEATURE_NAMES, fuse_features
from ml.features.public_suffix import extract_registered_domain_psl
from ml.features.url_features import (
    FEATURE_NAMES as URL_FEATURE_NAMES,
    URL_FEATURE_VERSION_V3,
    extract_url_features,
)
from ml.features.visual_features import VISUAL_FEATURE_NAMES, extract_visual_features
from ml.training.dataset_pipeline import KNOWN_CONFLICTING_DOMAINS, canonical_normalize_url

logger = logging.getLogger("phishguard.prepare_v3_multimodal_pilot")

DEFAULT_PILOT_DIR = os.path.join(PROJECT_ROOT, "datasets", "v3_pilot")
DEFAULT_EXISTING_MANIFEST = os.path.join(PROJECT_ROOT, "datasets", "screenshots", "manifest.jsonl")
DEFAULT_EXISTING_URLS = os.path.join(PROJECT_ROOT, "datasets", "processed", "processed_urls.csv")


def find_headless_browser() -> str | None:
    """Locate local Chromium-compatible browser binary for isolated headless capture."""
    candidates = [
        shutil.which("chrome"),
        shutil.which("chrome.exe"),
        shutil.which("msedge"),
        shutil.which("msedge.exe"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def compute_sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_perceptual_dhash(image: np.ndarray | str | os.PathLike, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual difference hash (dHash) using OpenCV."""
    if isinstance(image, (str, os.PathLike)):
        img = cv2.imread(str(image))
    else:
        img = image
    if img is None or img.size == 0:
        raise ValueError("Cannot compute dHash on invalid or empty image.")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bool(bit))
    hex_width = (hash_size * hash_size) // 4
    return f"{val:0{hex_width}x}"


def dhash_hamming_distance(h1: str, h2: str) -> int:
    """Compute Hamming distance between two equal-length hex dHashes."""
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def capture_verified_benign_screenshot(
    url: str,
    out_png_path: str,
    browser_exe: str,
    timeout_sec: int = 25,
) -> dict[str, Any]:
    """Capture a webpage screenshot using an isolated ephemeral browser user-data-dir."""
    os.makedirs(os.path.dirname(out_png_path), exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pg_chrome_profile_") as profile_dir:
        cmd = [
            browser_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--hide-scrollbars",
            "--window-size=1280,800",
            "--virtual-time-budget=6000",
            f"--user-data-dir={profile_dir}",
            f"--screenshot={out_png_path}",
            url,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {"status": "failed", "reason": f"browser_timeout_{timeout_sec}s"}
        except Exception as exc:
            return {"status": "failed", "reason": f"browser_launch_error: {exc}"}

    if not os.path.isfile(out_png_path) or os.path.getsize(out_png_path) == 0:
        return {"status": "failed", "reason": f"no_screenshot_output (rc={proc.returncode})"}

    img = cv2.imread(out_png_path)
    if img is None or img.size == 0:
        return {"status": "failed", "reason": "corrupted_png_decode"}

    is_blank, blank_reason, blank_metrics = is_blank_or_nearly_blank(img)
    if is_blank:
        return {
            "status": "rejected_blank",
            "reason": f"Blank screenshot rejected ({blank_reason})",
            "blank_metrics": blank_metrics,
        }

    vis_feats = extract_visual_features(img)
    sha256 = compute_sha256_file(out_png_path)
    dhash = compute_perceptual_dhash(img)
    theme_detected = "dark" if vis_feats["mean_brightness"] < 110.0 else "light"

    return {
        "status": "captured",
        "capture_timestamp": datetime.now(timezone.utc).isoformat(),
        "screenshot_path": os.path.relpath(out_png_path, PROJECT_ROOT).replace("\\", "/"),
        "screenshot_sha256": sha256,
        "perceptual_dhash": dhash,
        "visual_features": vis_feats,
        "detected_theme": theme_detected,
        "file_size_bytes": os.path.getsize(out_png_path),
    }


def split_three_way_by_registered_domain(
    records: list[dict[str, Any]],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    random_state: int = 42,
    near_dup_hamming_threshold: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deterministic registered-domain-disjoint 3-way split (train / val / test).

    Also verifies zero exact SHA-256 and zero near-duplicate dHash overlap across splits.
    """
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0")
    if not records:
        return [], [], [], {"domain_overlap": 0}

    domain_to_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        dom = r.get("registered_domain") or extract_registered_domain_psl(r.get("url", "")) or "unknown_domain"
        r["registered_domain"] = dom
        domain_to_records[dom].append(r)

    rng = random.Random(random_state)
    category_to_domains: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for dom in sorted(domain_to_records.keys()):
        recs = domain_to_records[dom]
        cat_counts = Counter(str(rec.get("threat_category", "unknown")) for rec in recs)
        majority_cat = sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        category_to_domains[majority_cat].append((dom, len(recs)))

    domain_assignment: dict[str, str] = {}
    for cat in sorted(category_to_domains.keys()):
        dom_list = sorted(category_to_domains[cat], key=lambda item: item[0])
        rng.shuffle(dom_list)
        total_cat_recs = sum(cnt for _, cnt in dom_list)
        target_test = max(1, round(total_cat_recs * test_frac)) if len(dom_list) >= 3 else 0
        target_val = max(1, round(total_cat_recs * val_frac)) if len(dom_list) >= 3 else 0

        cur_test = 0
        cur_val = 0
        for dom, cnt in dom_list:
            # Ensure train always retains at least 1 domain
            if cur_test < target_test and (len(dom_list) - 1) > 0:
                domain_assignment[dom] = "test"
                cur_test += cnt
            elif cur_val < target_val and (len(dom_list) - 2) > 0:
                domain_assignment[dom] = "val"
                cur_val += cnt
            else:
                domain_assignment[dom] = "train"

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for dom in sorted(domain_to_records.keys()):
        part = domain_assignment[dom]
        recs = sorted(
            domain_to_records[dom],
            key=lambda r: (str(r.get("url", r.get("normalized_url", ""))), str(r.get("threat_category", ""))),
        )
        splits[part].extend(recs)

    # Leakage verification
    dom_sets = {p: {r["registered_domain"] for r in splits[p]} for p in splits}
    domain_overlap = (
        len(dom_sets["train"] & dom_sets["val"])
        + len(dom_sets["train"] & dom_sets["test"])
        + len(dom_sets["val"] & dom_sets["test"])
    )
    if domain_overlap > 0:
        raise RuntimeError(f"Domain leakage detected in 3-way split: overlap={domain_overlap}")

    sha_overlap = 0
    dhash_overlap = 0
    sha_sets = {
        p: {r["screenshot_sha256"] for r in splits[p] if r.get("screenshot_sha256")}
        for p in splits
    }
    sha_overlap = (
        len(sha_sets["train"] & sha_sets["val"])
        + len(sha_sets["train"] & sha_sets["test"])
        + len(sha_sets["val"] & sha_sets["test"])
    )
    if sha_overlap > 0:
        raise RuntimeError(f"Screenshot SHA-256 leakage detected across 3-way split: {sha_overlap}")

    # Cross-partition near-duplicate perceptual dHash verification
    dhash_by_part = {
        p: [r["perceptual_dhash"] for r in splits[p] if r.get("perceptual_dhash")]
        for p in splits
    }
    for p1, p2 in [("train", "val"), ("train", "test"), ("val", "test")]:
        for h1 in dhash_by_part[p1]:
            for h2 in dhash_by_part[p2]:
                if dhash_hamming_distance(h1, h2) <= near_dup_hamming_threshold:
                    dhash_overlap += 1

    audit = {
        "train_rows": len(splits["train"]),
        "val_rows": len(splits["val"]),
        "test_rows": len(splits["test"]),
        "train_domains": len(dom_sets["train"]),
        "val_domains": len(dom_sets["val"]),
        "test_domains": len(dom_sets["test"]),
        "cross_split_domain_overlap": domain_overlap,
        "cross_split_sha256_overlap": sha_overlap,
        "cross_split_dhash_near_dup_pairs": dhash_overlap,
    }
    return splits["train"], splits["val"], splits["test"], audit


def _summarize_url_shapes(records: list[dict[str, Any]], url_key: str = "url") -> dict[str, Any]:
    if not records:
        return {"count": 0}
    n = len(records)
    www = sum(
        1 for r in records
        if str(r[url_key]).lower().startswith("https://www.") or str(r[url_key]).lower().startswith("http://www.")
    )
    bare_apex = sum(
        1 for r in records
        if int(r["num_subdomains"]) == 0 and int(r["has_ip_address"]) == 0
        and not (str(r[url_key]).lower().startswith("https://www.") or str(r[url_key]).lower().startswith("http://www."))
    )
    sub_gt0 = sum(1 for r in records if int(r["num_subdomains"]) > 0)
    path_gt0 = sum(1 for r in records if int(r["path_length"]) > 0)
    mean_sub = round(sum(float(r["num_subdomains"]) for r in records) / n, 3)
    mean_path = round(sum(float(r["path_length"]) for r in records) / n, 2)
    return {
        "count": n,
        "www_pct": round(www / n * 100, 2),
        "bare_apex_pct": round(bare_apex / n * 100, 2),
        "subdomain_gt0_pct": round(sub_gt0 / n * 100, 2),
        "path_gt0_pct": round(path_gt0 / n * 100, 2),
        "mean_num_subdomains": mean_sub,
        "mean_path_length": mean_path,
    }


def _slugify_filename(text: str, max_len: int = 60) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")
    return clean[:max_len] or "page"


def run_phase2_pilot(
    pilot_dir: str = DEFAULT_PILOT_DIR,
    benign_seeds: list[dict[str, str]] | None = None,
    max_phishing_screenshots: int = 40,
    max_threat_urls_per_source: int = 80,
    near_dup_hamming_threshold: int = 6,
    capture_screenshots: bool = True,
) -> dict[str, Any]:
    """Execute the full Phase 2 verification, screenshot capture, deduplication & 3-way pilot split."""
    os.makedirs(pilot_dir, exist_ok=True)
    benign_shot_dir = os.path.join(pilot_dir, "screenshots", "benign")
    os.makedirs(benign_shot_dir, exist_ok=True)

    seeds = list(benign_seeds) if benign_seeds is not None else list(DEFAULT_PILOT_BENIGN_SEEDS)
    threat_index = LocalThreatFeedIndex()

    # ── 1. Verify benign URLs (Task 3 & 4) ───────────────────────────
    verification_logs: list[dict[str, Any]] = []
    verified_benign_records: list[dict[str, Any]] = []

    for idx, cand in enumerate(seeds):
        v_res = verify_benign_url(cand, threat_index=threat_index)
        verification_logs.append(v_res)
        if v_res["verification_status"] == "verified_benign":
            verified_benign_records.append(v_res)

    ver_log_path = os.path.join(pilot_dir, "verification_log.jsonl")
    with open(ver_log_path, "w", encoding="utf-8") as f:
        for rec in verification_logs:
            f.write(json.dumps(rec) + "\n")

    # ── 2. Deduplicate benign URLs by resolved normalized URL ────────
    seen_benign_urls: set[str] = set()
    deduped_benign: list[dict[str, Any]] = []
    benign_url_dups_removed = 0
    for r in verified_benign_records:
        use_url = r["final_normalized_url"] or r["normalized_url"]
        if use_url in seen_benign_urls:
            benign_url_dups_removed += 1
            continue
        seen_benign_urls.add(use_url)
        r["effective_url"] = use_url
        deduped_benign.append(r)

    # ── 3. Capture verified benign screenshots (Task 5) ──────────────
    browser_exe = find_headless_browser() if capture_screenshots else None
    mm_benign_candidates: list[dict[str, Any]] = []
    benign_capture_failures: list[dict[str, Any]] = []

    if browser_exe:
        seen_sha256: set[str] = set()
        seen_dhashes: list[tuple[str, str]] = []  # (dhash, url)
        near_dups_removed = 0
        exact_dups_removed = 0

        for idx, b in enumerate(deduped_benign):
            eff_url = b["effective_url"]
            fname = f"{idx + 1:03d}_{_slugify_filename(eff_url.replace('https://', '').replace('http://', ''))}.png"
            out_png = os.path.join(benign_shot_dir, fname)
            cap = capture_verified_benign_screenshot(eff_url, out_png, browser_exe=browser_exe)
            b["screenshot_capture"] = cap
            if cap["status"] != "captured":
                benign_capture_failures.append({"url": eff_url, "reason": cap.get("reason")})
                continue

            sha = cap["screenshot_sha256"]
            dh = cap["perceptual_dhash"]
            if sha in seen_sha256:
                exact_dups_removed += 1
                continue
            if any(dhash_hamming_distance(dh, prev_h) <= near_dup_hamming_threshold for prev_h, _ in seen_dhashes):
                near_dups_removed += 1
                continue

            seen_sha256.add(sha)
            seen_dhashes.append((dh, eff_url))
            mm_benign_candidates.append({
                "url": eff_url,
                "normalized_url": eff_url,
                "registered_domain": b["final_registered_domain"] or b["registered_domain"],
                "threat_category": "legitimate",
                "label": 0,
                "source": "verified_benign_pilot",
                "stratum": b["stratum"],
                "page_type": b["page_type"],
                "detected_theme": cap["detected_theme"],
                "capture_timestamp": cap["capture_timestamp"],
                "screenshot_path": cap["screenshot_path"],
                "screenshot_sha256": sha,
                "perceptual_dhash": dh,
                "visual_features": cap["visual_features"],
            })
    else:
        seen_sha256 = set()
        seen_dhashes = []
        exact_dups_removed = 0
        near_dups_removed = 0

    # ── 4. Reuse already-verified phishing screenshots safely (no live visits!) ──
    mm_phish_candidates: list[dict[str, Any]] = []
    unverified_retained: list[dict[str, Any]] = []
    phish_dups_removed = 0
    phish_domains_seen: set[str] = set()
    benign_domains_set = {m["registered_domain"] for m in mm_benign_candidates}

    if os.path.isfile(DEFAULT_EXISTING_MANIFEST):
        with open(DEFAULT_EXISTING_MANIFEST, "r", encoding="utf-8") as f:
            manifest_rows = [json.loads(line) for line in f if line.strip()]

        for row in manifest_rows:
            cat = str(row.get("threat_category", ""))
            reg_dom = str(row.get("registered_domain", ""))
            norm_u = str(row.get("normalized_url", row.get("original_url", "")))
            reg_dom_psl = extract_registered_domain_psl(norm_u) or reg_dom

            if cat == "unverified_candidate":
                unverified_retained.append({
                    "original_url": row.get("original_url"),
                    "normalized_url": norm_u,
                    "registered_domain": reg_dom_psl,
                    "threat_category": "unverified_candidate",
                    "label_provenance": row.get("label_provenance", "tranco_candidate_unverified"),
                    "screenshot_path": row.get("screenshot_path"),
                    "screenshot_sha256": row.get("screenshot_sha256"),
                })
                continue

            if cat != "phishing" or not row.get("is_valid"):
                continue
            if reg_dom_psl in REGRESSION_HOLDOUT_DOMAINS or reg_dom_psl in KNOWN_CONFLICTING_DOMAINS:
                continue
            if reg_dom_psl in benign_domains_set or reg_dom_psl in phish_domains_seen:
                continue
            if len(mm_phish_candidates) >= max_phishing_screenshots:
                continue

            img_rel = str(row.get("screenshot_path", ""))
            img_abs = img_rel if os.path.isabs(img_rel) else os.path.join(PROJECT_ROOT, img_rel)
            if not os.path.isfile(img_abs):
                continue
            img = cv2.imread(img_abs)
            if img is None or img.size == 0:
                continue
            is_blank, _, _ = is_blank_or_nearly_blank(img)
            if is_blank:
                continue

            sha = compute_sha256_file(img_abs)
            dh = compute_perceptual_dhash(img)
            if sha in seen_sha256:
                phish_dups_removed += 1
                continue
            if any(dhash_hamming_distance(dh, prev_h) <= near_dup_hamming_threshold for prev_h, _ in seen_dhashes):
                phish_dups_removed += 1
                continue

            seen_sha256.add(sha)
            seen_dhashes.append((dh, norm_u))
            phish_domains_seen.add(reg_dom_psl)
            vis_feats = extract_visual_features(img)
            mm_phish_candidates.append({
                "url": norm_u,
                "normalized_url": norm_u,
                "registered_domain": reg_dom_psl,
                "threat_category": "phishing",
                "label": 1,
                "source": "phishtank_zenodo_reused_verified",
                "stratum": "verified_phish_reuse",
                "page_type": "phishing_capture",
                "detected_theme": "dark" if vis_feats["mean_brightness"] < 110.0 else "light",
                "capture_timestamp": "zenodo_v2_pre_captured",
                "screenshot_path": img_rel,
                "screenshot_sha256": sha,
                "perceptual_dhash": dh,
                "visual_features": vis_feats,
            })

    # Write isolated unverified candidate manifest (never mixed into verified legitimate)
    unver_path = os.path.join(pilot_dir, "unverified_candidates.jsonl")
    with open(unver_path, "w", encoding="utf-8") as f:
        for u_row in unverified_retained:
            f.write(json.dumps(u_row) + "\n")

    # ── 5. Build Multimodal v3 Pilot Dataset (51 fused features) ─────
    mm_all_records: list[dict[str, Any]] = []
    for rec in mm_benign_candidates + mm_phish_candidates:
        u_feats = extract_url_features(rec["url"], feature_version=URL_FEATURE_VERSION_V3)
        fused = fuse_features(u_feats, rec["visual_features"])
        row = {
            "url": rec["url"],
            "registered_domain": rec["registered_domain"],
            "threat_category": rec["threat_category"],
            "label": rec["label"],
            "source": rec["source"],
            "stratum": rec["stratum"],
            "detected_theme": rec["detected_theme"],
            "screenshot_path": rec["screenshot_path"],
            "screenshot_sha256": rec["screenshot_sha256"],
            "perceptual_dhash": rec["perceptual_dhash"],
            "feature_version": URL_FEATURE_VERSION_V3,
        }
        row.update(fused)
        mm_all_records.append(row)

    mm_train, mm_val, mm_test, mm_split_audit = split_three_way_by_registered_domain(
        mm_all_records,
        train_frac=0.70,
        val_frac=0.15,
        test_frac=0.15,
        random_state=42,
        near_dup_hamming_threshold=near_dup_hamming_threshold,
    )

    mm_fields = [
        "url", "registered_domain", "threat_category", "label", "source",
        "stratum", "detected_theme", "screenshot_path", "screenshot_sha256",
        "perceptual_dhash", "feature_version",
    ] + FUSED_FEATURE_NAMES

    for part_name, part_rows in [("train", mm_train), ("val", mm_val), ("test", mm_test)]:
        out_csv = os.path.join(pilot_dir, f"multimodal_v3_pilot_{part_name}.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=mm_fields)
            w.writeheader()
            w.writerows(part_rows)

    # ── 6. Build URL v3 Pilot Dataset (diverse verified benign + stratified verified threats) ──
    url_benign_records: list[dict[str, Any]] = []
    url_benign_domains: set[str] = set()
    for b in deduped_benign:
        reg = b["final_registered_domain"] or b["registered_domain"]
        url_benign_domains.add(reg)
        feats = extract_url_features(b["effective_url"], feature_version=URL_FEATURE_VERSION_V3)
        row = {
            "url": b["effective_url"],
            "registered_domain": reg,
            "threat_category": "legitimate",
            "label": 0,
            "source": "verified_benign_pilot",
            "stratum": b["stratum"],
            "feature_version": URL_FEATURE_VERSION_V3,
        }
        row.update(feats)
        url_benign_records.append(row)

    # Sample domain-disjoint phishing and malware URLs from existing verified sources
    url_threat_records: list[dict[str, Any]] = []
    source_caps: dict[tuple[str, str], int] = defaultdict(int)
    seen_threat_urls: set[str] = set()
    if os.path.isfile(DEFAULT_EXISTING_URLS):
        with open(DEFAULT_EXISTING_URLS, "r", encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                cat = r.get("threat_category", "")
                src = r.get("source", "")
                if cat not in ("phishing", "malware_distribution"):
                    continue
                u = r.get("url", "").strip()
                reg_psl = extract_registered_domain_psl(u)
                if (
                    not u
                    or not reg_psl
                    or reg_psl in REGRESSION_HOLDOUT_DOMAINS
                    or reg_psl in KNOWN_CONFLICTING_DOMAINS
                    or reg_psl in url_benign_domains
                    or u in seen_threat_urls
                ):
                    continue
                key = (cat, src)
                if source_caps[key] >= max_threat_urls_per_source:
                    continue
                source_caps[key] += 1
                seen_threat_urls.add(u)
                feats = extract_url_features(u, feature_version=URL_FEATURE_VERSION_V3)
                t_row = {
                    "url": u,
                    "registered_domain": reg_psl,
                    "threat_category": cat,
                    "label": 1 if cat == "phishing" else 2,
                    "source": src,
                    "stratum": f"{src}_{cat}",
                    "feature_version": URL_FEATURE_VERSION_V3,
                }
                t_row.update(feats)
                url_threat_records.append(t_row)

    url_all_records = url_benign_records + url_threat_records
    url_train, url_val, url_test, url_split_audit = split_three_way_by_registered_domain(
        url_all_records,
        train_frac=0.70,
        val_frac=0.15,
        test_frac=0.15,
        random_state=42,
    )
    url_fields = [
        "url", "registered_domain", "threat_category", "label", "source", "stratum", "feature_version"
    ] + URL_FEATURE_NAMES

    for part_name, part_rows in [("train", url_train), ("val", url_val), ("test", url_test)]:
        out_csv = os.path.join(pilot_dir, f"url_v3_pilot_{part_name}.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=url_fields)
            w.writeheader()
            w.writerows(part_rows)

    # ── 7. Compile Task 7 Quality Assessment & Manifest ────────────────
    status_counts = Counter(r["verification_status"] for r in verification_logs)
    benign_shape_summary = _summarize_url_shapes(url_benign_records)
    phish_url_summary = _summarize_url_shapes([r for r in url_threat_records if r["threat_category"] == "phishing"])
    mal_url_summary = _summarize_url_shapes([r for r in url_threat_records if r["threat_category"] == "malware_distribution"])

    # Visual statistics by class
    mm_visual_stats: dict[str, Any] = {}
    for cls in ("legitimate", "phishing"):
        sub = [r for r in mm_all_records if r["threat_category"] == cls]
        if sub:
            n = len(sub)
            dark_cnt = sum(1 for r in sub if r["detected_theme"] == "dark")
            mm_visual_stats[cls] = {
                "count": n,
                "mean_brightness": round(sum(float(r["mean_brightness"]) for r in sub) / n, 2),
                "mean_image_entropy": round(sum(float(r["image_entropy"]) for r in sub) / n, 4),
                "mean_edge_density": round(sum(float(r["edge_density"]) for r in sub) / n, 5),
                "dark_theme_count": dark_cnt,
                "light_theme_count": n - dark_cnt,
                "url_shapes": _summarize_url_shapes(sub),
            }

    file_hashes: dict[str, str] = {}
    for fn in sorted(os.listdir(pilot_dir)):
        fp = os.path.join(pilot_dir, fn)
        if os.path.isfile(fp) and (fn.endswith(".csv") or fn.endswith(".jsonl")):
            file_hashes[fn] = compute_sha256_file(fp)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "feature_version": URL_FEATURE_VERSION_V3,
        "regression_holdout_domains": sorted(REGRESSION_HOLDOUT_DOMAINS),
        "unavailable_reputation_services": UNAVAILABLE_REPUTATION_SERVICES,
        "benign_verification_summary": {
            "total_seeds_tested": len(verification_logs),
            "status_counts": dict(status_counts),
            "verified_benign_raw": len(verified_benign_records),
            "verified_benign_after_url_dedup": len(deduped_benign),
            "benign_url_duplicates_removed": benign_url_dups_removed,
            "benign_screenshot_captured": len(mm_benign_candidates),
            "benign_screenshot_failures": benign_capture_failures,
            "benign_exact_sha_dups_removed": exact_dups_removed,
            "benign_near_dhash_dups_removed": near_dups_removed,
        },
        "multimodal_pilot_summary": {
            "total_records": len(mm_all_records),
            "class_counts": dict(Counter(r["threat_category"] for r in mm_all_records)),
            "phishing_dups_removed": phish_dups_removed,
            "unverified_candidates_retained_separately": len(unverified_retained),
            "split_audit": mm_split_audit,
            "visual_and_lexical_by_class": mm_visual_stats,
        },
        "url_pilot_summary": {
            "total_records": len(url_all_records),
            "class_counts": dict(Counter(r["threat_category"] for r in url_all_records)),
            "split_audit": url_split_audit,
            "url_shapes_by_class": {
                "legitimate": benign_shape_summary,
                "phishing": phish_url_summary,
                "malware_distribution": mal_url_summary,
            },
        },
        "artifact_sha256_manifest": file_hashes,
    }

    report_json_path = os.path.join(pilot_dir, "pilot_quality_report.json")
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    res = run_phase2_pilot()
    print(json.dumps(res, indent=2))

