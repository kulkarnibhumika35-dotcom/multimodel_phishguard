"""
PhishGuard – Phase 2B Resumable Visual Screenshot Acquisition & Perceptual Dedup

1. Captures genuine benign webpage screenshots into ``datasets/v3/screenshots/benign/``
   using bounded-concurrency isolated temporary Chrome headless profiles at exact
   ``1920x1080`` (matching Zenodo V2.0 phishing screenshots to eliminate viewport/resolution bias).
2. Reuses verified, pre-captured CC BY 4.0 phishing screenshots from Zenodo V2.0
   (local ``datasets/screenshots/`` first, then selective HTTP Range reads via
   ``acquire_visual_dataset.py``) without visiting any active malicious URLs.
3. Enforces exact SHA-256 and perceptual dHash (64-bit, Hamming <= 6) deduplication
   across the entire combined corpus, excludes blank/nearly-blank images, and rejects
   regression holdout & conflict domains.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.scripts.acquire_v3_benign_urls import DEFAULT_V3_DIR, DomainRateLimiter
from datasets.scripts.acquire_visual_dataset import (
    DEFAULT_MANIFEST_PATH as LOCAL_ZENODO_MANIFEST,
    RemoteZipReader,
    ZENODO_DOWNLOAD_URL,
    fetch_entry_bytes_range,
    parse_csv_records,
)
from datasets.scripts.benign_verification_pipeline import REGRESSION_HOLDOUT_DOMAINS
from datasets.scripts.clean_and_extract_visual_features import is_blank_or_nearly_blank
from datasets.scripts.prepare_v3_multimodal_pilot import (
    _slugify_filename,
    compute_perceptual_dhash,
    compute_sha256_file,
    dhash_hamming_distance,
    find_headless_browser,
)
from ml.features.public_suffix import extract_registered_domain_psl
from ml.features.visual_features import extract_visual_features
from ml.training.dataset_pipeline import KNOWN_CONFLICTING_DOMAINS, canonical_normalize_url

logger = logging.getLogger("phishguard.acquire_v3_screenshots")


def select_stratified_benign_targets(
    verified_jsonl_path: str,
    max_targets: int = 2500,
    max_per_domain: int = 2,
) -> list[dict[str, Any]]:
    """Select verified benign URLs stratified across structural URL shapes and page types."""
    if not os.path.isfile(verified_jsonl_path):
        raise FileNotFoundError(f"Verified benign URLs JSONL not found: {verified_jsonl_path}")

    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(verified_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("verification_status") != "verified_benign":
                continue
            dom = rec.get("final_registered_domain") or rec.get("registered_domain") or ""
            if not dom or dom in REGRESSION_HOLDOUT_DOMAINS or dom in KNOWN_CONFLICTING_DOMAINS:
                continue
            stratum = rec.get("stratum", "unspecified")
            by_stratum[stratum].append(rec)

    # Sort deterministically inside each stratum before round-robin selection
    for stratum in by_stratum:
        by_stratum[stratum].sort(
            key=lambda r: (
                0 if r.get("verification_confidence") == "corroborated_benign" else 1,
                str(r.get("final_normalized_url") or r.get("normalized_url") or ""),
            )
        )

    stratum_order = [
        "auth_login_page",
        "pricing_product_page",
        "docs_support_page",
        "query_string",
        "non_www_subdomain",
        "multipart_public_suffix",
        "bare_apex",
        "www_root",
        "non_root_path",
    ] + sorted(k for k in by_stratum if k not in {
        "auth_login_page", "pricing_product_page", "docs_support_page",
        "query_string", "non_www_subdomain", "multipart_public_suffix",
        "bare_apex", "www_root", "non_root_path",
    })

    selected: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    domain_counts: Counter[str] = Counter()
    cursors: dict[str, int] = defaultdict(int)

    while len(selected) < max_targets:
        added_this_round = False
        for stratum in stratum_order:
            bucket = by_stratum.get(stratum, [])
            while cursors[stratum] < len(bucket):
                cand = bucket[cursors[stratum]]
                cursors[stratum] += 1
                eff_u = cand.get("final_normalized_url") or cand.get("normalized_url")
                dom = cand.get("final_registered_domain") or cand.get("registered_domain")
                if not eff_u or eff_u in seen_urls or domain_counts[dom] >= max_per_domain:
                    continue
                seen_urls.add(eff_u)
                domain_counts[dom] += 1
                selected.append(cand)
                added_this_round = True
                break
            if len(selected) >= max_targets:
                break
        if not added_this_round:
            break

    return selected


def _capture_single_1080p(
    cand: dict[str, Any],
    shot_dir: str,
    browser_exe: str,
    rate_limiter: DomainRateLimiter,
    timeout_sec: int = 30,
) -> dict[str, Any]:
    """Capture 1920x1080 PNG screenshot in an isolated temporary browser profile."""
    import subprocess

    eff_u = cand.get("final_normalized_url") or cand.get("normalized_url")
    dom = cand.get("final_registered_domain") or cand.get("registered_domain")
    rate_limiter.wait_for_domain(dom)

    url_hash8 = hashlib.sha256(eff_u.encode("utf-8")).hexdigest()[:8]
    fname = f"{_slugify_filename(dom, 32)}_{url_hash8}.png"
    out_png = os.path.join(shot_dir, fname)

    with tempfile.TemporaryDirectory(prefix="pg2b_chrome_") as profile_dir:
        cmd = [
            browser_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--window-size=1920,1080",
            "--virtual-time-budget=4500",
            f"--user-data-dir={profile_dir}",
            f"--screenshot={out_png}",
            eff_u,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"browser_timeout_{timeout_sec}s"}
        except Exception as exc:
            return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"browser_error: {exc}"}

    if not os.path.isfile(out_png) or os.path.getsize(out_png) == 0:
        return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"empty_output_rc_{proc.returncode}"}

    img = cv2.imread(out_png)
    if img is None or img.size == 0:
        try:
            os.remove(out_png)
        except OSError:
            pass
        return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": "corrupted_png"}

    h, w = img.shape[:2]
    is_blank, blank_reason, _ = is_blank_or_nearly_blank(img)
    if is_blank:
        try:
            os.remove(out_png)
        except OSError:
            pass
        return {"status": "rejected_blank", "url": eff_u, "registered_domain": dom, "reason": f"blank_{blank_reason}"}

    sha = compute_sha256_file(out_png)
    dhash = compute_perceptual_dhash(img)
    vis_feats = extract_visual_features(img)
    theme = "dark" if vis_feats["mean_brightness"] < 110.0 else "light"

    return {
        "status": "captured",
        "url": eff_u,
        "original_url": cand.get("original_url"),
        "registered_domain": dom,
        "threat_category": "legitimate",
        "label": 0,
        "source": "verified_benign_live_1080p",
        "stratum": cand.get("stratum", "unspecified"),
        "verification_confidence": cand.get("verification_confidence", "provisionally_accepted"),
        "capture_timestamp": datetime.now(timezone.utc).isoformat(),
        "resolution": f"{w}x{h}",
        "detected_theme": theme,
        "screenshot_path": os.path.relpath(out_png, PROJECT_ROOT).replace("\\", "/"),
        "screenshot_sha256": sha,
        "perceptual_dhash": dhash,
        "file_size_bytes": os.path.getsize(out_png),
        "visual_features": vis_feats,
    }


def acquire_benign_screenshots(
    v3_dir: str = DEFAULT_V3_DIR,
    target_count: int = 2500,
    max_workers: int = 4,
    max_per_domain: int = 2,
    near_dup_hamming: int = 6,
    resume: bool = True,
) -> dict[str, Any]:
    """Resumable capture of verified benign 1920x1080 screenshots with SHA256+dHash dedup."""
    browser_exe = find_headless_browser()
    if not browser_exe:
        raise RuntimeError("No local Chrome/Edge binary found for isolated headless screenshot capture.")

    verified_jsonl = os.path.join(v3_dir, "benign_urls_verified.jsonl")
    shot_dir = os.path.join(v3_dir, "screenshots", "benign")
    manifest_path = os.path.join(v3_dir, "benign_screenshots_manifest.jsonl")
    failures_path = os.path.join(v3_dir, "benign_screenshots_failures.jsonl")
    os.makedirs(shot_dir, exist_ok=True)

    seen_urls: set[str] = set()
    seen_sha: set[str] = set()
    seen_dhashes: list[str] = []
    captured_count = 0
    failure_count = 0
    dup_removed = 0

    if resume and os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    seen_urls.add(rec["url"])
                    seen_sha.add(rec["screenshot_sha256"])
                    seen_dhashes.append(rec["perceptual_dhash"])
                    captured_count += 1
    if resume and os.path.isfile(failures_path):
        with open(failures_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    seen_urls.add(rec["url"])
                    failure_count += 1
    if not resume:
        for p in (manifest_path, failures_path):
            if os.path.isfile(p):
                os.remove(p)

    if captured_count >= target_count:
        return {"captured_count": captured_count, "failure_count": failure_count, "dup_removed": dup_removed, "elapsed_seconds": 0.0}

    # Over-select candidates (~1.4x) to allow blanks/timeouts/dups
    candidates = select_stratified_benign_targets(
        verified_jsonl,
        max_targets=int(target_count * 1.5),
        max_per_domain=max_per_domain,
    )
    pending = [c for c in candidates if (c.get("final_normalized_url") or c.get("normalized_url")) not in seen_urls]

    rate_limiter = DomainRateLimiter(min_interval_sec=1.0)
    write_lock = threading.Lock()
    stop_event = threading.Event()
    t_start = time.monotonic()

    f_man = open(manifest_path, "a", encoding="utf-8")
    f_fail = open(failures_path, "a", encoding="utf-8")

    try:
        batch_size = max_workers * 6
        for start in range(0, len(pending), batch_size):
            if stop_event.is_set() or captured_count >= target_count:
                break
            batch = pending[start : start + batch_size]
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(_capture_single_1080p, c, shot_dir, browser_exe, rate_limiter) for c in batch]
                for fut in as_completed(futs):
                    res = fut.result()
                    with write_lock:
                        if res["status"] != "captured":
                            f_fail.write(json.dumps(res) + "\n")
                            failure_count += 1
                            continue

                        sha = res["screenshot_sha256"]
                        dh = res["perceptual_dhash"]
                        if sha in seen_sha or any(dhash_hamming_distance(dh, h) <= near_dup_hamming for h in seen_dhashes):
                            dup_removed += 1
                            try:
                                os.remove(os.path.join(PROJECT_ROOT, res["screenshot_path"]))
                            except OSError:
                                pass
                            f_fail.write(json.dumps({"status": "dedup_removed", "url": res["url"], "reason": "exact_or_near_duplicate"}) + "\n")
                            continue

                        if captured_count < target_count:
                            seen_sha.add(sha)
                            seen_dhashes.append(dh)
                            f_man.write(json.dumps(res) + "\n")
                            captured_count += 1
                        if captured_count >= target_count:
                            stop_event.set()
                f_man.flush()
                f_fail.flush()
            logger.info(
                "Benign screenshot progress: %d / %d captured (%d failures, %d dups removed) in %.1fs",
                captured_count, target_count, failure_count, dup_removed, time.monotonic() - t_start,
            )
    finally:
        f_man.close()
        f_fail.close()

    return {
        "captured_count": captured_count,
        "failure_count": failure_count,
        "dup_removed": dup_removed,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "manifest_path": manifest_path,
    }


def acquire_verified_phishing_screenshots(
    v3_dir: str = DEFAULT_V3_DIR,
    target_count: int = 2500,
    max_per_domain: int = 5,
    near_dup_hamming: int = 6,
    benign_sha_set: set[str] | None = None,
    benign_dhashes: list[str] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Reuse verified CC BY 4.0 Zenodo V2.0 phishing screenshots (local first, then HTTP Range).

    Never visits active phishing URLs. Deduplicates by SHA-256 and perceptual dHash.
    """
    phish_dir = os.path.join(v3_dir, "screenshots", "phishing_zenodo")
    manifest_path = os.path.join(v3_dir, "phishing_screenshots_manifest.jsonl")
    rejected_path = os.path.join(v3_dir, "phishing_screenshots_rejected.jsonl")
    os.makedirs(phish_dir, exist_ok=True)

    seen_sha: set[str] = set(benign_sha_set or set())
    seen_dhashes: list[str] = list(benign_dhashes or [])
    seen_urls: set[str] = set()
    domain_counts: Counter[str] = Counter()
    accepted_count = 0
    rejected_count = 0
    dup_removed = 0
    reused_local = 0
    fetched_range = 0

    if resume and os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    seen_urls.add(rec["url"])
                    seen_sha.add(rec["screenshot_sha256"])
                    seen_dhashes.append(rec["perceptual_dhash"])
                    domain_counts[rec["registered_domain"]] += 1
                    accepted_count += 1
    if not resume:
        for p in (manifest_path, rejected_path):
            if os.path.isfile(p):
                os.remove(p)

    t_start = time.monotonic()
    f_man = open(manifest_path, "a", encoding="utf-8")
    f_rej = open(rejected_path, "a", encoding="utf-8")

    try:
        # 1. Reuse existing locally downloaded valid Zenodo V2.0 phishing screenshots first
        if os.path.isfile(LOCAL_ZENODO_MANIFEST):
            with open(LOCAL_ZENODO_MANIFEST, "r", encoding="utf-8") as f:
                local_rows = [json.loads(line) for line in f if line.strip()]
            for row in local_rows:
                if accepted_count >= target_count:
                    break
                if row.get("threat_category") != "phishing" or not row.get("is_valid"):
                    continue
                norm_u = row.get("normalized_url") or row.get("original_url")
                reg_dom = extract_registered_domain_psl(norm_u)
                if (
                    not reg_dom
                    or reg_dom in REGRESSION_HOLDOUT_DOMAINS
                    or reg_dom in KNOWN_CONFLICTING_DOMAINS
                    or norm_u in seen_urls
                    or domain_counts[reg_dom] >= max_per_domain
                ):
                    continue
                img_rel = str(row.get("screenshot_path", ""))
                img_abs = img_rel if os.path.isabs(img_rel) else os.path.join(PROJECT_ROOT, img_rel)
                if not os.path.isfile(img_abs):
                    continue
                img = cv2.imread(img_abs)
                if img is None or img.size == 0:
                    continue
                is_blank, blank_reason, _ = is_blank_or_nearly_blank(img)
                if is_blank:
                    rejected_count += 1
                    f_rej.write(json.dumps({"url": norm_u, "reason": f"blank_{blank_reason}"}) + "\n")
                    continue
                sha = compute_sha256_file(img_abs)
                dh = compute_perceptual_dhash(img)
                if sha in seen_sha or any(dhash_hamming_distance(dh, h) <= near_dup_hamming for h in seen_dhashes):
                    dup_removed += 1
                    continue

                seen_urls.add(norm_u)
                seen_sha.add(sha)
                seen_dhashes.append(dh)
                domain_counts[reg_dom] += 1
                h, w = img.shape[:2]
                vis_feats = extract_visual_features(img)
                rec_out = {
                    "url": norm_u,
                    "original_url": row.get("original_url"),
                    "registered_domain": reg_dom,
                    "threat_category": "phishing",
                    "label": 1,
                    "source": "phishtank_zenodo_23477065_local_reuse",
                    "verification_confidence": "corroborated_phishing_phishtank_zenodo",
                    "capture_timestamp": "zenodo_v2_2026_10_19_release",
                    "resolution": f"{w}x{h}",
                    "detected_theme": "dark" if vis_feats["mean_brightness"] < 110.0 else "light",
                    "screenshot_path": img_rel,
                    "screenshot_sha256": sha,
                    "perceptual_dhash": dh,
                    "file_size_bytes": os.path.getsize(img_abs),
                    "visual_features": vis_feats,
                }
                f_man.write(json.dumps(rec_out) + "\n")
                accepted_count += 1
                reused_local += 1
            f_man.flush()
            f_rej.flush()

        # 2. Fetch additional verified phishing screenshots via HTTP Range from Zenodo V2.0 if needed
        if accepted_count < target_count:
            logger.info("Querying remote Zenodo V2.0 ZIP central directory for additional phishing screenshots...")
            rz = RemoteZipReader(ZENODO_DOWNLOAD_URL)
            with zipfile.ZipFile(rz, "r") as zf:
                csv_bytes = fetch_entry_bytes_range(ZENODO_DOWNLOAD_URL, zf.getinfo("Phishing dataset/url/merged_features_final.csv"))
                csv_records = parse_csv_records(csv_bytes)
                by_line = {r["line_num"]: r for r in csv_records}
                pat = re.compile(r"^(\d+)_")

                cand_entries = []
                for info in zf.infolist():
                    if info.is_dir() or "/phishing/" not in info.filename.lower() or not info.filename.lower().endswith((".png", ".jpg", ".jpeg")):
                        continue
                    m = pat.match(os.path.basename(info.filename))
                    if not m:
                        continue
                    ln = int(m.group(1))
                    if ln not in by_line:
                        continue
                    raw_u = by_line[ln]["url"]
                    norm_u = canonical_normalize_url(raw_u) or raw_u
                    dom = extract_registered_domain_psl(norm_u)
                    if (
                        not dom
                        or dom in REGRESSION_HOLDOUT_DOMAINS
                        or dom in KNOWN_CONFLICTING_DOMAINS
                        or norm_u in seen_urls
                    ):
                        continue
                    cand_entries.append((ln, norm_u, raw_u, dom, info))

                # Round-robin across unique registered domains first so diverse rare domains precede multi-URL hosts
                by_dom_entries: dict[str, list[tuple[int, str, str, str, zipfile.ZipInfo]]] = defaultdict(list)
                for item in cand_entries:
                    by_dom_entries[item[3]].append(item)
                for dom_k in by_dom_entries:
                    by_dom_entries[dom_k].sort(key=lambda x: x[0])

                ordered_entries = []
                round_idx = 0
                sorted_doms = sorted(by_dom_entries.keys())
                while True:
                    added = False
                    for dom_k in sorted_doms:
                        if round_idx < len(by_dom_entries[dom_k]):
                            ordered_entries.append(by_dom_entries[dom_k][round_idx])
                            added = True
                    if not added:
                        break
                    round_idx += 1

                for ln, norm_u, raw_u, dom, zinfo in ordered_entries:
                    if accepted_count >= target_count:
                        break
                    if norm_u in seen_urls or domain_counts[dom] >= max_per_domain:
                        continue
                    try:
                        img_bytes = fetch_entry_bytes_range(ZENODO_DOWNLOAD_URL, zinfo, max_retries=3, timeout=20.0)
                    except Exception as exc:
                        rejected_count += 1
                        f_rej.write(json.dumps({"url": norm_u, "reason": f"range_fetch_error: {exc}"}) + "\n")
                        continue

                    out_name = f"{ln}_{_slugify_filename(os.path.basename(zinfo.filename), 64)}"
                    if not out_name.lower().endswith(".png"):
                        out_name += ".png"
                    out_abs = os.path.join(phish_dir, out_name)
                    with open(out_abs, "wb") as fout:
                        fout.write(img_bytes)

                    img = cv2.imread(out_abs)
                    if img is None or img.size == 0:
                        rejected_count += 1
                        try:
                            os.remove(out_abs)
                        except OSError:
                            pass
                        f_rej.write(json.dumps({"url": norm_u, "reason": "corrupted_image"}) + "\n")
                        continue

                    is_blank, blank_reason, _ = is_blank_or_nearly_blank(img)
                    if is_blank:
                        rejected_count += 1
                        try:
                            os.remove(out_abs)
                        except OSError:
                            pass
                        f_rej.write(json.dumps({"url": norm_u, "reason": f"blank_{blank_reason}"}) + "\n")
                        continue

                    sha = hashlib.sha256(img_bytes).hexdigest()
                    dh = compute_perceptual_dhash(img)
                    if sha in seen_sha or any(dhash_hamming_distance(dh, h) <= near_dup_hamming for h in seen_dhashes):
                        dup_removed += 1
                        try:
                            os.remove(out_abs)
                        except OSError:
                            pass
                        continue

                    seen_urls.add(norm_u)
                    seen_sha.add(sha)
                    seen_dhashes.append(dh)
                    domain_counts[dom] += 1
                    h, w = img.shape[:2]
                    vis_feats = extract_visual_features(img)
                    rec_out = {
                        "url": norm_u,
                        "original_url": raw_u,
                        "registered_domain": dom,
                        "threat_category": "phishing",
                        "label": 1,
                        "source": "phishtank_zenodo_23477065_range",
                        "verification_confidence": "corroborated_phishing_phishtank_zenodo",
                        "capture_timestamp": "zenodo_v2_2026_10_19_release",
                        "resolution": f"{w}x{h}",
                        "detected_theme": "dark" if vis_feats["mean_brightness"] < 110.0 else "light",
                        "screenshot_path": os.path.relpath(out_abs, PROJECT_ROOT).replace("\\", "/"),
                        "screenshot_sha256": sha,
                        "perceptual_dhash": dh,
                        "file_size_bytes": len(img_bytes),
                        "visual_features": vis_feats,
                    }
                    f_man.write(json.dumps(rec_out) + "\n")
                    accepted_count += 1
                    fetched_range += 1
                    if accepted_count % 50 == 0:
                        f_man.flush()
                        logger.info(
                            "Zenodo phishing screenshot progress: %d / %d (local=%d, range=%d, dups=%d, rej=%d)",
                            accepted_count, target_count, reused_local, fetched_range, dup_removed, rejected_count,
                        )
    finally:
        f_man.close()
        f_rej.close()

    return {
        "accepted_count": accepted_count,
        "reused_local": reused_local,
        "fetched_via_range": fetched_range,
        "dup_removed": dup_removed,
        "rejected_count": rejected_count,
        "unique_domains": len(domain_counts),
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "manifest_path": manifest_path,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Acquire Phase 2B benign & phishing screenshots.")
    parser.add_argument("--mode", choices=["benign", "phishing", "both"], default="both")
    parser.add_argument("--benign-target", type=int, default=2500)
    parser.add_argument("--phishing-target", type=int, default=2500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-phish-per-domain", type=int, default=5)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    out: dict[str, Any] = {}
    benign_shas: set[str] = set()
    benign_dhs: list[str] = []
    if args.mode in ("benign", "both"):
        out["benign"] = acquire_benign_screenshots(
            target_count=args.benign_target,
            max_workers=args.workers,
            resume=not args.no_resume,
        )
        man_p = os.path.join(DEFAULT_V3_DIR, "benign_screenshots_manifest.jsonl")
        if os.path.isfile(man_p):
            with open(man_p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        benign_shas.add(r["screenshot_sha256"])
                        benign_dhs.append(r["perceptual_dhash"])

    if args.mode in ("phishing", "both"):
        out["phishing"] = acquire_verified_phishing_screenshots(
            target_count=args.phishing_target,
            max_per_domain=args.max_phish_per_domain,
            benign_sha_set=benign_shas,
            benign_dhashes=benign_dhs,
            resume=not args.no_resume,
        )
    print(json.dumps(out, indent=2))

