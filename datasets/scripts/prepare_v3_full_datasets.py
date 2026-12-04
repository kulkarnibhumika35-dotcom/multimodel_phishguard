"""
PhishGuard – Phase 2B Full-Scale Unified Dataset Assembly, Global Partitioning & Quality Gates

Builds isolated v3 training, validation, testing, and independent evaluation datasets
under ``datasets/v3/`` using one shared deterministic global registered-domain partition.

Preserves all existing datasets (datasets/raw/*, datasets/processed/*), baseline test sets,
model artifacts (ml/models/*), and production v1 inference unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.scripts.acquire_v3_benign_urls import DEFAULT_V3_DIR
from datasets.scripts.acquire_v3_screenshots import is_uncertain_benign_record
from datasets.scripts.benign_verification_pipeline import (
    REGRESSION_HOLDOUT_DOMAINS,
    UNAVAILABLE_REPUTATION_SERVICES,
)
from datasets.scripts.prepare_v3_multimodal_pilot import dhash_hamming_distance
from ml.features.feature_fusion import FUSED_FEATURE_NAMES, fuse_features
from ml.features.public_suffix import extract_registered_domain_psl
from ml.features.url_features import (
    FEATURE_NAMES as URL_FEATURE_NAMES,
    URL_FEATURE_VERSION_V3,
    extract_url_features,
)
from ml.features.visual_features import VISUAL_FEATURE_NAMES
from ml.training.dataset_pipeline import KNOWN_CONFLICTING_DOMAINS, canonical_normalize_url

logger = logging.getLogger("phishguard.prepare_v3_full_datasets")

RAW_DIR = os.path.join(PROJECT_ROOT, "datasets", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "datasets", "processed")
LOCAL_VISUAL_FEATURES_CSV = os.path.join(PROCESSED_DIR, "visual_features.csv")
BASELINE_URL_TEST_CSV = os.path.join(PROCESSED_DIR, "url_test.csv")
BASELINE_MM_TEST_CSV = os.path.join(PROCESSED_DIR, "multimodal_test.csv")


def compute_sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _load_historical_test_domains(processed_dir: str = PROCESSED_DIR) -> tuple[set[str], set[str]]:
    url_test_doms: set[str] = set()
    mm_test_doms: set[str] = set()
    baseline_url_test = os.path.join(processed_dir, "url_test.csv")
    baseline_mm_test = os.path.join(processed_dir, "multimodal_test.csv")
    if os.path.isfile(baseline_url_test):
        with open(baseline_url_test, "r", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                d = extract_registered_domain_psl(r.get("url", ""))
                if d:
                    url_test_doms.add(d)
    if os.path.isfile(baseline_mm_test):
        with open(baseline_mm_test, "r", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                d = extract_registered_domain_psl(r.get("original_url", r.get("normalized_url", "")))
                if d:
                    mm_test_doms.add(d)
    return url_test_doms, mm_test_doms


def _deterministic_three_way_assign(
    domain_groups: dict[str, tuple[str, int]],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    random_state: int = 42,
    fixed_assignments: dict[str, str] | None = None,
) -> dict[str, str]:
    """Deterministically assign registered domains to train/val/test preserving fixed domains."""
    rng = random.Random(random_state)
    assignments = dict(fixed_assignments or {})

    by_cat: dict[str, list[tuple[str, int]]] = defaultdict(list)
    existing_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }

    for dom in sorted(domain_groups.keys()):
        cat, cnt = domain_groups[dom]
        if dom in assignments:
            existing_counts[assignments[dom]][cat] += cnt
        else:
            by_cat[cat].append((dom, cnt))

    for cat in sorted(by_cat.keys()):
        dom_list = sorted(by_cat[cat], key=lambda item: item[0])
        rng.shuffle(dom_list)
        total_cat = (
            sum(c for _, c in dom_list)
            + existing_counts["train"][cat]
            + existing_counts["val"][cat]
            + existing_counts["test"][cat]
        )
        target_test = int(round(total_cat * test_frac))
        target_val = int(round(total_cat * val_frac))
        cur_test = existing_counts["test"][cat]
        cur_val = existing_counts["val"][cat]

        for dom, cnt in dom_list:
            if cur_test < target_test:
                assignments[dom] = "test"
                cur_test += cnt
            elif cur_val < target_val:
                assignments[dom] = "val"
                cur_val += cnt
            else:
                assignments[dom] = "train"

    return assignments


def _summarize_url_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    n = len(rows)
    www = sum(1 for r in rows if str(r["url"]).lower().startswith(("https://www.", "http://www.")))
    bare_apex = sum(
        1 for r in rows
        if int(float(r["num_subdomains"])) == 0
        and int(float(r["has_ip_address"])) == 0
        and not str(r["url"]).lower().startswith(("https://www.", "http://www."))
    )
    non_www_sub = sum(
        1 for r in rows
        if int(float(r["num_subdomains"])) > 0
        and not str(r["url"]).lower().startswith(("https://www.", "http://www."))
    )
    path_gt0 = sum(1 for r in rows if int(float(r["path_length"])) > 0)
    query_gt0 = sum(1 for r in rows if int(float(r["query_length"])) > 0)
    kw_1 = sum(1 for r in rows if int(float(r["has_suspicious_keyword"])) == 1)
    ip_1 = sum(1 for r in rows if int(float(r["has_ip_address"])) == 1)
    https_1 = sum(1 for r in rows if int(float(r["is_https"])) == 1)
    return {
        "count": n,
        "unique_domains": len({r["registered_domain"] for r in rows}),
        "www_pct": round(www / n * 100, 2),
        "bare_apex_pct": round(bare_apex / n * 100, 2),
        "non_www_subdomain_pct": round(non_www_sub / n * 100, 2),
        "path_gt0_pct": round(path_gt0 / n * 100, 2),
        "query_gt0_pct": round(query_gt0 / n * 100, 2),
        "suspicious_keyword_pct": round(kw_1 / n * 100, 2),
        "has_ip_pct": round(ip_1 / n * 100, 2),
        "is_https_pct": round(https_1 / n * 100, 2),
        "mean_path_length": round(sum(float(r["path_length"]) for r in rows) / n, 2),
        "mean_query_length": round(sum(float(r["query_length"]) for r in rows) / n, 2),
        "mean_num_subdomains": round(sum(float(r["num_subdomains"]) for r in rows) / n, 3),
    }


def _summarize_visual_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    n = len(rows)
    dark = sum(1 for r in rows if r.get("detected_theme") == "dark")
    res_counts = dict(Counter(r.get("resolution", "unknown") for r in rows))
    src_counts = dict(Counter(r.get("source", "unknown") for r in rows))
    return {
        "count": n,
        "unique_domains": len({r["registered_domain"] for r in rows}),
        "mean_brightness": round(sum(float(r["mean_brightness"]) for r in rows) / n, 2),
        "mean_image_entropy": round(sum(float(r["image_entropy"]) for r in rows) / n, 4),
        "mean_edge_density": round(sum(float(r["edge_density"]) for r in rows) / n, 5),
        "dark_theme_count": dark,
        "light_theme_count": n - dark,
        "resolution_counts": res_counts,
        "source_counts": src_counts,
    }


def build_v3_full_datasets(
    v3_dir: str = DEFAULT_V3_DIR,
    raw_dir: str = RAW_DIR,
    processed_dir: str = PROCESSED_DIR,
    target_total_legit_urls: int = 35000,
    target_total_phish_urls: int = 41000,
    target_total_malware_urls: int = 24000,
    max_phiusiil_to_live_ratio: float | None = 1.5,
    random_state: int = 42,
    near_dup_hamming: int = 6,
) -> dict[str, Any]:
    """Assemble global leakage-free v3 URL, visual, multimodal, and independent eval datasets."""
    os.makedirs(v3_dir, exist_ok=True)
    t_start = datetime.now(timezone.utc)

    # ── 1. Load Visual / Multimodal Records (Benign + Phishing) ──────
    benign_shot_man = os.path.join(v3_dir, "benign_screenshots_manifest.jsonl")
    phish_shot_man = os.path.join(v3_dir, "phishing_screenshots_manifest.jsonl")

    mm_raw_records: list[dict[str, Any]] = []
    mm_domains_seen_cats: dict[str, set[str]] = defaultdict(set)
    mm_low_entropy_excluded = 0
    for man_path in (benign_shot_man, phish_shot_man):
        if os.path.isfile(man_path):
            with open(man_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    dom = extract_registered_domain_psl(rec["url"])
                    if not dom or dom in REGRESSION_HOLDOUT_DOMAINS or dom in KNOWN_CONFLICTING_DOMAINS:
                        continue
                    if rec.get("threat_category") == "legitimate" and is_uncertain_benign_record(rec)[0]:
                        continue
                    ent_val = float((rec.get("visual_features") or {}).get("image_entropy", 0.0))
                    if ent_val < 0.50:
                        mm_low_entropy_excluded += 1
                        continue
                    rec["registered_domain"] = dom
                    mm_raw_records.append(rec)
                    mm_domains_seen_cats[dom].add(rec["threat_category"])

    # ── 2. Load Newly Verified Benign URLs (Excluding Uncertain / Flagged Records) ──
    verified_benign_path = os.path.join(v3_dir, "benign_urls_verified.jsonl")
    uncertain_benign_path = os.path.join(v3_dir, "uncertain_benign_excluded.jsonl")
    live_benign_records: list[dict[str, Any]] = []
    uncertain_benign_records: list[dict[str, Any]] = []
    if os.path.isfile(verified_benign_path):
        with open(verified_benign_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("verification_status") != "verified_benign":
                    continue
                eff_u = rec.get("final_normalized_url") or rec.get("normalized_url")
                dom = extract_registered_domain_psl(eff_u)
                if not dom or dom in REGRESSION_HOLDOUT_DOMAINS or dom in KNOWN_CONFLICTING_DOMAINS:
                    continue
                uncertain, why_unc = is_uncertain_benign_record(rec)
                if uncertain:
                    uncertain_benign_records.append({"url": eff_u, "registered_domain": dom, "reason": why_unc})
                    continue
                live_benign_records.append({
                    "url": eff_u,
                    "registered_domain": dom,
                    "threat_category": "legitimate",
                    "label": 0,
                    "source": rec.get("dataset_provenance", "tranco_cc_by_4_0_live_verified"),
                    "stratum": rec.get("stratum", "unspecified"),
                    "verification_confidence": rec.get("verification_confidence", "provisionally_accepted"),
                    "audit_record": rec,
                })
    with open(uncertain_benign_path, "w", encoding="utf-8") as f_unc:
        for urec in uncertain_benign_records:
            f_unc.write(json.dumps(urec) + "\n")

    # Add screenshot benign URLs if not already in live_benign_records
    live_benign_url_set = {r["url"] for r in live_benign_records}
    for r in mm_raw_records:
        if r["threat_category"] == "legitimate" and r["url"] not in live_benign_url_set:
            live_benign_url_set.add(r["url"])
            live_benign_records.append({
                "url": r["url"],
                "registered_domain": r["registered_domain"],
                "threat_category": "legitimate",
                "label": 0,
                "source": r["source"],
                "stratum": r.get("stratum", "unspecified"),
                "verification_confidence": r.get("verification_confidence", "provisionally_accepted"),
            })

    # ── 3. Load Commercially Compatible Raw Threat & PhiUSIIL Records (Exclude OpenPhish!) ──
    # Note: OpenPhish Community (300 Kaggle rows) is explicitly excluded per licensing requirement.
    phiusiil_legit: list[dict[str, Any]] = []
    phiusiil_phish: list[dict[str, Any]] = []
    phi_path = os.path.join(raw_dir, "phiusiil.csv")
    if os.path.isfile(phi_path):
        with open(phi_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                u = canonical_normalize_url(row.get("URL", ""))
                if not u:
                    continue
                dom = extract_registered_domain_psl(u)
                if not dom or dom in REGRESSION_HOLDOUT_DOMAINS or dom in KNOWN_CONFLICTING_DOMAINS:
                    continue
                if str(row.get("label", "")).strip() == "1":
                    phiusiil_legit.append({
                        "url": u,
                        "registered_domain": dom,
                        "threat_category": "legitimate",
                        "label": 0,
                        "source": "phiusiil_cc_by_4_0",
                        "stratum": "historical_phiusiil_www_root",
                        "verification_confidence": "historical_phiusiil_audited",
                    })
                elif str(row.get("label", "")).strip() == "0":
                    phiusiil_phish.append({
                        "url": u,
                        "registered_domain": dom,
                        "threat_category": "phishing",
                        "label": 1,
                        "source": "phiusiil_cc_by_4_0",
                        "stratum": "phiusiil_phishing",
                        "verification_confidence": "corroborated_phishing_phiusiil",
                    })

    phishtank_phish: list[dict[str, Any]] = []
    pt_path = os.path.join(raw_dir, "phishing.csv")
    if os.path.isfile(pt_path):
        with open(pt_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                if str(row.get("verified", "")).lower() != "yes" or str(row.get("online", "")).lower() != "yes":
                    continue
                u = canonical_normalize_url(row.get("url", ""))
                if not u:
                    continue
                dom = extract_registered_domain_psl(u)
                if not dom or dom in REGRESSION_HOLDOUT_DOMAINS or dom in KNOWN_CONFLICTING_DOMAINS:
                    continue
                phishtank_phish.append({
                    "url": u,
                    "registered_domain": dom,
                    "threat_category": "phishing",
                    "label": 1,
                    "source": "phishtank_verified_online",
                    "stratum": "phishtank_phishing",
                    "verification_confidence": "corroborated_phishing_phishtank",
                })

    urlhaus_malware: list[dict[str, Any]] = []
    openphish_excluded_count = 0
    tranco_unverified_count = 0
    kaggle_path = os.path.join(raw_dir, "kaggle_urls.csv")
    if os.path.isfile(kaggle_path):
        with open(kaggle_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                src = str(row.get("source", "")).strip().lower()
                if src == "openphish":
                    openphish_excluded_count += 1
                    continue
                if src == "tranco":
                    tranco_unverified_count += 1
                    continue
                if src == "urlhaus":
                    u = canonical_normalize_url(row.get("url", ""))
                    if not u:
                        continue
                    dom = extract_registered_domain_psl(u)
                    if not dom or dom in REGRESSION_HOLDOUT_DOMAINS or dom in KNOWN_CONFLICTING_DOMAINS:
                        continue
                    urlhaus_malware.append({
                        "url": u,
                        "registered_domain": dom,
                        "threat_category": "malware_distribution",
                        "label": 2,
                        "source": "urlhaus_cc0",
                        "stratum": "urlhaus_malware",
                        "verification_confidence": "corroborated_malware_urlhaus",
                    })

    # ── 4. Deduplicate & Enforce Target Class Allocations ────────────
    rng = random.Random(random_state)

    def _dedup_url_list(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        dups = 0
        for it in items:
            if it["url"] in seen:
                dups += 1
                continue
            seen.add(it["url"])
            out.append(it)
        return out, dups

    live_benign_records, live_dups = _dedup_url_list(live_benign_records)
    phiusiil_legit, phi_legit_dups = _dedup_url_list(phiusiil_legit)
    phishtank_phish, pt_dups = _dedup_url_list(phishtank_phish)
    phiusiil_phish, phi_phish_dups = _dedup_url_list(phiusiil_phish)
    urlhaus_malware, uh_dups = _dedup_url_list(urlhaus_malware)

    # Cap PhiUSIIL legitimate subset cleanly so live-verified diverse URLs are never swamped
    # by PhiUSIIL's 100% www.+root_path structural bias.
    live_benign_doms = {r["registered_domain"] for r in live_benign_records}
    phiusiil_legit_filtered = [
        r for r in sorted(phiusiil_legit, key=lambda x: x["url"])
        if r["registered_domain"] not in live_benign_doms
    ]
    rng.shuffle(phiusiil_legit_filtered)
    needed_phi_legit = max(0, target_total_legit_urls - len(live_benign_records))
    if max_phiusiil_to_live_ratio is not None and len(live_benign_records) > 0:
        phi_cap_by_ratio = int(round(len(live_benign_records) * max_phiusiil_to_live_ratio))
        needed_phi_legit = min(needed_phi_legit, phi_cap_by_ratio)
    selected_legit = live_benign_records + phiusiil_legit_filtered[:needed_phi_legit]

    # Combine PhishTank (~50% weight) + PhiUSIIL phishing (~50% weight), ensuring multimodal phishing URLs included
    mm_phish_urls = {r["url"]: r for r in mm_raw_records if r["threat_category"] == "phishing"}
    # Build phishing pool: all multimodal phishing URLs first, then balanced PhishTank + PhiUSIIL phishing
    phish_pool_seen: set[str] = set()
    selected_phish: list[dict[str, Any]] = []
    for u, mr in sorted(mm_phish_urls.items()):
        phish_pool_seen.add(u)
        selected_phish.append({
            "url": u,
            "registered_domain": mr["registered_domain"],
            "threat_category": "phishing",
            "label": 1,
            "source": "phishtank_zenodo_23477065",
            "stratum": "phishtank_zenodo_multimodal",
            "verification_confidence": mr.get("verification_confidence", "corroborated_phishing_phishtank_zenodo"),
        })

    pt_sorted = [r for r in sorted(phishtank_phish, key=lambda x: x["url"]) if r["url"] not in phish_pool_seen]
    phi_p_sorted = [r for r in sorted(phiusiil_phish, key=lambda x: x["url"]) if r["url"] not in phish_pool_seen]
    rng.shuffle(pt_sorted)
    rng.shuffle(phi_p_sorted)

    rem_phish = max(0, target_total_phish_urls - len(selected_phish))
    half_pt = min(len(pt_sorted), rem_phish // 2)
    half_phi = min(len(phi_p_sorted), rem_phish - half_pt)
    for r in pt_sorted[:half_pt] + phi_p_sorted[:half_phi]:
        if r["url"] not in phish_pool_seen:
            phish_pool_seen.add(r["url"])
            selected_phish.append(r)
    if len(selected_phish) < target_total_phish_urls:
        for r in phi_p_sorted[half_phi:] + pt_sorted[half_pt:]:
            if len(selected_phish) >= target_total_phish_urls:
                break
            if r["url"] not in phish_pool_seen:
                phish_pool_seen.add(r["url"])
                selected_phish.append(r)

    uh_sorted = sorted(urlhaus_malware, key=lambda x: x["url"])
    rng.shuffle(uh_sorted)
    selected_malware = uh_sorted[:target_total_malware_urls]

    # ── 5. Quarantine ALL Cross-Class Domain Conflicts Globally ──────
    all_url_candidates = selected_legit + selected_phish + selected_malware
    domain_categories: dict[str, set[str]] = defaultdict(set)
    for r in all_url_candidates:
        domain_categories[r["registered_domain"]].add(r["threat_category"])
    for r in mm_raw_records:
        domain_categories[r["registered_domain"]].add(r["threat_category"])

    conflicting_domains = {dom for dom, cats in domain_categories.items() if len(cats) > 1}
    conflict_rows = [
        {"registered_domain": d, "conflicting_categories": ", ".join(sorted(domain_categories[d]))}
        for d in sorted(conflicting_domains)
    ]
    with open(os.path.join(v3_dir, "cross_class_quarantined_conflicts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["registered_domain", "conflicting_categories"])
        w.writeheader()
        w.writerows(conflict_rows)

    clean_url_records = [r for r in all_url_candidates if r["registered_domain"] not in conflicting_domains]
    mm_no_conflict = [r for r in mm_raw_records if r["registered_domain"] not in conflicting_domains]

    # Global combined-corpus exact SHA-256 + perceptual dHash deduplication (prioritizing minority benign class)
    mm_sorted_for_dedup = sorted(
        mm_no_conflict,
        key=lambda r: (0 if r["threat_category"] == "legitimate" else 1, r["registered_domain"], r["url"]),
    )
    seen_mm_sha: set[str] = set()
    seen_mm_dhashes: list[str] = []
    clean_mm_records: list[dict[str, Any]] = []
    mm_global_dups_removed = 0
    for mr in mm_sorted_for_dedup:
        sha = mr.get("screenshot_sha256", "")
        dh = mr.get("perceptual_dhash", "")
        if (sha and sha in seen_mm_sha) or (
            dh and any(dhash_hamming_distance(dh, prev_h) <= near_dup_hamming for prev_h in seen_mm_dhashes)
        ):
            mm_global_dups_removed += 1
            continue
        if sha:
            seen_mm_sha.add(sha)
        if dh:
            seen_mm_dhashes.append(dh)
        clean_mm_records.append(mr)

    # ── 6. Preserve or Reserve Independent Real-World Eval Cohort (~130 Disjoint Domains) ──
    existing_indep_path = os.path.join(v3_dir, "independent_eval_cohort.csv")
    checkpoint_indep_path = os.path.join(PROJECT_ROOT, "datasets", "v3_phase2b_checkpoint", "independent_eval_cohort.csv")
    seed_indep_path = None
    if os.path.isfile(existing_indep_path):
        seed_indep_path = existing_indep_path
    elif os.path.abspath(v3_dir) == os.path.abspath(DEFAULT_V3_DIR) and os.path.isfile(checkpoint_indep_path):
        seed_indep_path = checkpoint_indep_path

    indep_cohort_rows: list[dict[str, Any]] = []
    reserved_indep_doms: set[str] = set()
    if seed_indep_path is not None:
        with open(seed_indep_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                indep_cohort_rows.append(row)
                if row.get("cohort_role") == "independent_disjoint_eval" and row.get("registered_domain"):
                    reserved_indep_doms.add(row["registered_domain"])

    if not reserved_indep_doms:
        mm_domain_set = {r["registered_domain"] for r in clean_mm_records}
        indep_candidates_legit = sorted(
            {r["registered_domain"] for r in clean_url_records if r["threat_category"] == "legitimate" and r["registered_domain"] not in mm_domain_set and r["source"] != "phiusiil_cc_by_4_0"}
        )
        indep_candidates_phish = sorted(
            {r["registered_domain"] for r in clean_url_records if r["threat_category"] == "phishing" and r["registered_domain"] not in mm_domain_set}
        )
        indep_candidates_mal = sorted(
            {r["registered_domain"] for r in clean_url_records if r["threat_category"] == "malware_distribution" and r["registered_domain"] not in mm_domain_set}
        )
        rng.shuffle(indep_candidates_legit)
        rng.shuffle(indep_candidates_phish)
        rng.shuffle(indep_candidates_mal)

        reserved_indep_doms = (
            set(indep_candidates_legit[:50])
            | set(indep_candidates_phish[:50])
            | set(indep_candidates_mal[:30])
        )

        holdout_urls = [
            ("https://claude.ai/", "legitimate", "targeted_regression_holdout"),
            ("https://github.com/", "legitimate", "targeted_regression_holdout"),
            ("https://www.wikipedia.org/", "legitimate", "targeted_regression_holdout"),
            ("https://www.google.com/", "legitimate", "targeted_regression_holdout"),
            ("https://www.microsoft.com/", "legitimate", "targeted_regression_holdout"),
            ("https://tbcpl.lol/", "phishing", "targeted_regression_holdout"),
        ]
        for hu, hcat, hgrp in holdout_urls:
            feats = extract_url_features(hu, feature_version=URL_FEATURE_VERSION_V3)
            row = {
                "url": hu,
                "registered_domain": extract_registered_domain_psl(hu),
                "threat_category": hcat,
                "cohort_role": hgrp,
                "feature_version": URL_FEATURE_VERSION_V3,
            }
            row.update(feats)
            indep_cohort_rows.append(row)

        indep_seen_doms: set[str] = set()
        for r in clean_url_records:
            dom = r["registered_domain"]
            if dom in reserved_indep_doms and dom not in indep_seen_doms:
                indep_seen_doms.add(dom)
                feats = extract_url_features(r["url"], feature_version=URL_FEATURE_VERSION_V3)
                row = {
                    "url": r["url"],
                    "registered_domain": dom,
                    "threat_category": r["threat_category"],
                    "cohort_role": "independent_disjoint_eval",
                    "feature_version": URL_FEATURE_VERSION_V3,
                }
                row.update(feats)
                indep_cohort_rows.append(row)

    final_url_records = [r for r in clean_url_records if r["registered_domain"] not in reserved_indep_doms]
    clean_mm_records = [r for r in clean_mm_records if r["registered_domain"] not in reserved_indep_doms]

    # ── 7. Build Global Registered-Domain Partition (Multimodal First, Then Unified URL) ──
    mm_dom_info: dict[str, tuple[str, int]] = {}
    mm_dom_counts: Counter[str] = Counter()
    mm_dom_cat: dict[str, str] = {}
    for r in clean_mm_records:
        mm_dom_counts[r["registered_domain"]] += 1
        mm_dom_cat[r["registered_domain"]] = r["threat_category"]
    for dom, cnt in mm_dom_counts.items():
        mm_dom_info[dom] = (mm_dom_cat[dom], cnt)

    mm_assignments = _deterministic_three_way_assign(mm_dom_info, 0.70, 0.15, 0.15, random_state=random_state)

    # Combine with all remaining URL domains cleanly under the SAME global partition map
    all_dom_info: dict[str, tuple[str, int]] = {}
    url_dom_counts: Counter[str] = Counter()
    url_dom_cat: dict[str, str] = {}
    for r in final_url_records:
        url_dom_counts[r["registered_domain"]] += 1
        url_dom_cat[r["registered_domain"]] = r["threat_category"]
    for dom, cnt in url_dom_counts.items():
        all_dom_info[dom] = (url_dom_cat[dom], cnt)
    for dom, info in mm_dom_info.items():
        if dom not in all_dom_info:
            all_dom_info[dom] = info

    global_assignments = _deterministic_three_way_assign(
        all_dom_info,
        0.70, 0.15, 0.15,
        random_state=random_state,
        fixed_assignments=mm_assignments,
    )

    with open(os.path.join(v3_dir, "global_domain_partitions.json"), "w", encoding="utf-8") as f:
        json.dump(global_assignments, f, indent=2, sort_keys=True)

    # ── 8. Extract Features and Write URL, Visual & Multimodal Splits ──
    url_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for r in sorted(final_url_records, key=lambda x: (x["registered_domain"], x["url"])):
        part = global_assignments[r["registered_domain"]]
        feats = extract_url_features(r["url"], feature_version=URL_FEATURE_VERSION_V3)
        row = {
            "url": r["url"],
            "registered_domain": r["registered_domain"],
            "threat_category": r["threat_category"],
            "label": r["label"],
            "source": r["source"],
            "stratum": r["stratum"],
            "verification_confidence": r["verification_confidence"],
            "feature_version": URL_FEATURE_VERSION_V3,
        }
        row.update(feats)
        url_splits[part].append(row)

    url_fields = [
        "url", "registered_domain", "threat_category", "label",
        "source", "stratum", "verification_confidence", "feature_version",
    ] + URL_FEATURE_NAMES
    for p, rows in url_splits.items():
        with open(os.path.join(v3_dir, f"url_v3_{p}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=url_fields)
            w.writeheader()
            w.writerows(rows)

    vis_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    mm_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for r in sorted(clean_mm_records, key=lambda x: (x["registered_domain"], x["url"])):
        part = global_assignments[r["registered_domain"]]
        u_feats = extract_url_features(r["url"], feature_version=URL_FEATURE_VERSION_V3)
        v_feats = r["visual_features"]
        fused = fuse_features(u_feats, v_feats)
        meta = {
            "url": r["url"],
            "registered_domain": r["registered_domain"],
            "threat_category": r["threat_category"],
            "label": r["label"],
            "source": r["source"],
            "stratum": r.get("stratum", r["threat_category"]),
            "verification_confidence": r.get("verification_confidence", ""),
            "capture_timestamp": r.get("capture_timestamp", ""),
            "resolution": r.get("resolution", ""),
            "detected_theme": r.get("detected_theme", ""),
            "screenshot_path": r["screenshot_path"],
            "screenshot_sha256": r["screenshot_sha256"],
            "perceptual_dhash": r["perceptual_dhash"],
            "feature_version": URL_FEATURE_VERSION_V3,
        }
        v_row = dict(meta)
        v_row.update({k: v_feats[k] for k in VISUAL_FEATURE_NAMES})
        m_row = dict(meta)
        m_row.update(fused)
        vis_splits[part].append(v_row)
        mm_splits[part].append(m_row)

    meta_cols = [
        "url", "registered_domain", "threat_category", "label", "source", "stratum",
        "verification_confidence", "capture_timestamp", "resolution", "detected_theme",
        "screenshot_path", "screenshot_sha256", "perceptual_dhash", "feature_version",
    ]
    for p in ("train", "val", "test"):
        with open(os.path.join(v3_dir, f"visual_v3_{p}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=meta_cols + VISUAL_FEATURE_NAMES)
            w.writeheader()
            w.writerows(vis_splits[p])
        with open(os.path.join(v3_dir, f"multimodal_v3_{p}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=meta_cols + FUSED_FEATURE_NAMES)
            w.writeheader()
            w.writerows(mm_splits[p])

    # Write independent eval cohort & isolated Tranco unverified candidates
    indep_fields = ["url", "registered_domain", "threat_category", "cohort_role", "feature_version"] + URL_FEATURE_NAMES
    with open(os.path.join(v3_dir, "independent_eval_cohort.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=indep_fields)
        w.writeheader()
        w.writerows(indep_cohort_rows)

    unver_out = os.path.join(v3_dir, "unverified_candidates_retained.jsonl")
    tranco_unver_written = 0
    unver_csv_in = os.path.join(processed_dir, "unverified_candidates.csv")
    if os.path.isfile(unver_csv_in):
        with (
            open(unver_csv_in, "r", encoding="utf-8", errors="replace") as fin,
            open(unver_out, "w", encoding="utf-8") as fout,
        ):
            for r in csv.DictReader(fin):
                fout.write(json.dumps({
                    "url": r.get("url"),
                    "registered_domain": extract_registered_domain_psl(r.get("url", "")),
                    "threat_category": "unverified_candidate",
                    "source": r.get("source", "tranco"),
                    "verification_confidence": "unverified_candidate",
                }) + "\n")
                tranco_unver_written += 1

    # ── 9. Stratified Verification Audit Sample (50 Accepted Benign Records) ──
    live_with_audit = [r["audit_record"] for r in live_benign_records if "audit_record" in r and r["registered_domain"] not in conflicting_domains]
    audit_by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in live_with_audit:
        audit_by_stratum[a.get("stratum", "unspecified")].append(a)
    stratified_audit_sample: list[dict[str, Any]] = []
    for st in sorted(audit_by_stratum.keys()):
        for a in sorted(audit_by_stratum[st], key=lambda x: str(x.get("final_normalized_url", "")))[:6]:
            stratified_audit_sample.append({
                "stratum": a.get("stratum"),
                "original_url": a.get("original_url"),
                "final_url": a.get("final_url"),
                "http_status": a.get("http_status"),
                "tls_verified": a.get("tls_verified"),
                "verification_confidence": a.get("verification_confidence"),
                "title": (a.get("content_verification") or {}).get("title"),
                "visible_text_chars": (a.get("content_verification") or {}).get("visible_text_chars"),
                "verification_timestamp": a.get("verification_timestamp"),
            })
            if len(stratified_audit_sample) >= 50:
                break
        if len(stratified_audit_sample) >= 50:
            break
    with open(os.path.join(v3_dir, "stratified_benign_audit_sample.json"), "w", encoding="utf-8") as f:
        json.dump(stratified_audit_sample, f, indent=2)

    # ── 10. Global Cross-Model Leakage, Historical Test Overlap & dHash Checks ──
    url_dom_sets = {p: {r["registered_domain"] for r in url_splits[p]} for p in ("train", "val", "test")}
    mm_dom_sets = {p: {r["registered_domain"] for r in mm_splits[p]} for p in ("train", "val", "test")}

    cross_leakage = {
        "url_train_val_domain_overlap": len(url_dom_sets["train"] & url_dom_sets["val"]),
        "url_train_test_domain_overlap": len(url_dom_sets["train"] & url_dom_sets["test"]),
        "url_val_test_domain_overlap": len(url_dom_sets["val"] & url_dom_sets["test"]),
        "mm_train_val_domain_overlap": len(mm_dom_sets["train"] & mm_dom_sets["val"]),
        "mm_train_test_domain_overlap": len(mm_dom_sets["train"] & mm_dom_sets["test"]),
        "mm_val_test_domain_overlap": len(mm_dom_sets["val"] & mm_dom_sets["test"]),
        "cross_model_url_train_vs_mm_test_domain_overlap": len(url_dom_sets["train"] & mm_dom_sets["test"]),
        "cross_model_mm_train_vs_url_test_domain_overlap": len(mm_dom_sets["train"] & url_dom_sets["test"]),
        "cross_model_url_train_vs_mm_val_domain_overlap": len(url_dom_sets["train"] & mm_dom_sets["val"]),
        "holdout_overlap_in_any_split": len(
            (url_dom_sets["train"] | url_dom_sets["val"] | url_dom_sets["test"]
             | mm_dom_sets["train"] | mm_dom_sets["val"] | mm_dom_sets["test"]) & REGRESSION_HOLDOUT_DOMAINS
        ),
        "independent_eval_overlap_in_any_split": len(
            (url_dom_sets["train"] | url_dom_sets["val"] | url_dom_sets["test"]
             | mm_dom_sets["train"] | mm_dom_sets["val"] | mm_dom_sets["test"]) & reserved_indep_doms
        ),
    }

    sha_sets = {p: {r["screenshot_sha256"] for r in mm_splits[p]} for p in ("train", "val", "test")}
    cross_sha = (
        len(sha_sets["train"] & sha_sets["val"])
        + len(sha_sets["train"] & sha_sets["test"])
        + len(sha_sets["val"] & sha_sets["test"])
    )
    dhash_pairs = 0
    for p1, p2 in (("train", "val"), ("train", "test"), ("val", "test")):
        for r1 in mm_splits[p1]:
            for r2 in mm_splits[p2]:
                if dhash_hamming_distance(r1["perceptual_dhash"], r2["perceptual_dhash"]) <= near_dup_hamming:
                    dhash_pairs += 1

    base_url_test_doms, base_mm_test_doms = _load_historical_test_domains(processed_dir=processed_dir)
    historical_overlap = {
        "baseline_url_test_unique_domains": len(base_url_test_doms),
        "v3_url_train_overlapping_baseline_url_test_domains": len(url_dom_sets["train"] & base_url_test_doms),
        "v3_url_train_pct_of_baseline_url_test": round(
            len(url_dom_sets["train"] & base_url_test_doms) / max(1, len(base_url_test_doms)) * 100, 2
        ),
        "baseline_multimodal_test_unique_domains": len(base_mm_test_doms),
        "v3_mm_train_overlapping_baseline_mm_test_domains": len(mm_dom_sets["train"] & base_mm_test_doms),
    }

    # Quarantine & storage statistics
    quarantine_reasons = Counter()
    q_path = os.path.join(v3_dir, "benign_urls_quarantined.jsonl")
    if os.path.isfile(q_path):
        with open(q_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    reason = str(rec.get("rejection_reason", "unknown")).split(":")[0].strip()
                    quarantine_reasons[f"{rec.get('verification_status')}:{reason}"] += 1

    all_url_rows = url_splits["train"] + url_splits["val"] + url_splits["test"]
    all_mm_rows = mm_splits["train"] + mm_splits["val"] + mm_splits["test"]

    # File hashes & storage footprint
    artifact_hashes = {}
    v3_total_bytes = 0
    for root, _, files in os.walk(v3_dir):
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            sz = os.path.getsize(fp)
            v3_total_bytes += sz
            if root == v3_dir and fn.endswith((".csv", ".json", ".jsonl")) and fn != "quality_gate_report.json":
                artifact_hashes[fn] = compute_sha256_file(fp)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "feature_version": URL_FEATURE_VERSION_V3,
        "licensing_and_exclusions": {
            "openphish_community_excluded": openphish_excluded_count,
            "tranco_raw_unverified_excluded_from_supervised": tranco_unverified_count,
            "unverified_candidates_retained_separately": tranco_unver_written,
            "uncertain_benign_excluded": len(uncertain_benign_records),
            "mm_low_entropy_excluded": mm_low_entropy_excluded,
            "regression_holdouts_excluded": sorted(REGRESSION_HOLDOUT_DOMAINS),
            "unavailable_reputation_services": UNAVAILABLE_REPUTATION_SERVICES,
        },
        "url_dataset_summary": {
            "total_rows": len(all_url_rows),
            "split_counts": {p: len(url_splits[p]) for p in ("train", "val", "test")},
            "class_counts": dict(Counter(r["threat_category"] for r in all_url_rows)),
            "source_counts": dict(Counter(r["source"] for r in all_url_rows)),
            "verification_confidence_counts": dict(Counter(r["verification_confidence"] for r in all_url_rows)),
            "by_class_lexical_shapes": {
                cat: _summarize_url_subset([r for r in all_url_rows if r["threat_category"] == cat])
                for cat in ("legitimate", "phishing", "malware_distribution")
            },
        },
        "multimodal_dataset_summary": {
            "total_rows": len(all_mm_rows),
            "split_counts": {p: len(mm_splits[p]) for p in ("train", "val", "test")},
            "class_counts": dict(Counter(r["threat_category"] for r in all_mm_rows)),
            "source_counts": dict(Counter(r["source"] for r in all_mm_rows)),
            "verification_confidence_counts": dict(Counter(r["verification_confidence"] for r in all_mm_rows)),
            "by_class_visual_summary": {
                cat: _summarize_visual_subset([r for r in all_mm_rows if r["threat_category"] == cat])
                for cat in ("legitimate", "phishing")
            },
            "by_class_lexical_shapes": {
                cat: _summarize_url_subset([r for r in all_mm_rows if r["threat_category"] == cat])
                for cat in ("legitimate", "phishing")
            },
        },
        "independent_eval_cohort": {
            "total_rows": len(indep_cohort_rows),
            "role_counts": dict(Counter(r["cohort_role"] for r in indep_cohort_rows)),
            "class_counts": dict(Counter(r["threat_category"] for r in indep_cohort_rows)),
        },
        "dedup_and_conflicts": {
            "live_benign_url_dups_removed": live_dups,
            "phiusiil_legit_url_dups_removed": phi_legit_dups,
            "phishtank_url_dups_removed": pt_dups,
            "phiusiil_phish_url_dups_removed": phi_phish_dups,
            "urlhaus_url_dups_removed": uh_dups,
            "mm_global_sha_or_dhash_dups_removed": mm_global_dups_removed,
            "cross_class_domains_quarantined": len(conflicting_domains),
            "quarantine_reason_top20": dict(quarantine_reasons.most_common(20)),
        },
        "leakage_checks": {
            **cross_leakage,
            "mm_cross_split_sha256_overlap": cross_sha,
            "mm_cross_split_dhash_near_dup_pairs": dhash_pairs,
            "historical_baseline_overlap": historical_overlap,
        },
        "storage_and_hashes": {
            "v3_directory_total_bytes": v3_total_bytes,
            "v3_directory_total_mb": round(v3_total_bytes / 1024 / 1024, 2),
            "artifact_sha256_manifest": artifact_hashes,
        },
    }

    with open(os.path.join(v3_dir, "quality_gate_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Build Phase 2B v3 datasets and quality report.")
    parser.add_argument("--v3-dir", default=DEFAULT_V3_DIR)
    parser.add_argument("--target-legit", type=int, default=35000)
    parser.add_argument("--target-phish", type=int, default=41000)
    parser.add_argument("--target-malware", type=int, default=24000)
    parser.add_argument("--max-phiusiil-ratio", type=float, default=1.5)
    args = parser.parse_args()
    res = build_v3_full_datasets(
        v3_dir=args.v3_dir,
        target_total_legit_urls=args.target_legit,
        target_total_phish_urls=args.target_phish,
        target_total_malware_urls=args.target_malware,
        max_phiusiil_to_live_ratio=args.max_phiusiil_ratio,
    )
    print(json.dumps(res, indent=2))

