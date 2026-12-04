"""
Tests for PhishGuard Phase 2B Resumable Acquisition, Global Partitioning, and Quality Gates.
"""

from __future__ import annotations

import csv
import json
import os
import sys

import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.scripts.acquire_v3_benign_urls import (
    _classify_url_stratum,
    extract_internal_diverse_links,
)
from datasets.scripts.acquire_v3_screenshots import select_stratified_benign_targets
from datasets.scripts.benign_verification_pipeline import REGRESSION_HOLDOUT_DOMAINS
from datasets.scripts.prepare_v3_full_datasets import _deterministic_three_way_assign, build_v3_full_datasets


class TestInternalLinkDiscoveryAndStrata:
    def test_classify_url_stratum_covers_required_categories(self):
        assert _classify_url_stratum("https://stripe.com/") == "bare_apex"
        assert _classify_url_stratum("https://www.python.org/") == "www_root"
        assert _classify_url_stratum("https://docs.python.org/") == "non_www_subdomain"
        assert _classify_url_stratum("https://example.org/users/login") == "auth_login_page"
        assert _classify_url_stratum("https://example.org/pricing") == "pricing_product_page"
        assert _classify_url_stratum("https://example.org/docs/guide") == "docs_support_page"
        assert _classify_url_stratum("https://example.org/search?q=ml") == "query_string"
        assert _classify_url_stratum("https://bbc.co.uk/") == "multipart_public_suffix"

    def test_extract_internal_diverse_links_same_domain_only(self):
        html = """
        <html><body>
          <a href="/login">Login</a>
          <a href="/pricing">Pricing</a>
          <a href="/docs/api">Docs</a>
          <a href="/search?q=test">Search</a>
          <a href="https://external-evil.xyz/phish">External</a>
          <a href="https://docs.example.org/guide">Subdomain</a>
          <a href="/static/logo.png">PNG</a>
        </body></html>
        """
        links = extract_internal_diverse_links("https://example.org/", html, "example.org", max_links=4)
        urls = [u for u, _ in links]
        strata = {s for _, s in links}
        assert len(urls) == 4
        assert all("external-evil.xyz" not in u for u in urls)
        assert all(".png" not in u for u in urls)
        assert "auth_login_page" in strata
        assert "pricing_product_page" in strata
        assert "docs_support_page" in strata


class TestStratifiedScreenshotSelection:
    def test_excludes_holdouts_and_respects_domain_cap(self, tmp_path):
        ver_jsonl = tmp_path / "benign_urls_verified.jsonl"
        rows = [
            {
                "normalized_url": "https://claude.ai/",
                "final_normalized_url": "https://claude.ai",
                "registered_domain": "claude.ai",
                "verification_status": "verified_benign",
                "stratum": "bare_apex",
                "verification_confidence": "corroborated_benign",
            },
            {
                "normalized_url": "https://safe-example.org/",
                "final_normalized_url": "https://safe-example.org",
                "registered_domain": "safe-example.org",
                "verification_status": "verified_benign",
                "stratum": "bare_apex",
                "verification_confidence": "corroborated_benign",
            },
            {
                "normalized_url": "https://safe-example.org/login",
                "final_normalized_url": "https://safe-example.org/login",
                "registered_domain": "safe-example.org",
                "verification_status": "verified_benign",
                "stratum": "auth_login_page",
                "verification_confidence": "provisionally_accepted",
            },
            {
                "normalized_url": "https://safe-example.org/pricing",
                "final_normalized_url": "https://safe-example.org/pricing",
                "registered_domain": "safe-example.org",
                "verification_status": "verified_benign",
                "stratum": "pricing_product_page",
                "verification_confidence": "provisionally_accepted",
            },
        ]
        ver_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        sel = select_stratified_benign_targets(str(ver_jsonl), max_targets=10, max_per_domain=2)
        sel_urls = [r["final_normalized_url"] for r in sel]
        assert "https://claude.ai" not in sel_urls
        assert sum(1 for r in sel if r["registered_domain"] == "safe-example.org") == 2


class TestGlobalPartitionAndAssembly:
    def test_deterministic_three_way_assign_preserves_fixed_domains(self):
        mm_groups = {f"mm-dom-{i}.org": ("legitimate" if i % 2 == 0 else "phishing", 1) for i in range(20)}
        fixed = _deterministic_three_way_assign(mm_groups, 0.70, 0.15, 0.15, random_state=42)

        all_groups = dict(mm_groups)
        for i in range(40):
            all_groups[f"url-dom-{i}.net"] = ("legitimate" if i % 2 == 0 else "phishing", 2)

        global1 = _deterministic_three_way_assign(all_groups, 0.70, 0.15, 0.15, random_state=42, fixed_assignments=fixed)
        global2 = _deterministic_three_way_assign(all_groups, 0.70, 0.15, 0.15, random_state=42, fixed_assignments=fixed)
        assert global1 == global2
        for dom, part in fixed.items():
            assert global1[dom] == part

    def test_build_v3_full_datasets_isolation_and_conflict_quarantine(self, tmp_path):
        v3_dir = tmp_path / "v3"
        raw_dir = tmp_path / "raw"
        proc_dir = tmp_path / "processed"
        v3_dir.mkdir()
        raw_dir.mkdir()
        proc_dir.mkdir()

        # Minimal isolated synthetic raw feeds (avoiding 335k-row disk read inside unit tests)
        with open(raw_dir / "phiusiil.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["URL", "label"])
            for i in range(25):
                w.writerow([f"https://www.phi-legit-{i}.org", "1"])
            for i in range(25):
                w.writerow([f"http://phi-phish-{i}.xyz/login", "0"])

        with open(raw_dir / "phishing.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["phish_id", "url", "phish_detail_url", "submission_time", "verified", "verification_time", "online", "target"])
            for i in range(20):
                w.writerow([str(i), f"https://pt-phish-{i}.net/signin", "", "", "yes", "", "yes", "Other"])
            # Cross-class conflict domain also present in live verified benign
            w.writerow(["999", "https://clean-benign-0.org/bad", "", "", "yes", "", "yes", "Other"])

        with open(raw_dir / "kaggle_urls.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["url", "label", "source"])
            for i in range(20):
                w.writerow([f"http://192.0.2.{i + 10}:8080/drop.bin", "1", "urlhaus"])
            # Non-commercial OpenPhish sample must be excluded cleanly
            w.writerow(["https://openphish-noncomm.xyz/auth", "1", "openphish"])

        # Synthetic verified benign URLs including a holdout and the conflicting clean-benign-0.org
        benign_rows = []
        for i in range(20):
            benign_rows.append({
                "original_url": f"https://clean-benign-{i}.org/",
                "final_normalized_url": f"https://clean-benign-{i}.org",
                "registered_domain": f"clean-benign-{i}.org",
                "verification_status": "verified_benign",
                "stratum": "bare_apex",
                "verification_confidence": "corroborated_benign",
                "dataset_provenance": "tranco_cc_by_4_0_live_verified",
                "http_status": 200,
                "tls_verified": True,
                "content_verification": {"title": f"Site {i}", "visible_text_chars": 300},
                "verification_timestamp": "2026-12-04T12:00:00Z",
            })
        benign_rows.append({
            "original_url": "https://github.com/",
            "final_normalized_url": "https://github.com",
            "registered_domain": "github.com",
            "verification_status": "verified_benign",
            "stratum": "bare_apex",
            "verification_confidence": "corroborated_benign",
        })
        (v3_dir / "benign_urls_verified.jsonl").write_text(
            "\n".join(json.dumps(r) for r in benign_rows) + "\n", encoding="utf-8"
        )

        report = build_v3_full_datasets(
            v3_dir=str(v3_dir),
            raw_dir=str(raw_dir),
            processed_dir=str(proc_dir),
            target_total_legit_urls=40,
            target_total_phish_urls=40,
            target_total_malware_urls=40,
            random_state=42,
        )
        assert report["leakage_checks"]["holdout_overlap_in_any_split"] == 0
        assert report["leakage_checks"]["url_train_test_domain_overlap"] == 0
        assert report["leakage_checks"]["url_train_val_domain_overlap"] == 0
        assert report["leakage_checks"]["url_val_test_domain_overlap"] == 0
        assert report["licensing_and_exclusions"]["openphish_community_excluded"] == 1
        assert report["dedup_and_conflicts"]["cross_class_domains_quarantined"] >= 1

        # Ensure regression holdouts & OpenPhish never appear in url_v3_train/val/test
        for part in ("train", "val", "test"):
            with open(v3_dir / f"url_v3_{part}.csv", "r", encoding="utf-8") as f:
                rows_p = list(csv.DictReader(f))
            doms = {r["registered_domain"] for r in rows_p}
            urls = {r["url"] for r in rows_p}
            assert doms.isdisjoint(REGRESSION_HOLDOUT_DOMAINS)
            assert "clean-benign-0.org" not in doms
            assert "https://openphish-noncomm.xyz/auth" not in urls
