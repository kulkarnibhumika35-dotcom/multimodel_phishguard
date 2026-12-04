"""
Tests for PhishGuard Phase 2 Benign Verification, Visual Hashing, and 3-Way Pilot Split Pipeline.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.scripts.benign_verification_pipeline import (
    REGRESSION_HOLDOUT_DOMAINS,
    UNAVAILABLE_REPUTATION_SERVICES,
    LocalThreatFeedIndex,
    check_html_content_substance,
    verify_benign_url,
)
from datasets.scripts.prepare_v3_multimodal_pilot import (
    compute_perceptual_dhash,
    dhash_hamming_distance,
    split_three_way_by_registered_domain,
)


class TestContentSubstanceChecks:
    def test_rejects_parked_domain(self):
        html = """
        <html lang="en"><head><title>example.com - This domain is for sale</title></head>
        <body><h1>Buy this domain today!</h1><p>This domain may be for sale at SedoParking.</p></body></html>
        """
        res = check_html_content_substance(html)
        assert res["content_passed"] is False
        assert res["matched_rejection_category"] == "parked_or_for_sale"

    def test_rejects_interstitial_challenge(self):
        html = """
        <html><head><title>Just a moment...</title></head>
        <body><p>Enable JavaScript and cookies to continue</p></body></html>
        """
        res = check_html_content_substance(html)
        assert res["content_passed"] is False
        assert res["matched_rejection_category"] == "error_or_interstitial_challenge"

    def test_rejects_thin_empty_page(self):
        html = "<html><head><title>Empty</title></head><body><p>OK</p></body></html>"
        res = check_html_content_substance(html)
        assert res["content_passed"] is False
        assert res["matched_rejection_category"] == "empty_or_thin_page"

    def test_accepts_substantive_benign_page(self):
        links = "".join(f"<a href='/p{i}'>Link {i}</a>" for i in range(5))
        body = "Documentation and official developer guide covering architecture, API references, tutorials, and guides. " * 4
        html = f"""
        <html lang="en"><head><title>Official Developer Docs</title></head>
        <body><header><nav>{links}</nav></header><main><article><p>{body}</p></article></main></body></html>
        """
        res = check_html_content_substance(html)
        assert res["content_passed"] is True
        assert res["matched_rejection_category"] is None
        assert res["visible_text_chars"] >= 120


class TestVerifyBenignURL:
    def test_excludes_regression_holdouts_from_training(self):
        for dom in REGRESSION_HOLDOUT_DOMAINS:
            res = verify_benign_url({"url": f"https://{dom}/", "stratum": "holdout_test"})
            assert res["verification_status"] == "excluded_regression_holdout"
            assert res["label_assigned"] is None

    def test_quarantines_cross_domain_redirect_and_preserves_unavailable_notice(self):
        mock_resp = SimpleNamespace(
            status_code=200,
            url="https://unrelated-parked-target.xyz/landing",
            history=[SimpleNamespace(url="https://original-site.org/", status_code=302)],
            headers={"Content-Type": "text/html; charset=utf-8"},
            text="<html><head><title>Long valid title here</title></head><body>" + ("x " * 150) + "</body></html>",
        )
        with (
            patch("datasets.scripts.benign_verification_pipeline._check_tls_certificate", return_value=(True, None)),
            patch("datasets.scripts.benign_verification_pipeline.requests.get", return_value=mock_resp),
        ):
            res = verify_benign_url({"url": "https://original-site.org/", "stratum": "bare_apex"})
            assert res["verification_status"] == "quarantined"
            assert "Cross-domain redirect" in res["rejection_reason"]
            assert res["reputation_checks"]["unavailable_external_services"] == UNAVAILABLE_REPUTATION_SERVICES

    def test_accepts_verified_same_domain_page_with_evidence(self):
        links = "".join(f"<a href='/sec{i}'>Section {i}</a>" for i in range(4))
        html = (
            "<!doctype html><html lang='en'><head><title>Example Org Docs</title></head>"
            f"<body><nav>{links}</nav><main><p>" + ("Verified developer platform documentation content. " * 5) + "</p></main></body></html>"
        )
        mock_resp = SimpleNamespace(
            status_code=200,
            url="https://verified-docs.example.org/guide",
            history=[],
            headers={"Content-Type": "text/html"},
            text=html,
        )
        with (
            patch("datasets.scripts.benign_verification_pipeline._check_tls_certificate", return_value=(True, None)),
            patch("datasets.scripts.benign_verification_pipeline.requests.get", return_value=mock_resp),
        ):
            res = verify_benign_url({"url": "https://verified-docs.example.org/guide", "stratum": "non_www_subdomain"})
            assert res["verification_status"] == "verified_benign"
            assert res["label_assigned"] == "legitimate"
            assert res["tls_verified"] is True
            assert res["http_status"] == 200
            assert res["content_verification"]["content_passed"] is True
            assert res["verification_timestamp"] is not None

    def test_quarantines_local_threat_feed_match(self, tmp_path):
        pt_csv = tmp_path / "phish.csv"
        pt_csv.write_text(
            "phish_id,url,phish_detail_url,submission_time,verified,verification_time,online,target\n"
            "1,https://compromised-portal.org/login,http://pt/1,2026-11-01,yes,2026-11-01,yes,Other\n",
            encoding="utf-8",
        )
        idx = LocalThreatFeedIndex(phishtank_path=str(pt_csv), kaggle_path="")
        res = verify_benign_url(
            {"url": "https://compromised-portal.org/login", "stratum": "auth_login_page"},
            threat_index=idx,
        )
        assert res["verification_status"] == "quarantined"
        assert "phishtank" in res["reputation_checks"]["exact_url_threat_hits"]


class TestVisualHashingAndThreeWaySplit:
    def test_perceptual_dhash_identical_and_minor_change_vs_distinct(self):
        img1 = np.zeros((160, 240, 3), dtype=np.uint8)
        for x in range(240):
            img1[:, x, :] = x % 256
        img1_noise = img1.copy()
        img1_noise[0:5, 0:5] = 255

        img2 = np.full((160, 240, 3), 240, dtype=np.uint8)
        img2[:, :120, :] = 10

        h1 = compute_perceptual_dhash(img1)
        h1_noise = compute_perceptual_dhash(img1_noise)
        h2 = compute_perceptual_dhash(img2)

        assert len(h1) == 16
        assert dhash_hamming_distance(h1, h1_noise) <= 4
        assert dhash_hamming_distance(h1, h2) > 6

    def test_three_way_split_zero_leakage_and_hashseed_reproducible(self):
        script = (
            "import json; "
            "from datasets.scripts.prepare_v3_multimodal_pilot import split_three_way_by_registered_domain; "
            "recs = ["
            "{'url': f'https://benign-{i}.org/', 'registered_domain': f'benign-{i}.org', 'threat_category': 'legitimate', 'screenshot_sha256': f'b{i}', 'perceptual_dhash': f'{i:016x}'} "
            "for i in range(10)"
            "] + ["
            "{'url': f'http://phish-{i}.xyz/login', 'registered_domain': f'phish-{i}.xyz', 'threat_category': 'phishing', 'screenshot_sha256': f'p{i}', 'perceptual_dhash': f'{(100+i):016x}'} "
            "for i in range(10)"
            "]; "
            "tr, va, te, aud = split_three_way_by_registered_domain(recs, 0.70, 0.15, 0.15, random_state=42); "
            "print(json.dumps({'tr': [r['url'] for r in tr], 'va': [r['url'] for r in va], 'te': [r['url'] for r in te], 'aud': aud}))"
        )
        outputs = []
        for seed in ("0", "42", "77777"):
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = seed
            out = subprocess.check_output(
                [sys.executable, "-c", script],
                cwd=PROJECT_ROOT,
                env=env,
                text=True,
            ).strip()
            data = json.loads(out)
            assert data["aud"]["cross_split_domain_overlap"] == 0
            assert data["aud"]["cross_split_sha256_overlap"] == 0
            assert len(data["tr"]) > 0 and len(data["va"]) > 0 and len(data["te"]) > 0
            outputs.append(out)

        assert len(set(outputs)) == 1

