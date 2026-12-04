"""
Tests for PhishGuard Phase 2C Scaling, CDP Safety Guards, Uncertainty Exclusions,
and Symmetric Visual Entropy Quality Gates.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.scripts.acquire_v3_screenshots import (
    _finalize_captured_image,
    is_safe_navigation_target,
    is_uncertain_benign_record,
    select_stratified_benign_targets,
)


class TestUncertaintyAndMirrorGate:
    def test_flags_archive_mirrors_and_very_thin_non_login_html(self):
        unc, why = is_uncertain_benign_record({
            "registered_domain": "archive.is",
            "final_registered_domain": "archive.is",
            "content_verification": {"visible_text_chars": 1227, "has_password_input": False},
        })
        assert unc is True
        assert "archive" in (why or "")

        unc2, why2 = is_uncertain_benign_record({
            "registered_domain": "duckduckgo.com",
            "content_verification": {"visible_text_chars": 72, "has_password_input": False},
        })
        assert unc2 is True
        assert "very_thin" in (why2 or "")

        # Substantive page >= 300 chars or explicit password form passes uncertainty check
        ok, _ = is_uncertain_benign_record({
            "registered_domain": "example.org",
            "content_verification": {"visible_text_chars": 450, "has_password_input": False},
        })
        assert ok is False

        ok_login, _ = is_uncertain_benign_record({
            "registered_domain": "auth-example.org",
            "content_verification": {"visible_text_chars": 210, "has_password_input": True},
        })
        assert ok_login is False

    def test_select_stratified_excludes_uncertain_by_default(self, tmp_path):
        ver_p = tmp_path / "benign_urls_verified.jsonl"
        rows = [
            {
                "final_normalized_url": "https://archive.is/faq",
                "registered_domain": "archive.is",
                "verification_status": "verified_benign",
                "stratum": "docs_support_page",
                "content_verification": {"visible_text_chars": 553, "has_password_input": False},
            },
            {
                "final_normalized_url": "https://clean-site.org/docs",
                "registered_domain": "clean-site.org",
                "verification_status": "verified_benign",
                "stratum": "docs_support_page",
                "content_verification": {"visible_text_chars": 1500, "has_password_input": False},
            },
        ]
        ver_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        sel = select_stratified_benign_targets(str(ver_p), max_targets=10, exclude_uncertain=True)
        assert [r["final_normalized_url"] for r in sel] == ["https://clean-site.org/docs"]


class TestCDPSafetyNavigationGuards:
    @pytest.mark.parametrize("bad_url", [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://127.0.0.1:8080/",
        "http://169.254.169.254/latest/meta-data/",
        "https://10.0.0.1/admin",
        "https://192.168.1.1/",
        "http://localhost/secret",
        "https://github.com/login",
        "https://sub.claude.ai/",
    ])
    def test_rejects_unsafe_or_holdout_destinations(self, bad_url):
        safe, reason = is_safe_navigation_target(bad_url)
        assert safe is False
        assert reason is not None

    def test_rejects_cross_domain_redirect(self):
        safe, reason = is_safe_navigation_target("https://evil-redir.org/login", expected_reg_domain="example.org")
        assert safe is False
        assert "cross_domain_redirect" in (reason or "")

    def test_allows_same_registered_domain_subdomain(self):
        safe, reason = is_safe_navigation_target("https://login.example.org/auth", expected_reg_domain="example.org")
        assert safe is True
        assert reason is None


class TestSymmetricVisualEntropyGate:
    def test_rejects_low_entropy_1080p_stub_and_accepts_textured_page(self, tmp_path):
        # Nearly solid white 1920x1080 image with tiny dark bar (passes edge>0.0005, fails entropy<0.50)
        stub = np.full((1080, 1920, 3), 254, dtype=np.uint8)
        stub[100:130, 100:600] = 20
        out_stub = str(tmp_path / "stub.png")
        res_stub = _finalize_captured_image(
            stub, None, out_stub, {"original_url": "https://stub.org/"}, "https://stub.org/", "stub.org", min_entropy=0.50
        )
        assert res_stub["status"] in ("rejected_blank", "rejected_low_entropy")

        # Multi-tonal textured 1920x1080 page (high entropy + edges)
        rng = np.random.default_rng(42)
        rich = rng.integers(30, 230, size=(1080, 1920, 3), dtype=np.uint8)
        import cv2
        ok, buf = cv2.imencode(".png", rich)
        assert ok
        out_rich = str(tmp_path / "rich.png")
        res_rich = _finalize_captured_image(
            rich, buf.tobytes(), out_rich, {"original_url": "https://rich.org/"}, "https://rich.org/", "rich.org", min_entropy=0.50
        )
        assert res_rich["status"] == "captured"
        assert res_rich["resolution"] == "1920x1080"
        assert res_rich["visual_features"]["image_entropy"] >= 0.50

