"""Unit tests for ml.features.url_features.extract_url_features."""

import sys
import os

# Ensure the project root is on sys.path so `ml` is importable.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import pytest
from ml.features.public_suffix import (
    count_subdomains_psl,
    extract_registered_domain_psl,
    get_default_psl_resolver,
)
from ml.features.url_features import (
    CURRENT_URL_FEATURE_VERSION,
    URL_FEATURE_VERSION_LEGACY,
    URL_FEATURE_VERSION_STRICT_IP,
    URL_FEATURE_VERSION_V3,
    assert_feature_version_compatibility,
    extract_url_features,
    FEATURE_NAMES,
    is_ip_address_hostname,
    resolve_model_feature_version,
)


# ── Helpers ─────────────────────────────────────────────────────

def _assert_all_keys(features: dict):
    """Every call must return exactly the 20 canonical keys."""
    assert set(features.keys()) == set(FEATURE_NAMES)
    assert len(features) == 20


def _assert_all_numeric(features: dict):
    """Every value must be int or float."""
    for key, val in features.items():
        assert isinstance(val, (int, float)), f"{key} is {type(val)}"


# ── 1. Legitimate URL ──────────────────────────────────────────

class TestLegitimateURL:
    URL = "https://www.google.com/search?q=openai&lang=en"

    def test_returns_all_features(self):
        f = extract_url_features(self.URL)
        _assert_all_keys(f)
        _assert_all_numeric(f)

    def test_url_length(self):
        f = extract_url_features(self.URL)
        assert f["url_length"] == len(self.URL)

    def test_is_https(self):
        f = extract_url_features(self.URL)
        assert f["is_https"] == 1

    def test_no_ip_address(self):
        f = extract_url_features(self.URL)
        assert f["has_ip_address"] == 0

    def test_no_suspicious_tld(self):
        f = extract_url_features(self.URL)
        assert f["has_suspicious_tld"] == 0

    def test_no_suspicious_keyword(self):
        f = extract_url_features(self.URL)
        assert f["has_suspicious_keyword"] == 0

    def test_num_subdomains(self):
        f = extract_url_features(self.URL)
        # www.google.com → 1 subdomain
        assert f["num_subdomains"] == 1

    def test_query_length(self):
        f = extract_url_features(self.URL)
        # query = "q=openai&lang=en"
        assert f["query_length"] == len("q=openai&lang=en")

    def test_character_counts(self):
        f = extract_url_features(self.URL)
        assert f["num_dots"] == self.URL.count(".")
        assert f["num_slashes"] == self.URL.count("/")
        assert f["num_question_marks"] == 1
        assert f["num_ampersands"] == 1
        assert f["num_equals"] == 2

    def test_entropy_positive(self):
        f = extract_url_features(self.URL)
        assert f["url_entropy"] > 0


# ── 2. Suspicious / Phishing URL ──────────────────────────────

class TestSuspiciousURL:
    URL = "http://192.168.1.1/login/verify-account?user=admin&pass=1234"

    def test_returns_all_features(self):
        f = extract_url_features(self.URL)
        _assert_all_keys(f)
        _assert_all_numeric(f)

    def test_is_not_https(self):
        f = extract_url_features(self.URL)
        assert f["is_https"] == 0

    def test_has_ip_address(self):
        f = extract_url_features(self.URL)
        assert f["has_ip_address"] == 1

    def test_has_suspicious_keyword(self):
        f = extract_url_features(self.URL)
        # "login" and "verify" are both in the URL
        assert f["has_suspicious_keyword"] == 1

    def test_many_digits(self):
        f = extract_url_features(self.URL)
        assert f["num_digits"] >= 10  # IP digits + 1234

    def test_suspicious_tld_detection(self):
        f = extract_url_features("http://evil-site.xyz/free-prize")
        assert f["has_suspicious_tld"] == 1
        assert f["has_suspicious_keyword"] == 1  # "free" + "prize"

    def test_deep_subdomains(self):
        f = extract_url_features("http://a.b.c.d.example.com/phish")
        # a.b.c.d.example.com → 4 subdomains
        assert f["num_subdomains"] == 4


# ── 3. Malformed URLs ──────────────────────────────────────────

class TestMalformedURL:
    def test_no_scheme(self):
        f = extract_url_features("example.com/path")
        _assert_all_keys(f)
        assert f["url_length"] > 0
        assert f["hostname_length"] > 0

    def test_garbage_string(self):
        f = extract_url_features("not-a-url-at-all")
        _assert_all_keys(f)
        _assert_all_numeric(f)

    def test_only_scheme(self):
        f = extract_url_features("https://")
        _assert_all_keys(f)
        assert f["hostname_length"] == 0

    def test_special_characters(self):
        f = extract_url_features("http://exam%20ple.com/a@b?c=d&e=f#g")
        _assert_all_keys(f)
        _assert_all_numeric(f)
        assert f["num_percent"] >= 1
        assert f["num_at"] >= 1


# ── 4. Empty / None / Invalid Input ───────────────────────────

class TestEmptyInput:
    def test_empty_string(self):
        f = extract_url_features("")
        _assert_all_keys(f)
        assert all(v == 0 or v == 0.0 for v in f.values())

    def test_none(self):
        f = extract_url_features(None)
        _assert_all_keys(f)
        assert all(v == 0 or v == 0.0 for v in f.values())

    def test_whitespace_only(self):
        f = extract_url_features("   ")
        _assert_all_keys(f)
        assert all(v == 0 or v == 0.0 for v in f.values())

    def test_non_string_input(self):
        f = extract_url_features(12345)
        _assert_all_keys(f)
        assert all(v == 0 or v == 0.0 for v in f.values())


# ── 5. Specific Feature Values ─────────────────────────────────

class TestSpecificValues:
    def test_path_length(self):
        f = extract_url_features("https://example.com/a/long/nested/path")
        assert f["path_length"] == len("/a/long/nested/path")

    def test_query_length_no_query(self):
        f = extract_url_features("https://example.com/page")
        assert f["query_length"] == 0

    def test_http_vs_https(self):
        f_http = extract_url_features("http://example.com")
        f_https = extract_url_features("https://example.com")
        assert f_http["is_https"] == 0
        assert f_https["is_https"] == 1

    def test_hyphens_and_underscores(self):
        f = extract_url_features("http://my-site_test.com/path-a_b")
        assert f["num_hyphens"] == 2
        assert f["num_underscores"] == 2

    def test_entropy_single_char(self):
        # A URL of repeated chars has entropy 0 ... but real URLs won't be
        # all-same-char.  A short varied URL has nonzero entropy.
        f = extract_url_features("aaa")
        assert f["url_entropy"] == 0.0

    def test_feature_count_is_20(self):
        f = extract_url_features("https://test.com")
        assert len(f) == 20


# ── 6. Strict IP Detection & Feature-Version Compatibility ──────

class TestStrictIPAddressDetection:
    def test_live_and_hex_domains_not_flagged_as_ip(self):
        """Regression tests: hex characters in domain labels must not match has_ip_address."""
        non_ip_urls = [
            "https://claude.ai/",
            "https://github.com/",
            "https://www.wikipedia.org/",
            "https://tbcpl.lol/",
            "https://deadbeef.example.com/login",
            "https://cafe.de/",
            "https://a1b2.com/path",
            "https://ab.cd.ef/",
            "https://example.com:8443/path",
        ]
        for u in non_ip_urls:
            feats = extract_url_features(u)
            assert feats["has_ip_address"] == 0, f"Unexpected has_ip_address=1 for {u}"

    def test_valid_ipv4_addresses_and_ports(self):
        ipv4_urls = [
            "http://192.168.1.1/login",
            "http://10.0.0.1",
            "https://8.8.8.8:8443/dns",
            "http://127.0.0.1:8000/",
            "172.16.0.1",
            "http://user:pass@192.168.1.50:8080/dropper",
        ]
        for u in ipv4_urls:
            feats = extract_url_features(u)
            assert feats["has_ip_address"] == 1, f"Expected has_ip_address=1 for {u}"

    def test_valid_ipv6_raw_bracketed_and_ports(self):
        ipv6_urls = [
            "http://[::1]/",
            "http://[2001:db8::1]/path",
            "http://[2001:db8::1]:8443/login",
            "http://2001:db8::1/path",
            "2001:db8::1",
            "http://[fe80::1%eth0]:8080/",
            "[::ffff:192.0.2.128]:443",
        ]
        for u in ipv6_urls:
            feats = extract_url_features(u)
            assert feats["has_ip_address"] == 1, f"Expected has_ip_address=1 for {u}"

    def test_invalid_ip_addresses_and_malformed_ports(self):
        invalid_ip_urls = [
            "http://999.999.999.999/login",
            "http://256.0.0.1/",
            "http://192.168.1/",
            "http://1.2.3.4.5/",
            "http://192.168.1.1:99999/",
            "http://[invalid::ip::1]/path",
            "http://[2001:db8::1]:notaport/",
            "http://[2001:db8::1/",
            "http://192.168.1.1:badport/",
        ]
        for u in invalid_ip_urls:
            feats = extract_url_features(u)
            _assert_all_keys(feats)
            assert feats["has_ip_address"] == 0, f"Invalid IP incorrectly flagged for {u}"

    def test_direct_hostname_validator(self):
        assert is_ip_address_hostname("192.168.1.1") is True
        assert is_ip_address_hostname("192.168.1.1:8080") is True
        assert is_ip_address_hostname("[2001:db8::1]") is True
        assert is_ip_address_hostname("[2001:db8::1]:443") is True
        assert is_ip_address_hostname("2001:db8::1") is True
        assert is_ip_address_hostname("claude.ai") is False
        assert is_ip_address_hostname("www.wikipedia.org") is False
        assert is_ip_address_hostname("github.com") is False
        assert is_ip_address_hostname("tbcpl.lol") is False
        assert is_ip_address_hostname("999.999.999.999") is False

    def test_feature_version_isolation_and_compatibility_guard(self, tmp_path):
        # Legacy v1 keeps historical _LEGACY_IP_RE behavior only for v1 weights
        assert CURRENT_URL_FEATURE_VERSION == URL_FEATURE_VERSION_STRICT_IP
        assert extract_url_features("https://claude.ai/", feature_version=URL_FEATURE_VERSION_LEGACY)["has_ip_address"] == 1
        assert extract_url_features("https://www.wikipedia.org/", feature_version=URL_FEATURE_VERSION_LEGACY)["has_ip_address"] == 1
        assert extract_url_features("https://claude.ai/", feature_version=URL_FEATURE_VERSION_STRICT_IP)["has_ip_address"] == 0
        assert extract_url_features("https://www.wikipedia.org/", feature_version=URL_FEATURE_VERSION_STRICT_IP)["has_ip_address"] == 0

        # Unsupported version must fail explicitly
        with pytest.raises(ValueError, match="Unsupported URL feature version"):
            extract_url_features("https://github.com/", feature_version="99.0-unknown")

        # Mismatched training/inference versions must fail explicitly
        with pytest.raises(ValueError, match="Feature version mismatch"):
            assert_feature_version_compatibility(URL_FEATURE_VERSION_STRICT_IP, URL_FEATURE_VERSION_LEGACY)

        # Unversioned eval metadata defaults safely to legacy v1
        legacy_eval = tmp_path / "legacy_eval.json"
        legacy_eval.write_text(json.dumps({"accuracy": 0.93}), encoding="utf-8")
        assert resolve_model_feature_version(eval_path=str(legacy_eval)) == URL_FEATURE_VERSION_LEGACY

        # Versioned v2 metadata resolves to v2
        v2_eval = tmp_path / "v2_eval.json"
        v2_eval.write_text(
            json.dumps({"dataset_provenance": {"feature_version": URL_FEATURE_VERSION_STRICT_IP}}),
            encoding="utf-8",
        )
        assert resolve_model_feature_version(eval_path=str(v2_eval)) == URL_FEATURE_VERSION_STRICT_IP

        # Unsupported version in metadata fails closed
        bad_eval = tmp_path / "bad_eval.json"
        bad_eval.write_text(json.dumps({"feature_version": "3.0-experimental"}), encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported URL feature version"):
            resolve_model_feature_version(eval_path=str(bad_eval))


# ── 7. Versioned v3 Public-Suffix & Brand-Aware Semantics ───────

class TestV3PublicSuffixAndBrandSemantics:
    def test_public_suffix_resolver_deterministic_and_multipart_tlds(self):
        r1 = get_default_psl_resolver()
        assert len(r1.psl_sha256) == 64

        assert extract_registered_domain_psl("https://bbc.co.uk/") == "bbc.co.uk"
        assert extract_registered_domain_psl("https://www.bbc.co.uk/news") == "bbc.co.uk"
        assert extract_registered_domain_psl("https://service.gov.uk/") == "service.gov.uk"
        assert extract_registered_domain_psl("https://city.kawasaki.jp/") == "city.kawasaki.jp"
        assert extract_registered_domain_psl("https://sub.city.kawasaki.jp/") == "city.kawasaki.jp"
        assert extract_registered_domain_psl("http://192.168.1.1:8080/x") == "192.168.1.1"

        assert count_subdomains_psl("https://bbc.co.uk/") == 0
        assert count_subdomains_psl("https://www.bbc.co.uk/") == 1
        assert count_subdomains_psl("https://news.bbc.co.uk/") == 1
        assert count_subdomains_psl("https://a.b.bbc.co.uk/") == 2
        assert count_subdomains_psl("https://service.gov.uk/") == 0
        assert count_subdomains_psl("http://192.168.1.1:8080/x") == 0

    def test_v3_features_preserve_schema_and_correct_subdomains_and_ip(self):
        bbc_v2 = extract_url_features("https://bbc.co.uk/", feature_version=URL_FEATURE_VERSION_STRICT_IP)
        bbc_v3 = extract_url_features("https://bbc.co.uk/", feature_version=URL_FEATURE_VERSION_V3)
        assert list(bbc_v3.keys()) == FEATURE_NAMES
        assert bbc_v2["num_subdomains"] == 1
        assert bbc_v3["num_subdomains"] == 0

        wiki_v3 = extract_url_features("https://www.wikipedia.org/", feature_version=URL_FEATURE_VERSION_V3)
        claude_v3 = extract_url_features("https://claude.ai/", feature_version=URL_FEATURE_VERSION_V3)
        ip_v3 = extract_url_features("http://[2001:db8::1]:8080/login", feature_version=URL_FEATURE_VERSION_V3)
        assert wiki_v3["has_ip_address"] == 0
        assert claude_v3["has_ip_address"] == 0
        assert ip_v3["has_ip_address"] == 1
        assert ip_v3["num_subdomains"] == 0

    def test_v3_brand_keyword_ownership_vs_impersonation_and_unrelated_substrings(self):
        # Brand owner registered domains must not be penalized for owning their brand
        assert extract_url_features("https://www.microsoft.com/", feature_version="v3")["has_suspicious_keyword"] == 0
        assert extract_url_features("https://apple.com/", feature_version="v3")["has_suspicious_keyword"] == 0
        assert extract_url_features("https://www.paypal.com/", feature_version="v3")["has_suspicious_keyword"] == 0
        assert extract_url_features("https://www.netflix.com/", feature_version="v3")["has_suspicious_keyword"] == 0
        assert extract_url_features("https://www.ebay.com/", feature_version="v3")["has_suspicious_keyword"] == 0

        # Unrelated English words containing keyword substrings must not trigger false matches
        assert extract_url_features("https://www.snapple.com/", feature_version="v3")["has_suspicious_keyword"] == 0
        assert extract_url_features("https://www.pineapple.org/", feature_version="v3")["has_suspicious_keyword"] == 0
        assert extract_url_features("https://freedom.press/", feature_version="v3")["has_suspicious_keyword"] == 0

        # Suspicious action lures & brand impersonation patterns must still trigger
        assert extract_url_features("https://www.paypal.com/signin", feature_version="v3")["has_suspicious_keyword"] == 1
        assert extract_url_features("https://microsoft-verify.xyz/", feature_version="v3")["has_suspicious_keyword"] == 1
        assert extract_url_features("https://paypal.login-check.com/", feature_version="v3")["has_suspicious_keyword"] == 1
        assert extract_url_features("https://evil.com/apple/login", feature_version="v3")["has_suspicious_keyword"] == 1
        assert extract_url_features("https://applelogin.example.com/", feature_version="v3")["has_suspicious_keyword"] == 1
        assert extract_url_features("https://verifyaccount.xyz/", feature_version="v3")["has_suspicious_keyword"] == 1

    def test_v3_not_activated_with_legacy_or_v2_models(self):
        with pytest.raises(ValueError, match="Feature version mismatch"):
            assert_feature_version_compatibility(URL_FEATURE_VERSION_V3, URL_FEATURE_VERSION_LEGACY)
        with pytest.raises(ValueError, match="Feature version mismatch"):
            assert_feature_version_compatibility(URL_FEATURE_VERSION_V3, URL_FEATURE_VERSION_STRICT_IP)

