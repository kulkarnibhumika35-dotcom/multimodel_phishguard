"""
PhishGuard – Phase 2 Structurally Diverse Benign URL Verification Pipeline

Implements Tasks 3 & 4:
- Curates structurally diverse candidate URLs (bare apex, www, non-www subdomains,
  genuine auth/docs/support/pricing/query paths, multi-part ccTLDs, brand/hex names)
  without synthetic www-mutation, invented paths, or automatic Tranco relabeling.
- Strictly excludes regression holdout domains (claude.ai, github.com, wikipedia.org,
  google.com, microsoft.com, tbcpl.lol) from supervised splits.
- Cross-checks local threat feeds (PhishTank, URLhaus, OpenPhish, conflict domains) and
  explicitly documents unavailable external reputation APIs.
- Enforces multi-signal live verification: TLS validity, HTTP 200 status, strict
  registered-domain redirect consistency, HTML substance checks, and parked/error/
  interstitial/bot-wall quarantine.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import ssl
import socket
import sys
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.features.public_suffix import extract_registered_domain_psl
from ml.training.dataset_pipeline import KNOWN_CONFLICTING_DOMAINS, canonical_normalize_url

logger = logging.getLogger("phishguard.benign_verification_pipeline")

# Targeted regression holdout cohort: MUST NEVER enter train/val/test partitions
REGRESSION_HOLDOUT_DOMAINS: frozenset[str] = frozenset({
    "claude.ai",
    "github.com",
    "wikipedia.org",
    "google.com",
    "microsoft.com",
    "tbcpl.lol",
})

DEFAULT_THREAT_FILES = {
    "phishtank": os.path.join(PROJECT_ROOT, "datasets", "raw", "phishing.csv"),
    "kaggle": os.path.join(PROJECT_ROOT, "datasets", "raw", "kaggle_urls.csv"),
}

# Explicit honest reporting of unavailable external credentialed reputation services
UNAVAILABLE_REPUTATION_SERVICES: list[dict[str, str]] = [
    {
        "service": "google_safe_browsing_web_risk",
        "reason": "No API key / GCP credential configured in local environment",
    },
    {
        "service": "virustotal_v3",
        "reason": "No VirusTotal API key configured in local environment",
    },
    {
        "service": "openphish_commercial_feed",
        "reason": "Using local Kaggle OpenPhish snapshot; live real-time commercial feed requires subscription",
    },
]

_PARKED_OR_FOR_SALE_PATTERNS = [
    re.compile(r"\bthis\s+domain\s+(is|may\s+be)\s+for\s+sale\b", re.IGNORECASE),
    re.compile(r"\bbuy\s+this\s+domain\b", re.IGNORECASE),
    re.compile(r"\bdomain\s+is\s+parked\b", re.IGNORECASE),
    re.compile(r"\bsedoparking\b|\bafternic\b|\bhugedomains\b|\bdan\.com\b", re.IGNORECASE),
    re.compile(r"\bparked\s+free,\s+courtesy\s+of\b", re.IGNORECASE),
]

_ERROR_OR_INTERSTITIAL_PATTERNS = [
    re.compile(r"^just\s+a\s+moment\.{0,3}$", re.IGNORECASE),
    re.compile(r"attention\s+required!\s*\|\s*cloudflare", re.IGNORECASE),
    re.compile(r"verify\s+you\s+are\s+human", re.IGNORECASE),
    re.compile(r"\b(403\s+forbidden|404\s+not\s+found|502\s+bad\s+gateway|503\s+service\s+unavailable)\b", re.IGNORECASE),
    re.compile(r"\baccess\s+(to\s+this\s+page\s+has\s+been\s+)?denied\b", re.IGNORECASE),
    re.compile(r"\baccount\s+has\s+been\s+suspended\b", re.IGNORECASE),
    re.compile(r"\benable\s+javascript\s+and\s+cookies\s+to\s+continue\b", re.IGNORECASE),
]

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class LocalThreatFeedIndex:
    """In-memory index of local verified threat URLs and registered domains."""

    def __init__(
        self,
        phishtank_path: str = DEFAULT_THREAT_FILES["phishtank"],
        kaggle_path: str = DEFAULT_THREAT_FILES["kaggle"],
    ) -> None:
        self.threat_urls: dict[str, set[str]] = {}
        self.threat_domains: dict[str, set[str]] = {}
        self.sources_loaded: list[str] = []
        self._load(phishtank_path, kaggle_path)

    def _add(self, url: str, source: str) -> None:
        norm = canonical_normalize_url(url)
        if not norm:
            return
        self.threat_urls.setdefault(norm, set()).add(source)
        dom = extract_registered_domain_psl(norm)
        if dom:
            self.threat_domains.setdefault(dom, set()).add(source)

    def _load(self, phishtank_path: str, kaggle_path: str) -> None:
        if phishtank_path and os.path.isfile(phishtank_path):
            self.sources_loaded.append("phishtank_local_csv")
            with open(phishtank_path, "r", encoding="utf-8", errors="replace", newline="") as f:
                for row in csv.DictReader(f):
                    if str(row.get("verified", "")).lower() == "yes" and str(row.get("online", "")).lower() == "yes":
                        u = row.get("url", "").strip()
                        if u:
                            self._add(u, "phishtank")

        if kaggle_path and os.path.isfile(kaggle_path):
            self.sources_loaded.append("kaggle_local_csv")
            with open(kaggle_path, "r", encoding="utf-8", errors="replace", newline="") as f:
                for row in csv.DictReader(f):
                    src = str(row.get("source", "")).strip().lower()
                    lbl = str(row.get("label", "")).strip()
                    if src in ("urlhaus", "openphish") or lbl == "1":
                        u = row.get("url", "").strip()
                        if u:
                            self._add(u, f"kaggle_{src or 'threat'}")

    def check(self, url: str, reg_domain: str) -> dict[str, Any]:
        norm = canonical_normalize_url(url) or url
        exact_hits = sorted(self.threat_urls.get(norm, set()))
        dom_hits = sorted(self.threat_domains.get(reg_domain, set()))
        return {
            "local_sources_checked": list(self.sources_loaded),
            "unavailable_external_services": list(UNAVAILABLE_REPUTATION_SERVICES),
            "exact_url_threat_hits": exact_hits,
            "registered_domain_threat_hits": dom_hits,
            "is_known_conflicting_domain": reg_domain in KNOWN_CONFLICTING_DOMAINS,
        }


def check_html_content_substance(html_text: str) -> dict[str, Any]:
    """Analyze HTML response to exclude parked, error, interstitial, and empty pages."""
    soup = BeautifulSoup(html_text or "", "lxml")
    title = (soup.title.string.strip() if soup.title and soup.title.string else "")
    title = re.sub(r"\s+", " ", title).strip()

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    visible_text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
    html_lang = ""
    if soup.html and soup.html.get("lang"):
        html_lang = str(soup.html.get("lang")).strip()

    anchors = len(soup.find_all("a"))
    forms = soup.find_all("form")
    password_inputs = len(soup.find_all("input", {"type": re.compile(r"^password$", re.I)}))
    landmarks = len(soup.find_all(["main", "article", "nav", "header", "footer", "section"]))

    sample_text = f"{title}\n{visible_text[:2500]}"
    rejection_rule = None
    rejection_category = None

    for pat in _PARKED_OR_FOR_SALE_PATTERNS:
        if pat.search(sample_text):
            rejection_rule = pat.pattern
            rejection_category = "parked_or_for_sale"
            break

    if not rejection_rule:
        for pat in _ERROR_OR_INTERSTITIAL_PATTERNS:
            if pat.search(title) or pat.search(visible_text[:1000]):
                rejection_rule = pat.pattern
                rejection_category = "error_or_interstitial_challenge"
                break

    if not rejection_rule and len(visible_text) < 120 and landmarks < 2 and anchors < 3:
        rejection_rule = "insufficient_visible_content"
        rejection_category = "empty_or_thin_page"

    return {
        "title": title[:200],
        "visible_text_chars": len(visible_text),
        "anchor_count": anchors,
        "form_count": len(forms),
        "has_password_input": password_inputs > 0,
        "landmark_count": landmarks,
        "language": html_lang[:20],
        "matched_rejection_category": rejection_category,
        "matched_rejection_rule": rejection_rule,
        "content_passed": rejection_category is None,
    }


def _check_tls_certificate(hostname: str, port: int = 443, timeout: float = 8.0) -> tuple[bool, str | None]:
    """Validate TLS certificate chain and hostname match via stdlib ssl."""
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((hostname, port), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
                if not cert:
                    return False, "empty_peer_certificate"
        return True, None
    except Exception as exc:
        return False, str(exc)


def verify_benign_url(
    candidate: dict[str, str],
    threat_index: LocalThreatFeedIndex | None = None,
    timeout: float = 12.0,
) -> dict[str, Any]:
    """Execute strict multi-signal verification on a single candidate benign URL.

    Never promotes bare HTTP 200 without HTML substance, TLS (when HTTPS),
    redirect registered-domain consistency, and local threat-feed screening.
    """
    raw_url = str(candidate["url"]).strip()
    stratum = str(candidate.get("stratum", "unspecified"))
    provenance = str(candidate.get("dataset_provenance", "curated_diverse_benign_seed"))
    norm_url = canonical_normalize_url(raw_url) or raw_url
    reg_domain = extract_registered_domain_psl(norm_url)
    ts = datetime.now(timezone.utc).isoformat()

    base_record: dict[str, Any] = {
        "original_url": raw_url,
        "normalized_url": norm_url,
        "registered_domain": reg_domain,
        "stratum": stratum,
        "theme_hint": candidate.get("theme_hint", "unknown"),
        "page_type": candidate.get("page_type", "unknown"),
        "dataset_provenance": provenance,
        "verification_timestamp": ts,
        "final_url": None,
        "final_normalized_url": None,
        "final_registered_domain": None,
        "redirected_host_changed": False,
        "redirect_chain": [],
        "http_status": None,
        "tls_verified": None,
        "tls_error": None,
        "reputation_checks": None,
        "content_verification": None,
        "verification_status": "rejected",
        "rejection_reason": None,
        "label_assigned": None,
    }

    # 1. Regression holdout protection
    if reg_domain in REGRESSION_HOLDOUT_DOMAINS:
        base_record["verification_status"] = "excluded_regression_holdout"
        base_record["rejection_reason"] = f"Domain '{reg_domain}' is reserved for targeted regression cohort"
        return base_record

    # 2. Local threat & conflict screening
    rep = threat_index.check(norm_url, reg_domain) if threat_index else {
        "local_sources_checked": [],
        "unavailable_external_services": list(UNAVAILABLE_REPUTATION_SERVICES),
        "exact_url_threat_hits": [],
        "registered_domain_threat_hits": [],
        "is_known_conflicting_domain": reg_domain in KNOWN_CONFLICTING_DOMAINS,
    }
    base_record["reputation_checks"] = rep

    if rep["is_known_conflicting_domain"] or rep["exact_url_threat_hits"]:
        base_record["verification_status"] = "quarantined"
        base_record["rejection_reason"] = (
            f"Threat/conflict overlap: exact={rep['exact_url_threat_hits']}, "
            f"known_conflict={rep['is_known_conflicting_domain']}"
        )
        return base_record

    # Record domain-level shared-platform / historical threat hits explicitly
    # Note: major multi-tenant hosts (e.g. stackoverflow/gitlab/cloudflare) may appear
    # at domain level; quarantine if bare apex root matches a PhishTank/URLhaus entry
    parsed_orig = urlparse(norm_url)
    if rep["registered_domain_threat_hits"] and parsed_orig.path in ("", "/"):
        base_record["verification_status"] = "quarantined"
        base_record["rejection_reason"] = (
            f"Domain-level threat overlap on root URL: {rep['registered_domain_threat_hits']}"
        )
        return base_record

    # 3. Live HTTP + TLS verification
    if parsed_orig.scheme.lower() == "https" and parsed_orig.hostname:
        port = parsed_orig.port or 443
        tls_ok, tls_err = _check_tls_certificate(parsed_orig.hostname, port=port, timeout=min(timeout, 8.0))
        base_record["tls_verified"] = tls_ok
        base_record["tls_error"] = tls_err
        if not tls_ok:
            base_record["verification_status"] = "rejected"
            base_record["rejection_reason"] = f"TLS validation failed: {tls_err}"
            return base_record
    else:
        base_record["tls_verified"] = "not_applicable_http"

    try:
        resp = requests.get(
            raw_url,
            headers={"User-Agent": _USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
            timeout=timeout,
            allow_redirects=True,
            verify=True,
        )
    except requests.exceptions.SSLError as exc:
        base_record["tls_verified"] = False
        base_record["tls_error"] = str(exc)
        base_record["verification_status"] = "rejected"
        base_record["rejection_reason"] = f"HTTP TLS error: {exc}"
        return base_record
    except Exception as exc:
        base_record["verification_status"] = "rejected"
        base_record["rejection_reason"] = f"HTTP fetch error: {exc}"
        return base_record

    redirect_chain = [
        {"url": r.url, "status_code": r.status_code}
        for r in resp.history
    ] + [{"url": resp.url, "status_code": resp.status_code}]
    final_norm = canonical_normalize_url(resp.url) or resp.url
    final_reg_dom = extract_registered_domain_psl(final_norm)

    base_record["redirect_chain"] = redirect_chain
    base_record["http_status"] = resp.status_code
    base_record["final_url"] = resp.url
    base_record["final_normalized_url"] = final_norm
    base_record["final_registered_domain"] = final_reg_dom
    base_record["redirected_host_changed"] = (urlparse(final_norm).hostname or "").lower() != (parsed_orig.hostname or "").lower()

    if resp.status_code != 200:
        base_record["verification_status"] = "quarantined" if resp.status_code in (403, 429, 503) else "rejected"
        base_record["rejection_reason"] = f"Non-200 HTTP status: {resp.status_code}"
        return base_record

    # Reject cross-domain suspicious redirects unless explicitly preserved within same domain
    if final_reg_dom != reg_domain:
        base_record["verification_status"] = "quarantined"
        base_record["rejection_reason"] = f"Cross-domain redirect: {reg_domain} -> {final_reg_dom}"
        return base_record

    content_type = str(resp.headers.get("Content-Type", "")).lower()
    if "text/html" not in content_type and "application/xhtml" not in content_type:
        base_record["verification_status"] = "rejected"
        base_record["rejection_reason"] = f"Non-HTML Content-Type: {content_type}"
        return base_record

    # 4. Content substance verification
    content_info = check_html_content_substance(resp.text)
    base_record["content_verification"] = content_info
    if not content_info["content_passed"]:
        base_record["verification_status"] = "quarantined"
        base_record["rejection_reason"] = (
            f"Content quarantine ({content_info['matched_rejection_category']}): "
            f"{content_info['matched_rejection_rule']}"
        )
        return base_record

    # Note: Do not strip/add www on original URL; record final URL separately.
    # For dataset inclusion, use the normalized URL corresponding to the actual resolved endpoint
    # if only protocol/trailing-slash differed, or flag host-prefix canonical redirects cleanly.
    base_record["verification_status"] = "verified_benign"
    base_record["label_assigned"] = "legitimate"
    return base_record


# Curated structurally diverse pilot seed cohort (strictly excludes regression holdouts)
DEFAULT_PILOT_BENIGN_SEEDS: list[dict[str, str]] = [
    # 1. Natural bare-apex domains (light & dark themes)
    {"url": "https://python.org/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://mozilla.org/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://kernel.org/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://debian.org/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://pypi.org/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://fastapi.tiangolo.com/", "stratum": "non_www_subdomain", "page_type": "docs", "theme_hint": "light"},
    {"url": "https://stackoverflow.com/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://huggingface.co/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://stripe.com/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://vercel.com/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "dark"},
    {"url": "https://netlify.com/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "dark"},
    {"url": "https://supabase.com/", "stratum": "bare_apex", "page_type": "homepage", "theme_hint": "dark"},
    # 2. Naturally resolving www domains
    {"url": "https://www.python.org/", "stratum": "www_root", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://www.w3.org/", "stratum": "www_root", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://www.apache.org/", "stratum": "www_root", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://www.ietf.org/", "stratum": "www_root", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://www.nist.gov/", "stratum": "www_root", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://www.mit.edu/", "stratum": "www_root", "page_type": "homepage", "theme_hint": "light"},
    # 3. Legitimate non-www subdomains
    {"url": "https://docs.python.org/3/", "stratum": "non_www_subdomain", "page_type": "docs", "theme_hint": "light"},
    {"url": "https://developer.mozilla.org/en-US/", "stratum": "non_www_subdomain", "page_type": "docs", "theme_hint": "dark"},
    {"url": "https://docs.pytest.org/en/stable/", "stratum": "non_www_subdomain", "page_type": "docs", "theme_hint": "light"},
    {"url": "https://pandas.pydata.org/docs/", "stratum": "non_www_subdomain", "page_type": "docs", "theme_hint": "light"},
    {"url": "https://pytorch.org/docs/stable/index.html", "stratum": "non_root_path", "page_type": "docs", "theme_hint": "light"},
    {"url": "https://news.ycombinator.com/", "stratum": "non_www_subdomain", "page_type": "content", "theme_hint": "light"},
    # 4. Authentic login / registration / pricing / support pages
    {"url": "https://stackoverflow.com/users/login", "stratum": "auth_login_page", "page_type": "login", "theme_hint": "light"},
    {"url": "https://pypi.org/account/login/", "stratum": "auth_login_page", "page_type": "login", "theme_hint": "light"},
    {"url": "https://huggingface.co/login", "stratum": "auth_login_page", "page_type": "login", "theme_hint": "light"},
    {"url": "https://stripe.com/pricing", "stratum": "pricing_support_page", "page_type": "pricing", "theme_hint": "light"},
    {"url": "https://vercel.com/pricing", "stratum": "pricing_support_page", "page_type": "pricing", "theme_hint": "dark"},
    {"url": "https://www.cloudflare.com/plans/", "stratum": "pricing_support_page", "page_type": "pricing", "theme_hint": "light"},
    # 5. Legitimate query strings
    {"url": "https://pypi.org/search/?q=fastapi", "stratum": "query_string", "page_type": "search", "theme_hint": "light"},
    {"url": "https://arxiv.org/search/?query=phishing&searchtype=all", "stratum": "query_string", "page_type": "search", "theme_hint": "light"},
    # 6. Multi-part public suffixes
    {"url": "https://www.bbc.co.uk/news", "stratum": "multipart_public_suffix", "page_type": "content", "theme_hint": "light"},
    {"url": "https://www.gov.uk/", "stratum": "multipart_public_suffix", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://www.ox.ac.uk/", "stratum": "multipart_public_suffix", "page_type": "homepage", "theme_hint": "light"},
    # 7. Brand tokens & hexadecimal substrings (excluding holdouts)
    {"url": "https://www.apple.com/", "stratum": "brand_or_hex", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://developer.apple.com/", "stratum": "brand_or_hex", "page_type": "docs", "theme_hint": "light"},
    {"url": "https://www.adobe.com/", "stratum": "brand_or_hex", "page_type": "homepage", "theme_hint": "light"},
    {"url": "https://freedom.press/", "stratum": "brand_or_hex", "page_type": "content", "theme_hint": "light"},
    {"url": "https://code.visualstudio.com/", "stratum": "brand_or_hex", "page_type": "homepage", "theme_hint": "dark"},
]
