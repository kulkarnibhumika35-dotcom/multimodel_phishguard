"""
PhishGuard – URL Feature Extraction

Extracts 20 numerical features from a URL for phishing detection.
Uses only Python standard libraries. No network requests are made.

Feature Versions
----------------
- ``1.0-legacy-ip-regex`` (``v1``): Legacy extractor used to train existing v1
  production weights where ``has_ip_address`` used ``_LEGACY_IP_RE``. Retained
  strictly for backwards-compatible inference with v1/unversioned models.
- ``2.0-strict-ipaddress`` (``v2``): Corrected extractor using Python's
  ``ipaddress`` module for strict IPv4/IPv6 hostname validation (eliminating
  hexadecimal substring false positives on domain names).
- ``3.0-public-suffix-brand-aware`` (``v3``): Public-suffix-aware
  registered-domain / subdomain counting (Mozilla PSL) plus brand-ownership
  and token-boundary keyword matching (preventing false keyword flags on
  brand owner domains and unrelated substrings like ``freedom`` / ``snapple``
  while catching brand impersonation in subdomains, paths, and combo-squats).
"""

import ipaddress
import json
import math
import os
import re
from collections import Counter
from urllib.parse import urlparse

from ml.features.public_suffix import get_default_psl_resolver

# ── Constants ───────────────────────────────────────────────────

SUSPICIOUS_TLDS = frozenset({
    "zip", "top", "xyz", "buzz", "tk", "ml", "ga", "cf", "gq",
    "work", "click", "link", "surf", "rest", "fit", "cam",
})

SUSPICIOUS_KEYWORDS = frozenset({
    "login", "signin", "verify", "account", "update", "secure",
    "banking", "confirm", "password", "credential", "suspend",
    "paypal", "ebay", "apple", "microsoft", "netflix",
    "free", "lucky", "winner", "prize", "reward",
})

# Separated semantic keyword sets used in v3:
SUSPICIOUS_ACTION_KEYWORDS = frozenset({
    "login", "signin", "verify", "account", "update", "secure",
    "banking", "confirm", "password", "credential", "suspend",
    "free", "lucky", "winner", "prize", "reward",
})

SUSPICIOUS_BRAND_KEYWORDS = frozenset({
    "paypal", "ebay", "apple", "microsoft", "netflix",
})

# High-specificity credential lures that also indicate risk inside concatenated slugs
_COMPOUND_ACTION_SUBSTRINGS = (
    "login", "signin", "verify", "password", "credential",
)

_COMPOUND_BRAND_SUBSTRINGS = frozenset({
    "paypal", "microsoft", "netflix",
})

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

# Legacy regex retained strictly for v1 model artifact compatibility.
# Do NOT use for v2 dataset extraction or newly trained models.
_LEGACY_IP_RE = re.compile(
    r"(?:^|\.)(?:\d{1,3}\.){3}\d{1,3}(?:$|:)"          # IPv4
    r"|"
    r"\[?[0-9a-fA-F:]{2,39}\]?"                          # Buggy legacy IPv6 pattern
)

URL_FEATURE_VERSION_LEGACY = "1.0-legacy-ip-regex"
URL_FEATURE_VERSION_STRICT_IP = "2.0-strict-ipaddress"
URL_FEATURE_VERSION_V3 = "3.0-public-suffix-brand-aware"
LEGACY_URL_FEATURE_VERSION = URL_FEATURE_VERSION_LEGACY
CURRENT_URL_FEATURE_VERSION = URL_FEATURE_VERSION_STRICT_IP
CANDIDATE_V3_FEATURE_VERSION = URL_FEATURE_VERSION_V3

SUPPORTED_URL_FEATURE_VERSIONS = frozenset({
    URL_FEATURE_VERSION_LEGACY,
    URL_FEATURE_VERSION_STRICT_IP,
    URL_FEATURE_VERSION_V3,
})

_FEATURE_VERSION_ALIASES = {
    "v1": URL_FEATURE_VERSION_LEGACY,
    "1": URL_FEATURE_VERSION_LEGACY,
    "1.0": URL_FEATURE_VERSION_LEGACY,
    "v1_legacy_ip_regex": URL_FEATURE_VERSION_LEGACY,
    URL_FEATURE_VERSION_LEGACY: URL_FEATURE_VERSION_LEGACY,
    "v2": URL_FEATURE_VERSION_STRICT_IP,
    "2": URL_FEATURE_VERSION_STRICT_IP,
    "2.0": URL_FEATURE_VERSION_STRICT_IP,
    "v2_strict_ipaddress": URL_FEATURE_VERSION_STRICT_IP,
    URL_FEATURE_VERSION_STRICT_IP: URL_FEATURE_VERSION_STRICT_IP,
    "v3": URL_FEATURE_VERSION_V3,
    "3": URL_FEATURE_VERSION_V3,
    "3.0": URL_FEATURE_VERSION_V3,
    "v3_public_suffix_brand_aware": URL_FEATURE_VERSION_V3,
    URL_FEATURE_VERSION_V3: URL_FEATURE_VERSION_V3,
}

# ── Feature names (canonical order) ─────────────────────────────

FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_at",
    "num_question_marks",
    "num_ampersands",
    "num_equals",
    "num_percent",
    "num_digits",
    "num_subdomains",
    "is_https",
    "has_ip_address",
    "has_suspicious_tld",
    "has_suspicious_keyword",
    "path_length",
    "query_length",
    "url_entropy",
]


# ── Feature Version & IP Validation Helpers ─────────────────────

def normalize_feature_version(version: str | None) -> str:
    """Resolve and validate a URL feature extractor version identifier."""
    if version is None or not isinstance(version, str) or not version.strip():
        raise ValueError("Feature version must be a non-empty string.")
    canonical = _FEATURE_VERSION_ALIASES.get(version.strip().lower())
    if canonical is None or canonical not in SUPPORTED_URL_FEATURE_VERSIONS:
        raise ValueError(
            f"Unsupported URL feature version '{version}'. "
            f"Supported versions: {sorted(SUPPORTED_URL_FEATURE_VERSIONS)}"
        )
    return canonical


def resolve_model_feature_version(
    eval_path: str | None = None,
    metadata_path: str | None = None,
) -> str:
    """Determine the URL feature version a trained model artifact expects.

    Existing unversioned model artifacts (no ``feature_version`` field in
    metadata or evaluation JSON) resolve safely to
    ``URL_FEATURE_VERSION_LEGACY`` so corrected v2 features are never
    silently mismatched against legacy model weights.
    """
    candidates = [metadata_path, eval_path]
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            continue
        raw_ver = payload.get("feature_version") or payload.get("url_feature_version")
        if not raw_ver and isinstance(payload.get("dataset_provenance"), dict):
            prov = payload["dataset_provenance"]
            raw_ver = prov.get("feature_version") or prov.get("url_feature_version")
        if not raw_ver and isinstance(payload.get("metadata"), dict):
            meta = payload["metadata"]
            raw_ver = meta.get("feature_version") or meta.get("url_feature_version")
        if raw_ver is not None:
            return normalize_feature_version(str(raw_ver))

    return URL_FEATURE_VERSION_LEGACY


def assert_feature_version_compatibility(
    extractor_version: str,
    model_version: str,
) -> str:
    """Verify extractor and model artifact feature versions match."""
    ext_v = normalize_feature_version(extractor_version)
    mod_v = normalize_feature_version(model_version)
    if ext_v != mod_v:
        raise ValueError(
            f"Feature version mismatch: extractor='{ext_v}' is incompatible "
            f"with model artifact trained on '{mod_v}'."
        )
    return ext_v


def is_ip_address_hostname(hostname: str) -> bool:
    """Return True iff *hostname* is a valid IPv4 or IPv6 literal.

    Handles raw IPv4, raw IPv6, bracketed IPv6 (``[::1]``), optional ``:port``
    suffixes, optional ``user:pass@`` authority prefixes, and IPv6 zone IDs.
    Rejects malformed octets/colons, out-of-range ports, and ordinary hostnames
    that happen to contain hexadecimal characters (e.g., ``claude.ai``,
    ``www.wikipedia.org``).
    """
    if not hostname or not isinstance(hostname, str):
        return False

    candidate = hostname.strip().lower()
    if not candidate:
        return False

    if "@" in candidate:
        candidate = candidate.rsplit("@", 1)[-1]

    if candidate.startswith("["):
        end_idx = candidate.find("]")
        if end_idx == -1:
            return False
        host_part = candidate[1:end_idx]
        remainder = candidate[end_idx + 1 :]
        if remainder:
            if not remainder.startswith(":"):
                return False
            port_str = remainder[1:]
            if not port_str.isdigit() or not (0 <= int(port_str) <= 65535):
                return False
        candidate = host_part
    elif candidate.count(":") == 1:
        host_part, port_str = candidate.rsplit(":", 1)
        if not port_str.isdigit() or not (0 <= int(port_str) <= 65535):
            return False
        candidate = host_part

    if "%" in candidate and ":" in candidate:
        candidate = candidate.split("%", 1)[0]

    try:
        ipaddress.ip_address(candidate)
        return True
    except ValueError:
        return False


def _legacy_has_ip_address(hostname: str) -> bool:
    """Legacy v1 regex check kept strictly for backwards compatibility with v1 models."""
    return bool(_LEGACY_IP_RE.search(hostname))


# ── Public API ──────────────────────────────────────────────────

def extract_url_features(
    url: str,
    feature_version: str = CURRENT_URL_FEATURE_VERSION,
) -> dict[str, int | float]:
    """Extract 20 numerical features from *url* under *feature_version*.

    Returns a dictionary whose keys match ``FEATURE_NAMES``.
    Malformed or empty URLs are handled gracefully – every value
    defaults to ``0`` (or ``0.0`` for entropy).
    """
    resolved_version = normalize_feature_version(feature_version)

    if not url or not isinstance(url, str):
        return _empty_features()

    url = url.strip()
    if not url:
        return _empty_features()

    scheme, hostname, authority, path, query = _safe_parse_components(url)
    url_lower = url.lower()

    if resolved_version == URL_FEATURE_VERSION_V3:
        ip_target = authority or hostname
        has_ip_flag = is_ip_address_hostname(ip_target)
        has_ip = int(has_ip_flag)
        num_subdomains = 0 if has_ip_flag else _count_subdomains_v3(ip_target)
        has_kw = int(_has_suspicious_keyword_v3(ip_target, path, query))
        has_tld = 0 if has_ip_flag else int(_has_suspicious_tld(hostname))
    elif resolved_version == URL_FEATURE_VERSION_STRICT_IP:
        ip_target = authority or hostname
        has_ip = int(is_ip_address_hostname(ip_target))
        num_subdomains = _count_subdomains(hostname)
        has_kw = int(_has_suspicious_keyword(url_lower))
        has_tld = int(_has_suspicious_tld(hostname))
    else:
        has_ip = int(_legacy_has_ip_address(hostname))
        num_subdomains = _count_subdomains(hostname)
        has_kw = int(_has_suspicious_keyword(url_lower))
        has_tld = int(_has_suspicious_tld(hostname))

    return {
        "url_length":             len(url),
        "hostname_length":        len(hostname),
        "num_dots":               url.count("."),
        "num_hyphens":            url.count("-"),
        "num_underscores":        url.count("_"),
        "num_slashes":            url.count("/"),
        "num_at":                 url.count("@"),
        "num_question_marks":     url.count("?"),
        "num_ampersands":         url.count("&"),
        "num_equals":             url.count("="),
        "num_percent":            url.count("%"),
        "num_digits":             sum(c.isdigit() for c in url),
        "num_subdomains":         num_subdomains,
        "is_https":               int(scheme == "https"),
        "has_ip_address":         has_ip,
        "has_suspicious_tld":     has_tld,
        "has_suspicious_keyword": has_kw,
        "path_length":            len(path),
        "query_length":           len(query),
        "url_entropy":            round(_shannon_entropy(url), 4),
    }


# ── Internal helpers ────────────────────────────────────────────

def _empty_features() -> dict[str, int | float]:
    return {name: 0.0 if name == "url_entropy" else 0 for name in FEATURE_NAMES}


def _safe_parse(url: str):
    """Parse *url*, prepending a scheme when missing so urlparse works."""
    if "://" not in url and not url.startswith("//"):
        url = "http://" + url
    return urlparse(url)


def _safe_parse_components(url: str) -> tuple[str, str, str, str, str]:
    """Safely extract (scheme, hostname, authority, path, query) without raising on invalid IPv6 literals."""
    target = url if ("://" in url or url.startswith("//")) else ("http://" + url)
    try:
        parsed = urlparse(target)
        scheme = (parsed.scheme or "").lower()
        hostname = (parsed.hostname or "").lower()
        authority = (parsed.netloc or "").lower()
        if "@" in authority:
            authority = authority.rsplit("@", 1)[-1]
        return scheme, hostname, authority, parsed.path or "", parsed.query or ""
    except ValueError:
        # Handle malformed bracketed hosts (e.g., http://[invalid::ip::1]/path)
        scheme = ""
        rest = target
        if "://" in target:
            scheme, rest = target.split("://", 1)
            scheme = scheme.lower()
        elif target.startswith("//"):
            rest = target[2:]

        authority_and_path, _, query = rest.partition("?")
        query, _, _ = query.partition("#")
        authority_raw, slash, path_rest = authority_and_path.partition("/")
        path = (slash + path_rest).partition("#")[0] if slash else ""
        authority = authority_raw.rsplit("@", 1)[-1].lower()
        host = authority
        if host.startswith("[") and "]" in host:
            host = host[1 : host.find("]")]
        elif host.count(":") == 1:
            host = host.split(":", 1)[0]
        return scheme, host, authority, path, query


def _count_subdomains(hostname: str) -> int:
    """Return the number of sub-domain levels (e.g. ``a.b.example.com`` → 2)."""
    if not hostname:
        return 0
    parts = hostname.split(".")
    # domain.tld → 0 subdomains; sub.domain.tld → 1; etc.
    return max(0, len(parts) - 2)


def _count_subdomains_v3(host_or_authority: str) -> int:
    """Return accurate PSL subdomain count above the ICANN registered domain."""
    if not host_or_authority:
        return 0
    split_info = get_default_psl_resolver().split_hostname(host_or_authority, include_private=False)
    return int(split_info["num_subdomains"])


def _has_suspicious_tld(hostname: str) -> bool:
    if not hostname:
        return False
    tld = hostname.rsplit(".", 1)[-1]
    return tld in SUSPICIOUS_TLDS


def _has_suspicious_keyword(url_lower: str) -> bool:
    return any(kw in url_lower for kw in SUSPICIOUS_KEYWORDS)


def _has_suspicious_keyword_v3(host_or_authority: str, path: str, query: str) -> bool:
    """Detect suspicious action keywords and brand impersonation patterns in v3.

    Distinguishes:
    1. Token-boundary action lures (``login``, ``verify``, ``free``, etc.) and
       high-specificity concatenated credential lures (e.g. ``verifyaccount``)
       without falsely matching unrelated words like ``freedom`` or ``snapple``.
    2. Brand impersonation where a brand token (e.g. ``microsoft``, ``paypal``,
       ``apple``) appears in an unrelated domain's subdomain/path/query or
       combo-squatted SLD (e.g. ``microsoft-verify.com``), without falsely
       flagging legitimate brand-owner registered domains (e.g. ``microsoft.com``).
    """
    split_info = get_default_psl_resolver().split_hostname(host_or_authority or "", include_private=False)
    hostname = str(split_info["hostname"])
    subdomain = str(split_info["subdomain"])
    reg_domain = str(split_info["registered_domain"])
    reg_sld = reg_domain.split(".", 1)[0] if reg_domain and not is_ip_address_hostname(reg_domain) else ""

    host_tokens = [t for t in _TOKEN_SPLIT_RE.split(hostname) if t]
    sub_tokens = [t for t in _TOKEN_SPLIT_RE.split(subdomain) if t]
    reg_sld_tokens = [t for t in _TOKEN_SPLIT_RE.split(reg_sld) if t]
    pq_tokens = [t for t in _TOKEN_SPLIT_RE.split(f"{path} {query}".lower()) if t]
    all_tokens = host_tokens + pq_tokens

    # 1. Exact token match on generic suspicious action/lure keywords
    if any(tok in SUSPICIOUS_ACTION_KEYWORDS for tok in all_tokens):
        return True

    # 2. High-specificity credential compound slugs (e.g. 'verifyaccount', 'securelogin')
    if any(sub in tok for tok in all_tokens for sub in _COMPOUND_ACTION_SUBSTRINGS):
        return True

    # 3. Brand impersonation patterns (excluding exact owner SLD like 'microsoft.com')
    for brand in SUSPICIOUS_BRAND_KEYWORDS:
        # Subdomain or path/query containing the brand (skip owner domain's own subdomain/host tokens unless cross-brand)
        if brand in sub_tokens or brand in pq_tokens:
            if reg_sld != brand:
                return True
        if reg_sld and reg_sld != brand:
            if brand in reg_sld_tokens:
                return True
            if brand in _COMPOUND_BRAND_SUBSTRINGS and brand in reg_sld:
                return True
            if reg_sld.startswith(brand):
                return True
        for tok in sub_tokens + pq_tokens:
            if tok != brand and (
                (brand in _COMPOUND_BRAND_SUBSTRINGS and brand in tok)
                or tok.startswith(brand)
            ):
                if reg_sld != brand:
                    return True

    return False


def _shannon_entropy(text: str) -> float:
    """Compute the Shannon entropy (bits) of *text*."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )

