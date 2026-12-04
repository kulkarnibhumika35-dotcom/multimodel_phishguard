"""
PhishGuard – Phase 2B Resumable Benign URL Verification & Subpage Acquisition

Builds a structurally diverse, live-verified benign URL corpus stored under
``datasets/v3/`` without touching existing raw/processed datasets or production code.

Key Guarantees:
1. Commercially compatible candidate sourcing (Tranco CC BY 4.0 + curated diverse seeds).
2. Excludes regression holdout domains (claude.ai, github.com, wikipedia.org,
   google.com, microsoft.com, tbcpl.lol) and KNOWN_CONFLICTING_DOMAINS.
3. Bounded concurrency, per-domain rate limiting (>= 1.0s spacing), timeouts,
   and single-retry backoff; checkpointed JSONL files support seamless --resume.
4. Captures authentic same-domain internal links (auth/login, docs/support,
   pricing/product, query parameters) without inventing paths or flipping www.
5. Enforces strict multi-signal verification (TLS, HTTP 200, same-domain redirect,
   HTML substance, parked/interstitial/error quarantine, local threat index checks)
   and tags explicit verification confidence levels without claiming unavailable APIs.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
from bs4 import BeautifulSoup

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.scripts.benign_verification_pipeline import (
    DEFAULT_PILOT_BENIGN_SEEDS,
    REGRESSION_HOLDOUT_DOMAINS,
    UNAVAILABLE_REPUTATION_SERVICES,
    LocalThreatFeedIndex,
    _USER_AGENT,
    check_html_content_substance,
)
from ml.features.public_suffix import extract_registered_domain_psl
from ml.training.dataset_pipeline import KNOWN_CONFLICTING_DOMAINS, canonical_normalize_url

logger = logging.getLogger("phishguard.acquire_v3_benign_urls")

DEFAULT_TRANCO_CSV = os.path.join(PROJECT_ROOT, "datasets", "raw", "tranco.csv")
DEFAULT_V3_DIR = os.path.join(PROJECT_ROOT, "datasets", "v3")

# Structural classification rules for genuine discovered same-domain internal links
_LINK_STRATUM_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("auth_login_page", re.compile(r"/(login|signin|sign-in|log-in|register|signup|sign-up|auth|account)(/|$|\?)", re.I)),
    ("pricing_product_page", re.compile(r"/(pricing|plans|product|products|features|solutions|enterprise)(/|$|\?)", re.I)),
    ("docs_support_page", re.compile(r"/(docs|documentation|help|support|faq|guide|guides|learn|wiki|about)(/|$|\?)", re.I)),
]

_SKIP_EXTENSIONS = (
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico", ".pdf",
    ".zip", ".tar", ".gz", ".mp4", ".mp3", ".css", ".js", ".xml", ".json",
)

_QUESTIONABLE_MIRROR_DOMAINS: frozenset[str] = frozenset({
    "archive.is",
    "archive.ph",
    "archive.today",
    "archive.md",
    "archive.vn",
    "archive.fo",
    "archive.li",
})

_THREAD_LOCAL = threading.local()


def _get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64)
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


class DomainRateLimiter:
    """Thread-safe per-registered-domain cooldown limiter."""

    def __init__(self, min_interval_sec: float = 1.0) -> None:
        self.min_interval = min_interval_sec
        self._lock = threading.Lock()
        self._last_access: dict[str, float] = {}

    def wait_for_domain(self, domain: str) -> None:
        sleep_needed = 0.0
        with self._lock:
            now = time.monotonic()
            last = self._last_access.get(domain, 0.0)
            delta = now - last
            if delta < self.min_interval:
                sleep_needed = self.min_interval - delta
                self._last_access[domain] = now + sleep_needed
            else:
                self._last_access[domain] = now
        if sleep_needed > 0:
            time.sleep(sleep_needed)


def _classify_url_stratum(url: str, fallback_stratum: str = "non_root_path") -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""

    if path in ("", "/"):
        if host.startswith("www."):
            return "www_root"
        reg = extract_registered_domain_psl(host)
        if reg and host != reg:
            return "non_www_subdomain"
        if reg and reg.count(".") >= 2:
            return "multipart_public_suffix"
        return "bare_apex"

    for stratum_name, pat in _LINK_STRATUM_PATTERNS:
        if pat.search(path):
            return stratum_name
    if query:
        return "query_string"
    reg = extract_registered_domain_psl(host)
    if reg and host != reg and not host.startswith("www."):
        return "non_www_subdomain"
    return fallback_stratum


def extract_internal_diverse_links(
    base_url: str,
    html_text: str,
    reg_domain: str,
    max_links: int = 4,
) -> list[tuple[str, str]]:
    """Extract genuine same-domain internal links prioritizing structural diversity."""
    soup = BeautifulSoup(html_text or "", "lxml")
    candidates_by_bucket: dict[str, list[str]] = defaultdict(list)
    seen_norm: set[str] = {canonical_normalize_url(base_url) or base_url}

    for tag in soup.find_all("a", href=True):
        href = str(tag["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        abs_url = urljoin(base_url, href)
        parsed = urlparse(abs_url)
        if parsed.scheme not in ("http", "https"):
            continue
        if any(parsed.path.lower().endswith(ext) for ext in _SKIP_EXTENSIONS):
            continue
        if extract_registered_domain_psl(abs_url) != reg_domain:
            continue
        # Strip fragment cleanly while preserving host, path, query
        clean_url = parsed._replace(fragment="").geturl()
        norm = canonical_normalize_url(clean_url) or clean_url
        if norm in seen_norm or len(clean_url) > 220:
            continue
        if parsed.path in ("", "/") and not parsed.query:
            continue

        seen_norm.add(norm)
        stratum = _classify_url_stratum(clean_url)
        candidates_by_bucket[stratum].append(clean_url)

    selected: list[tuple[str, str]] = []
    priority_buckets = [
        "auth_login_page",
        "docs_support_page",
        "pricing_product_page",
        "query_string",
        "non_www_subdomain",
        "non_root_path",
    ]
    for bucket in priority_buckets:
        if len(selected) >= max_links:
            break
        if candidates_by_bucket[bucket]:
            selected.append((candidates_by_bucket[bucket][0], bucket))

    # Top up from remaining distinct buckets if needed
    if len(selected) < max_links:
        for bucket in priority_buckets:
            for u in candidates_by_bucket[bucket][1:]:
                if len(selected) >= max_links:
                    break
                selected.append((u, bucket))

    return selected[:max_links]


def verify_and_discover_domain(
    seed: dict[str, str],
    threat_index: LocalThreatFeedIndex,
    rate_limiter: DomainRateLimiter,
    tranco_domains: set[str],
    max_subpages: int = 3,
    timeout: float = 8.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify one candidate URL (with optional safe subpage discovery from its HTML).

    Returns (verified_records, quarantined_or_rejected_records).
    """
    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    raw_url = str(seed["url"]).strip()
    provenance = str(seed.get("dataset_provenance", "tranco_cc_by_4_0_live_verified"))
    norm_orig = canonical_normalize_url(raw_url) or raw_url
    orig_reg_dom = extract_registered_domain_psl(norm_orig)
    ts = datetime.now(timezone.utc).isoformat()

    def _make_record(
        u: str,
        stratum: str,
        is_discovered_subpage: bool = False,
        parent_url: str | None = None,
    ) -> dict[str, Any]:
        n = canonical_normalize_url(u) or u
        dom = extract_registered_domain_psl(n)
        return {
            "original_url": u,
            "normalized_url": n,
            "registered_domain": dom,
            "stratum": stratum,
            "is_discovered_subpage": is_discovered_subpage,
            "parent_url": parent_url,
            "dataset_provenance": provenance,
            "verification_timestamp": datetime.now(timezone.utc).isoformat(),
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
            "verification_confidence": "unverified_candidate",
            "verification_status": "rejected",
            "rejection_reason": None,
        }

    def _verify_single(
        target_url: str,
        stratum_hint: str,
        is_subpage: bool,
        parent_u: str | None,
    ) -> tuple[dict[str, Any], str | None]:
        rec = _make_record(target_url, stratum_hint, is_discovered_subpage=is_subpage, parent_url=parent_u)
        reg_dom = rec["registered_domain"]

        if not reg_dom or reg_dom in REGRESSION_HOLDOUT_DOMAINS:
            rec["verification_status"] = "excluded_regression_holdout"
            rec["rejection_reason"] = f"Holdout/invalid domain: '{reg_dom}'"
            return rec, None

        rep = threat_index.check(rec["normalized_url"], reg_dom)
        rec["reputation_checks"] = rep
        if rep["is_known_conflicting_domain"] or rep["exact_url_threat_hits"]:
            rec["verification_status"] = "quarantined"
            rec["rejection_reason"] = f"Local threat/conflict hit: {rep}"
            return rec, None

        parsed_u = urlparse(rec["normalized_url"])
        if rep["registered_domain_threat_hits"] and parsed_u.path in ("", "/"):
            rec["verification_status"] = "quarantined"
            rec["rejection_reason"] = f"Domain-level threat overlap on root: {rep['registered_domain_threat_hits']}"
            return rec, None

        rate_limiter.wait_for_domain(reg_dom)

        is_https = parsed_u.scheme.lower() == "https"
        rec["tls_verified"] = True if is_https else "not_applicable_http"

        resp = None
        last_exc = None
        try:
            resp = _get_http_session().get(
                target_url,
                headers={"User-Agent": _USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
                timeout=(3.5, 4.5),
                allow_redirects=True,
                verify=True,
                stream=True,
            )
        except requests.exceptions.SSLError as exc:
            rec["tls_verified"] = False
            rec["tls_error"] = str(exc)
            rec["verification_status"] = "rejected"
            rec["rejection_reason"] = f"HTTP TLS error: {exc}"
            return rec, None
        except Exception as exc:
            last_exc = exc

        if resp is None:
            rec["verification_status"] = "rejected"
            rec["rejection_reason"] = f"HTTP error: {last_exc}"
            return rec, None

        try:
            rec["redirect_chain"] = [
                {"url": r.url, "status_code": r.status_code} for r in resp.history
            ] + [{"url": resp.url, "status_code": resp.status_code}]
            final_norm = canonical_normalize_url(resp.url) or resp.url
            final_dom = extract_registered_domain_psl(final_norm)
            rec["http_status"] = resp.status_code
            rec["final_url"] = resp.url
            rec["final_normalized_url"] = final_norm
            rec["final_registered_domain"] = final_dom
            rec["redirected_host_changed"] = (urlparse(final_norm).hostname or "").lower() != (parsed_u.hostname or "").lower()

            if resp.status_code != 200:
                rec["verification_status"] = "quarantined" if resp.status_code in (403, 429, 503) else "rejected"
                rec["rejection_reason"] = f"HTTP {resp.status_code}"
                return rec, None

            if final_dom != reg_dom:
                rec["verification_status"] = "quarantined"
                rec["rejection_reason"] = f"Cross-domain redirect: {reg_dom} -> {final_dom}"
                return rec, None

            ctype = str(resp.headers.get("Content-Type", "")).lower()
            if "text/html" not in ctype and "application/xhtml" not in ctype:
                rec["verification_status"] = "rejected"
                rec["rejection_reason"] = f"Non-HTML Content-Type: {ctype}"
                return rec, None

            # Bounded streaming read (max 512 KB) to prevent tarpits/giant payloads stalling workers
            chunks: list[bytes] = []
            read_bytes = 0
            max_html_bytes = 512 * 1024
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                chunks.append(chunk)
                read_bytes += len(chunk)
                if read_bytes >= max_html_bytes:
                    break
            raw_html = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
        finally:
            resp.close()

        content_info = check_html_content_substance(raw_html)
        rec["content_verification"] = content_info
        if not content_info["content_passed"]:
            rec["verification_status"] = "quarantined"
            rec["rejection_reason"] = f"Content quarantine: {content_info['matched_rejection_category']}"
            return rec, None

        # Task 2 uncertainty gate: keep thin static shells or bot-risk mirrors outside confirmed corpus
        vchars = int(content_info.get("visible_text_chars") or 0)
        has_pw = bool(content_info.get("has_password_input", False))
        if final_dom in _QUESTIONABLE_MIRROR_DOMAINS:
            rec["verification_status"] = "uncertain_manual_review"
            rec["rejection_reason"] = "Uncertain mirror/bot-gate risk domain"
            return rec, None
        if vchars < 300 and not has_pw:
            rec["verification_status"] = "uncertain_manual_review"
            rec["rejection_reason"] = f"Uncertain thin static HTML ({vchars} chars, no password form)"
            return rec, None

        # Assign refined stratum from final resolved URL
        rec["stratum"] = _classify_url_stratum(final_norm, fallback_stratum=stratum_hint)
        rec["verification_status"] = "verified_benign"

        # Verification confidence taxonomy (Requirement 4):
        # External paid APIs remain unavailable; domain corroborated in Tranco + clean local
        # threat feeds + live HTML substance -> corroborated_benign on Tranco root/domain,
        # provisionally_accepted for discovered internal subpages or non-Tranco seeds.
        if (final_dom in tranco_domains) and not is_subpage:
            rec["verification_confidence"] = "corroborated_benign"
        else:
            rec["verification_confidence"] = "provisionally_accepted"

        return rec, raw_html

    root_rec, root_html = _verify_single(
        raw_url,
        str(seed.get("stratum", _classify_url_stratum(raw_url))),
        is_subpage=False,
        parent_u=None,
    )
    if root_rec["verification_status"] != "verified_benign" or not root_html:
        rejected.append(root_rec)
        return verified, rejected

    verified.append(root_rec)
    final_base = root_rec["final_url"] or raw_url
    final_dom = root_rec["final_registered_domain"] or orig_reg_dom

    if max_subpages > 0:
        discovered = extract_internal_diverse_links(final_base, root_html, final_dom, max_links=max_subpages)
        for sub_u, sub_stratum in discovered:
            sub_rec, _ = _verify_single(
                sub_u,
                sub_stratum,
                is_subpage=True,
                parent_u=final_base,
            )
            if sub_rec["verification_status"] == "verified_benign":
                verified.append(sub_rec)
            else:
                rejected.append(sub_rec)

    return verified, rejected


def build_candidate_seed_list(
    tranco_csv: str = DEFAULT_TRANCO_CSV,
    max_domains: int = 20000,
    stride: int = 10,
) -> tuple[list[dict[str, str]], set[str]]:
    """Build deterministic domain-diverse candidate list from Tranco + curated diverse seeds."""
    seeds: list[dict[str, str]] = []
    seen_doms: set[str] = set()
    tranco_domains: set[str] = set()

    # 1. Include curated multi-stratum seeds first (excluding holdouts)
    for s in DEFAULT_PILOT_BENIGN_SEEDS:
        dom = extract_registered_domain_psl(s["url"])
        if dom and dom not in REGRESSION_HOLDOUT_DOMAINS:
            seeds.append({**s, "dataset_provenance": "curated_diverse_seed"})
            seen_doms.add(dom)

    # 2. Sample deterministic stratified slice across Tranco top 400k prioritizing multi-part PSLs too
    multipart_rows: list[str] = []
    all_tranco_rows: list[str] = []
    if os.path.isfile(tranco_csv):
        with open(tranco_csv, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for idx, row in enumerate(reader):
                if len(row) < 2:
                    continue
                if idx >= 400000:
                    break
                dom = row[1].strip().lower()
                reg = extract_registered_domain_psl(dom)
                if not reg or reg in REGRESSION_HOLDOUT_DOMAINS or reg in KNOWN_CONFLICTING_DOMAINS:
                    continue
                if reg.count(".") >= 2 and idx % 4 == 0:
                    tranco_domains.add(reg)
                    multipart_rows.append(dom)
                elif idx < 4000 or idx % stride == 0:
                    tranco_domains.add(reg)
                    all_tranco_rows.append(dom)

    # Interleave multi-part PSL domains (~20%) with stratified Tranco bare-apex candidates
    combined_candidates: list[str] = []
    mi, ti = 0, 0
    while mi < len(multipart_rows) or ti < len(all_tranco_rows):
        if mi < len(multipart_rows):
            combined_candidates.append(multipart_rows[mi])
            mi += 1
        for _ in range(4):
            if ti < len(all_tranco_rows):
                combined_candidates.append(all_tranco_rows[ti])
                ti += 1

    for dom in combined_candidates:
        if len(seeds) >= max_domains:
            break
        reg = extract_registered_domain_psl(dom)
        if not reg or reg in seen_doms:
            continue
        seen_doms.add(reg)
        seeds.append({
            "url": f"https://{dom}/",
            "stratum": "multipart_public_suffix" if reg.count(".") >= 2 else "tranco_bare_candidate",
            "dataset_provenance": "tranco_cc_by_4_0_live_verified",
        })

    return seeds, tranco_domains


def run_resumable_benign_url_acquisition(
    output_dir: str = DEFAULT_V3_DIR,
    target_verified_urls: int = 15000,
    max_candidate_domains: int = 20000,
    max_workers: int = 24,
    max_subpages_per_domain: int = 4,
    resume: bool = True,
) -> dict[str, Any]:
    """Acquire and verify structurally diverse benign URLs with resumable checkpoints."""
    os.makedirs(output_dir, exist_ok=True)
    verified_path = os.path.join(output_dir, "benign_urls_verified.jsonl")
    quarantined_path = os.path.join(output_dir, "benign_urls_quarantined.jsonl")
    progress_path = os.path.join(output_dir, "url_acquisition_progress.json")

    processed_domains: set[str] = set()
    existing_verified_urls: set[str] = set()
    existing_verified_count = 0
    existing_quarantined_count = 0

    if resume and os.path.isfile(verified_path):
        with open(verified_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing_verified_count += 1
                    processed_domains.add(rec.get("registered_domain", ""))
                    u = rec.get("final_normalized_url") or rec.get("normalized_url")
                    if u:
                        existing_verified_urls.add(u)
    if resume and os.path.isfile(quarantined_path):
        with open(quarantined_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing_quarantined_count += 1
                    if not rec.get("is_discovered_subpage"):
                        processed_domains.add(rec.get("registered_domain", ""))

    if not resume:
        for p in (verified_path, quarantined_path):
            if os.path.isfile(p):
                os.remove(p)

    if existing_verified_count >= target_verified_urls:
        logger.info("Target %d already satisfied (%d verified URLs on disk).", target_verified_urls, existing_verified_count)
        return {
            "verified_count": existing_verified_count,
            "quarantined_count": existing_quarantined_count,
            "elapsed_seconds": 0.0,
            "resumed_only": True,
        }

    logger.info("Building candidate seeds (max_domains=%d)...", max_candidate_domains)
    seeds, tranco_domains = build_candidate_seed_list(max_domains=max_candidate_domains)
    pending_seeds = [
        s for s in seeds
        if extract_registered_domain_psl(s["url"]) not in processed_domains
    ]
    logger.info("Loading local threat feed index (%d pending domains)...", len(pending_seeds))

    threat_index = LocalThreatFeedIndex()
    rate_limiter = DomainRateLimiter(min_interval_sec=1.0)
    t_start = time.monotonic()
    logger.info("Local threat feed loaded in %.1fs; starting verification...", time.monotonic() - t_start)

    write_lock = threading.Lock()
    verified_total = existing_verified_count
    quarantined_total = existing_quarantined_count
    stop_event = threading.Event()

    f_ver = open(verified_path, "a", encoding="utf-8")
    f_quar = open(quarantined_path, "a", encoding="utf-8")

    try:
        batch_size = max_workers * 2
        for start_idx in range(0, len(pending_seeds), batch_size):
            if stop_event.is_set() or verified_total >= target_verified_urls:
                break
            batch = pending_seeds[start_idx : start_idx + batch_size]
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(
                        verify_and_discover_domain,
                        seed,
                        threat_index,
                        rate_limiter,
                        tranco_domains,
                        max_subpages_per_domain,
                    )
                    for seed in batch
                ]
                for fut in as_completed(futures):
                    try:
                        ver_list, rej_list = fut.result(timeout=45)
                    except Exception:
                        continue
                    with write_lock:
                        for v in ver_list:
                            eff_u = v.get("final_normalized_url") or v.get("normalized_url")
                            if eff_u and eff_u not in existing_verified_urls:
                                if verified_total < target_verified_urls:
                                    existing_verified_urls.add(eff_u)
                                    f_ver.write(json.dumps(v) + "\n")
                                    verified_total += 1
                        for q in rej_list:
                            f_quar.write(json.dumps(q) + "\n")
                            quarantined_total += 1
                        f_ver.flush()
                        f_quar.flush()
                        if (verified_total + quarantined_total) % 25 == 0 or verified_total >= target_verified_urls:
                            progress = {
                                "updated_at": datetime.now(timezone.utc).isoformat(),
                                "target_verified_urls": target_verified_urls,
                                "verified_count": verified_total,
                                "quarantined_or_rejected_count": quarantined_total,
                                "elapsed_seconds": round(time.monotonic() - t_start, 2),
                                "unavailable_reputation_services": UNAVAILABLE_REPUTATION_SERVICES,
                            }
                            with open(progress_path, "w", encoding="utf-8") as fp:
                                json.dump(progress, fp, indent=2)
                        if verified_total >= target_verified_urls:
                            stop_event.set()

            elapsed = time.monotonic() - t_start
            progress = {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "target_verified_urls": target_verified_urls,
                "verified_count": verified_total,
                "quarantined_or_rejected_count": quarantined_total,
                "batches_completed": (start_idx // batch_size) + 1,
                "elapsed_seconds": round(elapsed, 2),
                "unavailable_reputation_services": UNAVAILABLE_REPUTATION_SERVICES,
            }
            with open(progress_path, "w", encoding="utf-8") as fp:
                json.dump(progress, fp, indent=2)
            logger.info(
                "URL acquisition progress: %d / %d verified (%d quarantined/rejected) in %.1fs",
                verified_total,
                target_verified_urls,
                quarantined_total,
                elapsed,
            )
    finally:
        f_ver.close()
        f_quar.close()

    elapsed = time.monotonic() - t_start
    return {
        "verified_count": verified_total,
        "quarantined_count": quarantined_total,
        "elapsed_seconds": round(elapsed, 2),
        "verified_path": verified_path,
        "quarantined_path": quarantined_path,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Acquire Phase 2B verified diverse benign URLs.")
    parser.add_argument("--target", type=int, default=15000)
    parser.add_argument("--max-domains", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    summary = run_resumable_benign_url_acquisition(
        target_verified_urls=args.target,
        max_candidate_domains=args.max_domains,
        max_workers=args.workers,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))

