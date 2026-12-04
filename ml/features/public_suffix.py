"""
PhishGuard – Deterministic Mozilla Public Suffix List (PSL) Resolver

Uses the vendored snapshot at ``ml/features/data/public_suffix_list.dat``
(MPL-2.0, https://publicsuffix.org/list/public_suffix_list.dat) for reproducible,
offline public-suffix, registered-domain, and subdomain extraction.
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
from functools import lru_cache
from urllib.parse import urlparse

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DEFAULT_PSL_PATH = os.path.join(_DATA_DIR, "public_suffix_list.dat")


def _extract_host_from_target(target: str) -> str:
    """Extract normalized lowercase ASCII/Unicode hostname without port or brackets."""
    if not target or not isinstance(target, str):
        return ""

    raw = target.strip()
    if not raw:
        return ""

    parse_target = raw if ("://" in raw or raw.startswith("//")) else ("http://" + raw)
    try:
        parsed = urlparse(parse_target)
        host = (parsed.hostname or "").lower().strip()
        netloc = (parsed.netloc or "").lower().strip()
        if "@" in netloc:
            netloc = netloc.rsplit("@", 1)[-1]
        # Handle unbracketed bare IPv6 URLs where urlparse.hostname truncates at first ':'
        if netloc.count(":") >= 2 and not netloc.startswith("["):
            try:
                ipaddress.ip_address(netloc.split("%", 1)[0])
                return netloc
            except ValueError:
                pass
        return host.rstrip(".")
    except ValueError:
        return ""


class PublicSuffixResolver:
    """Deterministic parser & evaluator for the Mozilla Public Suffix List."""

    def __init__(self, psl_path: str = DEFAULT_PSL_PATH) -> None:
        if not os.path.isfile(psl_path):
            raise FileNotFoundError(f"Public Suffix List file not found: {psl_path}")

        with open(psl_path, "rb") as f:
            raw_bytes = f.read()

        self.psl_path = os.path.abspath(psl_path)
        self.psl_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        self._icann_exact: set[str] = set()
        self._icann_wildcards: set[str] = set()
        self._icann_exceptions: set[str] = set()

        self._private_exact: set[str] = set()
        self._private_wildcards: set[str] = set()
        self._private_exceptions: set[str] = set()

        in_private = False
        for raw_line in raw_bytes.decode("utf-8").splitlines():
            line = raw_line.strip()
            if "===BEGIN PRIVATE DOMAINS===" in line:
                in_private = True
                continue
            if "===END PRIVATE DOMAINS===" in line:
                in_private = False
                continue
            if not line or line.startswith("//"):
                continue

            token = line.split()[0].lower()
            is_exception = token.startswith("!")
            if is_exception:
                token = token[1:]

            is_wildcard = token.startswith("*.")
            if is_wildcard:
                token = token[2:]

            # Normalize IDNA/punycode so ASCII hostnames match Unicode rules identically
            try:
                ascii_token = token.encode("idna").decode("ascii").lower()
            except UnicodeError:
                ascii_token = token.lower()

            target_exact = self._private_exact if in_private else self._icann_exact
            target_wild = self._private_wildcards if in_private else self._icann_wildcards
            target_exc = self._private_exceptions if in_private else self._icann_exceptions

            for variant in {token, ascii_token}:
                if is_exception:
                    target_exc.add(variant)
                elif is_wildcard:
                    target_wild.add(variant)
                else:
                    target_exact.add(variant)

    def split_hostname(
        self,
        target: str,
        include_private: bool = False,
    ) -> dict[str, str | int]:
        """Split a URL or hostname into ``subdomain``, ``registered_domain``, and ``public_suffix``.

        For IPv4/IPv6 literals or single-label hosts (e.g., ``localhost``), returns
        ``registered_domain=host``, ``public_suffix=""``, ``subdomain=""``, and
        ``num_subdomains=0``.
        """
        host = _extract_host_from_target(target)
        if not host:
            return {
                "hostname": "",
                "subdomain": "",
                "registered_domain": "",
                "public_suffix": "",
                "num_subdomains": 0,
            }

        # Check IPv4 / IPv6 literals directly
        ip_candidate = host.strip("[]").split("%", 1)[0]
        try:
            ipaddress.ip_address(ip_candidate)
            return {
                "hostname": host,
                "subdomain": "",
                "registered_domain": ip_candidate,
                "public_suffix": "",
                "num_subdomains": 0,
            }
        except ValueError:
            pass

        labels = [p for p in host.split(".") if p]
        if len(labels) <= 1:
            return {
                "hostname": host,
                "subdomain": "",
                "registered_domain": host,
                "public_suffix": "",
                "num_subdomains": 0,
            }

        # Normalize labels to punycode for deterministic matching
        norm_labels: list[str] = []
        for lbl in labels:
            try:
                norm_labels.append(lbl.encode("idna").decode("ascii").lower())
            except UnicodeError:
                norm_labels.append(lbl.lower())

        suffix_len = self._match_suffix_length(norm_labels, include_private=include_private)
        if suffix_len <= 0:
            # Implicit PSL '*' fallback rule: rightmost label is the TLD
            suffix_len = 1

        if suffix_len >= len(labels):
            # Input host IS itself a public suffix (e.g. 'co.uk')
            return {
                "hostname": host,
                "subdomain": "",
                "registered_domain": host,
                "public_suffix": host,
                "num_subdomains": 0,
            }

        suffix = ".".join(labels[len(labels) - suffix_len :])
        reg_domain = ".".join(labels[len(labels) - suffix_len - 1 :])
        sub_parts = labels[: len(labels) - suffix_len - 1]
        subdomain = ".".join(sub_parts)

        return {
            "hostname": host,
            "subdomain": subdomain,
            "registered_domain": reg_domain,
            "public_suffix": suffix,
            "num_subdomains": len(sub_parts),
        }

    def _match_suffix_length(self, labels: list[str], include_private: bool = False) -> int:
        n = len(labels)
        best_len = 0

        for i in range(n):
            candidate = ".".join(labels[i:])
            cand_len = n - i

            # Check exception rules (!label.suffix) -> prevails with length cand_len - 1
            if candidate in self._icann_exceptions or (include_private and candidate in self._private_exceptions):
                return max(1, cand_len - 1)

            # Check wildcard rules (*.parent) matching candidate if i + 1 < n
            if i + 1 <= n:
                parent = ".".join(labels[i + 1 :]) if i + 1 < n else ""
                if parent and (
                    parent in self._icann_wildcards
                    or (include_private and parent in self._private_wildcards)
                ):
                    if cand_len > best_len:
                        best_len = cand_len

            # Check exact rules
            if candidate in self._icann_exact or (include_private and candidate in self._private_exact):
                if cand_len > best_len:
                    best_len = cand_len

        return best_len


@lru_cache(maxsize=1)
def get_default_psl_resolver() -> PublicSuffixResolver:
    """Return the cached default PublicSuffixResolver backed by the vendored PSL."""
    return PublicSuffixResolver(DEFAULT_PSL_PATH)


def extract_registered_domain_psl(target: str, include_private: bool = False) -> str:
    """Return the PSL registered domain for *target*."""
    return str(get_default_psl_resolver().split_hostname(target, include_private=include_private)["registered_domain"])


def count_subdomains_psl(target: str, include_private: bool = False) -> int:
    """Return the accurate subdomain label count above the PSL registered domain."""
    return int(get_default_psl_resolver().split_hostname(target, include_private=include_private)["num_subdomains"])

