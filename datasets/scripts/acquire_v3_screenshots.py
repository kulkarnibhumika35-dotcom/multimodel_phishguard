"""
PhishGuard – Phase 2C Resumable Visual Screenshot Acquisition (Persistent CDP Pool)

1. Captures genuine benign webpage screenshots into ``datasets/v3/screenshots/benign/``
   using a persistent warm Chromium/CDP browser pool with per-task isolated
   ``BrowserContext`` instances at exact ``1920x1080`` (matching Zenodo V2.0 phishing
   screenshots to eliminate viewport/resolution bias).
2. Enforces per-context isolation: incognito BrowserContext per task, explicit cookie/
   storage clearing and context disposal between tasks, denied permissions & downloads,
   strict pre-navigation and post-redirect SSRF / holdout / threat-feed / cross-domain
   redirect guards, bounded concurrency, and per-domain rate limits.
3. Reuses verified, pre-captured CC BY 4.0 phishing screenshots from Zenodo V2.0
   (local ``datasets/screenshots/`` first, then selective HTTP Range reads via
   ``acquire_visual_dataset.py``) without visiting any active malicious URLs.
4. Enforces exact SHA-256 and perceptual dHash (64-bit, Hamming <= 6) deduplication
   across the entire combined corpus, excludes blank/nearly-blank images, and excludes
   regression holdout & conflict domains.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import ctypes
import ctypes.wintypes
import hashlib
import json
import logging
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
import websockets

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
from datasets.scripts.benign_verification_pipeline import (
    REGRESSION_HOLDOUT_DOMAINS,
    LocalThreatFeedIndex,
)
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

# Domains / hosts flagged during Task 2 manual audit for conservative exclusion unless reviewed
QUESTIONABLE_MIRROR_DOMAINS: frozenset[str] = frozenset({
    "archive.is",
    "archive.ph",
    "archive.today",
    "archive.md",
    "archive.vn",
    "archive.fo",
    "archive.li",
})


def is_uncertain_benign_record(rec: dict[str, Any]) -> tuple[bool, str | None]:
    """Identify uncertain benign verification records that require manual review."""
    if rec.get("uncertain_manual_review"):
        return True, str(rec.get("uncertainty_reason") or "flagged_uncertain_manual_review")
    dom = (rec.get("final_registered_domain") or rec.get("registered_domain") or "").lower()
    if dom in QUESTIONABLE_MIRROR_DOMAINS:
        return True, "archive_mirror_bot_gate_risk"
    cv = rec.get("content_verification")
    if isinstance(cv, dict):
        vchars = int(cv.get("visible_text_chars") or 0)
        has_pw = bool(cv.get("has_password_input", False))
        # Very thin static HTML (< 300 chars) without login form suggests JS shell or thin gate
        if vchars < 300 and not has_pw:
            return True, f"very_thin_static_html({vchars}c)"
    return False, None


def is_safe_navigation_target(
    url: str,
    expected_reg_domain: str | None = None,
    threat_index: LocalThreatFeedIndex | None = None,
) -> tuple[bool, str | None]:
    """Validate URL scheme, public-routing host safety, holdout/conflict/threat exclusion."""
    if not url or not isinstance(url, str):
        return False, "empty_url"
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"unsafe_scheme:{parsed.scheme}"
    host = (parsed.hostname or "").strip().lower()
    if not host or host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        return False, f"unsafe_local_host:{host}"

    import ipaddress
    try:
        ip_obj = ipaddress.ip_address(host.strip("[]"))
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            return False, f"unsafe_non_public_ip:{host}"
    except ValueError:
        pass

    reg_dom = extract_registered_domain_psl(url)
    if not reg_dom:
        return False, "unresolvable_registered_domain"
    if reg_dom in REGRESSION_HOLDOUT_DOMAINS:
        return False, f"regression_holdout_domain:{reg_dom}"
    if reg_dom in KNOWN_CONFLICTING_DOMAINS:
        return False, f"known_conflicting_domain:{reg_dom}"
    if expected_reg_domain and reg_dom != expected_reg_domain.lower():
        return False, f"cross_domain_redirect:{expected_reg_domain}->{reg_dom}"

    if threat_index is not None:
        rep = threat_index.check(url, reg_dom)
        if rep["is_known_conflicting_domain"] or rep["exact_url_threat_hits"]:
            return False, f"local_threat_hit:{rep['exact_url_threat_hits']}"
        if rep["registered_domain_threat_hits"] and parsed.path in ("", "/"):
            return False, f"root_domain_threat_hit:{rep['registered_domain_threat_hits']}"

    return True, None


def select_stratified_benign_targets(
    verified_jsonl_path: str,
    max_targets: int = 2500,
    max_per_domain: int = 2,
    exclude_uncertain: bool = True,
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
            if exclude_uncertain:
                uncertain, _ = is_uncertain_benign_record(rec)
                if uncertain:
                    continue
            stratum = rec.get("stratum", "unspecified")
            by_stratum[stratum].append(rec)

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


def _finalize_captured_image(
    img: np.ndarray,
    png_bytes: bytes | None,
    out_png: str,
    cand: dict[str, Any],
    eff_u: str,
    dom: str,
    source_tag: str = "verified_benign_live_1080p",
    min_entropy: float = 0.50,
) -> dict[str, Any]:
    """Validate dimensions/blankness/entropy, write atomically, extract dHash + 30 visual features."""
    if img is None or img.size == 0:
        return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": "corrupted_png"}

    h, w = img.shape[:2]
    if (w, h) != (1920, 1080):
        return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"unexpected_resolution_{w}x{h}"}

    is_blank, blank_reason, _ = is_blank_or_nearly_blank(img)
    if is_blank:
        return {"status": "rejected_blank", "url": eff_u, "registered_domain": dom, "reason": f"blank_{blank_reason}"}

    vis_feats = extract_visual_features(img)
    if float(vis_feats.get("image_entropy", 0.0)) < min_entropy:
        return {
            "status": "rejected_low_entropy",
            "url": eff_u,
            "registered_domain": dom,
            "reason": f"low_entropy_{vis_feats['image_entropy']:.2f}",
        }

    tmp_path = out_png + ".tmp"
    if png_bytes is not None:
        with open(tmp_path, "wb") as f:
            f.write(png_bytes)
        os.replace(tmp_path, out_png)
        sha = hashlib.sha256(png_bytes).hexdigest()
    else:
        sha = compute_sha256_file(out_png)

    dhash = compute_perceptual_dhash(img)
    theme = "dark" if vis_feats["mean_brightness"] < 110.0 else "light"

    return {
        "status": "captured",
        "url": eff_u,
        "original_url": cand.get("original_url"),
        "registered_domain": dom,
        "threat_category": "legitimate",
        "label": 0,
        "source": source_tag,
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


def _capture_single_1080p_legacy(
    cand: dict[str, Any],
    shot_dir: str,
    browser_exe: str,
    rate_limiter: DomainRateLimiter,
    threat_index: LocalThreatFeedIndex | None = None,
    timeout_sec: int = 25,
) -> dict[str, Any]:
    """Legacy capture: spawns an isolated Chrome process for a single URL."""
    eff_u = cand.get("final_normalized_url") or cand.get("normalized_url")
    dom = cand.get("final_registered_domain") or cand.get("registered_domain")
    safe, unsafe_reason = is_safe_navigation_target(eff_u, expected_reg_domain=dom, threat_index=threat_index)
    if not safe:
        return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"safety_block:{unsafe_reason}"}

    rate_limiter.wait_for_domain(dom)
    url_hash8 = hashlib.sha256(eff_u.encode("utf-8")).hexdigest()[:8]
    out_png = os.path.join(shot_dir, f"{_slugify_filename(dom, 32)}_{url_hash8}.png")

    with tempfile.TemporaryDirectory(prefix="pg2c_legacy_") as profile_dir:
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
    res = _finalize_captured_image(img, None, out_png, cand, eff_u, dom)
    if res["status"] != "captured":
        try:
            os.remove(out_png)
        except OSError:
            pass
    return res


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class PersistentCDPBrowser:
    """Warm headless Chrome process with multiplexed CDP WebSocket & context isolation."""

    def __init__(self, browser_exe: str, browser_id: int = 0) -> None:
        self.browser_exe = browser_exe
        self.browser_id = browser_id
        self._profile_dir: tempfile.TemporaryDirectory[str] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._ws: Any = None
        self._reader_task: asyncio.Task[None] | None = None
        self._msg_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._session_events: dict[str, asyncio.Queue[dict[str, Any]]] = {}
        self._restart_lock = asyncio.Lock()

    async def start(self) -> None:
        await self.close()
        port = _find_free_port()
        self._profile_dir = tempfile.TemporaryDirectory(prefix=f"pg2c_cdp_{self.browser_id}_")
        cmd = [
            self.browser_exe,
            f"--remote-debugging-port={port}",
            f"--user-data-dir={self._profile_dir.name}",
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "--disable-popup-blocking",
            "--hide-scrollbars",
            "--window-size=1920,1080",
            "--force-device-scale-factor=1",
            "--mute-audio",
            "about:blank",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        ws_url = None
        for _ in range(50):
            if self._proc.poll() is not None:
                raise RuntimeError(f"Headless Chrome exited prematurely with code {self._proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1.0) as resp:
                    info = json.loads(resp.read().decode("utf-8"))
                    ws_url = info.get("webSocketDebuggerUrl")
                    if ws_url:
                        break
            except Exception:
                await asyncio.sleep(0.15)
        if not ws_url:
            raise RuntimeError("Failed to obtain Chrome DevTools WebSocket URL.")

        self._ws = await websockets.connect(ws_url, max_size=48 * 1024 * 1024, ping_interval=20, ping_timeout=20)
        self._msg_id = 0
        self._pending = {}
        self._session_events = {}
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                mid = msg.get("id")
                if mid is not None and mid in self._pending:
                    fut = self._pending.pop(mid)
                    if not fut.done():
                        fut.set_result(msg)
                else:
                    sid = msg.get("sessionId")
                    if sid and sid in self._session_events:
                        self._session_events[sid].put_nowait(msg)
        except Exception:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(ConnectionError("CDP WebSocket closed"))
            self._pending.clear()

    async def ensure_alive(self) -> None:
        async with self._restart_lock:
            alive = (
                self._proc is not None
                and self._proc.poll() is None
                and self._ws is not None
                and self._reader_task is not None
                and not self._reader_task.done()
            )
            if not alive:
                await self.start()

    async def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        session_id: str | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        if self._ws is None:
            raise ConnectionError("CDP WebSocket not initialized")
        self._msg_id += 1
        mid = self._msg_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[mid] = fut
        payload: dict[str, Any] = {"id": mid, "method": method, "params": params or {}}
        if session_id:
            payload["sessionId"] = session_id
        try:
            await self._ws.send(json.dumps(payload))
            res = await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(mid, None)
        if "error" in res:
            raise RuntimeError(f"CDP {method} error: {res['error']}")
        return res.get("result", {})

    async def capture_url(
        self,
        cand: dict[str, Any],
        shot_dir: str,
        threat_index: LocalThreatFeedIndex | None = None,
        timeout_sec: float = 18.0,
        settle_sec: float = 1.0,
    ) -> dict[str, Any]:
        """Execute one isolated capture in a fresh BrowserContext and clean all state."""
        eff_u = cand.get("final_normalized_url") or cand.get("normalized_url")
        dom = cand.get("final_registered_domain") or cand.get("registered_domain")
        safe, unsafe_reason = is_safe_navigation_target(eff_u, expected_reg_domain=dom, threat_index=threat_index)
        if not safe:
            return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"safety_block:{unsafe_reason}"}

        await self.ensure_alive()

        ctx_id: str | None = None
        target_id: str | None = None
        sid: str | None = None
        final_origin: str | None = None
        observed_doc_urls: list[str] = []
        main_doc_status: int | None = None

        try:
            ctx_res = await self.send("Target.createBrowserContext", {"disposeOnDetach": True})
            ctx_id = ctx_res["browserContextId"]

            # Deny permissions & block downloads in this isolated context
            try:
                await self.send("Browser.resetPermissions", {"browserContextId": ctx_id})
                await self.send("Browser.setDownloadBehavior", {"behavior": "deny", "browserContextId": ctx_id})
            except Exception:
                pass

            tgt_res = await self.send("Target.createTarget", {"url": "about:blank", "browserContextId": ctx_id})
            target_id = tgt_res["targetId"]
            att_res = await self.send("Target.attachToTarget", {"targetId": target_id, "flatten": True})
            sid = att_res["sessionId"]

            ev_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            self._session_events[sid] = ev_queue

            await self.send("Page.enable", session_id=sid)
            await self.send("Network.enable", session_id=sid)
            await self.send("Network.clearBrowserCookies", session_id=sid)
            await self.send(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1920, "height": 1080, "deviceScaleFactor": 1, "mobile": False},
                session_id=sid,
            )

            ft_res = await self.send("Page.getFrameTree", session_id=sid, timeout=5.0)
            main_frame_id = str(((ft_res.get("frameTree") or {}).get("frame") or {}).get("id") or "")

            nav_res = await self.send("Page.navigate", {"url": eff_u}, session_id=sid, timeout=timeout_sec)
            if nav_res.get("frameId"):
                main_frame_id = str(nav_res["frameId"])
            if nav_res.get("errorText"):
                return {
                    "status": "failed",
                    "url": eff_u,
                    "registered_domain": dom,
                    "reason": f"cdp_nav_error:{nav_res['errorText']}",
                }

            deadline = time.monotonic() + timeout_sec
            loaded = False
            unsafe_redirect_err: str | None = None

            while time.monotonic() < deadline:
                rem = max(0.05, deadline - time.monotonic())
                try:
                    ev = await asyncio.wait_for(ev_queue.get(), timeout=min(rem, 0.5))
                except asyncio.TimeoutError:
                    if loaded:
                        break
                    continue

                method = ev.get("method")
                params = ev.get("params") or {}
                ev_frame = str(params.get("frameId") or "")
                is_main_doc = params.get("type") == "Document" and (not main_frame_id or ev_frame == main_frame_id)
                if method == "Network.requestWillBeSent" and is_main_doc:
                    req_u = str((params.get("request") or {}).get("url", ""))
                    if req_u and req_u != "about:blank":
                        observed_doc_urls.append(req_u)
                        ok_r, bad_why = is_safe_navigation_target(req_u, expected_reg_domain=dom, threat_index=threat_index)
                        if not ok_r:
                            unsafe_redirect_err = bad_why
                            break
                elif method == "Network.responseReceived" and is_main_doc:
                    resp_obj = params.get("response") or {}
                    resp_u = str(resp_obj.get("url", ""))
                    st = resp_obj.get("status")
                    if isinstance(st, int):
                        main_doc_status = st
                    if resp_u and resp_u != "about:blank":
                        ok_r, bad_why = is_safe_navigation_target(resp_u, expected_reg_domain=dom, threat_index=threat_index)
                        if not ok_r:
                            unsafe_redirect_err = bad_why
                            break
                elif method == "Page.loadEventFired":
                    loaded = True
                    # Settle briefly for JS rendering, still draining main-frame document/redirect events
                    settle_until = time.monotonic() + settle_sec
                    while time.monotonic() < settle_until:
                        try:
                            ev2 = await asyncio.wait_for(ev_queue.get(), timeout=max(0.02, settle_until - time.monotonic()))
                            m2 = ev2.get("method")
                            p2 = ev2.get("params") or {}
                            ev2_frame = str(p2.get("frameId") or "")
                            if m2 == "Network.requestWillBeSent" and p2.get("type") == "Document" and (not main_frame_id or ev2_frame == main_frame_id):
                                req_u2 = str((p2.get("request") or {}).get("url", ""))
                                if req_u2:
                                    observed_doc_urls.append(req_u2)
                                    ok_r, bad_why = is_safe_navigation_target(req_u2, expected_reg_domain=dom, threat_index=threat_index)
                                    if not ok_r:
                                        unsafe_redirect_err = bad_why
                                        break
                        except asyncio.TimeoutError:
                            break
                    break

            if unsafe_redirect_err:
                return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"unsafe_redirect:{unsafe_redirect_err}"}

            if not loaded:
                return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"browser_timeout_{int(timeout_sec)}s"}

            if main_doc_status is not None and main_doc_status >= 400:
                return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"http_status_{main_doc_status}"}

            hist = await self.send("Page.getNavigationHistory", session_id=sid, timeout=5.0)
            entries = hist.get("entries") or []
            cidx = int(hist.get("currentIndex") or 0)
            final_url = str(entries[cidx]["url"]) if 0 <= cidx < len(entries) else eff_u
            ok_fin, why_fin = is_safe_navigation_target(final_url, expected_reg_domain=dom, threat_index=threat_index)
            if not ok_fin:
                return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"unsafe_final_url:{why_fin}"}

            pf = urlparse(final_url)
            final_origin = f"{pf.scheme}://{pf.netloc}" if pf.scheme and pf.netloc else None

            shot = await self.send("Page.captureScreenshot", {"format": "png", "fromSurface": True}, session_id=sid, timeout=15.0)
            png_bytes = base64.b64decode(shot["data"])
            arr = np.frombuffer(png_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

            url_hash8 = hashlib.sha256(eff_u.encode("utf-8")).hexdigest()[:8]
            out_png = os.path.join(shot_dir, f"{_slugify_filename(dom, 32)}_{url_hash8}.png")
            return _finalize_captured_image(img, png_bytes, out_png, cand, eff_u, dom)

        except Exception as exc:
            return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": f"cdp_error:{exc}"}
        finally:
            if sid:
                try:
                    await self.send("Network.clearBrowserCookies", session_id=sid, timeout=3.0)
                    if final_origin:
                        await self.send(
                            "Storage.clearDataForOrigin",
                            {"origin": final_origin, "storageTypes": "all"},
                            session_id=sid,
                            timeout=3.0,
                        )
                except Exception:
                    pass
                self._session_events.pop(sid, None)
            if target_id:
                try:
                    await self.send("Target.closeTarget", {"targetId": target_id}, timeout=3.0)
                except Exception:
                    pass
            if ctx_id:
                try:
                    await self.send("Target.disposeBrowserContext", {"browserContextId": ctx_id}, timeout=3.0)
                except Exception:
                    pass

    async def close(self) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except BaseException:
                pass
            self._reader_task = None
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        if self._proc is not None:
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(self._proc.pid)],
                        capture_output=True,
                        timeout=6,
                    )
                except Exception:
                    pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=4)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._profile_dir is not None:
            try:
                self._profile_dir.cleanup()
            except Exception:
                pass
            self._profile_dir = None


class AsyncCDPBrowserPool:
    """Bounded-concurrency pool managing persistent warm Chrome process(es)."""

    def __init__(
        self,
        browser_exe: str,
        max_workers: int = 4,
        num_browsers: int = 1,
        threat_index: LocalThreatFeedIndex | None = None,
    ) -> None:
        self.browser_exe = browser_exe
        self.max_workers = max(1, max_workers)
        self.num_browsers = max(1, num_browsers)
        self.threat_index = threat_index
        self.browsers = [PersistentCDPBrowser(browser_exe, i) for i in range(self.num_browsers)]
        self._rr_idx = 0
        self._domain_last_access: dict[str, float] = {}
        self._domain_locks: dict[str, asyncio.Lock] = {}

    async def __aenter__(self) -> "AsyncCDPBrowserPool":
        await asyncio.gather(*(b.start() for b in self.browsers))
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await asyncio.gather(*(b.close() for b in self.browsers))

    async def _wait_for_domain_async(self, dom: str, min_interval: float = 1.0) -> None:
        lock = self._domain_locks.setdefault(dom, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            last = self._domain_last_access.get(dom, 0.0)
            wait = min_interval - (now - last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._domain_last_access[dom] = time.monotonic()

    def _next_browser(self) -> PersistentCDPBrowser:
        b = self.browsers[self._rr_idx % len(self.browsers)]
        self._rr_idx += 1
        return b

    async def capture_with_retry(
        self,
        cand: dict[str, Any],
        shot_dir: str,
        timeout_sec: float = 18.0,
        max_retries: int = 1,
    ) -> dict[str, Any]:
        eff_u = cand.get("final_normalized_url") or cand.get("normalized_url")
        dom = cand.get("final_registered_domain") or cand.get("registered_domain")
        await self._wait_for_domain_async(dom)

        res: dict[str, Any] = {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": "unexecuted"}
        for attempt in range(max_retries + 1):
            browser = self._next_browser()
            res = await browser.capture_url(cand, shot_dir, threat_index=self.threat_index, timeout_sec=timeout_sec)
            if res["status"] in ("captured", "rejected_blank"):
                return res
            reason = str(res.get("reason", ""))
            # Permanent safety/HTTP rejections do not warrant retrying
            if any(reason.startswith(p) for p in ("safety_block:", "unsafe_", "http_status_4", "http_status_5")):
                return res
            if attempt < max_retries:
                await asyncio.sleep(0.6)
        return res


def acquire_benign_screenshots(
    v3_dir: str = DEFAULT_V3_DIR,
    target_count: int = 800,
    max_workers: int = 2,
    max_per_domain: int = 2,
    near_dup_hamming: int = 6,
    resume: bool = True,
    backend: str = "cdp_pool",
    timeout_sec: float = 18.0,
    exclude_uncertain: bool = True,
) -> dict[str, Any]:
    """Resumable capture of verified benign 1920x1080 screenshots with SHA256+dHash dedup."""
    browser_exe = find_headless_browser()
    if not browser_exe:
        raise RuntimeError("No local Chrome/Edge binary found for headless screenshot capture.")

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

    candidates = select_stratified_benign_targets(
        verified_jsonl,
        max_targets=int(target_count * 2.5),
        max_per_domain=max_per_domain,
        exclude_uncertain=exclude_uncertain,
    )
    pending = [c for c in candidates if (c.get("final_normalized_url") or c.get("normalized_url")) not in seen_urls]
    threat_index = LocalThreatFeedIndex()
    t_start = time.monotonic()

    f_man = open(manifest_path, "a", encoding="utf-8")
    f_fail = open(failures_path, "a", encoding="utf-8")

    def _record_result(res: dict[str, Any]) -> bool:
        nonlocal captured_count, failure_count, dup_removed
        if res["status"] != "captured":
            f_fail.write(json.dumps(res) + "\n")
            failure_count += 1
            return False

        sha = res["screenshot_sha256"]
        dh = res["perceptual_dhash"]
        if sha in seen_sha or any(dhash_hamming_distance(dh, h) <= near_dup_hamming for h in seen_dhashes):
            dup_removed += 1
            try:
                os.remove(os.path.join(PROJECT_ROOT, res["screenshot_path"]))
            except OSError:
                pass
            f_fail.write(json.dumps({"status": "dedup_removed", "url": res["url"], "reason": "exact_or_near_duplicate"}) + "\n")
            return False

        if captured_count < target_count:
            seen_sha.add(sha)
            seen_dhashes.append(dh)
            f_man.write(json.dumps(res) + "\n")
            captured_count += 1
            return True
        return False

    try:
        if backend == "legacy":
            rate_limiter = DomainRateLimiter(min_interval_sec=1.0)
            batch_size = max_workers * 6
            for start in range(0, len(pending), batch_size):
                if captured_count >= target_count:
                    break
                batch = pending[start : start + batch_size]
                with ThreadPoolExecutor(max_workers=max_workers) as ex:
                    futs = [
                        ex.submit(_capture_single_1080p_legacy, c, shot_dir, browser_exe, rate_limiter, threat_index, int(timeout_sec))
                        for c in batch
                    ]
                    for fut in as_completed(futs):
                        _record_result(fut.result())
                    f_man.flush()
                    f_fail.flush()
                logger.info(
                    "[legacy] Benign screenshot progress: %d / %d captured (%d failures, %d dups) in %.1fs",
                    captured_count, target_count, failure_count, dup_removed, time.monotonic() - t_start,
                )
        else:
            async def _run_cdp() -> None:
                sem = asyncio.Semaphore(max_workers)
                async with AsyncCDPBrowserPool(browser_exe, max_workers=max_workers, num_browsers=1, threat_index=threat_index) as pool:
                    batch_size = max(8, max_workers * 4)
                    processed_since_recycle = 0
                    for start in range(0, len(pending), batch_size):
                        if captured_count >= target_count:
                            break
                        if processed_since_recycle >= 64:
                            logger.info("[cdp_pool] Recycling warm Chromium process after %d captures/attempts...", processed_since_recycle)
                            await asyncio.gather(*(b.start() for b in pool.browsers))
                            processed_since_recycle = 0
                        batch = pending[start : start + batch_size]

                        async def _task(item: dict[str, Any]) -> dict[str, Any]:
                            eff_u = item.get("final_normalized_url") or item.get("normalized_url")
                            dom = item.get("final_registered_domain") or item.get("registered_domain")
                            async with sem:
                                try:
                                    return await asyncio.wait_for(
                                        pool.capture_with_retry(item, shot_dir, timeout_sec=timeout_sec, max_retries=1),
                                        timeout=timeout_sec * 2 + 12.0,
                                    )
                                except asyncio.TimeoutError:
                                    return {"status": "failed", "url": eff_u, "registered_domain": dom, "reason": "cdp_outer_timeout"}

                        tasks = [asyncio.create_task(_task(c)) for c in batch]
                        for coro in asyncio.as_completed(tasks):
                            res = await coro
                            _record_result(res)
                            processed_since_recycle += 1
                        f_man.flush()
                        f_fail.flush()
                        logger.info(
                            "[cdp_pool w=%d] Benign screenshot progress: %d / %d captured (%d failures, %d dups) in %.1fs",
                            max_workers, captured_count, target_count, failure_count, dup_removed, time.monotonic() - t_start,
                        )

            asyncio.run(_run_cdp())
    finally:
        f_man.close()
        f_fail.close()

    elapsed = round(time.monotonic() - t_start, 2)
    return {
        "backend": backend,
        "workers": max_workers,
        "captured_count": captured_count,
        "failure_count": failure_count,
        "dup_removed": dup_removed,
        "elapsed_seconds": elapsed,
        "captures_per_min": round((captured_count / elapsed) * 60.0, 2) if elapsed > 0 else 0.0,
        "manifest_path": manifest_path,
    }


def _measure_process_tree_win32(root_pid: int) -> tuple[float, float]:
    """Return (cumulative_cpu_sec, current_rss_mb) for root_pid + descendants on Windows."""
    if os.name != "nt":
        return 0.0, 0.0
    TH32CS_SNAPPROCESS = 0x00000002
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    class PROCESSENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.wintypes.DWORD),
            ("cntUsage", ctypes.wintypes.DWORD),
            ("th32ProcessID", ctypes.wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
            ("th32ModuleID", ctypes.wintypes.DWORD),
            ("cntThreads", ctypes.wintypes.DWORD),
            ("th32ParentProcessID", ctypes.wintypes.DWORD),
            ("pcPriClassBase", ctypes.wintypes.LONG),
            ("dwFlags", ctypes.wintypes.DWORD),
            ("szExeFile", ctypes.c_char * 260),
        ]

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.wintypes.DWORD),
            ("PageFaultCount", ctypes.wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    children: dict[int, list[int]] = {}
    pe = PROCESSENTRY32()
    pe.dwSize = ctypes.sizeof(PROCESSENTRY32)
    if k32.Process32First(snap, ctypes.byref(pe)):
        while True:
            children.setdefault(pe.th32ParentProcessID, []).append(pe.th32ProcessID)
            if not k32.Process32Next(snap, ctypes.byref(pe)):
                break
    k32.CloseHandle(snap)

    pids: set[int] = set()
    stack = [root_pid]
    while stack:
        p = stack.pop()
        if p not in pids:
            pids.add(p)
            stack.extend(children.get(p, []))

    cpu_sec = 0.0
    rss_mb = 0.0
    for p in pids:
        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, p)
        if not h:
            continue
        try:
            ct = ctypes.wintypes.FILETIME()
            et = ctypes.wintypes.FILETIME()
            kt = ctypes.wintypes.FILETIME()
            ut = ctypes.wintypes.FILETIME()
            if k32.GetProcessTimes(h, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
                cpu_sec += (((kt.dwHighDateTime << 32) | kt.dwLowDateTime) + ((ut.dwHighDateTime << 32) | ut.dwLowDateTime)) / 1e7
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                rss_mb += pmc.WorkingSetSize / (1024 * 1024)
        finally:
            k32.CloseHandle(h)
    return cpu_sec, rss_mb


def run_controlled_benchmark(
    v3_dir: str = DEFAULT_V3_DIR,
    sample_size: int = 100,
    configs: list[tuple[str, int]] | None = None,
    timeout_sec: float = 18.0,
    preserve_legacy_from_existing: bool = False,
) -> dict[str, Any]:
    """Benchmark legacy subprocess vs persistent CDP pool on the exact same 100 benign URLs."""
    if configs is None:
        configs = [("legacy", 2), ("cdp_pool", 2), ("cdp_pool", 4), ("cdp_pool", 6)]

    browser_exe = find_headless_browser()
    if not browser_exe:
        raise RuntimeError("No local Chrome/Edge binary found.")

    verified_jsonl = os.path.join(v3_dir, "benign_urls_verified.jsonl")
    cohort = select_stratified_benign_targets(verified_jsonl, max_targets=sample_size, max_per_domain=1, exclude_uncertain=True)
    if len(cohort) < sample_size:
        cohort = select_stratified_benign_targets(verified_jsonl, max_targets=sample_size, max_per_domain=2, exclude_uncertain=True)
    cohort = cohort[:sample_size]
    threat_index = LocalThreatFeedIndex()
    cores = os.cpu_count() or 1

    bench_root = tempfile.mkdtemp(prefix="pg2c_bench_")
    results: list[dict[str, Any]] = []
    bench_out = os.path.join(v3_dir, "screenshot_benchmark_report.json")
    if preserve_legacy_from_existing and os.path.isfile(bench_out):
        try:
            with open(bench_out, "r", encoding="utf-8") as f_old:
                prev = json.load(f_old)
            for row in prev.get("results", []):
                if row.get("backend") == "legacy" and int(row.get("cohort_size", 0)) == len(cohort):
                    results.append(row)
        except Exception:
            pass

    try:
        for backend, workers in configs:
            run_dir = os.path.join(bench_root, f"{backend}_w{workers}")
            os.makedirs(run_dir, exist_ok=True)
            rss_samples: list[float] = []
            max_seen_cpu = 0.0
            stop_mon = threading.Event()
            root_pid = os.getpid()
            cpu_before, _ = _measure_process_tree_win32(root_pid)

            def _monitor() -> None:
                nonlocal max_seen_cpu
                while not stop_mon.is_set():
                    c, r = _measure_process_tree_win32(root_pid)
                    max_seen_cpu = max(max_seen_cpu, c)
                    rss_samples.append(r)
                    time.sleep(0.5)

            mon_thread = threading.Thread(target=_monitor, daemon=True)
            t0 = time.monotonic()
            mon_thread.start()
            captured_records: list[dict[str, Any]] = []
            failed_records: list[dict[str, Any]] = []

            if backend == "legacy":
                limiter = DomainRateLimiter(min_interval_sec=1.0)
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = [
                        ex.submit(_capture_single_1080p_legacy, c, run_dir, browser_exe, limiter, threat_index, int(timeout_sec))
                        for c in cohort
                    ]
                    for fut in as_completed(futs):
                        r = fut.result()
                        if r["status"] == "captured":
                            captured_records.append(r)
                        else:
                            failed_records.append(r)
            else:
                async def _bench_cdp() -> list[dict[str, Any]]:
                    sem = asyncio.Semaphore(workers)
                    out_list: list[dict[str, Any]] = []
                    async with AsyncCDPBrowserPool(browser_exe, max_workers=workers, num_browsers=1, threat_index=threat_index) as pool:
                        async def _one(item: dict[str, Any]) -> dict[str, Any]:
                            async with sem:
                                return await pool.capture_with_retry(item, run_dir, timeout_sec=timeout_sec, max_retries=1)
                        res_all = await asyncio.gather(*(_one(c) for c in cohort))
                        out_list.extend(res_all)
                    return out_list

                for r in asyncio.run(_bench_cdp()):
                    if r["status"] == "captured":
                        captured_records.append(r)
                    else:
                        failed_records.append(r)

            elapsed = time.monotonic() - t0
            stop_mon.set()
            mon_thread.join(timeout=2.0)
            cpu_after, _ = _measure_process_tree_win32(root_pid)
            # Track cumulative CPU accounting including short-lived child processes observed during polling
            cpu_delta = max(0.0, max(cpu_after, max_seen_cpu) - cpu_before)

            n_ok = len(captured_records)
            n_fail = len(failed_records)
            res_1080 = sum(1 for r in captured_records if r.get("resolution") == "1920x1080")
            entry = {
                "backend": backend,
                "workers": workers,
                "cohort_size": len(cohort),
                "captured_ok": n_ok,
                "failed_or_blank": n_fail,
                "failure_rate_pct": round((n_fail / len(cohort)) * 100.0, 2) if cohort else 0.0,
                "elapsed_seconds": round(elapsed, 2),
                "captures_per_min": round((n_ok / elapsed) * 60.0, 2) if elapsed > 0 else 0.0,
                "cpu_seconds_observed": round(cpu_delta, 2),
                "system_cpu_utilization_pct": round((cpu_delta / max(elapsed * cores, 0.01)) * 100.0, 2),
                "mean_rss_mb": round(sum(rss_samples) / len(rss_samples), 1) if rss_samples else 0.0,
                "peak_rss_mb": round(max(rss_samples), 1) if rss_samples else 0.0,
                "exact_1920x1080_pct": round((res_1080 / n_ok) * 100.0, 2) if n_ok else 0.0,
                "mean_brightness": round(sum(r["visual_features"]["mean_brightness"] for r in captured_records) / n_ok, 2) if n_ok else 0.0,
                "mean_image_entropy": round(sum(r["visual_features"]["image_entropy"] for r in captured_records) / n_ok, 4) if n_ok else 0.0,
                "failure_reasons": dict(Counter(r.get("reason", "unknown") for r in failed_records)),
            }
            results.append(entry)
            logger.info("Benchmark %s (w=%d): %s", backend, workers, json.dumps(entry))
    finally:
        import shutil
        shutil.rmtree(bench_root, ignore_errors=True)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sample_size": len(cohort),
        "cpu_cores": cores,
        "results": results,
    }
    bench_out = os.path.join(v3_dir, "screenshot_benchmark_report.json")
    with open(bench_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def acquire_verified_phishing_screenshots(
    v3_dir: str = DEFAULT_V3_DIR,
    target_count: int = 800,
    max_per_domain: int = 3,
    near_dup_hamming: int = 6,
    min_entropy: float = 0.50,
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
                h, w = img.shape[:2]
                if (w, h) != (1920, 1080):
                    rejected_count += 1
                    f_rej.write(json.dumps({"url": norm_u, "reason": f"unexpected_resolution_{w}x{h}"}) + "\n")
                    continue
                vis_feats = extract_visual_features(img)
                if float(vis_feats.get("image_entropy", 0.0)) < min_entropy:
                    rejected_count += 1
                    f_rej.write(json.dumps({"url": norm_u, "reason": f"low_entropy_{vis_feats['image_entropy']:.2f}"}) + "\n")
                    continue
                sha = compute_sha256_file(img_abs)
                dh = compute_perceptual_dhash(img)
                if sha in seen_sha or any(dhash_hamming_distance(dh, h_prev) <= near_dup_hamming for h_prev in seen_dhashes):
                    dup_removed += 1
                    continue

                seen_urls.add(norm_u)
                seen_sha.add(sha)
                seen_dhashes.append(dh)
                domain_counts[reg_dom] += 1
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

                range_idx = 0
                while range_idx < len(ordered_entries) and accepted_count < target_count:
                    batch_items = []
                    while range_idx < len(ordered_entries) and len(batch_items) < 8:
                        ln, norm_u, raw_u, dom, zinfo = ordered_entries[range_idx]
                        range_idx += 1
                        if norm_u in seen_urls or domain_counts[dom] >= max_per_domain:
                            continue
                        batch_items.append((ln, norm_u, raw_u, dom, zinfo))
                    if not batch_items:
                        continue

                    def _fetch_one(item: tuple[int, str, str, str, zipfile.ZipInfo]) -> tuple[tuple[int, str, str, str, zipfile.ZipInfo], bytes | None, str | None]:
                        try:
                            return item, fetch_entry_bytes_range(ZENODO_DOWNLOAD_URL, item[4], max_retries=3, timeout=20.0), None
                        except Exception as exc:
                            return item, None, str(exc)

                    with ThreadPoolExecutor(max_workers=4) as rf_ex:
                        fetched_batch = list(rf_ex.map(_fetch_one, batch_items))

                    for (ln, norm_u, raw_u, dom, zinfo), img_bytes, fetch_err in fetched_batch:
                        if accepted_count >= target_count:
                            break
                        if norm_u in seen_urls or domain_counts[dom] >= max_per_domain:
                            continue
                        if fetch_err or img_bytes is None:
                            rejected_count += 1
                            f_rej.write(json.dumps({"url": norm_u, "reason": f"range_fetch_error: {fetch_err}"}) + "\n")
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

                        h, w = img.shape[:2]
                        is_blank, blank_reason, _ = is_blank_or_nearly_blank(img)
                        if is_blank or (w, h) != (1920, 1080):
                            rejected_count += 1
                            try:
                                os.remove(out_abs)
                            except OSError:
                                pass
                            why = f"blank_{blank_reason}" if is_blank else f"unexpected_resolution_{w}x{h}"
                            f_rej.write(json.dumps({"url": norm_u, "reason": why}) + "\n")
                            continue

                        vis_feats = extract_visual_features(img)
                        if float(vis_feats.get("image_entropy", 0.0)) < min_entropy:
                            rejected_count += 1
                            try:
                                os.remove(out_abs)
                            except OSError:
                                pass
                            f_rej.write(json.dumps({"url": norm_u, "reason": f"low_entropy_{vis_feats['image_entropy']:.2f}"}) + "\n")
                            continue

                        sha = hashlib.sha256(img_bytes).hexdigest()
                        dh = compute_perceptual_dhash(img)
                        if sha in seen_sha or any(dhash_hamming_distance(dh, h_prev) <= near_dup_hamming for h_prev in seen_dhashes):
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
                        if accepted_count % 25 == 0:
                            f_man.flush()
                            f_rej.flush()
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
    parser = argparse.ArgumentParser(description="Acquire Phase 2C benign & phishing screenshots.")
    parser.add_argument("--mode", choices=["benign", "phishing", "both", "benchmark"], default="both")
    parser.add_argument("--benign-target", type=int, default=800)
    parser.add_argument("--phishing-target", type=int, default=800)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--backend", choices=["cdp_pool", "legacy"], default="cdp_pool")
    parser.add_argument("--max-phish-per-domain", type=int, default=3)
    parser.add_argument("--bench-size", type=int, default=100)
    parser.add_argument("--bench-cdp-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.mode == "benchmark":
        cfgs = [("cdp_pool", 2), ("cdp_pool", 4), ("cdp_pool", 6)] if args.bench_cdp_only else None
        out["benchmark"] = run_controlled_benchmark(
            sample_size=args.bench_size,
            configs=cfgs,
            preserve_legacy_from_existing=args.bench_cdp_only,
        )
        print(json.dumps(out, indent=2))
        sys.exit(0)

    benign_shas: set[str] = set()
    benign_dhs: list[str] = []
    if args.mode in ("benign", "both"):
        out["benign"] = acquire_benign_screenshots(
            target_count=args.benign_target,
            max_workers=args.workers,
            backend=args.backend,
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
