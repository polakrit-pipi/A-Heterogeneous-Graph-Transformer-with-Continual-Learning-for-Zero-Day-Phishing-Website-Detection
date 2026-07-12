"""
src/data/collectors/threat_intel_collector.py
===============================================
Layer 7: Threat Intelligence Collector

Integrates with:
  - VirusTotal API  → malicious / suspicious vote count
  - AbuseIPDB API   → abuse confidence score
  - OpenPhish feed  → URL presence check
  - PhishTank API   → verified phishing check
  - Local blacklists → domain / IP blacklists
"""

from __future__ import annotations
import os
import time
import json
import hashlib
import requests
from dataclasses import dataclass, field
from typing import Optional
from functools import lru_cache

# ---------------------------------------------------------------------------
# Feature dataclass
# ---------------------------------------------------------------------------
@dataclass
class ThreatIntelFeatures:
    indicator: str    # URL, domain, or IP

    # VirusTotal
    vt_malicious:   int = 0
    vt_suspicious:  int = 0
    vt_harmless:    int = 0
    vt_undetected:  int = 0
    vt_total:       int = 0
    vt_malicious_ratio: float = 0.0

    # AbuseIPDB
    abuse_confidence_score: int = 0
    abuse_total_reports:    int = 0
    abuse_is_tor:           bool = False
    abuse_is_vpn:           bool = False

    # Feed membership
    in_openphish:   bool = False
    in_phishtank:   bool = False
    in_blacklist:   bool = False
    blacklist_hits: int  = 0

    # Aggregated
    threat_score: float = 0.0    # 0.0 → benign, 1.0 → high threat
    error: Optional[str] = None


# ---------------------------------------------------------------------------
class ThreatIntelCollector:
    """
    Queries Threat Intelligence APIs for a URL / domain / IP.

    Set API keys via environment variables:
      VT_API_KEY    – VirusTotal
      ABUSE_API_KEY – AbuseIPDB

    Usage
    -----
    collector = ThreatIntelCollector()
    features  = collector.collect_url("https://paypa1-verify.xyz/login")
    print(features.vt_malicious, features.in_phishtank)
    """

    VT_URL_BASE   = "https://www.virustotal.com/api/v3"
    ABUSE_URL_BASE = "https://api.abuseipdb.com/api/v2"

    def __init__(
        self,
        vt_api_key:    Optional[str] = None,
        abuse_api_key: Optional[str] = None,
        openphish_feed: Optional[set] = None,
        phishtank_feed: Optional[set] = None,
        local_blacklist: Optional[set] = None,
        rate_limit_delay: float = 0.25,
    ):
        self.vt_api_key    = vt_api_key    or os.getenv("VT_API_KEY", "")
        self.abuse_api_key = abuse_api_key or os.getenv("ABUSE_API_KEY", "")
        self.openphish_feed  = openphish_feed  or set()
        self.phishtank_feed  = phishtank_feed  or set()
        self.local_blacklist = local_blacklist or set()
        self.rate_limit_delay = rate_limit_delay

    # ------------------------------------------------------------------
    def collect_url(self, url: str) -> ThreatIntelFeatures:
        """Full collection for a URL."""
        feat = ThreatIntelFeatures(indicator=url)

        # Feed checks (fast — no API call)
        feat.in_openphish = self._check_feed(url, self.openphish_feed)
        feat.in_phishtank = self._check_feed(url, self.phishtank_feed)
        hits = self._check_blacklist(url)
        feat.in_blacklist  = hits > 0
        feat.blacklist_hits = hits

        # VirusTotal (URL scan)
        if self.vt_api_key:
            self._query_vt_url(feat, url)
            time.sleep(self.rate_limit_delay)

        # Compute aggregate threat score
        feat.threat_score = self._compute_threat_score(feat)
        return feat

    def collect_ip(self, ip: str) -> ThreatIntelFeatures:
        """Full collection for an IP address."""
        feat = ThreatIntelFeatures(indicator=ip)

        hits = self._check_blacklist(ip)
        feat.in_blacklist  = hits > 0
        feat.blacklist_hits = hits

        if self.vt_api_key:
            self._query_vt_ip(feat, ip)
            time.sleep(self.rate_limit_delay)

        if self.abuse_api_key:
            self._query_abuseipdb(feat, ip)
            time.sleep(self.rate_limit_delay)

        feat.threat_score = self._compute_threat_score(feat)
        return feat

    # ------------------------------------------------------------------
    def _query_vt_url(self, feat: ThreatIntelFeatures, url: str):
        """Query VirusTotal URL analysis."""
        try:
            url_id = self._vt_url_id(url)
            resp = requests.get(
                f"{self.VT_URL_BASE}/urls/{url_id}",
                headers={"x-apikey": self.vt_api_key},
                timeout=10,
            )
            if resp.status_code == 200:
                stats = (
                    resp.json()
                    .get("data", {})
                    .get("attributes", {})
                    .get("last_analysis_stats", {})
                )
                self._fill_vt_stats(feat, stats)
            elif resp.status_code == 404:
                # Submit URL for analysis
                self._submit_vt_url(url)
        except Exception as e:
            feat.error = f"VT URL error: {e}"

    def _query_vt_ip(self, feat: ThreatIntelFeatures, ip: str):
        try:
            resp = requests.get(
                f"{self.VT_URL_BASE}/ip_addresses/{ip}",
                headers={"x-apikey": self.vt_api_key},
                timeout=10,
            )
            if resp.status_code == 200:
                stats = (
                    resp.json()
                    .get("data", {})
                    .get("attributes", {})
                    .get("last_analysis_stats", {})
                )
                self._fill_vt_stats(feat, stats)
        except Exception as e:
            feat.error = f"VT IP error: {e}"

    def _submit_vt_url(self, url: str):
        try:
            requests.post(
                f"{self.VT_URL_BASE}/urls",
                headers={"x-apikey": self.vt_api_key},
                data={"url": url},
                timeout=10,
            )
        except Exception:
            pass

    def _fill_vt_stats(self, feat: ThreatIntelFeatures, stats: dict):
        feat.vt_malicious  = stats.get("malicious", 0)
        feat.vt_suspicious = stats.get("suspicious", 0)
        feat.vt_harmless   = stats.get("harmless", 0)
        feat.vt_undetected = stats.get("undetected", 0)
        feat.vt_total = (
            feat.vt_malicious + feat.vt_suspicious +
            feat.vt_harmless + feat.vt_undetected
        )
        if feat.vt_total > 0:
            feat.vt_malicious_ratio = feat.vt_malicious / feat.vt_total

    def _query_abuseipdb(self, feat: ThreatIntelFeatures, ip: str):
        try:
            resp = requests.get(
                f"{self.ABUSE_URL_BASE}/check",
                headers={
                    "Accept": "application/json",
                    "Key": self.abuse_api_key,
                },
                params={"ipAddress": ip, "maxAgeInDays": 90, "verbose": ""},
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json().get("data", {})
                feat.abuse_confidence_score = data.get("abuseConfidenceScore", 0)
                feat.abuse_total_reports    = data.get("totalReports", 0)
                feat.abuse_is_tor           = data.get("isTor", False)
                feat.abuse_is_vpn           = data.get("usageType", "").lower() in (
                    "vpn", "proxy", "tor"
                )
        except Exception as e:
            feat.error = f"AbuseIPDB error: {e}"

    # ------------------------------------------------------------------
    @staticmethod
    def _vt_url_id(url: str) -> str:
        """VirusTotal URL ID = base64url-encoded SHA256."""
        import base64
        sha = hashlib.sha256(url.encode()).digest()
        return base64.urlsafe_b64encode(sha).decode().rstrip("=")

    def _check_feed(self, url: str, feed: set) -> bool:
        return url in feed or any(url.startswith(u) for u in feed)

    def _check_blacklist(self, indicator: str) -> int:
        """Return number of blacklist sources that match."""
        hits = sum(1 for entry in self.local_blacklist if entry in indicator)
        return hits

    @staticmethod
    def _compute_threat_score(feat: ThreatIntelFeatures) -> float:
        """Weighted aggregate threat score ∈ [0, 1]."""
        score = 0.0
        weights = 0.0

        if feat.vt_total > 0:
            score += 0.35 * feat.vt_malicious_ratio
            weights += 0.35

        if feat.abuse_confidence_score > 0:
            score += 0.25 * (feat.abuse_confidence_score / 100)
            weights += 0.25

        score += 0.15 * float(feat.in_openphish)
        score += 0.15 * float(feat.in_phishtank)
        score += 0.10 * min(feat.blacklist_hits / 5, 1.0)

        return min(score, 1.0)

    # ------------------------------------------------------------------
    def to_feature_vector(self, feat: ThreatIntelFeatures) -> list[float]:
        """
        Convert ThreatIntelFeatures → 10-dim numeric vector.
        """
        return [
            feat.vt_malicious_ratio,
            min(feat.vt_malicious, 72) / 72,
            min(feat.vt_suspicious, 72) / 72,
            feat.abuse_confidence_score / 100,
            min(feat.abuse_total_reports, 500) / 500,
            float(feat.abuse_is_tor),
            float(feat.abuse_is_vpn),
            float(feat.in_openphish),
            float(feat.in_phishtank),
            feat.threat_score,
        ]

    # ------------------------------------------------------------------
    @staticmethod
    def load_openphish_feed(path_or_url: str = "https://openphish.com/feed.txt") -> set:
        """Load OpenPhish URLs into a set."""
        try:
            if path_or_url.startswith("http"):
                resp = requests.get(path_or_url, timeout=15)
                return set(resp.text.strip().splitlines())
            else:
                with open(path_or_url) as f:
                    return set(f.read().strip().splitlines())
        except Exception:
            return set()

    @staticmethod
    def load_phishtank_feed(json_path: str) -> set:
        """Load PhishTank JSON → set of URLs."""
        try:
            with open(json_path) as f:
                data = json.load(f)
            return {entry["url"] for entry in data if entry.get("verified") == "yes"}
        except Exception:
            return set()
