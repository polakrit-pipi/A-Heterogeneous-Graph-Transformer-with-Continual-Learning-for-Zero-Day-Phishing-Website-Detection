"""
src/data/collectors/url_collector.py
=====================================
Layer 1: Website / URL Information Collector

Extracts structured features from a raw URL:
  - scheme, domain, subdomain, path, query, fragment
  - TLD, URL length, digit ratio, special-char ratio
  - Suspicious keyword detection
  - URL entropy
"""

from __future__ import annotations
import re
import math
import string
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlparse, parse_qs

import tldextract


# -----------------------------------------------------------------
# Data class for URL features
# -----------------------------------------------------------------
@dataclass
class URLFeatures:
    raw_url: str

    # Parsed components
    scheme: str = ""
    subdomain: str = ""
    domain: str = ""
    suffix: str = ""          # TLD (e.g. "com", "co.th")
    path: str = ""
    query: str = ""
    fragment: str = ""

    # Statistical features
    url_length: int = 0
    domain_length: int = 0
    path_length: int = 0
    num_subdomains: int = 0
    num_dots: int = 0
    num_hyphens: int = 0
    num_underscores: int = 0
    num_slashes: int = 0
    num_digits: int = 0
    num_special_chars: int = 0
    digit_ratio: float = 0.0
    special_char_ratio: float = 0.0
    entropy: float = 0.0

    # Boolean features
    has_ip: bool = False
    has_port: bool = False
    has_at_symbol: bool = False
    is_https: bool = False
    is_shortened: bool = False
    has_suspicious_keyword: bool = False

    # Query params
    num_query_params: int = 0
    query_keys: list = field(default_factory=list)


# Suspicious keywords commonly found in phishing URLs
SUSPICIOUS_KEYWORDS = {
    "login", "signin", "verify", "account", "secure", "update",
    "banking", "paypal", "amazon", "apple", "google", "microsoft",
    "confirm", "password", "credential", "wallet", "suspended",
    "unusual", "activity", "alert", "notification", "click",
    "free", "prize", "winner", "lucky", "offer", "limited",
}

# Known URL-shortener domains
URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly",
    "is.gd", "buff.ly", "adf.ly", "short.link", "rb.gy",
}

# IPv4 pattern
_IP_RE = re.compile(
    r"(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)"
)


def _shannon_entropy(text: str) -> float:
    """Compute Shannon entropy of a string."""
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


class URLCollector:
    """
    Collect and extract features from a URL string.

    Usage
    -----
    collector = URLCollector()
    features  = collector.collect("https://secure-login.paypal.com.evil.xyz/verify?id=123")
    print(features.has_suspicious_keyword)  # True
    """

    def collect(self, url: str) -> URLFeatures:
        feat = URLFeatures(raw_url=url)

        # --- Parsing ---
        parsed = urlparse(url)
        extracted = tldextract.extract(url)

        feat.scheme      = parsed.scheme.lower()
        feat.subdomain   = extracted.subdomain
        feat.domain      = extracted.domain
        feat.suffix      = extracted.suffix
        feat.path        = parsed.path
        feat.query       = parsed.query
        feat.fragment    = parsed.fragment
        feat.is_https    = (feat.scheme == "https")

        # --- Lengths ---
        feat.url_length    = len(url)
        feat.domain_length = len(feat.domain)
        feat.path_length   = len(feat.path)

        # --- Character counts ---
        feat.num_subdomains   = len(feat.subdomain.split(".")) if feat.subdomain else 0
        feat.num_dots         = url.count(".")
        feat.num_hyphens      = url.count("-")
        feat.num_underscores  = url.count("_")
        feat.num_slashes      = url.count("/")
        feat.num_digits       = sum(c.isdigit() for c in url)
        feat.num_special_chars = sum(
            c in string.punctuation for c in url
        )

        safe_len = max(feat.url_length, 1)
        feat.digit_ratio        = feat.num_digits / safe_len
        feat.special_char_ratio = feat.num_special_chars / safe_len

        # --- Entropy ---
        feat.entropy = _shannon_entropy(url)

        # --- Boolean flags ---
        feat.has_ip = bool(_IP_RE.search(url))
        feat.has_port = bool(parsed.port)
        feat.has_at_symbol = "@" in url

        full_domain = f"{feat.domain}.{feat.suffix}"
        feat.is_shortened = full_domain.lower() in URL_SHORTENERS

        url_lower = url.lower()
        feat.has_suspicious_keyword = any(
            kw in url_lower for kw in SUSPICIOUS_KEYWORDS
        )

        # --- Query params ---
        if feat.query:
            qs = parse_qs(feat.query)
            feat.num_query_params = len(qs)
            feat.query_keys = list(qs.keys())

        return feat

    def to_feature_vector(self, feat: URLFeatures) -> list[float]:
        """
        Convert URLFeatures → fixed-length numeric vector for embedding.
        Dimension = 20
        """
        return [
            feat.url_length / 500,
            feat.domain_length / 63,
            feat.path_length / 200,
            feat.num_subdomains / 10,
            feat.num_dots / 20,
            feat.num_hyphens / 10,
            feat.num_underscores / 10,
            feat.num_slashes / 20,
            feat.num_digits / 50,
            feat.num_special_chars / 50,
            feat.digit_ratio,
            feat.special_char_ratio,
            feat.entropy / 8.0,
            feat.num_query_params / 20,
            float(feat.has_ip),
            float(feat.has_port),
            float(feat.has_at_symbol),
            float(feat.is_https),
            float(feat.is_shortened),
            float(feat.has_suspicious_keyword),
        ]
