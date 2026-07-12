"""
src/data/collectors/html_collector.py
=========================================
Layer 5: Website Content Collector

Extracts:
  - Raw HTML source
  - DOM structure features (tag counts, nesting depth)
  - JavaScript analysis (obfuscation, eval, unescape)
  - Form analysis (login forms, hidden inputs, action URLs)
  - Iframe detection (hidden iframes)
  - Redirect chain
  - External resource ratio
  - Brand impersonation keywords in HTML
  - Screenshot (base64 PNG via Playwright if available)
"""

from __future__ import annotations
import re
import base64
import hashlib
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlparse

try:
    import requests
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False


# Brand names commonly impersonated in phishing pages
BRAND_KEYWORDS = {
    "paypal", "apple", "amazon", "google", "microsoft", "facebook",
    "instagram", "netflix", "bank", "chase", "wellsfargo", "citibank",
    "hsbc", "barclays", "dhl", "fedex", "ups", "ebay", "dropbox",
}

# JavaScript obfuscation indicators
JS_OBFUSCATION_PATTERNS = [
    r"eval\s*\(",
    r"unescape\s*\(",
    r"document\.write\s*\(",
    r"\\x[0-9a-fA-F]{2}",          # hex encoding
    r"\\u[0-9a-fA-F]{4}",          # unicode encoding
    r"String\.fromCharCode",
    r"atob\s*\(",
    r"decodeURIComponent",
    r"(?:var\s+\w+\s*=\s*){5,}",   # many reassignments → obfuscation
]

JS_OBFUSCATION_RE = re.compile("|".join(JS_OBFUSCATION_PATTERNS), re.I)


@dataclass
class HTMLFeatures:
    url: str

    # Raw content
    html_content: str = ""
    html_hash: str = ""
    status_code: int = 0
    content_type: str = ""
    page_size_bytes: int = 0

    # DOM structure
    num_tags: int = 0
    num_scripts: int = 0
    num_iframes: int = 0
    num_links: int = 0
    num_images: int = 0
    num_forms: int = 0
    num_inputs: int = 0
    num_hidden_inputs: int = 0
    dom_depth: int = 0

    # Forms
    has_login_form: bool = False
    has_password_field: bool = False
    form_action_external: bool = False
    form_actions: list[str] = field(default_factory=list)

    # JavaScript
    has_js_obfuscation: bool = False
    num_js_obfuscation_hits: int = 0
    js_snippet: str = ""             # first 200 chars of inline JS

    # iframes
    has_hidden_iframe: bool = False
    iframe_srcs: list[str] = field(default_factory=list)

    # External resources
    num_external_links: int = 0
    num_external_scripts: int = 0
    num_external_images: int = 0
    external_ratio: float = 0.0

    # Brand / content
    has_brand_keyword: bool = False
    detected_brands: list[str] = field(default_factory=list)
    title: str = ""

    # Redirect chain
    redirect_chain: list[str] = field(default_factory=list)
    num_redirects: int = 0
    final_url: str = ""

    error: Optional[str] = None


class HTMLCollector:
    """
    Fetches a URL, parses HTML/DOM, and extracts phishing-relevant features.

    Usage
    -----
    collector = HTMLCollector(timeout=10.0)
    features  = collector.collect("https://paypa1-secure.xyz/login")
    print(features.has_login_form, features.has_js_obfuscation)
    """

    def __init__(self, timeout: float = 10.0, max_redirects: int = 10):
        self.timeout = timeout
        self.max_redirects = max_redirects
        self._headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }

    # ------------------------------------------------------------------
    def collect(self, url: str) -> HTMLFeatures:
        feat = HTMLFeatures(url=url)

        if not HAS_BS4:
            feat.error = "requests / bs4 not installed"
            return feat

        try:
            resp = requests.get(
                url,
                headers=self._headers,
                timeout=self.timeout,
                allow_redirects=True,
                verify=False,
            )
            # Redirect chain
            feat.redirect_chain = [r.url for r in resp.history]
            feat.num_redirects  = len(feat.redirect_chain)
            feat.final_url      = resp.url
            feat.status_code    = resp.status_code
            feat.content_type   = resp.headers.get("Content-Type", "")
            feat.page_size_bytes = len(resp.content)

            html = resp.text
            feat.html_content = html[:50_000]   # cap at 50 KB
            feat.html_hash    = hashlib.sha256(html.encode()).hexdigest()

        except Exception as e:
            feat.error = str(e)
            return feat

        self._parse_html(feat)
        return feat

    # ------------------------------------------------------------------
    def _parse_html(self, feat: HTMLFeatures):
        soup = BeautifulSoup(feat.html_content, "lxml")
        parsed_base = urlparse(feat.url)
        base_domain = parsed_base.netloc

        # Title
        title_tag = soup.find("title")
        feat.title = title_tag.get_text(strip=True) if title_tag else ""

        # Tag counts
        feat.num_tags    = len(soup.find_all())
        feat.num_scripts = len(soup.find_all("script"))
        feat.num_iframes = len(soup.find_all("iframe"))
        feat.num_links   = len(soup.find_all("a"))
        feat.num_images  = len(soup.find_all("img"))
        feat.num_forms   = len(soup.find_all("form"))

        # DOM depth (approximate)
        feat.dom_depth = self._calc_depth(soup.body or soup)

        # ----- Forms -----
        for form in soup.find_all("form"):
            action = form.get("action", "")
            feat.form_actions.append(action)
            if action and urlparse(action).netloc and urlparse(action).netloc != base_domain:
                feat.form_action_external = True

            inputs = form.find_all("input")
            feat.num_inputs += len(inputs)
            for inp in inputs:
                itype = (inp.get("type") or "").lower()
                if itype == "hidden":
                    feat.num_hidden_inputs += 1
                if itype == "password":
                    feat.has_password_field = True
                    feat.has_login_form = True
                if itype == "submit" and any(
                    kw in (inp.get("value") or "").lower()
                    for kw in ("login", "sign in", "submit", "continue")
                ):
                    feat.has_login_form = True

        # ----- JavaScript -----
        js_texts = []
        for script in soup.find_all("script"):
            js = script.get_text()
            if js:
                js_texts.append(js)

        all_js = " ".join(js_texts)
        hits = JS_OBFUSCATION_RE.findall(all_js)
        feat.num_js_obfuscation_hits = len(hits)
        feat.has_js_obfuscation = len(hits) > 0
        feat.js_snippet = all_js[:200]

        # ----- iframes -----
        for iframe in soup.find_all("iframe"):
            src  = iframe.get("src", "")
            feat.iframe_srcs.append(src)
            style = (iframe.get("style") or "").lower()
            width  = iframe.get("width",  "100")
            height = iframe.get("height", "100")
            if (
                "display:none" in style.replace(" ", "")
                or "visibility:hidden" in style.replace(" ", "")
                or str(width) in ("0", "1")
                or str(height) in ("0", "1")
            ):
                feat.has_hidden_iframe = True

        # ----- External resources -----
        total_links = 0
        ext_links = 0
        for a in soup.find_all("a", href=True):
            href = a["href"]
            dom = urlparse(href).netloc
            total_links += 1
            if dom and dom != base_domain:
                ext_links += 1
        feat.num_external_links = ext_links

        for src_tag in soup.find_all("script", src=True):
            dom = urlparse(src_tag["src"]).netloc
            if dom and dom != base_domain:
                feat.num_external_scripts += 1

        for img in soup.find_all("img", src=True):
            dom = urlparse(img["src"]).netloc
            if dom and dom != base_domain:
                feat.num_external_images += 1

        total_resources = (feat.num_links + feat.num_scripts + feat.num_images) or 1
        feat.external_ratio = (
            feat.num_external_links + feat.num_external_scripts + feat.num_external_images
        ) / total_resources

        # ----- Brand keywords -----
        text_lower = (soup.get_text() + feat.title + feat.url).lower()
        for brand in BRAND_KEYWORDS:
            if brand in text_lower:
                feat.detected_brands.append(brand)
        feat.has_brand_keyword = len(feat.detected_brands) > 0

    # ------------------------------------------------------------------
    @staticmethod
    def _calc_depth(tag, current=0) -> int:
        """Recursively compute maximum DOM nesting depth."""
        if not hasattr(tag, "children"):
            return current
        children = list(tag.children)
        if not children:
            return current
        return max(
            HTMLCollector._calc_depth(child, current + 1)
            for child in children
            if hasattr(child, "children")
        ) if any(hasattr(c, "children") for c in children) else current

    # ------------------------------------------------------------------
    def to_feature_vector(self, feat: HTMLFeatures) -> list[float]:
        """
        Convert HTMLFeatures → fixed-length numeric vector.
        Dimension = 20
        """
        return [
            min(feat.num_tags, 500) / 500,
            min(feat.num_scripts, 50) / 50,
            min(feat.num_iframes, 10) / 10,
            min(feat.num_links, 200) / 200,
            min(feat.num_forms, 10) / 10,
            min(feat.num_inputs, 30) / 30,
            min(feat.num_hidden_inputs, 10) / 10,
            min(feat.dom_depth, 30) / 30,
            feat.external_ratio,
            min(feat.num_redirects, 10) / 10,
            min(feat.page_size_bytes, 500_000) / 500_000,
            float(feat.has_login_form),
            float(feat.has_password_field),
            float(feat.form_action_external),
            float(feat.has_js_obfuscation),
            float(feat.has_hidden_iframe),
            float(feat.has_brand_keyword),
            float(feat.status_code != 200),
            float(feat.num_redirects > 3),
            float(feat.error is not None),
        ]
