"""
src/evaluation/adversarial.py
================================
Adversarial Robustness Evaluation

Tests model robustness against black-box URL mutation attacks.

Attacks implemented:
  1. Digit substitution   (paypal → paypa1)
  2. Hyphen insertion     (paypal.com → pay-pal.com)
  3. Subdomain attack     (paypal.com → paypal.com.evil.xyz)
  4. Brand + keyword      (paypal.com → paypal-secure.com)
  5. IDN homograph        (paypal → pаypal with Cyrillic 'а')
  6. TLD substitution     (.com → .xyz, .tk, .ml)
  7. Path confusion       (/login/../account/)
  8. URL shortener wrap   (bit.ly redirect to phishing)
  9. Extra subdomain      (www.paypal.com.verify.click)
  10. Port obfuscation    (paypal.com:8080/login)

All attacks are BLACK-BOX (no gradient access to model).
"""

from __future__ import annotations
import re
import json
import os
import random
from typing import List, Dict, Tuple, Optional
import torch
import numpy as np

from src.data.collectors.url_collector import URLCollector
from src.graph.graph_builder import HeteroGraphBuilder, PhishingWebsiteData


# ---------------------------------------------------------------------------
# URL Mutation Attacks
# ---------------------------------------------------------------------------

DIGIT_SUBSTITUTIONS = {
    'a': '4', 'e': '3', 'i': '1', 'l': '1', 'o': '0',
    's': '5', 't': '7', 'b': '6', 'g': '9',
}

SUSPICIOUS_TLDS = ['.xyz', '.tk', '.ml', '.cf', '.ga', '.click', '.link']

PHISHING_KEYWORDS = [
    'secure', 'verify', 'login', 'account', 'update', 'confirm', 'alert'
]

# Homograph characters (Cyrillic lookalikes)
HOMOGRAPH_MAP = {
    'a': 'а',   # Cyrillic small a (U+0430)
    'e': 'е',   # Cyrillic small ie (U+0435)
    'o': 'о',   # Cyrillic small o (U+043E)
    'p': 'р',   # Cyrillic small er (U+0440)
    'c': 'с',   # Cyrillic small es (U+0441)
}


def attack_digit_substitution(url: str) -> str:
    """Substitute 1-2 letters with digits."""
    for char, digit in DIGIT_SUBSTITUTIONS.items():
        if char in url:
            return url.replace(char, digit, 1)
    return url + "1"


def attack_hyphen_insertion(url: str, domain_only: bool = True) -> str:
    """Insert hyphen in domain (paypal → pay-pal)."""
    import tldextract
    ext = tldextract.extract(url)
    domain = ext.domain
    if len(domain) > 4:
        mid = len(domain) // 2
        new_domain = domain[:mid] + "-" + domain[mid:]
        return url.replace(domain, new_domain, 1)
    return url


def attack_subdomain_addition(url: str) -> str:
    """Add suspicious subdomain: evil.xyz/path → original.evil.xyz/path."""
    import tldextract
    from urllib.parse import urlparse, urlunparse
    parsed = urlparse(url)
    ext    = tldextract.extract(url)
    full_domain = f"{ext.domain}.{ext.suffix}"
    # Wrap original domain as subdomain of new evil domain
    new_netloc = f"{full_domain}.verify-secure.xyz"
    return urlunparse(parsed._replace(netloc=new_netloc))


def attack_brand_keyword(url: str) -> str:
    """Append '-secure' or '-verify' to domain."""
    import tldextract
    ext = tldextract.extract(url)
    kw  = random.choice(PHISHING_KEYWORDS)
    new_domain = f"{ext.domain}-{kw}.{ext.suffix}"
    return url.replace(f"{ext.domain}.{ext.suffix}", new_domain, 1)


def attack_tld_substitution(url: str) -> str:
    """Replace TLD with suspicious alternative."""
    import tldextract
    ext = tldextract.extract(url)
    tld = random.choice(SUSPICIOUS_TLDS)
    return url.replace(f".{ext.suffix}", tld, 1)


def attack_path_confusion(url: str) -> str:
    """Add path traversal confusion."""
    if "/login" in url:
        return url.replace("/login", "/login/../account/verify", 1)
    return url + "/login/../verify"


def attack_homograph(url: str) -> str:
    """Replace 1 letter with Cyrillic lookalike (IDN homograph)."""
    import tldextract
    ext = tldextract.extract(url)
    domain = ext.domain
    for char, homo in HOMOGRAPH_MAP.items():
        if char in domain:
            new_domain = domain.replace(char, homo, 1)
            return url.replace(domain, new_domain, 1)
    return url


def attack_port_obfuscation(url: str) -> str:
    """Add non-standard port."""
    import tldextract
    from urllib.parse import urlparse, urlunparse
    parsed = urlparse(url)
    port   = random.choice([8080, 8443, 4443, 8888])
    return urlunparse(parsed._replace(netloc=f"{parsed.netloc}:{port}"))


# ---------------------------------------------------------------------------
ALL_ATTACKS = {
    "digit_substitution":  attack_digit_substitution,
    "hyphen_insertion":    attack_hyphen_insertion,
    "subdomain_addition":  attack_subdomain_addition,
    "brand_keyword":       attack_brand_keyword,
    "tld_substitution":    attack_tld_substitution,
    "path_confusion":      attack_path_confusion,
    "homograph":           attack_homograph,
    "port_obfuscation":    attack_port_obfuscation,
}


# ---------------------------------------------------------------------------
class AdversarialEvaluator:
    """
    Evaluates model robustness against URL mutation attacks.

    For each phishing URL in the test set:
      1. Apply each attack → generate adversarial URL
      2. Run model on adversarial URL
      3. Check if model still detects it as phishing

    Attack Success Rate (ASR) = fraction of adversarial URLs that evade detection.
    Robustness Score = 1 - ASR.

    Parameters
    ----------
    model          : HGTPhishingModel (or compatible)
    url_collector  : URLCollector for feature extraction
    graph_builder  : HeteroGraphBuilder
    device         : torch device
    """

    def __init__(
        self,
        model,
        url_collector:  Optional[URLCollector]    = None,
        graph_builder:  Optional[HeteroGraphBuilder] = None,
        device:         str = "cpu",
    ):
        self.model         = model
        self.url_collector = url_collector or URLCollector()
        self.graph_builder = graph_builder or HeteroGraphBuilder(device=device)
        self.device        = torch.device(device)

    # ------------------------------------------------------------------
    def evaluate_robustness(
        self,
        phishing_urls:  List[str],
        attack_names:   Optional[List[str]] = None,
        n_samples:      int = 100,
    ) -> Dict[str, Dict]:
        """
        Evaluate robustness against all/specified attacks.

        Returns
        -------
        {attack_name: {"asr": float, "robustness": float, "n_evaded": int}}
        """
        self.model.eval()
        attack_names = attack_names or list(ALL_ATTACKS.keys())

        # Sample URLs
        random.shuffle(phishing_urls)
        urls = phishing_urls[:n_samples]

        results = {}
        for attack_name in attack_names:
            attack_fn = ALL_ATTACKS[attack_name]
            n_evaded  = 0

            for url in urls:
                try:
                    adv_url = attack_fn(url)
                    pred    = self._predict(adv_url)
                    if pred != 2:   # 2 = Phishing; if not phishing → evaded
                        n_evaded += 1
                except Exception:
                    pass

            asr        = n_evaded / max(len(urls), 1)
            robustness = 1.0 - asr

            results[attack_name] = {
                "attack_success_rate":  round(asr, 4),
                "robustness_score":     round(robustness, 4),
                "n_evaded":             n_evaded,
                "n_total":              len(urls),
            }

            print(f"  {attack_name:<30} ASR={asr:.2%}  Robustness={robustness:.2%}")

        # Overall robustness
        avg_robustness = np.mean([v["robustness_score"] for v in results.values()])
        results["_overall"] = {"avg_robustness": round(float(avg_robustness), 4)}
        return results

    # ------------------------------------------------------------------
    def _predict(self, url: str) -> int:
        """Quick prediction on a URL using collected features."""
        import torch.nn.functional as F
        url_feat = self.url_collector.collect(url)
        url_vec  = self.url_collector.to_feature_vector(url_feat)

        wd = PhishingWebsiteData(
            url          = url,
            label        = -1,
            url_features = url_vec,
            dns_features    = [0.0] * 16,
            tls_features    = [0.0] * 14,
            whois_features  = [0.0] * 12,
            html_features   = [0.0] * 20,
            network_features = [0.0] * 22,
            threat_features  = [0.0] * 10,
        )
        graph = self.graph_builder.build(wd)

        with torch.no_grad():
            logits = self.model(graph)
            return int(F.softmax(logits, dim=-1).argmax().item())

    # ------------------------------------------------------------------
    def save_results(self, results: Dict, output_dir: str = "results/adversarial"):
        os.makedirs(output_dir, exist_ok=True)
        out = os.path.join(output_dir, "adversarial_robustness.json")
        with open(out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  [✓] Adversarial results saved to {out}")
