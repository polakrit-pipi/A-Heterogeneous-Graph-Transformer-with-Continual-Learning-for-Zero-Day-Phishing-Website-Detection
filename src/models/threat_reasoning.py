"""
src/models/threat_reasoning.py
================================
Adaptive Threat Reasoning Engine

Produces human-readable explanations for each detection decision.

Steps:
1. Attention-based feature attribution → which graph nodes/features matter
2. Feature importance mapping → map score back to named threat indicators
3. Risk score calibration
4. Natural language explanation generation
5. Mitigation recommendation generation

Output example:
  {
    "label":           "Phishing",
    "risk_score":      0.98,
    "confidence":      "High",
    "reasons": [
      {"indicator": "Domain Age",        "value": "2 days",   "severity": "Critical"},
      {"indicator": "TLS Certificate",   "value": "Let's Encrypt / Self-signed", "severity": "High"},
      {"indicator": "Redirect Count",    "value": "6",        "severity": "High"},
      {"indicator": "Hidden Login Form", "value": "Detected", "severity": "High"},
      {"indicator": "JS Obfuscation",    "value": "Detected", "severity": "High"},
      {"indicator": "IP Blacklist",      "value": "3 sources", "severity": "Critical"},
      {"indicator": "Network Anomaly",   "value": "Fast-flux", "severity": "High"},
    ],
    "mitigation": [
      "Block domain at DNS level immediately",
      "Report to PhishTank and OpenPhish",
      "Alert users who may have visited this URL",
      "Revoke any sessions originating from this IP",
    ]
  }
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

# ---------------------------------------------------------------------------
# Severity levels
# ---------------------------------------------------------------------------
SEVERITY = {
    "Critical": 4,
    "High":     3,
    "Medium":   2,
    "Low":      1,
    "Info":     0,
}

LABEL_MAP = {0: "Benign", 1: "Suspicious", 2: "Phishing"}


# ---------------------------------------------------------------------------
@dataclass
class ThreatIndicator:
    indicator: str
    value: str
    severity: str      # Critical / High / Medium / Low / Info
    score: float = 0.0


@dataclass
class ThreatExplanation:
    url: str
    label: str
    risk_score: float
    confidence: str
    reasons: List[ThreatIndicator] = field(default_factory=list)
    mitigation: List[str] = field(default_factory=list)
    raw_features: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
class ThreatReasoningEngine:
    """
    Converts model output + raw feature values into a structured explanation.

    Parameters
    ----------
    top_k_features : number of top reasons to include in explanation
    risk_thresholds : dict with "benign", "suspicious", "phishing" float thresholds
    """

    def __init__(
        self,
        top_k_features: int = 7,
        risk_thresholds: Optional[Dict[str, float]] = None,
    ):
        self.top_k = top_k_features
        self.thresholds = risk_thresholds or {
            "benign":     0.30,
            "suspicious": 0.65,
            "phishing":   0.85,
        }

    # ------------------------------------------------------------------
    def explain(
        self,
        model_output: Dict[str, Any],
        raw_features: Dict[str, Any],
        url: str = "",
    ) -> ThreatExplanation:
        """
        Generate a full threat explanation.

        Parameters
        ----------
        model_output : dict with keys:
                         "logits"     : torch.Tensor [1, 3]
                         "embeddings" : torch.Tensor [1, D] (optional)
        raw_features : dict with keys:
                         "url"      : URLFeatures
                         "dns"      : DNSFeatures
                         "tls"      : TLSFeatures
                         "whois"    : WHOISFeatures
                         "html"     : HTMLFeatures
                         "network"  : NetworkFlowFeatures
                         "threat"   : ThreatIntelFeatures
        """
        logits = model_output["logits"]                      # [1, 3] or [3]
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)

        probs = F.softmax(logits, dim=-1).squeeze()          # [3]
        risk_score  = probs[2].item()                        # P(Phishing)
        pred_class  = probs.argmax().item()
        label       = LABEL_MAP[pred_class]
        confidence  = self._confidence_label(probs[pred_class].item())

        # Gather all indicators
        indicators = self._extract_indicators(raw_features)

        # Sort by severity then score
        indicators.sort(
            key=lambda x: (SEVERITY.get(x.severity, 0), x.score),
            reverse=True,
        )
        top_reasons = indicators[: self.top_k]

        mitigation = self._generate_mitigation(label, raw_features, top_reasons)

        return ThreatExplanation(
            url         = url,
            label       = label,
            risk_score  = round(risk_score, 4),
            confidence  = confidence,
            reasons     = top_reasons,
            mitigation  = mitigation,
            raw_features= raw_features,
        )

    # ------------------------------------------------------------------
    def _extract_indicators(self, rf: Dict[str, Any]) -> List[ThreatIndicator]:
        """
        Map raw features → list of ThreatIndicator.
        Each indicator is a named, human-readable observation.
        """
        indicators = []

        # ── WHOIS / Domain age ────────────────────────────────────────
        whois = rf.get("whois")
        if whois:
            age = getattr(whois, "domain_age_days", -1)
            if age == -1:
                indicators.append(ThreatIndicator(
                    "Domain Age", "WHOIS not available", "High", 0.8
                ))
            elif age < 7:
                indicators.append(ThreatIndicator(
                    "Domain Age", f"{age} days old", "Critical", 1.0
                ))
            elif age < 30:
                indicators.append(ThreatIndicator(
                    "Domain Age", f"{age} days old", "High", 0.8
                ))
            elif age < 90:
                indicators.append(ThreatIndicator(
                    "Domain Age", f"{age} days old", "Medium", 0.5
                ))

            if getattr(whois, "is_privacy_protected", False):
                indicators.append(ThreatIndicator(
                    "WHOIS Privacy", "Registrant identity hidden", "Medium", 0.5
                ))

        # ── TLS / Certificate ─────────────────────────────────────────
        tls = rf.get("tls")
        if tls:
            if getattr(tls, "is_self_signed", False):
                indicators.append(ThreatIndicator(
                    "TLS Certificate", "Self-signed certificate", "Critical", 1.0
                ))
            elif getattr(tls, "is_free_cert", False):
                indicators.append(ThreatIndicator(
                    "TLS Certificate", f"Free DV cert: {tls.issuer_cn}", "Medium", 0.5
                ))
            if not getattr(tls, "cert_matches_domain", True):
                indicators.append(ThreatIndicator(
                    "Certificate Mismatch", "Cert does not match domain", "High", 0.8
                ))
            days_left = getattr(tls, "days_until_expiry", 999)
            if days_left < 7:
                indicators.append(ThreatIndicator(
                    "Cert Expiry", f"Expires in {days_left} days", "High", 0.7
                ))

        # ── HTML features ─────────────────────────────────────────────
        html = rf.get("html")
        if html:
            if getattr(html, "has_js_obfuscation", False):
                indicators.append(ThreatIndicator(
                    "JavaScript Obfuscation",
                    f"{html.num_js_obfuscation_hits} obfuscation patterns",
                    "High", 0.8
                ))
            if getattr(html, "has_login_form", False):
                indicators.append(ThreatIndicator(
                    "Hidden Login Form", "Password form detected", "High", 0.75
                ))
            if getattr(html, "has_hidden_iframe", False):
                indicators.append(ThreatIndicator(
                    "Hidden iFrame", "Invisible iframe detected", "High", 0.75
                ))
            redirects = getattr(html, "num_redirects", 0)
            if redirects > 3:
                indicators.append(ThreatIndicator(
                    "Redirect Chain", f"{redirects} redirects", "High", 0.7
                ))
            if getattr(html, "form_action_external", False):
                indicators.append(ThreatIndicator(
                    "External Form Action", "Form submits to different domain",
                    "Critical", 0.9
                ))
            if getattr(html, "has_brand_keyword", False):
                brands = ", ".join(html.detected_brands[:3])
                indicators.append(ThreatIndicator(
                    "Brand Impersonation", f"Detected: {brands}", "High", 0.8
                ))

        # ── DNS features ──────────────────────────────────────────────
        dns = rf.get("dns")
        if dns:
            if getattr(dns, "uses_free_dns", False):
                indicators.append(ThreatIndicator(
                    "Suspicious DNS", "Free/bulletproof DNS provider", "High", 0.7
                ))
            min_ttl = getattr(dns, "min_ttl", -1)
            if 0 < min_ttl < 300:
                indicators.append(ThreatIndicator(
                    "Low DNS TTL", f"TTL = {min_ttl}s (fast-flux indicator)",
                    "High", 0.75
                ))
            if not getattr(dns, "has_spf", True):
                indicators.append(ThreatIndicator(
                    "No SPF Record", "Missing email authentication", "Medium", 0.4
                ))

        # ── URL features ──────────────────────────────────────────────
        url_feat = rf.get("url")
        if url_feat:
            if getattr(url_feat, "has_suspicious_keyword", False):
                indicators.append(ThreatIndicator(
                    "Suspicious URL Keywords",
                    "Phishing keywords in URL", "Medium", 0.6
                ))
            if getattr(url_feat, "has_ip", False):
                indicators.append(ThreatIndicator(
                    "IP in URL", "Direct IP address instead of domain",
                    "High", 0.8
                ))
            if getattr(url_feat, "is_shortened", False):
                indicators.append(ThreatIndicator(
                    "URL Shortener", "Shortened URL masking destination",
                    "Medium", 0.5
                ))

        # ── Threat Intelligence ────────────────────────────────────────
        threat = rf.get("threat")
        if threat:
            if getattr(threat, "in_blacklist", False):
                indicators.append(ThreatIndicator(
                    "IP Blacklist",
                    f"Found in {threat.blacklist_hits} blacklist sources",
                    "Critical", 1.0
                ))
            if getattr(threat, "in_phishtank", False):
                indicators.append(ThreatIndicator(
                    "PhishTank Database", "URL verified as phishing",
                    "Critical", 1.0
                ))
            if getattr(threat, "in_openphish", False):
                indicators.append(ThreatIndicator(
                    "OpenPhish Feed", "URL in active phishing feed",
                    "Critical", 1.0
                ))
            vt_mal = getattr(threat, "vt_malicious", 0)
            if vt_mal > 0:
                total = max(getattr(threat, "vt_total", 1), 1)
                indicators.append(ThreatIndicator(
                    "VirusTotal Detection",
                    f"{vt_mal}/{total} engines flagged malicious",
                    "Critical" if vt_mal > 5 else "High",
                    min(vt_mal / total, 1.0),
                ))
            abuse = getattr(threat, "abuse_confidence_score", 0)
            if abuse > 50:
                indicators.append(ThreatIndicator(
                    "AbuseIPDB Score",
                    f"Confidence score: {abuse}%",
                    "High" if abuse < 80 else "Critical",
                    abuse / 100,
                ))

        # ── Network features ──────────────────────────────────────────
        net = rf.get("network")
        if net:
            rst = getattr(net, "rst_count", 0)
            total_pkts = max(getattr(net, "total_packets", 1), 1)
            if rst / total_pkts > 0.3:
                indicators.append(ThreatIndicator(
                    "Network Anomaly", "High RST flag ratio (port scan/probe)",
                    "Medium", 0.5
                ))
            dur = getattr(net, "flow_duration_us", 0)
            if 0 < dur < 1000:   # < 1ms very fast connection
                indicators.append(ThreatIndicator(
                    "Network Flow", "Abnormally short connection duration",
                    "Medium", 0.5
                ))

        return indicators

    # ------------------------------------------------------------------
    @staticmethod
    def _confidence_label(prob: float) -> str:
        if prob >= 0.95: return "Very High"
        if prob >= 0.80: return "High"
        if prob >= 0.60: return "Medium"
        return "Low"

    # ------------------------------------------------------------------
    def _generate_mitigation(
        self,
        label: str,
        rf: Dict[str, Any],
        reasons: List[ThreatIndicator],
    ) -> List[str]:
        """Generate contextual mitigation steps based on label and indicators."""
        steps = []

        if label == "Benign":
            steps.append("No immediate action required.")
            steps.append("Continue periodic monitoring.")
            return steps

        if label in ("Suspicious", "Phishing"):
            steps.append("Block domain at DNS resolver and web gateway immediately.")
            steps.append("Report URL to PhishTank (https://www.phishtank.com).")
            steps.append("Report URL to OpenPhish (https://openphish.com/report.html).")

        indicator_names = {r.indicator for r in reasons}

        if "IP Blacklist" in indicator_names or "AbuseIPDB Score" in indicator_names:
            steps.append("Block all traffic to/from associated IP addresses at the firewall.")
            steps.append("Revoke sessions and credentials for users who connected to this IP.")

        if "Brand Impersonation" in indicator_names:
            rf_threat = rf.get("threat")
            brands = []
            html = rf.get("html")
            if html:
                brands = getattr(html, "detected_brands", [])
            brand_str = ", ".join(brands) if brands else "the impersonated brand"
            steps.append(f"Notify the security team of {brand_str} about impersonation.")

        if "Hidden Login Form" in indicator_names or "External Form Action" in indicator_names:
            steps.append("Alert users who may have submitted credentials on this page.")
            steps.append("Force password resets for potentially affected accounts.")

        if "JavaScript Obfuscation" in indicator_names:
            steps.append("Submit JavaScript samples to sandbox (e.g. any.run, VirusTotal) for dynamic analysis.")

        if "PhishTank Database" in indicator_names or "OpenPhish Feed" in indicator_names:
            steps.append("Escalate to CIRT for immediate incident response.")

        steps.append("Log this indicator in threat intelligence platform for correlation.")
        steps.append("Schedule recheck in 24 hours for temporal re-evaluation.")

        return steps

    # ------------------------------------------------------------------
    def format_report(self, explanation: ThreatExplanation) -> str:
        """Format ThreatExplanation as a human-readable text report."""
        lines = [
            "=" * 60,
            f"  PHISHING DETECTION REPORT",
            "=" * 60,
            f"  URL        : {explanation.url}",
            f"  Verdict    : {explanation.label}",
            f"  Risk Score : {explanation.risk_score * 100:.1f}%",
            f"  Confidence : {explanation.confidence}",
            "",
            "  THREAT INDICATORS",
            "  " + "-" * 40,
        ]

        for reason in explanation.reasons:
            sev_icon = {
                "Critical": "🔴",
                "High":     "🟠",
                "Medium":   "🟡",
                "Low":      "🟢",
                "Info":     "⚪",
            }.get(reason.severity, "⚪")
            lines.append(
                f"  {sev_icon} [{reason.severity:<8}] {reason.indicator}: {reason.value}"
            )

        lines += [
            "",
            "  MITIGATION RECOMMENDATIONS",
            "  " + "-" * 40,
        ]
        for i, step in enumerate(explanation.mitigation, 1):
            lines.append(f"  {i}. {step}")

        lines.append("=" * 60)
        return "\n".join(lines)
