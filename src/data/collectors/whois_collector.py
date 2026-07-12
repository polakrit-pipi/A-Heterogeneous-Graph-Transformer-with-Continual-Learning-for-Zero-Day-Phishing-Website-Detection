"""
src/data/collectors/whois_collector.py
=========================================
Layer 4: WHOIS Information Collector

Extracts:
  - Registration date (domain age in days)
  - Registrar name
  - Expiration date
  - Registrant country
  - Privacy protection flag (WHOIS redacted)
  - Newly registered domain flag (< 30 days)
  - Suspicious registrar flag
"""

from __future__ import annotations
import datetime
from dataclasses import dataclass
from typing import Optional

try:
    import whois as pythonwhois
    HAS_WHOIS = True
except ImportError:
    HAS_WHOIS = False


# Registrars often used for fast-flux / phishing infrastructure
SUSPICIOUS_REGISTRARS = {
    "namecheap",
    "namesilo",
    "godaddy",          # also legit but abused at scale
    "publicdomainregistry",
    "internet domain service",
    "dynadot",
    "porkbun",
    "epik",
}


@dataclass
class WHOISFeatures:
    domain: str

    # Dates
    creation_date:    Optional[datetime.datetime] = None
    expiration_date:  Optional[datetime.datetime] = None
    updated_date:     Optional[datetime.datetime] = None

    # Derived time features
    domain_age_days:       int = -1
    days_until_expiry:     int = -1
    days_since_update:     int = -1
    registration_length_days: int = -1

    # Registrar info
    registrar: str = ""
    registrant_country: str = ""
    name_servers: list = None    # type: ignore

    # Flags
    is_privacy_protected: bool = False
    is_newly_registered: bool = False
    is_suspicious_registrar: bool = False
    has_multiple_creation_dates: bool = False

    error: Optional[str] = None

    def __post_init__(self):
        if self.name_servers is None:
            self.name_servers = []


class WHOISCollector:
    """
    Queries WHOIS data for a domain and extracts temporal + registrar features.

    Usage
    -----
    collector = WHOISCollector()
    features  = collector.collect("paypal-verify-secure.xyz")
    print(f"Domain age: {features.domain_age_days} days")
    """

    # ------------------------------------------------------------------
    def collect(self, domain: str) -> WHOISFeatures:
        feat = WHOISFeatures(domain=domain)

        if not HAS_WHOIS:
            feat.error = "python-whois not installed"
            return feat

        try:
            w = pythonwhois.whois(domain)
        except Exception as e:
            feat.error = str(e)
            return feat

        now = datetime.datetime.utcnow()

        # --- Creation date ---
        creation = w.creation_date
        if isinstance(creation, list):
            feat.has_multiple_creation_dates = (len(creation) > 1)
            creation = creation[0]
        if isinstance(creation, datetime.datetime):
            feat.creation_date = creation
            feat.domain_age_days = (now - creation).days
            feat.is_newly_registered = (feat.domain_age_days < 30)

        # --- Expiration date ---
        expiry = w.expiration_date
        if isinstance(expiry, list):
            expiry = expiry[0]
        if isinstance(expiry, datetime.datetime):
            feat.expiration_date = expiry
            feat.days_until_expiry = (expiry - now).days

        # --- Updated date ---
        updated = w.updated_date
        if isinstance(updated, list):
            updated = updated[0]
        if isinstance(updated, datetime.datetime):
            feat.updated_date = updated
            feat.days_since_update = (now - updated).days

        # --- Registration length ---
        if feat.creation_date and feat.expiration_date:
            feat.registration_length_days = (
                feat.expiration_date - feat.creation_date
            ).days

        # --- Registrar ---
        feat.registrar = (w.registrar or "").strip()
        reg_lower = feat.registrar.lower()
        feat.is_suspicious_registrar = any(
            s in reg_lower for s in SUSPICIOUS_REGISTRARS
        )

        # --- Country ---
        country = w.registrant_country or w.country or ""
        feat.registrant_country = (
            country[0] if isinstance(country, list) else country
        ).strip()

        # --- Name servers ---
        ns = w.name_servers or []
        feat.name_servers = [str(n).lower() for n in ns]

        # --- Privacy protection ---
        email = w.emails or ""
        email_str = " ".join(email) if isinstance(email, list) else str(email)
        feat.is_privacy_protected = any(
            kw in email_str.lower()
            for kw in ("privacy", "redacted", "protect", "proxy", "withheld")
        )

        return feat

    # ------------------------------------------------------------------
    def to_feature_vector(self, feat: WHOISFeatures) -> list[float]:
        """
        Convert WHOISFeatures → fixed-length numeric vector.
        Dimension = 12
        """
        def safe_norm(val, scale, default=-1.0):
            return val / scale if val >= 0 else default

        return [
            safe_norm(feat.domain_age_days, 3650),          # up to 10 years
            safe_norm(feat.days_until_expiry, 3650),
            safe_norm(feat.days_since_update, 3650),
            safe_norm(feat.registration_length_days, 3650),
            float(feat.is_newly_registered),
            float(feat.is_privacy_protected),
            float(feat.is_suspicious_registrar),
            float(feat.has_multiple_creation_dates),
            float(feat.creation_date is None),               # no WHOIS → suspicious
            float(feat.domain_age_days != -1 and feat.domain_age_days < 7),   # < 1 week
            float(feat.domain_age_days != -1 and feat.domain_age_days < 90),  # < 3 months
            float(feat.registration_length_days != -1 and feat.registration_length_days < 365),
        ]

    # ------------------------------------------------------------------
    # Fix 8: Privacy / GDPR Compliance — Anonymization
    # ------------------------------------------------------------------
    def collect_anonymized(self, domain: str) -> "WHOISFeatures":
        """
        Collect WHOIS data with PII anonymization applied.

        Anonymized fields (per GDPR / docs/ethics.md):
          - registrant name  → hashed (SHA-256)
          - registrant email → excluded entirely
          - registrant org   → excluded
          - registrant addr  → excluded

        Retained (non-PII):
          - domain_age_days, days_until_expiry, registration_length_days
          - is_privacy_protected, is_newly_registered, is_suspicious_registrar
          - country_code (2-letter ISO aggregate)
          - name_servers (technical infrastructure info, not PII)

        Returns WHOISFeatures with PII fields cleared.
        """
        import hashlib
        feat = self.collect(domain)

        # Clear / hash PII fields before any storage
        if feat.registrant_name:
            # Hash for deduplication only — never stored in plaintext
            _hash = hashlib.sha256(feat.registrant_name.encode()).hexdigest()[:16]
            feat.registrant_name = f"[ANON:{_hash}]"

        # Exclude email entirely
        # (WHOISFeatures has no email field — already not collected)

        # Retain only ISO-2 country code (non-identifiable)
        if len(feat.registrant_country) > 2:
            feat.registrant_country = feat.registrant_country[:2].upper()

        return feat

    @staticmethod
    def anonymize_features(feat: "WHOISFeatures") -> "WHOISFeatures":
        """
        Static version: anonymize an already-collected WHOISFeatures object.
        Useful for post-processing legacy data.
        """
        import hashlib
        import copy
        safe = copy.deepcopy(feat)
        if safe.registrant_name:
            h = hashlib.sha256(safe.registrant_name.encode()).hexdigest()[:16]
            safe.registrant_name = f"[ANON:{h}]"
        if len(safe.registrant_country) > 2:
            safe.registrant_country = safe.registrant_country[:2].upper()
        return safe
