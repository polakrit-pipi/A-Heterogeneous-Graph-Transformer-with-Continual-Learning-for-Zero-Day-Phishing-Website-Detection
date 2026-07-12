"""
src/data/collectors/tls_collector.py
=======================================
Layer 3: TLS / SSL Certificate Collector

Extracts:
  - Issuer (CN, O, C)
  - Subject (CN)
  - Subject Alternative Names (SAN)
  - Cipher suite & TLS version
  - Certificate validity period
  - JA3 fingerprint (from pcap or ssl socket)
  - Self-signed flag
  - Let's Encrypt flag (free cert often abused)
  - DV vs OV vs EV classification
"""

from __future__ import annotations
import ssl
import socket
import hashlib
import datetime
from dataclasses import dataclass, field
from typing import Optional


# Issuers known to provide free DV certs (abused in phishing)
FREE_CERT_ISSUERS = {
    "let's encrypt",
    "zerossl",
    "buypass",
    "ssl.com",
}

# Known EV issuers
EV_ISSUERS = {
    "digicert",
    "globalsign",
    "entrust",
    "comodo",
    "sectigo",
    "thawte",
    "geotrust",
}


@dataclass
class TLSFeatures:
    domain: str

    # Certificate info
    issuer_cn: str  = ""
    issuer_org: str = ""
    issuer_country: str = ""
    subject_cn: str = ""
    sans: list[str] = field(default_factory=list)

    # Validity
    not_before: Optional[datetime.datetime] = None
    not_after:  Optional[datetime.datetime] = None
    validity_days: int = 0
    days_until_expiry: int = 0

    # Protocol / Cipher
    tls_version: str = ""
    cipher_name: str = ""
    cipher_bits: int = 0

    # Fingerprint
    sha256_fingerprint: str = ""
    ja3_hash: str = ""          # populated from pcap if available

    # Flags
    is_self_signed: bool = False
    is_free_cert: bool = False
    is_ev_cert: bool = False
    is_wildcard: bool = False
    cert_matches_domain: bool = False
    num_sans: int = 0

    error: Optional[str] = None


class TLSCollector:
    """
    Connects to a host over TLS and extracts certificate + protocol features.

    Usage
    -----
    collector = TLSCollector(timeout=5.0)
    features  = collector.collect("evil-paypal.xyz", port=443)
    """

    def __init__(self, timeout: float = 5.0):
        self.timeout = timeout

    # ------------------------------------------------------------------
    def collect(self, domain: str, port: int = 443) -> TLSFeatures:
        feat = TLSFeatures(domain=domain)
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE       # collect even invalid certs

        try:
            with socket.create_connection(
                (domain, port), timeout=self.timeout
            ) as raw_sock:
                with ctx.wrap_socket(raw_sock, server_hostname=domain) as ssock:
                    # TLS version & cipher
                    feat.tls_version = ssock.version() or ""
                    cipher = ssock.cipher()
                    if cipher:
                        feat.cipher_name = cipher[0] or ""
                        feat.cipher_bits = cipher[2] or 0

                    # Certificate
                    der_cert = ssock.getpeercert(binary_form=True)
                    pem_cert = ssock.getpeercert()

                    if der_cert:
                        feat.sha256_fingerprint = hashlib.sha256(der_cert).hexdigest()

                    if pem_cert:
                        self._parse_pem_cert(feat, pem_cert)

        except ssl.SSLError as e:
            feat.error = f"SSL error: {e}"
            feat.is_self_signed = True
        except (socket.timeout, ConnectionRefusedError, OSError) as e:
            feat.error = f"Connection error: {e}"

        return feat

    # ------------------------------------------------------------------
    def _parse_pem_cert(self, feat: TLSFeatures, cert: dict):
        """Parse ssl.getpeercert() dict into TLSFeatures."""
        # Subject
        for item in cert.get("subject", []):
            for key, val in item:
                if key == "commonName":
                    feat.subject_cn = val

        # Issuer
        for item in cert.get("issuer", []):
            for key, val in item:
                if key == "commonName":
                    feat.issuer_cn = val
                elif key == "organizationName":
                    feat.issuer_org = val
                elif key == "countryName":
                    feat.issuer_country = val

        # Validity
        fmt = "%b %d %H:%M:%S %Y %Z"
        try:
            feat.not_before = datetime.datetime.strptime(cert["notBefore"], fmt)
            feat.not_after  = datetime.datetime.strptime(cert["notAfter"],  fmt)
            feat.validity_days = (feat.not_after - feat.not_before).days
            now = datetime.datetime.utcnow()
            feat.days_until_expiry = (feat.not_after - now).days
        except Exception:
            pass

        # SANs
        for san_type, san_val in cert.get("subjectAltName", []):
            feat.sans.append(san_val)
        feat.num_sans = len(feat.sans)
        feat.is_wildcard = any("*" in s for s in feat.sans)

        # Flags
        issuer_lower = (feat.issuer_cn + feat.issuer_org).lower()
        feat.is_self_signed = (feat.subject_cn == feat.issuer_cn)
        feat.is_free_cert   = any(f in issuer_lower for f in FREE_CERT_ISSUERS)
        feat.is_ev_cert     = any(e in issuer_lower for e in EV_ISSUERS)

        # Domain match
        domain = feat.domain.lower()
        all_names = [feat.subject_cn.lower()] + [s.lower() for s in feat.sans]
        feat.cert_matches_domain = any(
            (n == domain) or (n.startswith("*.") and domain.endswith(n[1:]))
            for n in all_names
        )

    # ------------------------------------------------------------------
    def to_feature_vector(self, feat: TLSFeatures) -> list[float]:
        """
        Convert TLSFeatures → fixed-length numeric vector.
        Dimension = 14
        """
        tls_version_score = {
            "TLSv1":    0.2,
            "TLSv1.1":  0.4,
            "TLSv1.2":  0.7,
            "TLSv1.3":  1.0,
        }.get(feat.tls_version, 0.0)

        return [
            min(feat.validity_days, 825) / 825,    # max DV = 825 days
            max(feat.days_until_expiry, 0) / 365,
            feat.num_sans / 50,
            feat.cipher_bits / 256,
            tls_version_score,
            float(feat.is_self_signed),
            float(feat.is_free_cert),
            float(feat.is_ev_cert),
            float(feat.is_wildcard),
            float(feat.cert_matches_domain),
            float(feat.error is not None),
            float(feat.validity_days < 30),         # very short validity
            float(feat.days_until_expiry < 7),      # about to expire
            float(feat.num_sans > 20),              # mass SAN cert
        ]
