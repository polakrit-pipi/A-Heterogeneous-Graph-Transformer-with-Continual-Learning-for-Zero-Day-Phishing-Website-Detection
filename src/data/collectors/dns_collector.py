"""
src/data/collectors/dns_collector.py
======================================
Layer 2: DNS Information Collector

Extracts:
  - A / AAAA records   → IP addresses
  - MX records         → mail servers
  - NS records         → nameservers
  - CNAME              → canonical name
  - TTL values         → very short TTL → suspicious
  - Number of records per type
  - DNS anomaly flags (wildcard NS, free DNS providers, etc.)
"""

from __future__ import annotations
import asyncio
from dataclasses import dataclass, field
from typing import Optional

try:
    import dns.resolver
    import dns.exception
    HAS_DNS = True
except ImportError:
    HAS_DNS = False


# Free / bulletproof DNS providers often abused by phishers
SUSPICIOUS_NS_PROVIDERS = {
    "cloudns.net", "afraid.org", "dynu.com", "duckdns.org",
    "no-ip.com", "changeip.com", "hopto.org", "serveblog.net",
}


@dataclass
class DNSFeatures:
    domain: str

    # Records
    a_records: list[str]   = field(default_factory=list)
    aaaa_records: list[str]= field(default_factory=list)
    mx_records: list[str]  = field(default_factory=list)
    ns_records: list[str]  = field(default_factory=list)
    cname_record: Optional[str] = None

    # TTL info
    min_ttl: int = -1
    max_ttl: int = -1
    avg_ttl: float = -1.0

    # Counts
    num_a: int = 0
    num_aaaa: int = 0
    num_mx: int = 0
    num_ns: int = 0

    # Flags
    has_spf: bool = False
    has_dmarc: bool = False
    has_dkim: bool = False
    uses_free_dns: bool = False
    has_wildcard_ns: bool = False
    resolved: bool = False

    error: Optional[str] = None


class DNSCollector:
    """
    Resolves DNS records for a given domain and extracts features.

    Usage
    -----
    collector = DNSCollector(timeout=5.0)
    features  = collector.collect("paypal-secure-login.xyz")
    """

    def __init__(self, timeout: float = 5.0):
        self.timeout = timeout
        self._resolver = None
        if HAS_DNS:
            self._resolver = dns.resolver.Resolver()
            self._resolver.lifetime = timeout

    # ------------------------------------------------------------------
    def collect(self, domain: str) -> DNSFeatures:
        feat = DNSFeatures(domain=domain)

        if not HAS_DNS:
            feat.error = "dnspython not installed"
            return feat

        # A records
        ttls = []
        try:
            ans = self._resolver.resolve(domain, "A")
            feat.a_records = [r.address for r in ans]
            feat.num_a = len(feat.a_records)
            ttls.append(ans.rrset.ttl)
        except Exception:
            pass

        # AAAA records
        try:
            ans = self._resolver.resolve(domain, "AAAA")
            feat.aaaa_records = [r.address for r in ans]
            feat.num_aaaa = len(feat.aaaa_records)
            ttls.append(ans.rrset.ttl)
        except Exception:
            pass

        # MX records
        try:
            ans = self._resolver.resolve(domain, "MX")
            feat.mx_records = [str(r.exchange) for r in ans]
            feat.num_mx = len(feat.mx_records)
            ttls.append(ans.rrset.ttl)
        except Exception:
            pass

        # NS records
        try:
            ans = self._resolver.resolve(domain, "NS")
            feat.ns_records = [str(r.target) for r in ans]
            feat.num_ns = len(feat.ns_records)
            ttls.append(ans.rrset.ttl)
        except Exception:
            pass

        # CNAME
        try:
            ans = self._resolver.resolve(domain, "CNAME")
            feat.cname_record = str(ans[0].target)
        except Exception:
            pass

        # TXT → SPF / DMARC / DKIM
        try:
            ans = self._resolver.resolve(domain, "TXT")
            for rdata in ans:
                txt = " ".join(s.decode() if isinstance(s, bytes) else s
                               for s in rdata.strings)
                if "v=spf" in txt.lower():
                    feat.has_spf = True
                if "v=dkim" in txt.lower():
                    feat.has_dkim = True
        except Exception:
            pass

        try:
            dmarc_domain = f"_dmarc.{domain}"
            ans = self._resolver.resolve(dmarc_domain, "TXT")
            if ans:
                feat.has_dmarc = True
        except Exception:
            pass

        # TTL stats
        if ttls:
            feat.min_ttl = min(ttls)
            feat.max_ttl = max(ttls)
            feat.avg_ttl = sum(ttls) / len(ttls)

        # Free/bulletproof NS check
        for ns in feat.ns_records:
            if any(prov in ns.lower() for prov in SUSPICIOUS_NS_PROVIDERS):
                feat.uses_free_dns = True
            if "*" in ns:
                feat.has_wildcard_ns = True

        feat.resolved = bool(feat.a_records or feat.aaaa_records)
        return feat

    # ------------------------------------------------------------------
    def to_feature_vector(self, feat: DNSFeatures) -> list[float]:
        """
        Convert DNSFeatures → fixed-length numeric vector.
        Dimension = 16
        """
        # normalise TTL: short TTL (< 300s) is suspicious
        norm_min_ttl = max(feat.min_ttl, 0) / 86400   # max 1 day
        norm_avg_ttl = max(feat.avg_ttl, 0) / 86400

        return [
            feat.num_a / 10,
            feat.num_aaaa / 5,
            feat.num_mx / 10,
            feat.num_ns / 10,
            float(feat.cname_record is not None),
            norm_min_ttl,
            norm_avg_ttl,
            float(feat.has_spf),
            float(feat.has_dmarc),
            float(feat.has_dkim),
            float(feat.uses_free_dns),
            float(feat.has_wildcard_ns),
            float(feat.resolved),
            float(feat.min_ttl != -1 and feat.min_ttl < 300),  # very short TTL
            float(feat.num_a > 5),      # many IPs → fast-flux
            float(feat.num_ns == 0),    # no NS → suspicious
        ]
