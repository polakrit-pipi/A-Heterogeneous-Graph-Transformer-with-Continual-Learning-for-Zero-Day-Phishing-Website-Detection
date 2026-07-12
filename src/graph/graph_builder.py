"""
src/graph/graph_builder.py
============================
Dynamic Heterogeneous Graph Builder

Converts raw collected features into a PyTorch Geometric HeteroData object.

Node types:
    url, domain, ip, certificate, html_doc, js_script, dns_record,
    network_flow, organization

Edge types (as per config):
    (url,       resolve_to,       domain)
    (domain,    hosted_on,        ip)
    (url,       redirect_to,      url)
    (domain,    share_certificate, certificate)
    (ip,        communicate_with, network_flow)
    (domain,    belong_to,        organization)
    (domain,    lookup_by,        dns_record)
    (url,       contains,         html_doc)
    (html_doc,  executes,         js_script)

Each node carries a feature tensor (x) of dimension = encoder output.
"""

from __future__ import annotations
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Optional

try:
    from torch_geometric.data import HeteroData
    HAS_PYG = True
except ImportError:
    HAS_PYG = False


# ---------------------------------------------------------------------------
@dataclass
class PhishingWebsiteData:
    """
    Intermediate data container before building the graph.
    Holds raw feature vectors (as Python lists) for each node.
    """
    url: str
    label: int = -1      # 0=Benign, 1=Suspicious, 2=Phishing

    # Layer features (as numeric vectors, already from collector.to_feature_vector())
    url_features:    list[float] = field(default_factory=list)
    dns_features:    list[float] = field(default_factory=list)
    tls_features:    list[float] = field(default_factory=list)
    whois_features:  list[float] = field(default_factory=list)
    html_features:   list[float] = field(default_factory=list)
    network_features: list[float] = field(default_factory=list)
    threat_features:  list[float] = field(default_factory=list)

    # Graph topology hints
    ip_addresses:    list[str] = field(default_factory=list)
    redirect_chain:  list[str] = field(default_factory=list)
    js_count:        int = 0
    domain:          str = ""
    registrar_org:   str = ""

    # Raw text for encoders that need it (optional)
    raw_html:        str = ""
    raw_js:          str = ""

    # Temporal
    timestamp:       float = 0.0    # Unix timestamp of collection


# ---------------------------------------------------------------------------
class HeteroGraphBuilder:
    """
    Builds a PyTorch Geometric HeteroData object from a PhishingWebsiteData instance.

    Usage
    -----
    builder = HeteroGraphBuilder()
    graph   = builder.build(website_data)
    """

    # Pad feature vectors to fixed dimensions
    NODE_DIMS = {
        "url":          20,
        "domain":       16,    # DNS features
        "ip":           10,    # threat + basic
        "certificate":  14,    # TLS features
        "html_doc":     20,    # HTML features
        "js_script":    4,     # stub: obfuscation, size, etc.
        "dns_record":   16,    # DNS features
        "network_flow": 22,    # Network features
        "organization": 8,     # WHOIS features (subset)
    }

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)

    # ------------------------------------------------------------------
    def build(self, data: PhishingWebsiteData) -> "HeteroData":
        if not HAS_PYG:
            raise ImportError("torch-geometric is required: pip install torch-geometric")

        g = HeteroData()

        # ── Node 0: URL ──────────────────────────────────────────────
        g["url"].x = self._make_tensor([data.url_features], "url")
        g["url"].raw = [data.url]
        g["url"].node_id = torch.tensor([0])

        # ── Node 1: Domain ───────────────────────────────────────────
        g["domain"].x = self._make_tensor([data.dns_features], "domain")
        g["domain"].raw = [data.domain]
        g["domain"].node_id = torch.tensor([0])

        # ── Node 2: Certificate ───────────────────────────────────────
        g["certificate"].x = self._make_tensor([data.tls_features], "certificate")
        g["certificate"].node_id = torch.tensor([0])

        # ── Node 3: Organization ──────────────────────────────────────
        whois_org_feats = data.whois_features[:self.NODE_DIMS["organization"]]
        g["organization"].x = self._make_tensor([whois_org_feats], "organization")
        g["organization"].raw = [data.registrar_org]
        g["organization"].node_id = torch.tensor([0])

        # ── Node 4..N: IP addresses ───────────────────────────────────
        num_ips = max(len(data.ip_addresses), 1)
        ip_feats = []
        for _ in range(num_ips):
            ip_feats.append(
                data.threat_features[:self.NODE_DIMS["ip"]]
            )
        g["ip"].x = self._make_tensor(ip_feats, "ip")
        g["ip"].raw = data.ip_addresses if data.ip_addresses else ["0.0.0.0"]
        g["ip"].node_id = torch.arange(num_ips)

        # ── Node 5: HTML doc ──────────────────────────────────────────
        g["html_doc"].x = self._make_tensor([data.html_features], "html_doc")
        g["html_doc"].node_id = torch.tensor([0])

        # ── Node 6: JS scripts ────────────────────────────────────────
        num_js = max(data.js_count, 1)
        js_feats = []
        for _ in range(num_js):
            js_feats.append([
                float(bool(data.raw_js)),               # has JS
                min(len(data.raw_js), 10000) / 10000,   # JS size
                float("eval(" in data.raw_js),           # eval
                float("unescape" in data.raw_js),        # unescape
            ])
        g["js_script"].x = self._make_tensor(js_feats, "js_script")
        g["js_script"].node_id = torch.arange(num_js)

        # ── Node 7: DNS record ────────────────────────────────────────
        g["dns_record"].x = self._make_tensor([data.dns_features], "dns_record")
        g["dns_record"].node_id = torch.tensor([0])

        # ── Node 8: Network flow ──────────────────────────────────────
        g["network_flow"].x = self._make_tensor(
            [data.network_features], "network_flow"
        )
        g["network_flow"].node_id = torch.tensor([0])

        # ── Edges ─────────────────────────────────────────────────────
        # (url) → resolve_to → (domain)  [0→0]
        g["url", "resolve_to", "domain"].edge_index = torch.tensor(
            [[0], [0]], dtype=torch.long
        )

        # (domain) → hosted_on → (ip)  [0→0..N-1]
        g["domain", "hosted_on", "ip"].edge_index = torch.tensor(
            [[0] * num_ips, list(range(num_ips))], dtype=torch.long
        )

        # (url) → redirect_to → (url)  (self-loop placeholder)
        num_redirects = max(len(data.redirect_chain), 1)
        g["url", "redirect_to", "url"].edge_index = torch.zeros(
            (2, num_redirects), dtype=torch.long
        )

        # (domain) → share_certificate → (certificate)
        g["domain", "share_certificate", "certificate"].edge_index = torch.tensor(
            [[0], [0]], dtype=torch.long
        )

        # (ip) → communicate_with → (network_flow)
        g["ip", "communicate_with", "network_flow"].edge_index = torch.tensor(
            [[0], [0]], dtype=torch.long
        )

        # (domain) → belong_to → (organization)
        g["domain", "belong_to", "organization"].edge_index = torch.tensor(
            [[0], [0]], dtype=torch.long
        )

        # (domain) → lookup_by → (dns_record)
        g["domain", "lookup_by", "dns_record"].edge_index = torch.tensor(
            [[0], [0]], dtype=torch.long
        )

        # (url) → contains → (html_doc)
        g["url", "contains", "html_doc"].edge_index = torch.tensor(
            [[0], [0]], dtype=torch.long
        )

        # (html_doc) → executes → (js_script)
        g["html_doc", "executes", "js_script"].edge_index = torch.tensor(
            [[0] * num_js, list(range(num_js))], dtype=torch.long
        )

        # ── Label ─────────────────────────────────────────────────────
        g["url"].y = torch.tensor([data.label], dtype=torch.long)

        # ── Timestamp (for temporal graph) ────────────────────────────
        g["url"].timestamp = torch.tensor([data.timestamp], dtype=torch.float)

        return g

    # ------------------------------------------------------------------
    def _make_tensor(self, feat_list: list[list[float]], node_type: str) -> torch.Tensor:
        """Pad/truncate each feature vector to NODE_DIMS[node_type] and stack."""
        dim = self.NODE_DIMS[node_type]
        rows = []
        for feat in feat_list:
            if len(feat) >= dim:
                row = feat[:dim]
            else:
                row = feat + [0.0] * (dim - len(feat))
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float, device=self.device)
