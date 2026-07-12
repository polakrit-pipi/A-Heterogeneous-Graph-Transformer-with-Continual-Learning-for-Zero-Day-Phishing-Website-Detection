"""
src/models/phishing_detector.py
=================================
Full Phishing Detector — end-to-end wrapper

Combines:
  1. HGTPhishingModel        (graph encoder + classifier)
  2. ContinualLearningStrategy (DER++ / A-GEM / EWC)
  3. ThreatReasoningEngine   (explainability)

Exposes a clean .predict() API that takes a URL string and returns
a ThreatExplanation with risk score + reasons.
"""

from __future__ import annotations
import torch
import torch.nn as nn
from typing import Dict, Optional, Any, Literal

from src.models.hgt import HGTPhishingModel
from src.models.continual_learning import (
    DERPlusPlusStrategy, AGEMStrategy, EWCStrategy, ForgettingRateTracker
)
from src.models.threat_reasoning import ThreatReasoningEngine, ThreatExplanation
from src.graph.graph_builder import HeteroGraphBuilder, PhishingWebsiteData
from src.data.collectors.url_collector import URLCollector
from src.data.collectors.dns_collector import DNSCollector
from src.data.collectors.tls_collector import TLSCollector
from src.data.collectors.whois_collector import WHOISCollector
from src.data.collectors.html_collector import HTMLCollector
from src.data.collectors.network_collector import NetworkCollector
from src.data.collectors.threat_intel_collector import ThreatIntelCollector

import tldextract


CL_STRATEGY = Literal["DER++", "A-GEM", "EWC"]


class ContinualHeteroGraphPhishingDetector(nn.Module):
    """
    Complete phishing detection system.

    Parameters
    ----------
    hidden_dim       : HGT hidden dimension
    num_heads        : HGT attention heads
    num_layers       : HGT layers
    cl_strategy      : continual learning strategy
    buffer_size      : replay memory size
    device           : torch device
    vt_api_key       : VirusTotal API key (optional)
    abuse_api_key    : AbuseIPDB API key (optional)
    """

    def __init__(
        self,
        hidden_dim:   int = 256,
        num_heads:    int = 8,
        num_layers:   int = 3,
        cl_strategy:  CL_STRATEGY = "DER++",
        buffer_size:  int = 2000,
        device:       str = "cpu",
        vt_api_key:   Optional[str] = None,
        abuse_api_key: Optional[str] = None,
    ):
        super().__init__()
        self.device_str = device
        self._device = torch.device(device)

        # ── Core model ───────────────────────────────────────────────
        self.hgt = HGTPhishingModel(
            hidden_dim  = hidden_dim,
            num_heads   = num_heads,
            num_layers  = num_layers,
            num_classes = 3,
            dropout     = 0.1,
            use_rte     = True,
        ).to(self._device)

        # ── Continual learning strategy ──────────────────────────────
        self.cl_strategy_name = cl_strategy
        if cl_strategy == "DER++":
            self.cl = DERPlusPlusStrategy(self.hgt, buffer_size=buffer_size)
        elif cl_strategy == "A-GEM":
            self.cl = AGEMStrategy(self.hgt, buffer_size=buffer_size)
        elif cl_strategy == "EWC":
            self.cl = EWCStrategy(self.hgt)
        else:
            raise ValueError(f"Unknown CL strategy: {cl_strategy}")

        # ── Forgetting tracker ────────────────────────────────────────
        self.forgetting_tracker = ForgettingRateTracker()

        # ── Threat reasoning ─────────────────────────────────────────
        self.reasoner = ThreatReasoningEngine(top_k_features=7)

        # ── Data collectors (lazy) ───────────────────────────────────
        self._url_coll   = URLCollector()
        self._dns_coll   = DNSCollector()
        self._tls_coll   = TLSCollector()
        self._whois_coll = WHOISCollector()
        self._html_coll  = HTMLCollector()
        self._net_coll   = NetworkCollector()
        self._ti_coll    = ThreatIntelCollector(
            vt_api_key=vt_api_key,
            abuse_api_key=abuse_api_key,
        )

        # ── Graph builder ─────────────────────────────────────────────
        self._graph_builder = HeteroGraphBuilder(device=device)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, url: str) -> ThreatExplanation:
        """
        Full prediction pipeline:
          URL → Collect features → Build graph → HGT → ThreatExplanation

        Parameters
        ----------
        url : The URL to analyse

        Returns
        -------
        ThreatExplanation with risk_score, label, reasons, mitigation
        """
        self.hgt.eval()

        # Step 1: Collect all layers
        raw_features = self._collect_all_features(url)

        # Step 2: Build feature vectors
        website_data = self._build_website_data(url, raw_features)

        # Step 3: Build graph
        graph = self._graph_builder.build(website_data)

        # Step 4: Model inference
        import torch.nn.functional as F
        logits = self.hgt(graph)               # [1, 3]

        # Step 5: Generate explanation
        explanation = self.reasoner.explain(
            model_output={"logits": logits},
            raw_features={
                "url":     raw_features["url_feat"],
                "dns":     raw_features["dns_feat"],
                "tls":     raw_features["tls_feat"],
                "whois":   raw_features["whois_feat"],
                "html":    raw_features["html_feat"],
                "network": raw_features["net_feat"],
                "threat":  raw_features["threat_feat"],
            },
            url=url,
        )
        return explanation

    # ------------------------------------------------------------------
    def train_step(
        self,
        graph,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """One continual learning training step."""
        self.hgt.train()
        labels = labels.to(self._device)
        losses = self.cl.observe(graph, labels, optimizer)
        return losses

    # ------------------------------------------------------------------
    def _collect_all_features(self, url: str) -> dict:
        """Run all 7 collectors for a given URL. Returns raw feature objects."""
        extracted = tldextract.extract(url)
        domain    = f"{extracted.domain}.{extracted.suffix}"

        url_feat   = self._url_coll.collect(url)
        dns_feat   = self._dns_coll.collect(domain)
        tls_feat   = self._tls_coll.collect(domain)
        whois_feat = self._whois_coll.collect(domain)
        html_feat  = self._html_coll.collect(url)
        net_feat   = NetworkCollector()  # stub (no live capture)
        threat_feat = self._ti_coll.collect_url(url)

        return {
            "url_feat":    url_feat,
            "dns_feat":    dns_feat,
            "tls_feat":    tls_feat,
            "whois_feat":  whois_feat,
            "html_feat":   html_feat,
            "net_feat":    net_feat,
            "threat_feat": threat_feat,
            "domain":      domain,
        }

    def _build_website_data(self, url: str, raw: dict) -> PhishingWebsiteData:
        """Convert raw feature objects → PhishingWebsiteData."""
        return PhishingWebsiteData(
            url=url,
            label=-1,   # unknown at prediction time
            url_features    = self._url_coll.to_feature_vector(raw["url_feat"]),
            dns_features    = self._dns_coll.to_feature_vector(raw["dns_feat"]),
            tls_features    = self._tls_coll.to_feature_vector(raw["tls_feat"]),
            whois_features  = self._whois_coll.to_feature_vector(raw["whois_feat"]),
            html_features   = self._html_coll.to_feature_vector(raw["html_feat"]),
            network_features = [0.0] * 22,   # stub
            threat_features = self._ti_coll.to_feature_vector(raw["threat_feat"]),
            ip_addresses    = raw["dns_feat"].a_records,
            redirect_chain  = getattr(raw["html_feat"], "redirect_chain", []),
            js_count        = getattr(raw["html_feat"], "num_scripts", 1),
            domain          = raw["domain"],
            raw_html        = getattr(raw["html_feat"], "html_content", "")[:5000],
            raw_js          = getattr(raw["html_feat"], "js_snippet", ""),
        )

    # ------------------------------------------------------------------
    def save(self, path: str):
        torch.save({
            "model_state":   self.hgt.state_dict(),
            "cl_strategy":   self.cl_strategy_name,
            "buffer":        self.cl.buffer._buffer if hasattr(self.cl, "buffer") else [],
        }, path)
        print(f"[✓] Model saved to {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self._device)
        self.hgt.load_state_dict(ckpt["model_state"])
        print(f"[✓] Model loaded from {path}")
