"""
src/data/dataset.py
=====================
PhishingGraphDataset

A PyTorch Geometric dataset that:
  1. Loads URL lists from PhishTank / OpenPhish (phishing) and Tranco (benign)
  2. Calls all 7 collectors per URL
  3. Builds HeteroData graphs via HeteroGraphBuilder
  4. Caches processed graphs to disk

Usage
-----
dataset = PhishingGraphDataset(
    phishing_urls = ["https://evil.xyz/login", ...],
    benign_urls   = ["https://google.com", ...],
    cache_dir     = "data/cache",
)
graph, label = dataset[0]
"""

from __future__ import annotations
import os
import json
import pickle
import time
import random
from typing import List, Optional, Tuple
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.data.collectors.url_collector     import URLCollector
from src.data.collectors.dns_collector     import DNSCollector
from src.data.collectors.tls_collector     import TLSCollector
from src.data.collectors.whois_collector   import WHOISCollector
from src.data.collectors.html_collector    import HTMLCollector
from src.data.collectors.network_collector import NetworkCollector
from src.data.collectors.threat_intel_collector import ThreatIntelCollector
from src.graph.graph_builder import HeteroGraphBuilder, PhishingWebsiteData

import tldextract
from tqdm import tqdm


class PhishingGraphDataset(Dataset):
    """
    Dataset of HeteroData graphs, one per URL.

    Labels: 0 = Benign, 1 = Suspicious, 2 = Phishing

    Parameters
    ----------
    phishing_urls   : list of known phishing URLs (label=2)
    benign_urls     : list of known benign URLs (label=0)
    suspicious_urls : list of uncertain URLs (label=1) — optional
    cache_dir       : directory to cache processed graphs
    device          : torch device for graph tensors
    vt_api_key      : VirusTotal API key (optional)
    abuse_api_key   : AbuseIPDB API key (optional)
    max_urls        : cap dataset size for quick experiments
    timestamp_range : (start_unix, end_unix) for temporal splits
    """

    LABEL_PHISHING   = 2
    LABEL_SUSPICIOUS = 1
    LABEL_BENIGN     = 0

    def __init__(
        self,
        phishing_urls:   List[str],
        benign_urls:     List[str],
        suspicious_urls: Optional[List[str]] = None,
        cache_dir:       str = "data/cache",
        device:          str = "cpu",
        vt_api_key:      Optional[str] = None,
        abuse_api_key:   Optional[str] = None,
        max_urls:        Optional[int] = None,
        timestamp_range: Optional[Tuple[float, float]] = None,
    ):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

        # Build (url, label) pairs
        self._pairs: List[Tuple[str, int]] = []
        for url in phishing_urls:
            self._pairs.append((url, self.LABEL_PHISHING))
        for url in benign_urls:
            self._pairs.append((url, self.LABEL_BENIGN))
        for url in (suspicious_urls or []):
            self._pairs.append((url, self.LABEL_SUSPICIOUS))

        # Shuffle and cap
        random.shuffle(self._pairs)
        if max_urls:
            self._pairs = self._pairs[:max_urls]

        # Collectors
        self._url_coll   = URLCollector()
        self._dns_coll   = DNSCollector()
        self._tls_coll   = TLSCollector()
        self._whois_coll = WHOISCollector()
        self._html_coll  = HTMLCollector()
        self._net_coll   = NetworkCollector()
        self._ti_coll    = ThreatIntelCollector(
            vt_api_key=vt_api_key, abuse_api_key=abuse_api_key
        )
        self._graph_builder = HeteroGraphBuilder(device=device)

        # Pre-process (with caching)
        self._graphs: List[Tuple] = []
        self._process_all()

    # ------------------------------------------------------------------
    def _process_all(self):
        """Process all URLs → HeteroData graphs (with disk cache)."""
        print(f"\n[PhishingGraphDataset] Processing {len(self._pairs)} URLs...")
        for url, label in tqdm(self._pairs, desc="Building graphs"):
            cache_key = self._cache_key(url, label)
            cache_path = self.cache_dir / f"{cache_key}.pkl"

            if cache_path.exists():
                with open(cache_path, "rb") as f:
                    graph = pickle.load(f)
            else:
                graph = self._process_url(url, label)
                with open(cache_path, "wb") as f:
                    pickle.dump(graph, f)

            if graph is not None:
                self._graphs.append((graph, label))

        print(f"[PhishingGraphDataset] {len(self._graphs)} graphs ready.")

    def _process_url(self, url: str, label: int):
        """Collect features + build graph for one URL."""
        try:
            extracted = tldextract.extract(url)
            domain    = f"{extracted.domain}.{extracted.suffix}"

            # Collect
            url_feat   = self._url_coll.collect(url)
            dns_feat   = self._dns_coll.collect(domain)
            tls_feat   = self._tls_coll.collect(domain)
            whois_feat = self._whois_coll.collect(domain)
            html_feat  = self._html_coll.collect(url)
            threat_feat = self._ti_coll.collect_url(url)

            # Assemble
            wd = PhishingWebsiteData(
                url             = url,
                label           = label,
                url_features    = self._url_coll.to_feature_vector(url_feat),
                dns_features    = self._dns_coll.to_feature_vector(dns_feat),
                tls_features    = self._tls_coll.to_feature_vector(tls_feat),
                whois_features  = self._whois_coll.to_feature_vector(whois_feat),
                html_features   = self._html_coll.to_feature_vector(html_feat),
                network_features = [0.0] * 22,   # placeholder
                threat_features = self._ti_coll.to_feature_vector(threat_feat),
                ip_addresses    = dns_feat.a_records,
                redirect_chain  = getattr(html_feat, "redirect_chain", []),
                js_count        = getattr(html_feat, "num_scripts", 1),
                domain          = domain,
                raw_html        = getattr(html_feat, "html_content", "")[:5000],
                raw_js          = getattr(html_feat, "js_snippet", ""),
                timestamp       = time.time(),
            )
            return self._graph_builder.build(wd)

        except Exception as e:
            return None

    @staticmethod
    def _cache_key(url: str, label: int) -> str:
        import hashlib
        h = hashlib.md5(f"{url}_{label}".encode()).hexdigest()[:16]
        return h

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._graphs)

    def __getitem__(self, idx: int):
        graph, label = self._graphs[idx]
        return graph, torch.tensor(label, dtype=torch.long)

    # ------------------------------------------------------------------
    @classmethod
    def from_csv(
        cls,
        csv_path: str,
        url_col:   str = "url",
        label_col: str = "label",
        **kwargs,
    ) -> "PhishingGraphDataset":
        """
        Load URLs from a CSV file.
        Label column: 0=Benign, 1=Suspicious, 2=Phishing (or 'phishing'/'benign' strings)
        """
        import pandas as pd
        df = pd.read_csv(csv_path)
        phishing_urls   = []
        benign_urls     = []
        suspicious_urls = []

        for _, row in df.iterrows():
            url   = str(row[url_col])
            label = row[label_col]
            if isinstance(label, str):
                label = label.lower().strip()
                if label in ("phishing", "2", "malicious"):
                    phishing_urls.append(url)
                elif label in ("suspicious", "1"):
                    suspicious_urls.append(url)
                else:
                    benign_urls.append(url)
            else:
                l = int(label)
                if l == 2:   phishing_urls.append(url)
                elif l == 1: suspicious_urls.append(url)
                else:        benign_urls.append(url)

        return cls(
            phishing_urls   = phishing_urls,
            benign_urls     = benign_urls,
            suspicious_urls = suspicious_urls,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Collate function for DataLoader
# ---------------------------------------------------------------------------
def phishing_collate(batch):
    """
    Custom collate for HeteroData + label pairs.
    Returns (Batch of HeteroData, Tensor of labels).
    """
    try:
        from torch_geometric.data import Batch
        graphs = [item[0] for item in batch]
        labels = torch.stack([item[1] for item in batch])
        return Batch.from_data_list(graphs), labels
    except Exception:
        # Fallback: return list
        graphs = [item[0] for item in batch]
        labels = torch.stack([item[1] for item in batch])
        return graphs, labels
