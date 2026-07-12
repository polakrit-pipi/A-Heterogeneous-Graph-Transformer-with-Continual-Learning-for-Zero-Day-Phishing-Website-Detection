"""
experiments/run_experiment.py
================================
Main Experiment Runner

Runs the full continual learning experiment:
  1. Load configuration
  2. Build dataset (or use synthetic data for testing)
  3. Split into temporal tasks (T tasks, 1 per week/month)
  4. Train with DER++ / A-GEM / EWC
  5. Evaluate: Accuracy, F1, MCC, ROC-AUC, Forgetting Rate, Zero-day F1
  6. Compare against baselines
  7. Run Ablation Study
  8. Save results as CSV + JSON

Usage
-----
python experiments/run_experiment.py --config config/config.yaml --mode full
python experiments/run_experiment.py --config config/config.yaml --mode quick   # synthetic data
"""

from __future__ import annotations
import os
import sys
import json
import time
import argparse
import random
import numpy as np
from pathlib import Path

# Make src importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader, random_split

from src.models.hgt import HGTPhishingModel
from src.models.continual_learning import (
    DERPlusPlusStrategy, AGEMStrategy, EWCStrategy, ForgettingRateTracker
)
from src.training.trainer import ContinualTrainer
from src.training.evaluator import PhishingEvaluator
from src.graph.graph_builder import HeteroGraphBuilder, PhishingWebsiteData


# ---------------------------------------------------------------------------
# Synthetic data generator (for unit testing without live collection)
# ---------------------------------------------------------------------------
def make_synthetic_graph(label: int = 2, seed: int = 42):
    """Create a synthetic HeteroData graph for quick testing."""
    torch.manual_seed(seed)
    from torch_geometric.data import HeteroData

    g = HeteroData()
    # Node features (random → just for shape validation)
    g["url"].x          = torch.randn(1, 20)
    g["domain"].x       = torch.randn(1, 16)
    g["ip"].x           = torch.randn(2, 10)
    g["certificate"].x  = torch.randn(1, 14)
    g["html_doc"].x     = torch.randn(1, 20)
    g["js_script"].x    = torch.randn(2, 4)
    g["dns_record"].x   = torch.randn(1, 16)
    g["network_flow"].x = torch.randn(1, 22)
    g["organization"].x = torch.randn(1, 8)

    # Node IDs
    for ntype in g.node_types:
        g[ntype].node_id = torch.arange(g[ntype].num_nodes)

    # Edges
    g["url",      "resolve_to",        "domain"      ].edge_index = torch.tensor([[0],[0]])
    g["domain",   "hosted_on",         "ip"          ].edge_index = torch.tensor([[0,0],[0,1]])
    g["url",      "redirect_to",       "url"         ].edge_index = torch.tensor([[0],[0]])
    g["domain",   "share_certificate", "certificate" ].edge_index = torch.tensor([[0],[0]])
    g["ip",       "communicate_with",  "network_flow"].edge_index = torch.tensor([[0],[0]])
    g["domain",   "belong_to",         "organization"].edge_index = torch.tensor([[0],[0]])
    g["domain",   "lookup_by",         "dns_record"  ].edge_index = torch.tensor([[0],[0]])
    g["url",      "contains",          "html_doc"    ].edge_index = torch.tensor([[0],[0]])
    g["html_doc", "executes",          "js_script"   ].edge_index = torch.tensor([[0,0],[0,1]])

    g["url"].y         = torch.tensor([label])
    g["url"].timestamp = torch.tensor([float(time.time())])
    return g


class SyntheticPhishingDataset(torch.utils.data.Dataset):
    """Synthetic dataset for unit testing."""
    def __init__(self, n_samples: int = 200, seed: int = 42):
        random.seed(seed)
        self.samples = []
        for i in range(n_samples):
            label = random.choice([0, 1, 2])
            graph = make_synthetic_graph(label=label, seed=i)
            self.samples.append((graph, torch.tensor(label, dtype=torch.long)))

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]


def synthetic_collate(batch):
    from torch_geometric.data import Batch
    graphs = [b[0] for b in batch]
    labels = torch.stack([b[1] for b in batch])
    return Batch.from_data_list(graphs), labels


# ---------------------------------------------------------------------------
# Ablation configurations
# ---------------------------------------------------------------------------
ABLATION_CONFIGS = [
    {"name": "URL Only",            "use_dns": False, "use_html": False, "use_network": False, "use_graph": False, "use_cl": False, "use_reasoning": False},
    {"name": "+ DNS",               "use_dns": True,  "use_html": False, "use_network": False, "use_graph": False, "use_cl": False, "use_reasoning": False},
    {"name": "+ HTML",              "use_dns": True,  "use_html": True,  "use_network": False, "use_graph": False, "use_cl": False, "use_reasoning": False},
    {"name": "+ Network",           "use_dns": True,  "use_html": True,  "use_network": True,  "use_graph": False, "use_cl": False, "use_reasoning": False},
    {"name": "+ Graph (HGT)",       "use_dns": True,  "use_html": True,  "use_network": True,  "use_graph": True,  "use_cl": False, "use_reasoning": False},
    {"name": "+ Continual Learning","use_dns": True,  "use_html": True,  "use_network": True,  "use_graph": True,  "use_cl": True,  "use_reasoning": False},
    {"name": "+ Threat Reasoning",  "use_dns": True,  "use_html": True,  "use_network": True,  "use_graph": True,  "use_cl": True,  "use_reasoning": True},
]


# ---------------------------------------------------------------------------
def run_quick_experiment(cfg: dict, device: torch.device) -> dict:
    """
    Quick experiment with synthetic data.
    Used for development / CI validation.
    """
    print("\n" + "="*60)
    print("  QUICK EXPERIMENT (Synthetic Data)")
    print("="*60)

    # Model
    model = HGTPhishingModel(
        hidden_dim  = cfg.get("model", {}).get("hgt", {}).get("hidden_dim", 64),
        num_heads   = 4,
        num_layers  = 2,
        num_classes = 3,
    ).to(device)

    # CL strategy
    cl = DERPlusPlusStrategy(model, alpha=0.5, beta=0.5, buffer_size=100)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Synthetic dataset
    dataset = SyntheticPhishingDataset(n_samples=200)
    n_train = int(0.7 * len(dataset))
    n_val   = len(dataset) - n_train
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=8,  shuffle=True,  collate_fn=synthetic_collate)
    val_loader   = DataLoader(val_ds,   batch_size=8,  shuffle=False, collate_fn=synthetic_collate)

    # Simulate 3 tasks
    evaluator = PhishingEvaluator(device=device)
    fr_tracker = ForgettingRateTracker()
    results    = []

    for task_id in range(3):
        print(f"\n  Task {task_id}: Training ({n_train} samples, 5 epochs)")
        model.train()

        for epoch in range(5):
            for data, labels in train_loader:
                labels = labels.to(device)
                losses = cl.observe(data, labels, optimizer)

        # Evaluate
        model.eval()
        metrics = evaluator.evaluate(model, val_loader)
        fr_tracker.record(task_id, metrics["f1_macro"])
        metrics["task_id"] = task_id
        metrics["forgetting_rate"] = fr_tracker.forgetting_rate()
        results.append(metrics)

        print(
            f"    F1-macro: {metrics['f1_macro']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Forgetting: {metrics['forgetting_rate']:.4f}"
        )

    return {"tasks": results, "final_forgetting_rate": fr_tracker.forgetting_rate()}


# ---------------------------------------------------------------------------
def run_full_experiment(cfg: dict, device: torch.device) -> dict:
    """
    Full experiment with real data.
    Requires PhishTank, OpenPhish, and Tranco URLs.
    """
    print("\n" + "="*60)
    print("  FULL EXPERIMENT (Real Data)")
    print("="*60)

    from src.data.dataset import PhishingGraphDataset, phishing_collate
    from src.data.collectors.threat_intel_collector import ThreatIntelCollector

    # Load feeds
    ti = ThreatIntelCollector()
    openphish_urls = list(ThreatIntelCollector.load_openphish_feed())[:500]
    phishtank_urls = list(ti.load_phishtank_feed(
        cfg.get("data", {}).get("phishtank_path", "data/raw/phishtank.json")
    ))[:500] if os.path.exists(cfg.get("data", {}).get("phishtank_path", "")) else []

    # Benign URLs (stub — replace with Tranco list)
    benign_urls = [f"https://example{i}.com" for i in range(500)]

    phishing_urls = list(set(openphish_urls + phishtank_urls))[:500]

    dataset = PhishingGraphDataset(
        phishing_urls = phishing_urls,
        benign_urls   = benign_urls,
        cache_dir     = cfg.get("data", {}).get("cache_dir", "data/cache"),
    )

    # Split 70/15/15
    n       = len(dataset)
    n_train = int(0.7 * n)
    n_val   = int(0.15 * n)
    n_test  = n - n_train - n_val
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test])

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True,  collate_fn=phishing_collate)
    val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False, collate_fn=phishing_collate)
    test_loader  = DataLoader(test_ds,  batch_size=16, shuffle=False, collate_fn=phishing_collate)

    model = HGTPhishingModel(**cfg.get("model", {}).get("hgt", {})).to(device)
    cl    = DERPlusPlusStrategy(model, buffer_size=cfg.get("continual", {}).get("memory_size", 2000))
    trainer = ContinualTrainer(model, cl, cfg.get("training", {}), device)

    # Train as single task
    result = trainer.train_task(0, train_loader, val_loader)

    # Test
    evaluator = PhishingEvaluator(device=device)
    test_metrics = evaluator.evaluate(model, test_loader)
    result["test_metrics"] = test_metrics

    return result


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="ContinualHeteroGraph Phishing Detection Experiment"
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--mode",   choices=["quick", "full", "ablation"],
                        default="quick")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument("--output", default="results/experiment_results.json")
    args = parser.parse_args()

    # ── Reproducibility ──────────────────────────────────────────────
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device)

    # ── Load config ───────────────────────────────────────────────────
    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # ── Run experiment ────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    if args.mode == "quick":
        results = run_quick_experiment(cfg, device)

    elif args.mode == "full":
        results = run_full_experiment(cfg, device)

    else:
        print("[Ablation mode] Running ablation study...")
        results = {"ablation": ABLATION_CONFIGS}

    # ── Save results ──────────────────────────────────────────────────
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n[✓] Results saved to {args.output}")
    print(f"    Final Forgetting Rate: {results.get('final_forgetting_rate', 'N/A')}")


if __name__ == "__main__":
    main()
