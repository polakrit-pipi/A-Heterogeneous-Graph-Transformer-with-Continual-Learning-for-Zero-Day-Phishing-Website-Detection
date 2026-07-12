"""
src/utils/complexity.py
=========================
Theoretical and Empirical Complexity Analysis

Analyzes:
  1. Theoretical time complexity of HGT: O(|V| × d² × H × L)
  2. Empirical inference time vs graph size
  3. Memory footprint vs graph size
  4. Scalability: 1K → 10K → 100K nodes
  5. Comparison of #parameters vs baselines

Results are plotted and saved as CSV/JSON for paper figures.
"""

from __future__ import annotations
import os
import time
import math
import json
import tracemalloc
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# Theoretical Complexity Analysis
# ---------------------------------------------------------------------------
def theoretical_complexity(
    n_nodes: int,
    d: int,      # hidden dimension
    h: int,      # number of heads
    L: int,      # number of layers
    n_edge_types: int = 9,
    n_node_types: int = 9,
) -> Dict[str, str]:
    """
    Compute theoretical complexity of HGTPhishingModel.

    HGTConv per layer:
      - Multi-head attention: O(|V| × d²/H × H) = O(|V| × d²)
      - For each edge type: O(|E_t| × d/H)
      - Total per layer: O(|V| × d² + |E| × d/H)

    Overall:
      Time:  O(L × (|V| × d² + |E| × d/H))
      Space: O(L × (|V| × d + |E|))
    """
    # Approximate |E| ≈ 3|V| for typical web graphs
    n_edges = 3 * n_nodes

    ops_per_layer   = n_nodes * d**2 + n_edges * (d // h)
    total_ops       = L * ops_per_layer
    space_per_layer = n_nodes * d + n_edges
    total_space     = L * space_per_layer

    return {
        "time_complexity":  f"O(L × (|V|d² + |E|d/H))",
        "space_complexity": f"O(L × (|V|d + |E|))",
        "total_ops_estimate":    f"{total_ops / 1e6:.1f}M FLOPs",
        "total_space_estimate":  f"{total_space * 4 / 1024**2:.1f} MB",
        "params": {
            "n_nodes":      n_nodes,
            "d":            d,
            "H":            h,
            "L":            L,
            "n_edge_types": n_edge_types,
            "n_node_types": n_node_types,
        }
    }


# ---------------------------------------------------------------------------
# Empirical Complexity Profiler
# ---------------------------------------------------------------------------
class ComplexityProfiler:
    """
    Empirically measures inference time and memory usage.

    Parameters
    ----------
    model   : nn.Module to profile
    device  : torch device
    n_warmup: number of warmup runs before timing
    n_runs  : number of timed runs (averaged)
    """

    def __init__(
        self,
        model,
        device: str = "cpu",
        n_warmup: int = 5,
        n_runs:   int = 20,
    ):
        self.model    = model
        self.device   = torch.device(device)
        self.n_warmup = n_warmup
        self.n_runs   = n_runs

    # ------------------------------------------------------------------
    def profile_inference(self, data) -> Dict[str, float]:
        """
        Measure inference time (ms/sample) and peak memory (MB).

        Parameters
        ----------
        data : HeteroData graph

        Returns dict with timing and memory stats.
        """
        self.model.eval()
        self.model.to(self.device)

        # Warmup
        with torch.no_grad():
            for _ in range(self.n_warmup):
                _ = self.model(data)

        # Time
        times = []
        with torch.no_grad():
            for _ in range(self.n_runs):
                if self.device.type == "cuda":
                    start = torch.cuda.Event(enable_timing=True)
                    end   = torch.cuda.Event(enable_timing=True)
                    start.record()
                    _ = self.model(data)
                    end.record()
                    torch.cuda.synchronize()
                    times.append(start.elapsed_time(end))
                else:
                    t0 = time.perf_counter()
                    _ = self.model(data)
                    t1 = time.perf_counter()
                    times.append((t1 - t0) * 1000)   # ms

        # Memory
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            with torch.no_grad():
                _ = self.model(data)
            peak_mb = torch.cuda.max_memory_allocated(self.device) / (1024**2)
        else:
            tracemalloc.start()
            with torch.no_grad():
                _ = self.model(data)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = peak / (1024**2)

        return {
            "mean_ms":     float(np.mean(times)),
            "std_ms":      float(np.std(times)),
            "min_ms":      float(np.min(times)),
            "max_ms":      float(np.max(times)),
            "peak_memory_mb": float(peak_mb),
        }

    # ------------------------------------------------------------------
    def scalability_test(
        self,
        graph_factory,             # callable(n_nodes) → HeteroData
        node_counts: List[int] = None,
    ) -> List[Dict]:
        """
        Test inference time vs graph size.

        Parameters
        ----------
        graph_factory : function that creates a HeteroData with n nodes
        node_counts   : list of graph sizes to test

        Returns list of profiling results per size.
        """
        node_counts = node_counts or [10, 50, 100, 500, 1000, 5000]
        results     = []

        print("\n  Scalability Test:")
        print(f"  {'#Nodes':>10} {'Time(ms)':>12} {'Mem(MB)':>10}")
        print("  " + "-"*35)

        for n in node_counts:
            try:
                data    = graph_factory(n)
                profile = self.profile_inference(data)
                profile["n_nodes"] = n
                results.append(profile)
                print(
                    f"  {n:>10} {profile['mean_ms']:>12.2f} "
                    f"{profile['peak_memory_mb']:>10.2f}"
                )
            except Exception as e:
                print(f"  {n:>10} ERROR: {e}")

        return results

    # ------------------------------------------------------------------
    @staticmethod
    def count_parameters(model: nn.Module) -> Dict[str, int]:
        """Count total and trainable parameters."""
        total     = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {
            "total_params":     total,
            "trainable_params": trainable,
            "non_trainable":    total - trainable,
            "total_MB":         total * 4 / (1024**2),   # float32
        }

    # ------------------------------------------------------------------
    def compare_model_complexity(
        self,
        models: Dict[str, nn.Module],
        sample_data,
    ) -> Dict[str, Dict]:
        """
        Profile multiple models on the same data for comparison.

        Parameters
        ----------
        models      : {name: model}
        sample_data : sample HeteroData graph

        Returns {name: {params + timing + memory}}
        """
        results = {}
        print("\n  Model Complexity Comparison:")
        print(f"  {'Model':<25} {'Params':>12} {'Time(ms)':>12} {'Mem(MB)':>10}")
        print("  " + "-"*62)

        for name, model in models.items():
            model = model.to(self.device)
            param_info = self.count_parameters(model)
            profile    = self.profile_inference(sample_data)

            results[name] = {**param_info, **profile}
            print(
                f"  {name:<25} "
                f"{param_info['total_params']:>12,} "
                f"{profile['mean_ms']:>12.2f} "
                f"{profile['peak_memory_mb']:>10.2f}"
            )

        return results


# ---------------------------------------------------------------------------
# Synthetic graph factory for scalability test
# ---------------------------------------------------------------------------
def synthetic_graph_factory(n_nodes: int):
    """Create a synthetic HeteroData with approximately n_nodes URL nodes."""
    try:
        from torch_geometric.data import HeteroData
    except ImportError:
        return None

    from src.models.hgt import NODE_RAW_DIMS, EDGE_TYPES

    g = HeteroData()
    # Distribute nodes proportionally
    for ntype, dim in NODE_RAW_DIMS.items():
        k = max(1, n_nodes // len(NODE_RAW_DIMS))
        g[ntype].x = torch.randn(k, dim)
        g[ntype].node_id = torch.arange(k)

    # Minimal edges
    for src, rel, dst in EDGE_TYPES:
        n_src = g[src].num_nodes
        n_dst = g[dst].num_nodes
        g[src, rel, dst].edge_index = torch.zeros((2, 1), dtype=torch.long)

    g["url"].y = torch.zeros(g["url"].num_nodes, dtype=torch.long)
    g["url"].timestamp = torch.zeros(g["url"].num_nodes)
    return g


# ---------------------------------------------------------------------------
# Full complexity analysis runner
# ---------------------------------------------------------------------------
def run_complexity_analysis(
    our_model,
    baseline_models: Dict[str, nn.Module],
    output_dir: str = "results/complexity",
    device:     str = "cpu",
) -> Dict:
    """
    Run full complexity analysis and save results.

    Returns combined results dict.
    """
    os.makedirs(output_dir, exist_ok=True)
    profiler = ComplexityProfiler(our_model, device=device)

    # Theoretical complexity
    from src.models.hgt import HGTPhishingModel
    if hasattr(our_model, "hidden_dim"):
        theo = theoretical_complexity(
            n_nodes = 100,
            d = our_model.hidden_dim,
            h = getattr(our_model, "num_heads_", 8),
            L = len(our_model.convs),
        )
    else:
        theo = theoretical_complexity(100, 256, 8, 3)

    print("\n  Theoretical Complexity:")
    print(f"    Time:  {theo['time_complexity']}")
    print(f"    Space: {theo['space_complexity']}")
    print(f"    Est. FLOPs (100 nodes): {theo['total_ops_estimate']}")

    # Sample graph for timing
    sample_data = synthetic_graph_factory(100)

    # Model comparison
    all_models = {"ContinualHGT (Ours)": our_model}
    all_models.update(baseline_models)
    comparison = profiler.compare_model_complexity(all_models, sample_data)

    # Scalability test (HGT only)
    scale_results = profiler.scalability_test(
        graph_factory = synthetic_graph_factory,
        node_counts   = [10, 50, 100, 200, 500, 1000],
    )

    results = {
        "theoretical":  theo,
        "model_comparison": comparison,
        "scalability":  scale_results,
    }

    out_path = os.path.join(output_dir, "complexity_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  [✓] Complexity results saved to {out_path}")

    return results
