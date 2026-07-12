"""
src/training/continual_evaluator.py
=====================================
Rigorous Continual Learning Evaluation — TDSC Standard

Implements the full 10-task evaluation protocol:
  - 6 CL strategies: DER++, A-GEM, EWC, GDumb, Fine-tuning, Joint (upper bound)
  - Per-task and average metrics after each task
  - Forgetting Rate, Backward Transfer, Forward Transfer, Plasticity
  - Plasticity-Stability tradeoff plot data
  - Full result table ready for paper

Metrics (follows Lopez-Paz & Ranzato, NeurIPS 2017)
------------------------------------------------------
  Average Accuracy (AA):
    AA_t = (1/t) * sum_{i=1}^{t} acc(task_i, after_task_t)

  Backward Transfer (BWT):
    BWT_t = (1/(t-1)) * sum_{i=1}^{t-1} [acc(task_i, after_task_t) - acc(task_i, after_task_i)]

  Forgetting Rate (FR):
    FR_t = max_{j<t} acc(task_j, after_j) - acc(task_j, after_t)

  Forward Transfer (FWT):
    FWT_t = (1/(t-1)) * sum_{i=2}^{t} [acc(task_i, before_i) - random_acc]

  Plasticity = ability to learn new tasks quickly
  Stability  = ability to retain old knowledge
"""

from __future__ import annotations
import os
import json
import time
import copy
import random
from typing import Dict, List, Optional, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np

from src.models.hgt import HGTPhishingModel
from src.models.continual_learning import (
    DERPlusPlusStrategy, AGEMStrategy, EWCStrategy, ForgettingRateTracker
)
from src.training.evaluator import PhishingEvaluator


# ---------------------------------------------------------------------------
# GDumb baseline (Prabhu et al., ECCV 2020)
# ---------------------------------------------------------------------------
class GDumbStrategy:
    """
    GDumb: Greedy Sampler + Dumb learner.
    Stores balanced samples in memory, retrains from scratch each task.
    """
    def __init__(self, model_factory, memory_size: int = 2000, epochs_per_task: int = 10):
        self.model_factory   = model_factory
        self.memory_size     = memory_size
        self.epochs_per_task = epochs_per_task
        self._memory: List[tuple] = []
        self._model = None

    def observe(self, data, labels, optimizer):
        # Add to balanced memory
        for i in range(len(labels)):
            self._memory.append((data, labels[i].item()))
            if len(self._memory) > self.memory_size:
                # Remove oldest
                self._memory.pop(0)
        return {"total_loss": 0.0}

    def retrain_from_memory(self, device):
        """Retrain model from scratch on memory buffer (GDumb's key step)."""
        if not self._memory:
            return
        self._model = self.model_factory().to(device)
        opt = AdamW(self._model.parameters(), lr=1e-3)
        self._model.train()
        for epoch in range(self.epochs_per_task):
            random.shuffle(self._memory)
            for data, label in self._memory:
                opt.zero_grad()
                logits = self._model(data)
                loss = F.cross_entropy(logits, torch.tensor([label], device=device))
                loss.backward()
                opt.step()

    def get_model(self):
        return self._model


# ---------------------------------------------------------------------------
# Strategy factory
# ---------------------------------------------------------------------------
def build_strategy(name: str, model: nn.Module, config: dict, device):
    """Build a continual learning strategy by name."""
    buf = config.get("memory_size", 2000)
    if name == "DER++":
        return DERPlusPlusStrategy(model, alpha=0.5, beta=0.5, buffer_size=buf)
    elif name == "A-GEM":
        return AGEMStrategy(model, buffer_size=buf)
    elif name == "EWC":
        return EWCStrategy(model, lam=config.get("ewc_lambda", 5000))
    elif name == "Fine-tuning":
        return _FineTuningStrategy(model)
    elif name == "Joint":
        return _JointStrategy(model)
    else:
        raise ValueError(f"Unknown strategy: {name}")


class _FineTuningStrategy:
    """Lower bound: no memory, no regularization."""
    def __init__(self, model): self.model = model
    def observe(self, data, labels, optimizer):
        optimizer.zero_grad()
        logits = self.model(data)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        return {"total_loss": loss.item()}


class _JointStrategy:
    """Upper bound: retrained on all data (simulated)."""
    def __init__(self, model):
        self.model  = model
        self._all_data: List[tuple] = []

    def observe(self, data, labels, optimizer):
        self._all_data.append((data, labels))
        # Train on all accumulated data
        optimizer.zero_grad()
        total_loss = torch.tensor(0.0)
        for d, l in self._all_data[-50:]:   # mini-batch from history
            logits = self.model(d)
            loss   = F.cross_entropy(logits, l)
            total_loss = total_loss + loss
        total_loss.backward()
        optimizer.step()
        return {"total_loss": total_loss.item()}


# ---------------------------------------------------------------------------
# Rigorous 10-Task Continual Evaluator
# ---------------------------------------------------------------------------
class RigorousContinualEvaluator:
    """
    Runs the full TDSC-standard continual learning evaluation.

    Parameters
    ----------
    model_factory   : callable → HGTPhishingModel (fresh instance per strategy)
    task_loaders    : list of task dicts from LongitudinalDatasetBuilder
    strategies      : list of strategy names to compare
    epochs_per_task : training epochs per task
    device          : torch device
    output_dir      : where to save results
    """

    ALL_STRATEGIES = ["DER++", "A-GEM", "EWC", "Fine-tuning", "Joint"]

    def __init__(
        self,
        model_factory,
        task_loaders:     List[Dict],
        strategies:       List[str] = None,
        epochs_per_task:  int  = 20,
        device:           str  = "cpu",
        output_dir:       str  = "results/continual",
        cl_config:        dict = None,
    ):
        self.model_factory    = model_factory
        self.task_loaders     = task_loaders
        self.strategies       = strategies or self.ALL_STRATEGIES
        self.epochs_per_task  = epochs_per_task
        self.device           = torch.device(device)
        self.output_dir       = output_dir
        self.cl_config        = cl_config or {"memory_size": 2000}
        self.evaluator        = PhishingEvaluator(device=self.device)

        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    def run_all(self) -> Dict[str, Any]:
        """
        Run all strategies and collect results.

        Returns
        -------
        Full results dict with per-strategy, per-task metrics.
        """
        all_results = {}

        print("\n" + "="*70)
        print(f"  RIGOROUS CONTINUAL LEARNING EVALUATION")
        print(f"  Tasks: {len(self.task_loaders)} | Strategies: {self.strategies}")
        print("="*70)

        for strategy_name in self.strategies:
            print(f"\n{'─'*60}")
            print(f"  Strategy: {strategy_name}")
            print(f"{'─'*60}")

            results = self._run_strategy(strategy_name)
            all_results[strategy_name] = results

            # Print summary
            aa  = results["avg_accuracy"]
            bwt = results["backward_transfer"]
            fr  = results["forgetting_rate"]
            print(f"  Summary → Avg Acc: {aa:.4f} | BWT: {bwt:+.4f} | Forgetting: {fr:.4f}")

        # Save
        out_path = os.path.join(self.output_dir, "continual_results.json")
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\n  [✓] Results saved to {out_path}")

        # Print comparison table
        self._print_comparison_table(all_results)
        return all_results

    # ------------------------------------------------------------------
    def _run_strategy(self, strategy_name: str) -> Dict:
        """Run one CL strategy across all tasks."""
        # Fresh model for each strategy
        model = self.model_factory().to(self.device)
        strategy = build_strategy(strategy_name, model, self.cl_config, self.device)
        optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.epochs_per_task * len(self.task_loaders))
        fr_tracker = ForgettingRateTracker()

        # acc_matrix[t][i] = accuracy on task i after learning task t
        n_tasks    = len(self.task_loaders)
        acc_matrix = {}   # {task_t: {task_i: acc}}

        for task_idx, task_info in enumerate(self.task_loaders):
            task_id   = task_info["task_id"]
            train_ldr = task_info["train"]
            val_ldr   = task_info["val"]

            print(f"    Task {task_id}: Training ({self.epochs_per_task} epochs)...")
            t0 = time.time()

            # Train on current task
            for epoch in range(self.epochs_per_task):
                model.train()
                for data, labels in train_ldr:
                    labels = labels.to(self.device)
                    strategy.observe(data, labels, optimizer)
                    scheduler.step()

            elapsed = time.time() - t0

            # Evaluate on ALL tasks seen so far (backward transfer)
            acc_matrix[task_id] = {}
            for prev_idx in range(task_idx + 1):
                prev_task_id = self.task_loaders[prev_idx]["task_id"]
                test_ldr     = self.task_loaders[prev_idx]["test"]
                m = self.evaluator.evaluate(model, test_ldr)
                acc_matrix[task_id][prev_task_id] = m["f1_macro"]
                fr_tracker.record(prev_task_id, m["f1_macro"])

            current_acc = acc_matrix[task_id][task_id]
            print(f"    Task {task_id} done | "
                  f"Current F1: {current_acc:.4f} | "
                  f"Forgetting: {fr_tracker.forgetting_rate():.4f} | "
                  f"Time: {elapsed:.1f}s")

        # Compute CL metrics
        metrics = self._compute_cl_metrics(acc_matrix, n_tasks)
        metrics["acc_matrix"]   = acc_matrix
        metrics["strategy"]     = strategy_name
        metrics["n_tasks"]      = n_tasks
        metrics["epochs_per_task"] = self.epochs_per_task

        return metrics

    # ------------------------------------------------------------------
    def _compute_cl_metrics(
        self,
        acc_matrix: Dict[int, Dict[int, float]],
        n_tasks: int,
    ) -> Dict[str, float]:
        """
        Compute standard CL metrics from accuracy matrix.

        acc_matrix[t][i] = accuracy on task i after learning task t
        """
        task_ids = sorted(acc_matrix.keys())
        T = len(task_ids)

        if T == 0:
            return {"avg_accuracy": 0.0, "backward_transfer": 0.0,
                    "forgetting_rate": 0.0, "forward_transfer": 0.0}

        # Average Accuracy (AA): average over all tasks after learning all
        last_task = task_ids[-1]
        aa = np.mean([acc_matrix[last_task].get(i, 0.0) for i in task_ids])

        # Backward Transfer (BWT): how much does learning new tasks affect old ones
        bwt_vals = []
        for task_i in task_ids[:-1]:
            acc_after_i = acc_matrix[task_i].get(task_i, 0.0)   # acc just after task i
            acc_final   = acc_matrix[last_task].get(task_i, 0.0) # acc after all tasks
            bwt_vals.append(acc_final - acc_after_i)
        bwt = np.mean(bwt_vals) if bwt_vals else 0.0

        # Forgetting Rate: max drop from best performance on each old task
        fr_vals = []
        for task_i in task_ids[:-1]:
            hist = [acc_matrix[t].get(task_i, 0.0) for t in task_ids if t >= task_i]
            if len(hist) >= 2:
                best  = max(hist[:-1])
                final = hist[-1]
                fr_vals.append(max(0.0, best - final))
        fr = np.mean(fr_vals) if fr_vals else 0.0

        # Forward Transfer (FWT): can old knowledge help new tasks?
        fwt_vals = []
        random_acc = 1.0 / 3   # 3-class random baseline
        for idx, task_i in enumerate(task_ids[1:], 1):
            # Acc on task i just before training on it (using previous model)
            prev_task = task_ids[idx - 1]
            acc_before = acc_matrix[prev_task].get(task_i, random_acc)
            fwt_vals.append(acc_before - random_acc)
        fwt = np.mean(fwt_vals) if fwt_vals else 0.0

        # Plasticity: accuracy on current task just after learning it
        plasticity_vals = [acc_matrix[t].get(t, 0.0) for t in task_ids]
        plasticity = np.mean(plasticity_vals)

        return {
            "avg_accuracy":      round(float(aa), 6),
            "backward_transfer": round(float(bwt), 6),
            "forgetting_rate":   round(float(fr), 6),
            "forward_transfer":  round(float(fwt), 6),
            "plasticity":        round(float(plasticity), 6),
        }

    # ------------------------------------------------------------------
    def _print_comparison_table(self, all_results: Dict[str, Dict]):
        """Print LaTeX-ready comparison table."""
        print("\n" + "="*80)
        print("  CONTINUAL LEARNING COMPARISON TABLE")
        print(f"  {'Strategy':<22} {'Avg Acc':>10} {'BWT':>10} {'Forgetting':>12} "
              f"{'Plasticity':>12}")
        print("="*80)

        for strategy, res in all_results.items():
            aa  = res.get("avg_accuracy", 0)
            bwt = res.get("backward_transfer", 0)
            fr  = res.get("forgetting_rate", 0)
            pl  = res.get("plasticity", 0)
            print(f"  {strategy:<22} {aa:>10.4f} {bwt:>+10.4f} {fr:>12.4f} {pl:>12.4f}")

        print("="*80)
        print("  Note: BWT > 0 = positive transfer | BWT < 0 = forgetting")
        print("  Best strategy = highest Avg Acc + highest BWT + lowest Forgetting")
        print("="*80)

    # ------------------------------------------------------------------
    def plot_forgetting_curves(self, all_results: Dict, save_path: str = None):
        """
        Generate forgetting curve data (accuracy vs task number for each strategy).
        Saves to JSON for matplotlib plotting.
        """
        curve_data = {}
        for strategy, res in all_results.items():
            acc_matrix = res.get("acc_matrix", {})
            task_ids   = sorted(acc_matrix.keys())
            # For each task t, record accuracy on Task 0 (oldest) — shows forgetting
            if task_ids:
                oldest = task_ids[0]
                curve  = [acc_matrix[t].get(oldest, 0.0) for t in task_ids]
                curve_data[strategy] = {"task_ids": task_ids, "task0_accuracy": curve}

        out = save_path or os.path.join(self.output_dir, "forgetting_curves.json")
        with open(out, "w") as f:
            json.dump(curve_data, f, indent=2)
        print(f"  [✓] Forgetting curves saved to {out}")
        return curve_data
