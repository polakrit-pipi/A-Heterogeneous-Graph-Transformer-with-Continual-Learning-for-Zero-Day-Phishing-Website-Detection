"""
src/training/evaluator.py
===========================
Comprehensive Evaluation Module

Metrics computed:
  - Accuracy
  - Precision / Recall / F1 (macro & weighted)
  - ROC-AUC (one-vs-rest)
  - MCC (Matthews Correlation Coefficient)
  - Inference time (ms/sample)
  - Peak memory usage (MB)
  - Forgetting Rate (tracked externally via ForgettingRateTracker)
  - Zero-day F1 (evaluated on held-out temporal test set)
"""

from __future__ import annotations
import time
import tracemalloc
from typing import Dict, Optional, List
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)


LABEL_NAMES = ["Benign", "Suspicious", "Phishing"]


class PhishingEvaluator:
    """
    Evaluates an HGTPhishingModel on a DataLoader.

    Usage
    -----
    evaluator = PhishingEvaluator(device=device)
    metrics   = evaluator.evaluate(model, test_loader)
    print(metrics)
    """

    def __init__(self, device: torch.device = torch.device("cpu")):
        self.device = device

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(
        self,
        model: torch.nn.Module,
        loader,
        return_preds: bool = False,
    ) -> Dict[str, float]:
        """
        Run full evaluation.

        Parameters
        ----------
        model        : HGTPhishingModel (or any nn.Module with forward(data) → logits)
        loader       : DataLoader yielding (HeteroData, labels)
        return_preds : if True, also return y_true, y_pred in output dict

        Returns
        -------
        dict with all metrics
        """
        model.eval()
        model.to(self.device)

        all_preds  = []
        all_labels = []
        all_probs  = []
        total_time = 0.0
        n_samples  = 0

        for data, labels in loader:
            labels = labels.to(self.device)
            t0 = time.perf_counter()
            logits = model(data)
            t1 = time.perf_counter()

            total_time += (t1 - t0)
            n_samples  += len(labels)

            probs = F.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())

        if not all_labels:
            return {}

        y_true = torch.cat(all_labels).numpy()
        y_pred = torch.cat(all_preds).numpy()
        y_prob = torch.cat(all_probs).numpy()   # [N, 3]

        # ── Metrics ───────────────────────────────────────────────────
        acc = accuracy_score(y_true, y_pred)

        prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )

        # Per-class F1
        _, _, f1_per_class, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0,
            labels=[0, 1, 2]
        )

        # ROC-AUC (one-vs-rest, requires ≥2 classes)
        try:
            roc_auc = roc_auc_score(
                y_true, y_prob,
                multi_class="ovr", average="macro",
                labels=[0, 1, 2],
            )
        except ValueError:
            roc_auc = float("nan")

        # MCC
        mcc = matthews_corrcoef(y_true, y_pred)

        # Inference speed
        inference_ms = (total_time / max(n_samples, 1)) * 1000   # ms per sample

        metrics = {
            "accuracy":         round(float(acc), 6),
            "precision_macro":  round(float(prec_macro), 6),
            "recall_macro":     round(float(rec_macro), 6),
            "f1_macro":         round(float(f1_macro), 6),
            "precision_weighted": round(float(prec_w), 6),
            "recall_weighted":  round(float(rec_w), 6),
            "f1_weighted":      round(float(f1_w), 6),
            "roc_auc":          round(float(roc_auc), 6),
            "mcc":              round(float(mcc), 6),
            "f1_benign":        round(float(f1_per_class[0]), 6) if len(f1_per_class) > 0 else 0,
            "f1_suspicious":    round(float(f1_per_class[1]), 6) if len(f1_per_class) > 1 else 0,
            "f1_phishing":      round(float(f1_per_class[2]), 6) if len(f1_per_class) > 2 else 0,
            "inference_ms_per_sample": round(float(inference_ms), 4),
            "n_samples":        n_samples,
        }

        if return_preds:
            metrics["y_true"] = y_true.tolist()
            metrics["y_pred"] = y_pred.tolist()
            metrics["y_prob"] = y_prob.tolist()

        return metrics

    # ------------------------------------------------------------------
    def evaluate_zero_day(
        self,
        model: torch.nn.Module,
        temporal_test_loader,
        train_end_timestamp: float,
    ) -> Dict[str, float]:
        """
        Zero-day evaluation: only evaluate on samples collected AFTER training cutoff.
        This simulates detection of novel phishing campaigns.
        """
        model.eval()
        zero_day_preds  = []
        zero_day_labels = []

        with torch.no_grad():
            for data, labels in temporal_test_loader:
                # Filter: only use samples after training cutoff
                timestamps = data["url"].timestamp.squeeze()
                mask = timestamps > train_end_timestamp
                if mask.sum() == 0:
                    continue

                logits = model(data)
                preds  = logits.argmax(dim=-1)

                zero_day_preds.append(preds[mask].cpu())
                zero_day_labels.append(labels[mask].cpu())

        if not zero_day_preds:
            return {"zero_day_f1": 0.0, "zero_day_n_samples": 0}

        y_true = torch.cat(zero_day_labels).numpy()
        y_pred = torch.cat(zero_day_preds).numpy()

        _, _, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        acc = accuracy_score(y_true, y_pred)

        return {
            "zero_day_f1":      round(float(f1), 6),
            "zero_day_accuracy": round(float(acc), 6),
            "zero_day_n_samples": len(y_true),
        }

    # ------------------------------------------------------------------
    def measure_memory(self, model: torch.nn.Module, sample_data) -> float:
        """Measure peak GPU memory (MB) during a single forward pass."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            model(sample_data)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            tracemalloc.start()
            model(sample_data)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = peak / (1024 ** 2)

        return round(peak_mb, 2)

    # ------------------------------------------------------------------
    def print_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ):
        print(classification_report(
            y_true, y_pred,
            target_names=LABEL_NAMES,
            digits=4,
        ))

    def print_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ):
        cm = confusion_matrix(y_true, y_pred)
        print("\nConfusion Matrix (rows=true, cols=pred):")
        header = f"{'':>15}" + "".join(f"{n:>12}" for n in LABEL_NAMES)
        print(header)
        for i, row in enumerate(cm):
            print(f"{LABEL_NAMES[i]:>15}" + "".join(f"{v:>12}" for v in row))
