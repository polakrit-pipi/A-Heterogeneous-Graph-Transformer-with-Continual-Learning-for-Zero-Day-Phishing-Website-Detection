"""
src/training/trainer.py
=========================
Continual Learning Trainer

Handles:
  - Task-incremental training loop (one task = one time window of data)
  - Per-task evaluation to track forgetting rate
  - Learning rate scheduling
  - Checkpoint saving
  - WandB / TensorBoard logging (optional)
"""

from __future__ import annotations
import os
import time
import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.models.hgt import HGTPhishingModel
from src.models.continual_learning import (
    DERPlusPlusStrategy, AGEMStrategy, EWCStrategy,
    ForgettingRateTracker,
)
from src.training.evaluator import PhishingEvaluator


class ContinualTrainer:
    """
    Manages the full continual learning training loop.

    Parameters
    ----------
    model       : HGTPhishingModel
    cl_strategy : DERPlusPlusStrategy | AGEMStrategy | EWCStrategy
    config      : dict from config.yaml (training section)
    device      : torch.device
    log_dir     : directory for TensorBoard logs
    use_wandb   : whether to log to Weights & Biases
    """

    def __init__(
        self,
        model: HGTPhishingModel,
        cl_strategy,
        config: dict,
        device: torch.device,
        log_dir: str = "logs",
        use_wandb: bool = False,
    ):
        self.model       = model.to(device)
        self.cl          = cl_strategy
        self.cfg         = config
        self.device      = device
        self.log_dir     = log_dir
        self.use_wandb   = use_wandb

        self.evaluator   = PhishingEvaluator(device=device)
        self.fr_tracker  = ForgettingRateTracker()

        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr           = config.get("learning_rate", 1e-3),
            weight_decay = config.get("weight_decay", 1e-4),
        )

        # Scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max  = config.get("epochs", 100),
            eta_min = 1e-6,
        )

        # State
        self._current_task = 0
        self._global_step  = 0
        self._best_f1      = 0.0
        self._history: List[dict] = []

        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(config.get("checkpoint_dir", "checkpoints"), exist_ok=True)

        # Optional WandB
        if use_wandb:
            try:
                import wandb
                wandb.init(project="phishing-detection", config=config)
                self._wandb = wandb
            except ImportError:
                self.use_wandb = False

    # ------------------------------------------------------------------
    def train_task(
        self,
        task_id: int,
        train_loader,
        val_loader,
        test_loaders: Optional[Dict[int, any]] = None,
    ) -> dict:
        """
        Train on a single task (time window).

        Parameters
        ----------
        task_id      : current task ID
        train_loader : DataLoader for current task's training data
        val_loader   : DataLoader for current task's validation data
        test_loaders : dict of {task_id → DataLoader} for all seen tasks
                       (used to measure forgetting)

        Returns
        -------
        dict with best F1, forgetting rate, training time
        """
        self._current_task = task_id
        epochs  = self.cfg.get("epochs", 100)
        patience = self.cfg.get("patience", 20)
        no_improve = 0
        best_val_f1 = 0.0
        start_time = time.time()

        print(f"\n{'='*60}")
        print(f"  TASK {task_id} — Training started")
        print(f"{'='*60}")

        for epoch in range(1, epochs + 1):
            # ── Training epoch ────────────────────────────────────────
            train_losses = self._train_epoch(train_loader)

            # ── Validation ────────────────────────────────────────────
            if epoch % self.cfg.get("eval_every", 1) == 0:
                val_metrics = self.evaluator.evaluate(self.model, val_loader)
                val_f1 = val_metrics["f1_macro"]

                # Record for forgetting tracker
                self.fr_tracker.record(task_id, val_f1)

                # Evaluate on ALL previous tasks (backward transfer)
                if test_loaders:
                    for tid, loader in test_loaders.items():
                        if tid < task_id:
                            m = self.evaluator.evaluate(self.model, loader)
                            self.fr_tracker.record(tid, m["f1_macro"])

                forgetting = self.fr_tracker.forgetting_rate()

                log = {
                    "task":         task_id,
                    "epoch":        epoch,
                    "train_loss":   train_losses["total_loss"],
                    "val_f1":       val_f1,
                    "val_accuracy": val_metrics["accuracy"],
                    "forgetting":   forgetting,
                }
                self._history.append(log)

                if epoch % self.cfg.get("log_every", 10) == 0:
                    print(
                        f"  Epoch {epoch:>4}/{epochs} | "
                        f"Loss: {train_losses['total_loss']:.4f} | "
                        f"Val F1: {val_f1:.4f} | "
                        f"Forgetting: {forgetting:.4f}"
                    )

                if self.use_wandb:
                    self._wandb.log(log, step=self._global_step)

                # Early stopping
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    no_improve  = 0
                    self._save_checkpoint(task_id, epoch, val_f1)
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        print(f"  Early stopping at epoch {epoch}")
                        break

            self.scheduler.step()
            self._global_step += 1

        elapsed = time.time() - start_time
        print(f"\n  Task {task_id} done. Best Val F1: {best_val_f1:.4f} | Time: {elapsed:.1f}s")

        return {
            "task_id":        task_id,
            "best_val_f1":    best_val_f1,
            "forgetting_rate": self.fr_tracker.forgetting_rate(),
            "training_time_s": elapsed,
        }

    # ------------------------------------------------------------------
    def _train_epoch(self, loader) -> dict:
        """One full training epoch over dataloader."""
        self.model.train()
        total_losses = {}

        for batch_idx, (data, labels) in enumerate(loader):
            labels = labels.to(self.device)
            losses = self.cl.observe(data, labels, self.optimizer)

            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0.0) + v

        # Average over batches
        n = max(batch_idx + 1, 1)
        return {k: v / n for k, v in total_losses.items()}

    # ------------------------------------------------------------------
    def _save_checkpoint(self, task_id: int, epoch: int, val_f1: float):
        ckpt_dir = self.cfg.get("checkpoint_dir", "checkpoints")
        path = os.path.join(ckpt_dir, f"task{task_id}_epoch{epoch}_f1{val_f1:.4f}.pt")
        torch.save({
            "task_id":    task_id,
            "epoch":      epoch,
            "val_f1":     val_f1,
            "model_state": self.model.state_dict(),
            "optim_state": self.optimizer.state_dict(),
        }, path)

    # ------------------------------------------------------------------
    def get_training_history(self) -> List[dict]:
        return self._history
