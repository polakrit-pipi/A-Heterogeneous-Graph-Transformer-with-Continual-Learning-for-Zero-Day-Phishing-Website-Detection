"""
src/models/continual_learning.py
==================================
Continual Learning Module

Implements three complementary strategies:

1. DER++ (Dark Experience Replay ++)
   - Store (x, logits, y) triples in a reservoir buffer
   - Replay old samples + distill from old logits
   - Reference: Buzzega et al., NeurIPS 2020

2. A-GEM (Averaged Gradient Episodic Memory)
   - Project gradients so they don't increase loss on old tasks
   - Reference: Chaudhry et al., ICLR 2019

3. EWC (Elastic Weight Consolidation)
   - Penalise changes to parameters important for old tasks
   - Reference: Kirkpatrick et al., PNAS 2017

The module wraps any nn.Module (our HGTPhishingModel) and handles:
  - Memory buffer management (reservoir sampling)
  - Loss augmentation (replay + distillation)
  - Gradient projection (A-GEM)
  - Fisher information estimation (EWC)
  - Per-task performance tracking (for Forgetting Rate metric)
"""

from __future__ import annotations
import copy
import random
import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# Reservoir Memory Buffer
# ===========================================================================
class ReservoirBuffer:
    """
    Fixed-size reservoir buffer (Algorithm R, Vitter 1985).
    Stores (graph_data, logits, label) tuples.

    Parameters
    ----------
    capacity : maximum number of samples to store
    """

    def __init__(self, capacity: int = 2000):
        self.capacity = capacity
        self._buffer: List[dict] = []
        self._total_seen: int = 0

    # ------------------------------------------------------------------
    def add(self, sample: dict):
        """
        Add a sample dict: {"data": HeteroData, "logits": Tensor, "y": int}
        Uses reservoir sampling to decide whether to store.
        """
        self._total_seen += 1
        if len(self._buffer) < self.capacity:
            self._buffer.append(sample)
        else:
            # Reservoir sampling: replace with prob capacity / total_seen
            idx = random.randint(0, self._total_seen - 1)
            if idx < self.capacity:
                self._buffer[idx] = sample

    def add_batch(self, samples: List[dict]):
        for s in samples:
            self.add(s)

    def sample(self, n: int) -> List[dict]:
        """Sample n items (with replacement if n > buffer size)."""
        if len(self._buffer) == 0:
            return []
        n = min(n, len(self._buffer))
        return random.sample(self._buffer, n)

    def __len__(self) -> int:
        return len(self._buffer)

    def is_empty(self) -> bool:
        return len(self._buffer) == 0


# ===========================================================================
# DER++ Continual Learning
# ===========================================================================
class DERPlusPlusStrategy:
    """
    DER++ strategy wrapper.

    After each forward pass on new data, we:
    1. Compute cross-entropy loss on new data  (L_task)
    2. Sample from memory buffer
    3. Compute MSE loss between current logits and stored logits (L_distill)
    4. Compute cross-entropy loss on stored labels (L_replay)
    5. Total loss = L_task + alpha * L_distill + beta * L_replay

    Parameters
    ----------
    model      : the HGT model
    alpha      : weight for distillation loss
    beta       : weight for replay CE loss
    buffer_size: replay buffer capacity
    """

    def __init__(
        self,
        model: nn.Module,
        alpha: float = 0.5,
        beta:  float = 0.5,
        buffer_size: int = 2000,
    ):
        self.model = model
        self.alpha = alpha
        self.beta  = beta
        self.buffer = ReservoirBuffer(buffer_size)

    # ------------------------------------------------------------------
    def observe(
        self,
        data,                               # HeteroData batch
        labels: torch.Tensor,               # [N]
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """
        One training step with DER++ loss.

        Returns dict with individual loss terms.
        """
        optimizer.zero_grad()
        device = labels.device

        # ── Forward on new data ───────────────────────────────────────
        logits_new = self.model(data)           # [N, C]
        loss_task  = F.cross_entropy(logits_new, labels)

        loss_distill = torch.tensor(0.0, device=device)
        loss_replay  = torch.tensor(0.0, device=device)

        # ── Replay from buffer ────────────────────────────────────────
        if not self.buffer.is_empty():
            mem_samples = self.buffer.sample(min(len(self.buffer), 32))

            for sample in mem_samples:
                mem_data   = sample["data"]
                mem_logits = sample["logits"].to(device)
                mem_y      = sample["y"].to(device)

                cur_logits = self.model(mem_data)

                # Distillation: current should match old logits
                loss_distill = loss_distill + F.mse_loss(cur_logits, mem_logits)

                # CE on stored labels
                loss_replay  = loss_replay  + F.cross_entropy(cur_logits, mem_y)

            n_mem = len(mem_samples)
            loss_distill = loss_distill / n_mem
            loss_replay  = loss_replay  / n_mem

        total_loss = loss_task + self.alpha * loss_distill + self.beta * loss_replay
        total_loss.backward()
        optimizer.step()

        # ── Store current samples in buffer ───────────────────────────
        with torch.no_grad():
            logits_stored = self.model(data).detach().cpu()

        for i in range(len(labels)):
            self.buffer.add({
                "data":   data,
                "logits": logits_stored[i].unsqueeze(0),
                "y":      labels[i].cpu().unsqueeze(0),
            })

        return {
            "loss_task":     loss_task.item(),
            "loss_distill":  loss_distill.item(),
            "loss_replay":   loss_replay.item(),
            "total_loss":    total_loss.item(),
        }


# ===========================================================================
# A-GEM Continual Learning
# ===========================================================================
class AGEMStrategy:
    """
    A-GEM: projects the gradient of current task so it doesn't
    increase the average loss on memory tasks.

    Parameters
    ----------
    model       : the HGT model
    buffer_size : memory buffer capacity
    """

    def __init__(self, model: nn.Module, buffer_size: int = 2000):
        self.model  = model
        self.buffer = ReservoirBuffer(buffer_size)

    # ------------------------------------------------------------------
    def observe(
        self,
        data,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        optimizer.zero_grad()
        device = labels.device

        # ── Gradient on current task ──────────────────────────────────
        logits = self.model(data)
        loss   = F.cross_entropy(logits, labels)
        loss.backward()
        grad_new = self._get_grad_vector()

        # ── Reference gradient from memory ────────────────────────────
        if not self.buffer.is_empty():
            mem_samples = self.buffer.sample(min(len(self.buffer), 64))
            optimizer.zero_grad()
            mem_loss = torch.tensor(0.0, device=device)
            for sample in mem_samples:
                mem_data = sample["data"]
                mem_y    = sample["y"].to(device)
                mem_logits = self.model(mem_data)
                mem_loss = mem_loss + F.cross_entropy(mem_logits, mem_y)
            mem_loss = mem_loss / len(mem_samples)
            mem_loss.backward()
            grad_ref = self._get_grad_vector()

            # Project gradient: if g_new ⋅ g_ref < 0, project g_new
            dot = (grad_new * grad_ref).sum()
            if dot < 0:
                grad_new = grad_new - (dot / (grad_ref.norm() ** 2 + 1e-8)) * grad_ref

            self._set_grad_vector(grad_new)

        optimizer.step()

        # ── Store in buffer ───────────────────────────────────────────
        with torch.no_grad():
            logits_stored = self.model(data).detach().cpu()
        for i in range(len(labels)):
            self.buffer.add({
                "data":   data,
                "logits": logits_stored[i].unsqueeze(0),
                "y":      labels[i].cpu().unsqueeze(0),
            })

        return {"total_loss": loss.item()}

    # ------------------------------------------------------------------
    def _get_grad_vector(self) -> torch.Tensor:
        grads = []
        for p in self.model.parameters():
            if p.grad is not None:
                grads.append(p.grad.detach().flatten())
        return torch.cat(grads) if grads else torch.tensor([])

    def _set_grad_vector(self, grad_vec: torch.Tensor):
        offset = 0
        for p in self.model.parameters():
            if p.grad is not None:
                n = p.grad.numel()
                p.grad.data.copy_(grad_vec[offset: offset + n].view(p.grad.shape))
                offset += n


# ===========================================================================
# EWC Continual Learning
# ===========================================================================
class EWCStrategy:
    """
    Elastic Weight Consolidation (EWC).

    After finishing task t, computes Fisher Information Matrix diagonal
    and adds penalty for drifting away from important weights.

    Parameters
    ----------
    model  : the HGT model
    lam    : EWC regularisation strength
    """

    def __init__(self, model: nn.Module, lam: float = 5000.0):
        self.model = model
        self.lam   = lam
        self._fisher:    Optional[Dict[str, torch.Tensor]] = None
        self._opt_params: Optional[Dict[str, torch.Tensor]] = None
        self.buffer = ReservoirBuffer(500)   # smaller buffer for EWC

    # ------------------------------------------------------------------
    def compute_fisher(self, dataloader, n_samples: int = 200):
        """
        Estimate Fisher Information diagonal on a dataset.
        Call this after training on each task.
        """
        self.model.eval()
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}

        for i, (data, labels) in enumerate(dataloader):
            if i * len(labels) >= n_samples:
                break
            logits = self.model(data)
            log_probs = F.log_softmax(logits, dim=-1)
            # Sample from model distribution
            sampled = torch.multinomial(log_probs.exp(), 1).squeeze()
            loss = F.nll_loss(log_probs, sampled)
            self.model.zero_grad()
            loss.backward()

            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.detach() ** 2

        n_batches = max(i + 1, 1)
        self._fisher = {n: f / n_batches for n, f in fisher.items()}
        self._opt_params = {
            n: p.detach().clone() for n, p in self.model.named_parameters()
        }

    # ------------------------------------------------------------------
    def observe(
        self,
        data,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        optimizer.zero_grad()
        logits = self.model(data)
        loss_task = F.cross_entropy(logits, labels)

        ewc_penalty = torch.tensor(0.0, device=labels.device)
        if self._fisher is not None:
            for n, p in self.model.named_parameters():
                if n in self._fisher:
                    ewc_penalty += (
                        self._fisher[n] * (p - self._opt_params[n]) ** 2
                    ).sum()

        total_loss = loss_task + (self.lam / 2) * ewc_penalty
        total_loss.backward()
        optimizer.step()

        return {
            "loss_task":   loss_task.item(),
            "ewc_penalty": ewc_penalty.item(),
            "total_loss":  total_loss.item(),
        }


# ===========================================================================
# Forgetting Rate Tracker
# ===========================================================================
class ForgettingRateTracker:
    """
    Tracks per-task accuracy over time to compute the Forgetting Rate metric.

    Forgetting Rate = max_{j<t} [acc(task_j, after_j) - acc(task_j, after_t)]
    """

    def __init__(self):
        self._task_acc: Dict[int, List[float]] = {}   # task_id → [acc_at_each_step]

    def record(self, task_id: int, accuracy: float):
        if task_id not in self._task_acc:
            self._task_acc[task_id] = []
        self._task_acc[task_id].append(accuracy)

    def forgetting_rate(self) -> float:
        """Average per-task forgetting across all completed tasks."""
        rates = []
        for tid, accs in self._task_acc.items():
            if len(accs) >= 2:
                best  = max(accs[:-1])    # best accuracy before current step
                final = accs[-1]
                rates.append(max(0.0, best - final))
        return sum(rates) / len(rates) if rates else 0.0

    def backward_transfer(self) -> float:
        """BWT = average change in accuracy of old tasks after new task."""
        rates = []
        for tid, accs in self._task_acc.items():
            if len(accs) >= 2:
                rates.append(accs[-1] - accs[0])
        return sum(rates) / len(rates) if rates else 0.0
