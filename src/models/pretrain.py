"""
src/models/pretrain.py
========================
GraphMAE — Graph Masked Autoencoder Pre-training

Transforms HGTPhishingModel into a TRUE Foundation Model by:
  1. Pre-training on large UNLABELED heterogeneous web graphs
     (Tranco top-1M benign domains — no labels needed)
  2. Using MASKED reconstruction as self-supervised objective
  3. Fine-tuning on labelled phishing data afterwards

This addresses the core "Foundation Model" claim:
  - Pre-trained on broad domain (general web graph)
  - Transfer learning to downstream task (phishing detection)
  - Zero-shot capability via graph structure matching

Reference:
  Hou et al., "GraphMAE: Self-Supervised Masked Graph Autoencoders"
  KDD 2022 — https://arxiv.org/abs/2205.10803

Pre-training Pipeline
---------------------
  Unlabeled URLs (Tranco 1M)
       ↓
  Build HeteroData graph per URL
       ↓
  Mask 25% of node features (BERT-style masking)
       ↓
  HGT Encoder → latent embeddings
       ↓
  Masked Feature Decoder → reconstruct masked features
       ↓
  Scaled Cosine Error loss (SCE) — robust to outliers
       ↓
  Save pre-trained HGT weights
       ↓
  Fine-tune on labelled phishing data (downstream)
"""

from __future__ import annotations
import os
import math
import time
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from torch_geometric.data import HeteroData, Batch
    HAS_PYG = True
except ImportError:
    HAS_PYG = False

from src.models.hgt import HGTPhishingModel, NODE_RAW_DIMS


# ---------------------------------------------------------------------------
# Scaled Cosine Error Loss (SCE)
# ---------------------------------------------------------------------------
def sce_loss(x: torch.Tensor, y: torch.Tensor, alpha: float = 3.0) -> torch.Tensor:
    """
    Scaled Cosine Error — more robust than MSE for feature reconstruction.
    Loss = (1 - cos_sim(x, y)) ^ alpha

    Parameters
    ----------
    x     : reconstructed features [N, D]
    y     : original features      [N, D]
    alpha : scaling exponent (default=3.0 per GraphMAE paper)
    """
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    loss = (1 - (x * y).sum(dim=-1)).pow(alpha)
    return loss.mean()


# ---------------------------------------------------------------------------
# Per-node-type Feature Decoder
# ---------------------------------------------------------------------------
class HeteroFeatureDecoder(nn.Module):
    """
    Decodes latent HGT embeddings back to original node feature space.
    One MLP decoder per node type.

    Parameters
    ----------
    hidden_dim  : HGT latent dimension
    node_dims   : dict mapping node_type → raw feature dimension
    """

    def __init__(self, hidden_dim: int, node_dims: Dict[str, int]):
        super().__init__()
        self.decoders = nn.ModuleDict({
            ntype: nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, dim),
            )
            for ntype, dim in node_dims.items()
        })

    def forward(
        self,
        embeddings: Dict[str, torch.Tensor],
        node_types: List[str],
    ) -> Dict[str, torch.Tensor]:
        """Decode embeddings for specified node types."""
        recon = {}
        for ntype in node_types:
            if ntype in embeddings and ntype in self.decoders:
                recon[ntype] = self.decoders[ntype](embeddings[ntype])
        return recon


# ---------------------------------------------------------------------------
# GraphMAE Pre-trainer
# ---------------------------------------------------------------------------
class GraphMAEPretrainer:
    """
    Self-supervised pre-training of HGTPhishingModel using masked graph autoencoding.

    Algorithm
    ---------
    For each batch of graphs:
      1. Randomly mask `mask_ratio` of nodes per type
         (set their features to a learnable [MASK] token)
      2. Run HGT encoder → get latent embeddings
      3. Run decoder on MASKED nodes only → reconstruct original features
      4. Compute SCE loss on masked nodes → backward → update

    Parameters
    ----------
    model        : HGTPhishingModel to pre-train
    mask_ratio   : fraction of nodes to mask (default=0.25)
    alpha        : SCE loss exponent (default=3.0)
    device       : torch device
    """

    def __init__(
        self,
        model:       HGTPhishingModel,
        mask_ratio:  float = 0.25,
        alpha:       float = 3.0,
        hidden_dim:  int   = 256,
        device:      str   = "cpu",
    ):
        self.model      = model
        self.mask_ratio = mask_ratio
        self.alpha      = alpha
        self.device     = torch.device(device)

        # Learnable [MASK] token per node type
        self.mask_tokens = nn.ParameterDict({
            ntype: nn.Parameter(torch.zeros(1, dim))
            for ntype, dim in NODE_RAW_DIMS.items()
        })

        # Decoder
        self.decoder = HeteroFeatureDecoder(hidden_dim, NODE_RAW_DIMS)

        # Move to device
        self.model.to(self.device)
        self.decoder.to(self.device)
        for v in self.mask_tokens.values():
            v.data = v.data.to(self.device)

    # ------------------------------------------------------------------
    def _apply_mask(
        self, data: HeteroData
    ) -> Tuple[HeteroData, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Apply random masking to node features.

        Returns
        -------
        masked_data   : HeteroData with masked features
        original_feat : original features per node type
        mask_indices  : which nodes were masked per type
        """
        masked_data = data.clone()
        original_feat = {}
        mask_indices  = {}

        for ntype in data.node_types:
            if not hasattr(data[ntype], "x") or data[ntype].x is None:
                continue

            x = data[ntype].x.clone().to(self.device)
            original_feat[ntype] = x.clone()

            n = x.shape[0]
            n_mask = max(1, int(n * self.mask_ratio))

            # Random mask indices
            perm = torch.randperm(n, device=self.device)
            mask_idx = perm[:n_mask]
            mask_indices[ntype] = mask_idx

            # Replace with [MASK] token
            mask_tok = self.mask_tokens[ntype].expand(n_mask, -1)
            x[mask_idx] = mask_tok
            masked_data[ntype].x = x

        return masked_data, original_feat, mask_indices

    # ------------------------------------------------------------------
    def pretrain_step(
        self,
        data: HeteroData,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """
        One pre-training step on a single HeteroData graph.

        Returns dict with loss values.
        """
        self.model.train()
        self.decoder.train()
        optimizer.zero_grad()

        # 1. Mask
        masked_data, orig_feats, mask_idx = self._apply_mask(data)

        # 2. Encode (HGT forward, no classifier)
        embeddings = self.model.encode(masked_data)   # Dict[ntype → Tensor]

        # 3. Decode masked nodes only
        recon = self.decoder(embeddings, list(mask_idx.keys()))

        # 4. SCE Loss on masked nodes
        total_loss = torch.tensor(0.0, device=self.device)
        loss_per_type = {}

        for ntype, idx in mask_idx.items():
            if ntype not in recon or ntype not in orig_feats:
                continue

            recon_masked = recon[ntype][idx]       # [n_mask, D_raw]
            orig_masked  = orig_feats[ntype][idx]  # [n_mask, D_raw]

            loss = sce_loss(recon_masked, orig_masked, alpha=self.alpha)
            loss_per_type[ntype] = loss.item()
            total_loss = total_loss + loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()

        return {
            "total_loss": total_loss.item(),
            **{f"loss_{k}": v for k, v in loss_per_type.items()},
        }

    # ------------------------------------------------------------------
    def pretrain(
        self,
        dataloader,
        epochs:      int  = 100,
        lr:          float = 3e-4,
        weight_decay: float = 1e-5,
        save_path:   str  = "checkpoints/pretrained_hgt.pt",
        log_every:   int  = 10,
    ) -> List[float]:
        """
        Full pre-training loop.

        Parameters
        ----------
        dataloader : DataLoader yielding (HeteroData, _) — labels ignored
        epochs     : number of pre-training epochs
        lr         : learning rate
        save_path  : where to save pre-trained weights

        Returns
        -------
        loss_history : list of epoch-average losses
        """
        all_params = (
            list(self.model.parameters()) +
            list(self.decoder.parameters()) +
            list(self.mask_tokens.values())
        )
        optimizer = AdamW(all_params, lr=lr, weight_decay=weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        loss_history = []
        best_loss = float("inf")

        print(f"\n{'='*60}")
        print(f"  GraphMAE Pre-training — {epochs} epochs")
        print(f"  mask_ratio={self.mask_ratio}, alpha={self.alpha}")
        print(f"{'='*60}")

        for epoch in range(1, epochs + 1):
            epoch_losses = []

            for batch_idx, batch in enumerate(dataloader):
                # Support both (data, label) and bare data
                if isinstance(batch, (list, tuple)):
                    data = batch[0]
                else:
                    data = batch

                if isinstance(data, list):
                    # Batch of graphs → process one by one
                    for g in data:
                        losses = self.pretrain_step(g, optimizer)
                        epoch_losses.append(losses["total_loss"])
                else:
                    losses = self.pretrain_step(data, optimizer)
                    epoch_losses.append(losses["total_loss"])

            avg_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
            loss_history.append(avg_loss)
            scheduler.step()

            if epoch % log_every == 0 or epoch == 1:
                print(
                    f"  Epoch {epoch:>4}/{epochs} | "
                    f"Loss: {avg_loss:.6f} | "
                    f"LR: {scheduler.get_last_lr()[0]:.2e}"
                )

            # Save best
            if avg_loss < best_loss:
                best_loss = avg_loss
                self.save_pretrained(save_path)

        print(f"\n  [✓] Pre-training done. Best loss: {best_loss:.6f}")
        print(f"  [✓] Saved to {save_path}")
        return loss_history

    # ------------------------------------------------------------------
    def save_pretrained(self, path: str):
        """Save pre-trained HGT encoder weights."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "model_state":   self.model.state_dict(),
            "decoder_state": self.decoder.state_dict(),
            "mask_tokens":   {k: v.data for k, v in self.mask_tokens.items()},
            "config": {
                "mask_ratio": self.mask_ratio,
                "alpha":      self.alpha,
            }
        }, path)

    @classmethod
    def load_pretrained(
        cls,
        model: HGTPhishingModel,
        path:  str,
        device: str = "cpu",
    ) -> "GraphMAEPretrainer":
        """Load a saved pre-trained checkpoint."""
        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        cfg = ckpt.get("config", {})
        trainer = cls(
            model      = model,
            mask_ratio = cfg.get("mask_ratio", 0.25),
            alpha      = cfg.get("alpha", 3.0),
            device     = device,
        )
        trainer.decoder.load_state_dict(ckpt["decoder_state"])
        print(f"[✓] Loaded pre-trained weights from {path}")
        return trainer


# ---------------------------------------------------------------------------
# Pre-training entry point
# ---------------------------------------------------------------------------
def run_pretraining(
    dataloader,
    hidden_dim: int   = 256,
    num_heads:  int   = 8,
    num_layers: int   = 3,
    epochs:     int   = 100,
    mask_ratio: float = 0.25,
    save_path:  str   = "checkpoints/pretrained_hgt.pt",
    device:     str   = "cpu",
) -> HGTPhishingModel:
    """
    Convenience function: pre-train and return ready-to-fine-tune model.

    Usage
    -----
    from src.models.pretrain import run_pretraining
    from src.data.dataset import PhishingGraphDataset, phishing_collate
    from torch.utils.data import DataLoader

    # Use benign-only (unlabeled) dataset for pre-training
    pretrain_ds = PhishingGraphDataset(
        phishing_urls = [],
        benign_urls   = tranco_top_100k,
        cache_dir     = "data/cache/pretrain",
    )
    loader = DataLoader(pretrain_ds, batch_size=32, collate_fn=phishing_collate)

    model = run_pretraining(loader, epochs=100, save_path="checkpoints/pretrained_hgt.pt")
    # → model is now pre-trained, ready for fine-tuning
    """
    model = HGTPhishingModel(
        hidden_dim  = hidden_dim,
        num_heads   = num_heads,
        num_layers  = num_layers,
        num_classes = 3,
        use_rte     = True,
    )

    pretrainer = GraphMAEPretrainer(
        model      = model,
        mask_ratio = mask_ratio,
        hidden_dim = hidden_dim,
        device     = device,
    )

    pretrainer.pretrain(
        dataloader = dataloader,
        epochs     = epochs,
        save_path  = save_path,
    )

    return model
