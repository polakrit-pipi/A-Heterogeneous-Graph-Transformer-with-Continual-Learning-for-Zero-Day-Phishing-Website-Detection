"""
src/models/hgt.py
===================
Heterogeneous Graph Transformer (HGT) Foundation Model

Architecture
------------
1. Per-node-type input projection (linear encoder)
2. N × HGTConv layers with multi-head attention
3. Relative Temporal Encoding (RTE) via learned time embeddings
4. URL-node readout → classification head → {Benign, Suspicious, Phishing}

Reference:
  Hu et al., "Heterogeneous Graph Transformer", WWW 2020
  https://arxiv.org/abs/2003.01332
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional

try:
    from torch_geometric.nn import HGTConv, Linear
    from torch_geometric.data import HeteroData
    HAS_PYG = True
except ImportError:
    HAS_PYG = False

# Node raw feature dimensions (must match HeteroGraphBuilder.NODE_DIMS)
NODE_RAW_DIMS: Dict[str, int] = {
    "url":          20,
    "domain":       16,
    "ip":           10,
    "certificate":  14,
    "html_doc":     20,
    "js_script":    4,
    "dns_record":   16,
    "network_flow": 22,
    "organization": 8,
}

# Edge types (src, relation, dst)
EDGE_TYPES: List[Tuple[str, str, str]] = [
    ("url",       "resolve_to",        "domain"),
    ("domain",    "hosted_on",         "ip"),
    ("url",       "redirect_to",       "url"),
    ("domain",    "share_certificate", "certificate"),
    ("ip",        "communicate_with",  "network_flow"),
    ("domain",    "belong_to",         "organization"),
    ("domain",    "lookup_by",         "dns_record"),
    ("url",       "contains",          "html_doc"),
    ("html_doc",  "executes",          "js_script"),
]


# ---------------------------------------------------------------------------
class TemporalEncoding(nn.Module):
    """
    Relative Temporal Encoding (RTE).
    Maps a scalar time value to a d-dimensional embedding using
    sinusoidal + learned linear projection.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = nn.Linear(1, hidden_dim)
        self.hidden_dim = hidden_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [N] → [N, 1]
        t = t.unsqueeze(-1).float()
        return torch.sin(self.proj(t))


# ---------------------------------------------------------------------------
class HGTPhishingModel(nn.Module):
    """
    Heterogeneous Graph Transformer for phishing detection.

    Parameters
    ----------
    hidden_dim  : hidden embedding dimension for all node types
    num_heads   : number of attention heads in HGTConv
    num_layers  : number of HGTConv stacking layers
    num_classes : output classes (3: benign / suspicious / phishing)
    dropout     : dropout probability
    use_rte     : use Relative Temporal Encoding
    """

    def __init__(
        self,
        hidden_dim:  int = 256,
        num_heads:   int = 8,
        num_layers:  int = 3,
        num_classes: int = 3,
        dropout:     float = 0.1,
        use_rte:     bool = True,
    ):
        super().__init__()
        if not HAS_PYG:
            raise ImportError("torch-geometric required")

        self.hidden_dim  = hidden_dim
        self.num_layers  = num_layers
        self.num_classes = num_classes
        self.dropout     = dropout
        self.use_rte     = use_rte

        node_types = list(NODE_RAW_DIMS.keys())
        metadata   = (node_types, EDGE_TYPES)

        # ── Input Projections (per node type) ────────────────────────
        self.input_proj = nn.ModuleDict({
            ntype: nn.Sequential(
                nn.Linear(raw_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            for ntype, raw_dim in NODE_RAW_DIMS.items()
        })

        # ── Temporal Encoding ─────────────────────────────────────────
        if use_rte:
            self.temporal_enc = TemporalEncoding(hidden_dim)

        # ── HGT Layers ────────────────────────────────────────────────
        self.convs = nn.ModuleList([
            HGTConv(
                in_channels  = hidden_dim,
                out_channels = hidden_dim,
                metadata     = metadata,
                heads        = num_heads,
                group        = "sum",
            )
            for _ in range(num_layers)
        ])

        self.norms = nn.ModuleList([
            nn.ModuleDict({
                ntype: nn.LayerNorm(hidden_dim) for ntype in node_types
            })
            for _ in range(num_layers)
        ])

        # ── Classification Head (URL node only) ───────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

        # ── Attention storage (for explainability) ───────────────────
        self._last_attention: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    def encode(self, data: "HeteroData") -> Dict[str, torch.Tensor]:
        """
        Run input projections + HGT layers.
        Returns per-type node embeddings after all layers.
        """
        node_types = list(NODE_RAW_DIMS.keys())

        # --- Input projection ---
        x_dict: Dict[str, torch.Tensor] = {}
        for ntype in node_types:
            if ntype in data.node_types and data[ntype].x is not None:
                x = data[ntype].x.float()
                x_dict[ntype] = self.input_proj[ntype](x)
            else:
                # Placeholder empty tensor
                x_dict[ntype] = torch.zeros(
                    (1, self.hidden_dim),
                    device=next(self.parameters()).device,
                )

        # --- Temporal encoding (URL node only) ---
        if self.use_rte and hasattr(data["url"], "timestamp"):
            t = data["url"].timestamp.to(next(self.parameters()).device)
            t_enc = self.temporal_enc(t)                  # [N_url, hidden_dim]
            x_dict["url"] = x_dict["url"] + t_enc

        # --- Edge index dict ---
        edge_index_dict = {}
        for etype in EDGE_TYPES:
            key = etype
            if etype in data.edge_types:
                ei = data[etype].edge_index
                edge_index_dict[key] = ei.to(next(self.parameters()).device)
            else:
                edge_index_dict[key] = torch.zeros(
                    (2, 0), dtype=torch.long,
                    device=next(self.parameters()).device,
                )

        # --- HGT layers ---
        for layer_idx, conv in enumerate(self.convs):
            x_dict_new = conv(x_dict, edge_index_dict)
            # Residual + norm
            for ntype in node_types:
                if ntype in x_dict_new and x_dict_new[ntype] is not None:
                    x_dict_new[ntype] = self.norms[layer_idx][ntype](
                        x_dict_new[ntype] + x_dict[ntype]
                    )
                    x_dict_new[ntype] = F.dropout(
                        x_dict_new[ntype], p=self.dropout, training=self.training
                    )
            x_dict = x_dict_new

        return x_dict

    # ------------------------------------------------------------------
    def forward(self, data: "HeteroData") -> torch.Tensor:
        """
        Full forward pass.

        Returns
        -------
        logits : [N_url, num_classes]
        """
        x_dict = self.encode(data)
        url_emb = x_dict["url"]                     # [N_url, hidden_dim]
        logits  = self.classifier(url_emb)          # [N_url, num_classes]
        return logits

    # ------------------------------------------------------------------
    def get_embeddings(self, data: "HeteroData") -> torch.Tensor:
        """Return URL-node embeddings (before classifier) for CL memory."""
        x_dict = self.encode(data)
        return x_dict["url"]

    # ------------------------------------------------------------------
    def get_attention_weights(self, data: "HeteroData") -> Dict[str, torch.Tensor]:
        """
        Compute per-edge-type attention weights for explainability.
        Uses gradient-of-output w.r.t. node embeddings as a proxy.
        """
        self.eval()
        data_on_device = data
        emb = self.get_embeddings(data_on_device)
        emb.retain_grad()

        logits = self.classifier(emb)
        pred_class = logits.argmax(dim=-1)

        # Gradient of max-class score w.r.t. URL embedding
        score = logits[0, pred_class[0]]
        score.backward()

        if emb.grad is not None:
            attn = emb.grad.abs().mean(dim=-1)   # [N_url]
        else:
            attn = torch.zeros(emb.shape[0])

        self._last_attention["url"] = attn
        return self._last_attention

    # ------------------------------------------------------------------
    # Foundation Model: Pre-trained weight loading & fine-tuning control
    # ------------------------------------------------------------------
    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str,
        device: str = "cpu",
        **kwargs,
    ) -> "HGTPhishingModel":
        """
        Load a GraphMAE pre-trained HGTPhishingModel.

        Usage
        -----
        model = HGTPhishingModel.from_pretrained(
            "checkpoints/pretrained_hgt.pt",
            device = "cuda",
        )
        # → encoder is pre-trained; classifier is randomly initialized
        # → fine-tune on labelled phishing data next
        """
        import torch
        ckpt = torch.load(checkpoint_path, map_location=device)
        cfg  = ckpt.get("config", {})

        # Build model with same architecture
        model = cls(
            hidden_dim  = kwargs.get("hidden_dim",  256),
            num_heads   = kwargs.get("num_heads",   8),
            num_layers  = kwargs.get("num_layers",  3),
            num_classes = kwargs.get("num_classes", 3),
            dropout     = kwargs.get("dropout",     0.1),
            use_rte     = kwargs.get("use_rte",     True),
        )

        # Load encoder weights (strict=False: classifier head may differ)
        missing, unexpected = model.load_state_dict(
            ckpt["model_state"], strict=False
        )
        if missing:
            print(f"  [from_pretrained] Missing keys (will be randomly init): {missing[:5]}")
        if unexpected:
            print(f"  [from_pretrained] Unexpected keys (ignored): {unexpected[:5]}")

        model = model.to(torch.device(device))
        print(f"  [✓] Loaded pre-trained HGT from '{checkpoint_path}'")
        return model

    def freeze_encoder(self):
        """
        Freeze encoder (input_proj + HGT conv layers + temporal encoding).
        Use during early fine-tuning epochs to preserve pre-trained features.
        Only the classification head remains trainable.
        """
        # Freeze input projections
        for p in self.input_proj.parameters():
            p.requires_grad = False
        # Freeze HGT conv layers
        for conv in self.convs:
            for p in conv.parameters():
                p.requires_grad = False
        # Freeze layer norms
        for norm_dict in self.norms:
            for norm in norm_dict.values():
                for p in norm.parameters():
                    p.requires_grad = False
        # Freeze temporal encoding
        if self.use_rte:
            for p in self.temporal_enc.parameters():
                p.requires_grad = False

        n_frozen = sum(1 for p in self.parameters() if not p.requires_grad)
        n_total  = sum(1 for p in self.parameters())
        print(f"  [freeze_encoder] Frozen {n_frozen}/{n_total} parameter tensors. "
              f"Only classifier head is trainable.")

    def unfreeze_encoder(self, layers: int = -1):
        """
        Unfreeze encoder for full fine-tuning.

        Parameters
        ----------
        layers : number of HGT layers to unfreeze from the top.
                 -1 = unfreeze all (default)
        """
        # Unfreeze input projections
        for p in self.input_proj.parameters():
            p.requires_grad = True
        # Unfreeze specified HGT layers (from top = last layers)
        conv_list = list(self.convs)
        if layers == -1:
            to_unfreeze = conv_list
        else:
            to_unfreeze = conv_list[-layers:]
        for conv in to_unfreeze:
            for p in conv.parameters():
                p.requires_grad = True
        # Unfreeze layer norms
        for norm_dict in self.norms:
            for norm in norm_dict.values():
                for p in norm.parameters():
                    p.requires_grad = True
        # Unfreeze temporal encoding
        if self.use_rte:
            for p in self.temporal_enc.parameters():
                p.requires_grad = True

        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  [unfreeze_encoder] Trainable parameters: {n_trainable:,}")

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
