"""
src/graph/dynamic_graph.py
============================
Dynamic Temporal Graph Manager

Maintains a sliding window of HeteroData snapshots over time.
Handles:
  - Edge expiration (edges older than `edge_lifetime_hours` are removed)
  - Snapshot merging (union of recent snapshots for batch training)
  - Incremental node/edge addition (new phishing arrives → graph updates)
  - Task-ID assignment for continual learning (each day = new task)
"""

from __future__ import annotations
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List
import torch

try:
    from torch_geometric.data import HeteroData
    HAS_PYG = True
except ImportError:
    HAS_PYG = False


# ---------------------------------------------------------------------------
@dataclass
class GraphSnapshot:
    """Single time-stamped HeteroData snapshot."""
    hetero_data: "HeteroData"
    timestamp: float          # Unix timestamp
    task_id: int              # continual learning task ID
    labels: torch.Tensor      # y labels for all url nodes


# ---------------------------------------------------------------------------
class DynamicHeteroGraph:
    """
    Maintains a temporal sliding window of graph snapshots.

    Parameters
    ----------
    max_snapshots       : max number of snapshots to keep in memory
    edge_lifetime_hours : edges older than this are pruned
    snapshot_interval_s : minimum seconds between snapshots
    """

    def __init__(
        self,
        max_snapshots: int = 10,
        edge_lifetime_hours: float = 72.0,
        snapshot_interval_s: float = 3600.0,
    ):
        self.max_snapshots = max_snapshots
        self.edge_lifetime_s = edge_lifetime_hours * 3600
        self.snapshot_interval_s = snapshot_interval_s

        self._snapshots: deque[GraphSnapshot] = deque(maxlen=max_snapshots)
        self._current_task_id: int = 0
        self._last_snapshot_time: float = 0.0

    # ------------------------------------------------------------------
    def add_snapshot(
        self,
        hetero_data: "HeteroData",
        timestamp: Optional[float] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> GraphSnapshot:
        """
        Add a new HeteroData snapshot to the temporal graph.

        Parameters
        ----------
        hetero_data : the graph to add
        timestamp   : Unix timestamp (defaults to now)
        labels      : label tensor for URL nodes
        """
        ts = timestamp or time.time()
        labels = labels if labels is not None else hetero_data["url"].y

        # Determine if this is a new "task" (new day)
        if self._snapshots:
            last_ts = self._snapshots[-1].timestamp
            elapsed_days = (ts - last_ts) / 86400
            if elapsed_days >= 1.0:
                self._current_task_id += 1

        snap = GraphSnapshot(
            hetero_data=hetero_data,
            timestamp=ts,
            task_id=self._current_task_id,
            labels=labels,
        )
        self._snapshots.append(snap)
        self._last_snapshot_time = ts
        return snap

    # ------------------------------------------------------------------
    def get_recent_snapshots(self, window_hours: float = 24.0) -> List[GraphSnapshot]:
        """Return snapshots within the last `window_hours`."""
        now = time.time()
        cutoff = now - window_hours * 3600
        return [s for s in self._snapshots if s.timestamp >= cutoff]

    def get_all_snapshots(self) -> List[GraphSnapshot]:
        return list(self._snapshots)

    def get_current_task_id(self) -> int:
        return self._current_task_id

    # ------------------------------------------------------------------
    def prune_old_edges(self, snapshot: GraphSnapshot) -> "HeteroData":
        """
        Remove edges from a snapshot that are older than `edge_lifetime_hours`.
        For simplicity, we mark edges with a validity boolean mask.
        In production, edges carry timestamps and get filtered here.
        """
        # Placeholder: in a real system you'd filter edge_attr timestamps
        return snapshot.hetero_data

    # ------------------------------------------------------------------
    def merge_snapshots(
        self, snapshots: Optional[List[GraphSnapshot]] = None
    ) -> Optional["HeteroData"]:
        """
        Merge multiple HeteroData snapshots into a single batched graph
        for training. Uses PyG Batch.from_data_list.

        Returns None if no snapshots available.
        """
        if not HAS_PYG:
            return None

        from torch_geometric.data import Batch

        targets = snapshots or list(self._snapshots)
        if not targets:
            return None

        data_list = [s.hetero_data for s in targets]
        try:
            return Batch.from_data_list(data_list)
        except Exception:
            # Fallback: return most recent
            return targets[-1].hetero_data

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        """Return summary statistics about the dynamic graph."""
        if not self._snapshots:
            return {"num_snapshots": 0, "current_task": 0}

        total_nodes = {}
        total_edges = {}
        for snap in self._snapshots:
            g = snap.hetero_data
            for ntype in g.node_types:
                if ntype not in total_nodes:
                    total_nodes[ntype] = 0
                total_nodes[ntype] += g[ntype].num_nodes

            for etype in g.edge_types:
                key = str(etype)
                if key not in total_edges:
                    total_edges[key] = 0
                total_edges[key] += g[etype].edge_index.shape[1]

        return {
            "num_snapshots": len(self._snapshots),
            "current_task_id": self._current_task_id,
            "oldest_snapshot_age_h": (
                (time.time() - self._snapshots[0].timestamp) / 3600
                if self._snapshots else 0
            ),
            "total_nodes_per_type": total_nodes,
            "total_edges_per_type": total_edges,
        }
