"""
src/data/dataset_builder.py
=============================
Longitudinal Phishing Dataset Builder

Builds a TEMPORALLY-SPLIT dataset for continual learning evaluation.
Each "task" = one time window (e.g., one month of phishing data).

Pipeline
--------
  1. Download daily PhishTank + OpenPhish snapshots
  2. Download Tranco top-1M for benign domains
  3. Partition by timestamp → 10 temporal tasks
  4. For each task: collect features → build graphs → cache
  5. Return list of (train_loader, val_loader, test_loader) per task

Temporal Split Design
---------------------
  Task 0: Month 1  (oldest — most training data)
  Task 1: Month 2
  ...
  Task 9: Month 10 (newest — zero-day evaluation)

Each task is evaluated on ALL previous tasks to measure forgetting.
"""

from __future__ import annotations
import os
import json
import csv
import time
import hashlib
import datetime
import pickle
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field

import torch
from torch.utils.data import DataLoader, Subset

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


# ---------------------------------------------------------------------------
@dataclass
class URLRecord:
    """A single labelled URL with timestamp."""
    url:       str
    label:     int          # 0=Benign, 1=Suspicious, 2=Phishing
    timestamp: float        # Unix timestamp of when it was verified phishing
    source:    str = ""     # "phishtank", "openphish", "tranco", etc.
    meta:      dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
class LongitudinalDatasetBuilder:
    """
    Downloads, partitions, and builds a temporally-stratified dataset.

    Parameters
    ----------
    data_dir      : root directory for raw + processed data
    n_tasks       : number of temporal splits (default=10)
    task_duration : duration of each task window in days
    max_per_task  : max URLs per task (phishing + benign combined)
    seed          : random seed for reproducibility
    """

    PHISHTANK_URL = "http://data.phishtank.com/data/online-valid.json"
    OPENPHISH_URL = "https://openphish.com/feed.txt"
    TRANCO_URL    = "https://tranco-list.eu/download/top-1m.csv.zip"
    URLHAUS_URL   = "https://urlhaus.abuse.ch/downloads/json/"

    def __init__(
        self,
        data_dir:       str  = "data",
        n_tasks:        int  = 10,
        task_duration:  int  = 30,    # days per task
        max_per_task:   int  = 2000,
        seed:           int  = 42,
    ):
        self.data_dir      = Path(data_dir)
        self.n_tasks       = n_tasks
        self.task_duration = task_duration
        self.max_per_task  = max_per_task
        self.seed          = seed

        self.raw_dir   = self.data_dir / "raw"
        self.cache_dir = self.data_dir / "cache" / "graphs"
        self.meta_dir  = self.data_dir / "meta"

        for d in [self.raw_dir, self.cache_dir, self.meta_dir]:
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def download_phishtank(self, save_path: Optional[str] = None) -> List[URLRecord]:
        """
        Download PhishTank verified phishing URLs.
        Returns list of URLRecord sorted by verification time.
        """
        path = Path(save_path or self.raw_dir / "phishtank.json")
        if path.exists():
            print(f"  [cache] PhishTank data already exists at {path}")
        elif HAS_REQUESTS:
            print("  [download] Fetching PhishTank data...")
            resp = requests.get(self.PHISHTANK_URL, timeout=60)
            path.write_bytes(resp.content)
            print(f"  [✓] Saved to {path}")
        else:
            print("  [skip] requests not installed — cannot download PhishTank")
            return []

        return self._parse_phishtank(path)

    def _parse_phishtank(self, path: Path) -> List[URLRecord]:
        records = []
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for entry in data:
                if entry.get("verified") != "yes":
                    continue
                # Parse timestamp
                ts = self._parse_timestamp(entry.get("verification_time", ""))
                records.append(URLRecord(
                    url       = entry.get("url", ""),
                    label     = 2,    # Phishing
                    timestamp = ts,
                    source    = "phishtank",
                    meta      = {
                        "target":    entry.get("target", ""),
                        "phish_id":  entry.get("phish_id", ""),
                    },
                ))
        except Exception as e:
            print(f"  [warn] PhishTank parse error: {e}")
        print(f"  [✓] PhishTank: {len(records)} verified phishing URLs")
        return records

    # ------------------------------------------------------------------
    def download_openphish(self, save_path: Optional[str] = None) -> List[URLRecord]:
        """Download OpenPhish active phishing feed."""
        path = Path(save_path or self.raw_dir / "openphish.txt")
        if path.exists():
            print(f"  [cache] OpenPhish data exists at {path}")
        elif HAS_REQUESTS:
            print("  [download] Fetching OpenPhish feed...")
            resp = requests.get(self.OPENPHISH_URL, timeout=30)
            path.write_text(resp.text)
        else:
            return []

        records = []
        now = time.time()
        for i, url in enumerate(path.read_text().strip().splitlines()):
            url = url.strip()
            if url:
                records.append(URLRecord(
                    url       = url,
                    label     = 2,
                    timestamp = now - i * 3600,   # stagger by 1h for temporal diversity
                    source    = "openphish",
                ))
        print(f"  [✓] OpenPhish: {len(records)} URLs")
        return records

    # ------------------------------------------------------------------
    def load_tranco_benign(
        self,
        n:    int  = 50000,
        save_path: Optional[str] = None,
    ) -> List[URLRecord]:
        """Load top-N benign domains from Tranco list."""
        path = Path(save_path or self.raw_dir / "tranco_top1m.csv")

        if not path.exists():
            if HAS_REQUESTS:
                print("  [download] Fetching Tranco list...")
                import zipfile, io
                resp = requests.get(self.TRANCO_URL, timeout=60)
                with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                    with z.open("top-1m.csv") as f:
                        path.write_bytes(f.read())
                print(f"  [✓] Tranco saved to {path}")
            else:
                print("  [skip] requests not installed")
                return []

        records = []
        now = time.time()
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if i >= n:
                    break
                if len(row) >= 2:
                    domain = row[1].strip()
                    url    = f"https://{domain}"
                    records.append(URLRecord(
                        url       = url,
                        label     = 0,    # Benign
                        timestamp = now - random.randint(0, 86400 * 300),
                        source    = "tranco",
                        meta      = {"rank": int(row[0])},
                    ))

        print(f"  [✓] Tranco: {len(records)} benign domains loaded")
        return records

    # ------------------------------------------------------------------
    def partition_temporal(
        self,
        records: List[URLRecord],
    ) -> List[List[URLRecord]]:
        """
        Split records into N temporal tasks based on timestamp.

        Returns list of N lists, where task[0] is oldest and task[N-1] newest.
        """
        if not records:
            return [[] for _ in range(self.n_tasks)]

        records = sorted(records, key=lambda r: r.timestamp)
        min_ts  = records[0].timestamp
        max_ts  = records[-1].timestamp
        span    = max(max_ts - min_ts, 1)
        window  = span / self.n_tasks

        tasks = [[] for _ in range(self.n_tasks)]
        for rec in records:
            idx = min(int((rec.timestamp - min_ts) / window), self.n_tasks - 1)
            tasks[idx].append(rec)

        for i, task in enumerate(tasks):
            n_phish  = sum(1 for r in task if r.label == 2)
            n_benign = sum(1 for r in task if r.label == 0)
            print(f"  Task {i:>2}: {len(task):>5} URLs "
                  f"(phishing={n_phish}, benign={n_benign})")

        return tasks

    # ------------------------------------------------------------------
    def build_task_datasets(
        self,
        tasks: List[List[URLRecord]],
        cache: bool = True,
    ) -> List[Dict[str, any]]:
        """
        Convert each task's URLRecords into PhishingGraphDataset.

        Returns
        -------
        List of dicts:
            {
              "task_id":     int,
              "train":       DataLoader,
              "val":         DataLoader,
              "test":        DataLoader,
              "n_samples":   int,
              "timestamp_range": (min_ts, max_ts),
            }
        """
        from src.data.dataset import PhishingGraphDataset, phishing_collate

        task_loaders = []

        for task_id, records in enumerate(tasks):
            if not records:
                print(f"  [skip] Task {task_id} is empty")
                continue

            # Cap size
            random.seed(self.seed + task_id)
            random.shuffle(records)
            records = records[:self.max_per_task]

            phishing_urls   = [r.url for r in records if r.label == 2]
            benign_urls     = [r.url for r in records if r.label == 0]
            suspicious_urls = [r.url for r in records if r.label == 1]

            task_cache = self.cache_dir / f"task_{task_id:02d}"

            print(f"\n  Building Task {task_id}: "
                  f"{len(phishing_urls)} phish, {len(benign_urls)} benign")

            dataset = PhishingGraphDataset(
                phishing_urls   = phishing_urls,
                benign_urls     = benign_urls,
                suspicious_urls = suspicious_urls,
                cache_dir       = str(task_cache),
            )

            n = len(dataset)
            if n == 0:
                continue

            n_train = int(0.70 * n)
            n_val   = int(0.15 * n)
            n_test  = n - n_train - n_val

            indices = list(range(n))
            random.shuffle(indices)
            train_idx = indices[:n_train]
            val_idx   = indices[n_train: n_train + n_val]
            test_idx  = indices[n_train + n_val:]

            def make_loader(idx_list, shuffle):
                return DataLoader(
                    Subset(dataset, idx_list),
                    batch_size  = 16,
                    shuffle     = shuffle,
                    collate_fn  = phishing_collate,
                    num_workers = 0,
                )

            ts_vals = [r.timestamp for r in records]
            task_loaders.append({
                "task_id":         task_id,
                "train":           make_loader(train_idx, shuffle=True),
                "val":             make_loader(val_idx,   shuffle=False),
                "test":            make_loader(test_idx,  shuffle=False),
                "n_samples":       n,
                "timestamp_range": (min(ts_vals), max(ts_vals)),
                "dataset":         dataset,
            })

        return task_loaders

    # ------------------------------------------------------------------
    def build_full_pipeline(
        self,
        n_phishing_urls: int = 5000,
        n_benign_urls:   int = 5000,
    ) -> List[Dict]:
        """
        Full pipeline: download → partition → build datasets.
        Returns list of task loaders ready for continual training.
        """
        print("\n" + "="*60)
        print("  Longitudinal Dataset Builder")
        print("="*60)

        # 1. Download
        phishing_records = (
            self.download_phishtank()[:n_phishing_urls // 2] +
            self.download_openphish()[:n_phishing_urls // 2]
        )
        benign_records = self.load_tranco_benign(n=n_benign_urls)

        all_records = phishing_records + benign_records
        print(f"\n  Total: {len(all_records)} URLs loaded")

        # 2. Partition into tasks
        print(f"\n  Partitioning into {self.n_tasks} temporal tasks...")
        tasks = self.partition_temporal(all_records)

        # Save metadata
        meta = {
            "n_tasks":    self.n_tasks,
            "total_urls": len(all_records),
            "tasks":      [
                {
                    "task_id":  i,
                    "n_urls":   len(t),
                    "n_phish":  sum(1 for r in t if r.label == 2),
                    "n_benign": sum(1 for r in t if r.label == 0),
                }
                for i, t in enumerate(tasks)
            ]
        }
        with open(self.meta_dir / "dataset_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        # 3. Build graph datasets
        print(f"\n  Building graph datasets...")
        task_loaders = self.build_task_datasets(tasks)

        print(f"\n  [✓] {len(task_loaders)} tasks ready for continual training")
        return task_loaders

    # ------------------------------------------------------------------
    @staticmethod
    def _parse_timestamp(ts_str: str) -> float:
        """Parse PhishTank timestamp string to Unix float."""
        formats = [
            "%Y-%m-%dT%H:%M:%S+00:00",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
        ]
        for fmt in formats:
            try:
                return datetime.datetime.strptime(ts_str, fmt).timestamp()
            except ValueError:
                continue
        return time.time()   # fallback: now


# ---------------------------------------------------------------------------
# Convenience: build synthetic 10-task dataset for quick testing
# ---------------------------------------------------------------------------
def build_synthetic_task_loaders(
    n_tasks: int = 10,
    n_per_task: int = 100,
    seed: int = 42,
) -> List[Dict]:
    """
    Build synthetic 10-task loaders for unit testing (no network required).

    Returns list of dicts matching the real builder output format.
    """
    from experiments.run_experiment import SyntheticPhishingDataset, synthetic_collate

    task_loaders = []
    for task_id in range(n_tasks):
        ds = SyntheticPhishingDataset(n_samples=n_per_task, seed=seed + task_id)
        n_train = int(0.7 * len(ds))
        n_val   = int(0.15 * len(ds))
        n_test  = len(ds) - n_train - n_val

        from torch.utils.data import random_split
        train_ds, val_ds, test_ds = random_split(ds, [n_train, n_val, n_test])

        task_loaders.append({
            "task_id": task_id,
            "train":   DataLoader(train_ds, batch_size=8, shuffle=True,  collate_fn=synthetic_collate),
            "val":     DataLoader(val_ds,   batch_size=8, shuffle=False, collate_fn=synthetic_collate),
            "test":    DataLoader(test_ds,  batch_size=8, shuffle=False, collate_fn=synthetic_collate),
            "n_samples": len(ds),
            "timestamp_range": (
                time.time() - (n_tasks - task_id) * 86400 * 30,
                time.time() - (n_tasks - task_id - 1) * 86400 * 30,
            ),
        })

    return task_loaders
