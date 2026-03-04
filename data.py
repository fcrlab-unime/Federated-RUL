"""
src/data.py
───────────
Handles:
  - Building the global HuggingFace Dataset from CSV files
  - DirichletPartitioner setup
  - CapacityDataset (sliding-window sequences per client partition)
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import datasets as hf_datasets
from flwr_datasets.partitioner import DirichletPartitioner


# ─────────────────────────────────────────────────────────────────────────────
#  CSV path registry
# ─────────────────────────────────────────────────────────────────────────────

def get_all_csv_paths(base_rw: str, base_arc: str) -> list[str]:
    """Return the full flat list of CSV paths used in the federation."""
    return [
        # group 0 – room-temp, many cycles
        f"{base_rw}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW9_selected_cycles.csv",
        f"{base_rw}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW10_selected_cycles.csv",
        f"{base_rw}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW11_selected_cycles.csv",
        f"{base_rw}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW12_selected_cycles.csv",
        f"{base_rw}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW1_selected_cycles.csv",
        f"{base_rw}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW2_selected_cycles.csv",
        f"{base_rw}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW7_selected_cycles.csv",
        f"{base_rw}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW8_selected_cycles.csv",
        f"{base_rw}/RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW17_selected_cycles.csv",
        f"{base_rw}/RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW18_selected_cycles.csv",
        # group 1 – 40 °C
        f"{base_rw}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW21_selected_cycles.csv",
        f"{base_rw}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW22_selected_cycles.csv",
        f"{base_rw}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW23_selected_cycles.csv",
        f"{base_rw}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW24_selected_cycles.csv",
        f"{base_rw}/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW25_selected_cycles.csv",
        f"{base_rw}/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW26_selected_cycles.csv",
        # group 2 – ARC dataset
        f"{base_arc}/1. BatteryAgingARC-FY08Q4/B0005_selected_features.csv",
        f"{base_arc}/1. BatteryAgingARC-FY08Q4/B0006_selected_features.csv",
        f"{base_arc}/1. BatteryAgingARC-FY08Q4/B0007_selected_features.csv",
        f"{base_arc}/1. BatteryAgingARC-FY08Q4/B0018_selected_features.csv",
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  Global HuggingFace Dataset
# ─────────────────────────────────────────────────────────────────────────────

def build_global_hf_dataset(csv_paths: list[str]) -> hf_datasets.Dataset:
    """
    Load all CSVs into a single HuggingFace Dataset.

    Columns
    -------
    capacity_Ah  : float32 – target signal
    battery_id   : int     – label used by DirichletPartitioner
    cycle_idx    : int     – original temporal index within the battery
    """
    frames = []
    for battery_id, path in enumerate(csv_paths):
        if not os.path.exists(path):
            print(f"  [SKIP] {path}")
            continue
        df = pd.read_csv(path)[["capacity_Ah"]].copy()
        df["battery_id"] = battery_id
        df["cycle_idx"]  = np.arange(len(df))
        frames.append(df)

    if not frames:
        raise RuntimeError("No CSV files were loaded. Check your data paths.")

    combined = pd.concat(frames, ignore_index=True)
    combined["capacity_Ah"] = combined["capacity_Ah"].astype(np.float32)
    print(f"  Global dataset: {len(combined):,} cycles "
          f"from {combined['battery_id'].nunique()} batteries")
    return hf_datasets.Dataset.from_pandas(combined, preserve_index=False)


# ─────────────────────────────────────────────────────────────────────────────
#  Partitioner factory
# ─────────────────────────────────────────────────────────────────────────────

def build_partitioner(
    hf_dataset: hf_datasets.Dataset,
    num_clients: int,
    alpha: float,
    min_partition_size: int,
) -> DirichletPartitioner:
    """Attach a DirichletPartitioner to *hf_dataset* and return it."""
    partitioner = DirichletPartitioner(
        num_partitions=num_clients,
        partition_by="battery_id",
        alpha=alpha,
        min_partition_size=min_partition_size,
        self_balancing=True,
    )
    partitioner.dataset = hf_dataset
    return partitioner


def log_partition_summary(partitioner: DirichletPartitioner, num_clients: int) -> None:
    """Print how many cycles / batteries each client received."""
    for cid in range(num_clients):
        part = partitioner.load_partition(cid)
        battery_counts = pd.Series(part["battery_id"]).value_counts().to_dict()
        print(f"  Client {cid}: {len(part):>5} cicli | batterie: {battery_counts}")


# ─────────────────────────────────────────────────────────────────────────────
#  PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────

class CapacityDataset(Dataset):
    """
    Builds sliding-window sequences from a DataFrame partition.

    Temporal order is preserved *within* each battery by sorting on
    (battery_id, cycle_idx) before windowing.

    Parameters
    ----------
    partition_df    : DataFrame with columns capacity_Ah, battery_id, cycle_idx
    n_past          : look-back window length
    m_future        : forecast horizon
    split           : "train" (first 80 %) or "test" (last 20 %)
    norm_min/max    : if None, computed from the training portion of each battery
    """

    def __init__(
        self,
        partition_df: pd.DataFrame,
        n_past: int,
        m_future: int,
        split: str = "train",
        norm_min: Optional[float] = None,
        norm_max: Optional[float] = None,
    ):
        df = (
            partition_df
            .sort_values(["battery_id", "cycle_idx"])
            .reset_index(drop=True)
        )

        X_all, y_all = [], []

        for _, group in df.groupby("battery_id", sort=False):
            cap       = group["capacity_Ah"].values.astype(np.float32)
            split_idx = int(len(cap) * 0.8)

            _min = norm_min if norm_min is not None else float(cap[:split_idx].min())
            _max = norm_max if norm_max is not None else float(cap[:split_idx].max())

            portion = cap[:split_idx] if split == "train" else cap[split_idx:]
            if len(portion) < n_past + m_future:
                continue

            cap_norm = (portion - _min) / (_max - _min + 1e-8)
            for i in range(len(cap_norm) - n_past - m_future):
                X_all.append(cap_norm[i : i + n_past])
                y_all.append(cap_norm[i + n_past : i + n_past + m_future])

        if not X_all:
            raise ValueError(f"No sequences built for split='{split}'.")

        self.min = norm_min
        self.max = norm_max

        X = np.array(X_all, dtype=np.float32)
        y = np.array(y_all, dtype=np.float32)

        self.X = torch.from_numpy(X).unsqueeze(-1)   # (N, n_past, 1)
        self.y = torch.from_numpy(y)                  # (N, m_future)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
