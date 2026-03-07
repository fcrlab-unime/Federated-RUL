"""
data.py
-------
  - CSV registry con group_id (0=room-temp, 1=40C, 2=ARC)
  - build_global_hf_dataset
  - build_partitioner: two-level
      * ARC (group_id=2) → client 2, fisso, invariante rispetto ad alpha
      * RW  (group_id 0+1) → DirichletPartitioner tra client 0 e 1
  - CapacityDataset: sliding-window sequences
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


def get_all_csv_paths(base_rw: str, base_arc: str) -> list[dict]:
    return [
        # group 0: RW room-temp (20 batterie)
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW9_selected_cycles.csv",  "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW10_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW11_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW12_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW1_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW2_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW7_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW8_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/data/Matlab/RW3_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/data/Matlab/RW4_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/data/Matlab/RW5_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/data/Matlab/RW6_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/RW_Skewed_Low_Room_Temp_DataSet_2Post/data/Matlab/RW13_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/RW_Skewed_Low_Room_Temp_DataSet_2Post/data/Matlab/RW14_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/RW_Skewed_Low_Room_Temp_DataSet_2Post/data/Matlab/RW15_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/RW_Skewed_Low_Room_Temp_DataSet_2Post/data/Matlab/RW16_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW17_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW18_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW19_selected_cycles.csv", "group_id": 0},
        {"path": f"{base_rw}/RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW20_selected_cycles.csv", "group_id": 0},
        # group 1: RW 40C (8 batterie)
        {"path": f"{base_rw}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW21_selected_cycles.csv", "group_id": 1},
        {"path": f"{base_rw}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW22_selected_cycles.csv", "group_id": 1},
        {"path": f"{base_rw}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW23_selected_cycles.csv", "group_id": 1},
        {"path": f"{base_rw}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW24_selected_cycles.csv", "group_id": 1},
        {"path": f"{base_rw}/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW25_selected_cycles.csv", "group_id": 1},
        {"path": f"{base_rw}/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW26_selected_cycles.csv", "group_id": 1},
        {"path": f"{base_rw}/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW27_selected_cycles.csv", "group_id": 1},
        {"path": f"{base_rw}/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW28_selected_cycles.csv", "group_id": 1},
        # group 2: ARC (32 batterie)
        {"path": f"{base_arc}/1. BatteryAgingARC-FY08Q4/B0005_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/1. BatteryAgingARC-FY08Q4/B0006_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/1. BatteryAgingARC-FY08Q4/B0007_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/1. BatteryAgingARC-FY08Q4/B0018_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/2. BatteryAgingARC_25_26_27_28_P1/B0025_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/2. BatteryAgingARC_25_26_27_28_P1/B0026_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/2. BatteryAgingARC_25_26_27_28_P1/B0027_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/2. BatteryAgingARC_25_26_27_28_P1/B0028_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0025_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0026_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0027_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0028_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0029_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0030_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0031_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0032_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0033_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0034_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0036_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0038_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0039_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0040_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0041_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0042_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0043_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/3. BatteryAgingARC_25-44/B0044_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/4. BatteryAgingARC_45_46_47_48/B0045_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/4. BatteryAgingARC_45_46_47_48/B0046_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/4. BatteryAgingARC_45_46_47_48/B0047_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/4. BatteryAgingARC_45_46_47_48/B0048_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/5. BatteryAgingARC_49_50_51_52/B0049_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/5. BatteryAgingARC_49_50_51_52/B0050_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/5. BatteryAgingARC_49_50_51_52/B0051_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/5. BatteryAgingARC_49_50_51_52/B0052_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/6. BatteryAgingARC_53_54_55_56/B0053_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/6. BatteryAgingARC_53_54_55_56/B0054_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/6. BatteryAgingARC_53_54_55_56/B0055_selected_features.csv", "group_id": 2},
        {"path": f"{base_arc}/6. BatteryAgingARC_53_54_55_56/B0056_selected_features.csv", "group_id": 2},
    ]


def build_global_hf_dataset(csv_entries: list[dict]) -> hf_datasets.Dataset:
    frames = []
    for battery_id, entry in enumerate(csv_entries):
        path, group_id = entry["path"], entry["group_id"]
        if not os.path.exists(path):
            print(f"  [SKIP] {path}"); continue
        df = pd.read_csv(path)[["capacity_Ah"]].copy()
        df["battery_id"]  = battery_id
        df["group_id"]    = group_id
        df["cycle_idx"]   = np.arange(len(df))
        df["capacity_Ah"] = df["capacity_Ah"].astype(np.float32)
        frames.append(df)
    if not frames:
        raise RuntimeError("Nessun CSV caricato — controlla i percorsi.")
    combined = pd.concat(frames, ignore_index=True)
    label = {0: "room-temp", 1: "40C", 2: "ARC"}
    print(f"\n  Dataset globale: {len(combined):,} cicli | {combined['battery_id'].nunique()} batterie")
    for gid in sorted(combined["group_id"].unique()):
        sub = combined[combined["group_id"] == gid]
        print(f"    {label.get(gid,gid):>10}: {len(sub):>7} cicli | {sub['battery_id'].nunique()} batterie")
    return hf_datasets.Dataset.from_pandas(combined, preserve_index=False)


def build_partitioner(
    hf_dataset: hf_datasets.Dataset,
    num_clients: int,
    alpha: float,
    min_partition_size: int = 1,
) -> dict:
    """
    Ritorna dict {cid: hf_datasets.Dataset}.

    alpha=1.0 → Dirichlet su TUTTO il dataset (RW+ARC) tra tutti e 3 i client.
                Mixing completo, nessuna separazione tra dataset.

    alpha<1.0 → Two-level:
                Client 2 riceve ARC intero, fisso.
                Client 0 e 1 si dividono RW via Dirichlet(alpha).
    """
    df_all = hf_dataset.to_pandas()

    rw_df = df_all[df_all["group_id"] != 2].reset_index(drop=True)
    rw_hf = hf_datasets.Dataset.from_pandas(rw_df, preserve_index=False)

    if alpha >= 1.0:
        # Solo RW, tutti e 3 i client
        rw_part = DirichletPartitioner(
            num_partitions=num_clients,
            partition_by="group_id",
            alpha=alpha,
            min_partition_size=min_partition_size,
            self_balancing=False,
        )
        rw_part.dataset = rw_hf
        return {cid: rw_part.load_partition(cid) for cid in range(num_clients)}

    else:
        # Two-level: ARC fisso a client 2, RW tra client 0 e 1
        arc_df = df_all[df_all["group_id"] == 2].reset_index(drop=True)
        rw_part = DirichletPartitioner(
            num_partitions=num_clients - 1,
            partition_by="group_id",
            alpha=alpha,
            min_partition_size=min_partition_size,
            self_balancing=True,
        )
        rw_part.dataset = rw_hf
        return {
            0: rw_part.load_partition(0),
            1: rw_part.load_partition(1),
            2: hf_datasets.Dataset.from_pandas(arc_df, preserve_index=False),
        }


def log_partition_summary(partitions: dict, num_clients: int) -> None:
    label = {0: "room-temp", 1: "40C", 2: "ARC"}
    print(f"\n  Partizioni effettive:")
    for cid in range(num_clients):
        df         = partitions[cid].to_pandas()
        group_dist = df.groupby("group_id")["cycle_idx"].count().to_dict()
        n_bat      = df["battery_id"].nunique()
        dist_str   = " | ".join(f"{label.get(g,g)}: {c}" for g, c in sorted(group_dist.items()))
        print(f"  Client {cid}: {len(df):>7} cicli | {n_bat} batterie | [{dist_str}]")


class CapacityDataset(Dataset):
    def __init__(self, partition_df, n_past, m_future, split="train",
                 norm_min=None, norm_max=None):
        df = partition_df.sort_values(["battery_id", "cycle_idx"]).reset_index(drop=True)
        X_all, y_all = [], []
        min_seq = n_past + m_future + 1

        for _, group in df.groupby("battery_id", sort=False):
            cap       = group["capacity_Ah"].values.astype(np.float32)
            split_idx = int(len(cap) * 0.8)
            if split_idx < min_seq or (len(cap) - split_idx) < min_seq:
                continue
            _min = norm_min if norm_min is not None else float(cap[:split_idx].min())
            _max = norm_max if norm_max is not None else float(cap[:split_idx].max())
            portion  = cap[:split_idx] if split == "train" else cap[split_idx:]
            cap_norm = (portion - _min) / (_max - _min + 1e-8)
            for i in range(len(cap_norm) - n_past - m_future):
                X_all.append(cap_norm[i : i + n_past])
                y_all.append(cap_norm[i + n_past : i + n_past + m_future])

        if not X_all:
            raise ValueError(
                f"Nessuna sequenza per split='{split}'. "
                f"Batterie: {df['battery_id'].nunique()} | "
                f"Cicli: { {bid: len(g) for bid, g in df.groupby('battery_id')} }"
            )
        self.min = norm_min
        self.max = norm_max
        self.X = torch.from_numpy(np.array(X_all, dtype=np.float32)).unsqueeze(-1)
        self.y = torch.from_numpy(np.array(y_all, dtype=np.float32))

    def __len__(self):  return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]