"""
convert_mae.py
--------------
Converte MAE normalizzato in MAE in cicli, sia aggregato che per client.

Per ogni esperimento:
  1. Rilegge il config salvato → ricostruisce il partizionamento (stesso seed)
  2. Per ogni client → ricava le batterie assegnate → calcola cap_range e deg_rate medi
  3. mae_cycles = mae_norm * cap_range / deg_rate  (media pesata per batteria)

Usage:
  python convert_mae.py
  python convert_mae.py --results_dir results --config configs/base.yaml
"""
from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd
import yaml

from data  import get_all_csv_paths, build_global_hf_dataset, build_partitioner
from run   import set_seed


def battery_stats_from_csv(csv_path: str) -> dict | None:
    """
    cap_min/max sul primo 80% (coerente con CapacityDataset), deg_rate sull'intera serie.

    RW (colonna is_reference presente): usa solo i reference discharge.
    ARC (no is_reference): usa tutti i cicli.
    """
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path).dropna(subset=["capacity_Ah"])
    if len(df) < 2:
        return None

    if "is_reference" in df.columns:
        ref_df = df[df["is_reference"] == True]
        if len(ref_df) < 2:
            return None
        cap = ref_df["capacity_Ah"].values.astype(float)
    else:
        cap = df["capacity_Ah"].values.astype(float)

    split_idx = int(len(cap) * 0.8)
    if split_idx < 1:
        return None
    cap_min   = float(cap[:split_idx].min())
    cap_max   = float(cap[:split_idx].max())
    cap_range = cap_max - cap_min
    deg_rate  = (cap[0] - cap[-1]) / len(cap)
    return {"cap_range": cap_range, "deg_rate": deg_rate, "n_cycles": len(cap)}


def build_battery_stats_map(cfg: dict) -> dict[int, dict]:
    """Ritorna {battery_id: stats} per tutte le batterie del config."""
    entries = get_all_csv_paths(cfg["base_rw"], cfg.get("base_arc", ""))
    result  = {}
    for bid, entry in enumerate(entries):
        stats = battery_stats_from_csv(entry["path"])
        if stats:
            result[bid] = stats
    return result


def mae_to_cycles(mae_norm: float, battery_ids: list[int],
                  stats_map: dict[int, dict]) -> dict:
    """
    Converte mae_norm in cicli usando le statistiche delle batterie assegnate al client.
    Media pesata per numero di cicli.
    """
    rows = []
    for bid in battery_ids:
        s = stats_map.get(bid)
        if s is None or s["deg_rate"] <= 0 or s["cap_range"] <= 0:
            continue
        mae_ah     = mae_norm * s["cap_range"]
        mae_cycles = mae_ah / s["deg_rate"]
        rows.append({"mae_cycles": mae_cycles, "n_cycles": s["n_cycles"]})

    if not rows:
        return {"mae_cycles": float("nan"), "n_batteries": 0}

    df      = pd.DataFrame(rows)
    weights = df["n_cycles"] / df["n_cycles"].sum()
    return {
        "mae_cycles":  float((df["mae_cycles"] * weights).sum()),
        "n_batteries": len(df),
    }


def rebuild_partitions(cfg: dict) -> dict[int, list[int]]:
    """
    Riesegue il partizionamento con lo stesso seed → {cid: [battery_id, ...]}
    """
    set_seed(cfg.get("seed", 42))
    entries   = get_all_csv_paths(cfg["base_rw"], cfg.get("base_arc", ""))
    hf_global = build_global_hf_dataset(entries)
    partitions = build_partitioner(
        hf_global, cfg["num_clients"], cfg["alpha"],
        cfg.get("min_partition_size", 1),
    )
    return {
        cid: sorted(part.to_pandas()["battery_id"].unique().tolist())
        for cid, part in partitions.items()
    }


def convert_experiment(exp_dir: str, stats_map: dict) -> dict | None:
    gm_path  = os.path.join(exp_dir, "global_metrics.csv")
    cm_path  = os.path.join(exp_dir, "client_metrics.csv")
    cfg_path = os.path.join(exp_dir, "config.yaml")

    if not all(os.path.exists(p) for p in [gm_path, cm_path, cfg_path]):
        return None

    gm  = pd.read_csv(gm_path)
    cm  = pd.read_csv(cm_path)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    if gm.empty or cm.empty:
        return None

    final_round     = int(gm["round"].iloc[-1])
    final_mae_norm  = float(gm["mae"].iloc[-1])
    cm_final        = cm[cm["round"] == final_round]

    print(f"  Ricostruzione partizioni per {cfg.get('experiment_name','?')} "
          f"(alpha={cfg.get('alpha')}, seed={cfg.get('seed',42)})...")
    try:
        cid_to_batteries = rebuild_partitions(cfg)
    except Exception as e:
        print(f"  [WARN] Partizionamento fallito: {e} — uso stats globali")
        all_bids         = list(stats_map.keys())
        cid_to_batteries = {cid: all_bids for cid in range(cfg["num_clients"])}

    all_bids   = [bid for bids in cid_to_batteries.values() for bid in bids]
    global_conv = mae_to_cycles(final_mae_norm, all_bids, stats_map)

    result = {
        "experiment":           cfg.get("experiment_name"),
        "final_round":          final_round,
        "mae_norm_global":      round(final_mae_norm, 6),
        "mae_cycles_global":    round(global_conv["mae_cycles"], 1),
        "n_batteries_global":   global_conv["n_batteries"],
    }

    for cid in range(cfg["num_clients"]):
        row = cm_final[cm_final["client_id"] == str(cid)]
        if row.empty:
            row = cm_final[cm_final["client_id"] == cid]
        if row.empty:
            continue

        client_mae_norm = float(row["mae"].iloc[-1])
        bids            = cid_to_batteries.get(cid, [])
        conv            = mae_to_cycles(client_mae_norm, bids, stats_map)

        result[f"mae_norm_client{cid}"]    = round(client_mae_norm, 6)
        result[f"mae_cycles_client{cid}"]  = round(conv["mae_cycles"], 1)
        result[f"n_batteries_client{cid}"] = conv["n_batteries"]

        print(f"    Client {cid}: MAE_norm={client_mae_norm:.5f} → "
              f"MAE_cycles={conv['mae_cycles']:.1f} "
              f"({conv['n_batteries']} batterie)")

    return result


def convert_all(results_dir: str, base_cfg: dict) -> pd.DataFrame:
    stats_map = build_battery_stats_map(base_cfg)
    print(f"Statistiche caricate: {len(stats_map)} batterie\n")

    rows = []
    for exp_name in sorted(os.listdir(results_dir)):
        exp_dir = os.path.join(results_dir, exp_name)
        if not os.path.isdir(exp_dir):
            continue
        print(f"[{exp_name}]")
        result = convert_experiment(exp_dir, stats_map)
        if result:
            rows.append(result)
            print(f"  GLOBAL → MAE_cycles={result['mae_cycles_global']:.1f}\n")
        else:
            print(f"  [SKIP] file mancanti\n")

    if not rows:
        print("Nessun esperimento convertito.")
        return pd.DataFrame()

    summary = pd.DataFrame(rows)
    out     = os.path.join(results_dir, "mae_cycles_summary.csv")
    summary.to_csv(out, index=False)
    print(f"Salvato: {out}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--config",      default="configs/base.yaml")
    args = p.parse_args()

    with open(args.config) as f:
        base_cfg = yaml.safe_load(f)

    convert_all(args.results_dir, base_cfg)