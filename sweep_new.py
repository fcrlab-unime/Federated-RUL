"""
sweep.py -- 9 esperimenti FL + 1 standalone.

Standalone: training locale per client, partizionamento con alpha=0.1.

Usage:
  python sweep.py
  python sweep.py --dry-run
  python sweep.py --only fedprox_e5_alpha0.1
  python sweep.py --only standalone
  python sweep.py --resume
"""
from __future__ import annotations
import argparse, copy, os, time
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error

from run   import load_config, run, save_results
from data  import (get_all_csv_paths, build_global_hf_dataset,
                   build_partitioner, CapacityDataset)
from model import build_model


EXPERIMENTS = [
    {"experiment_name": "fedavg_e5_alpha1.0",  "mu": 0.0,  "epochs": 5, "alpha": 1.0},
    {"experiment_name": "fedavg_e5_alpha0.3",  "mu": 0.0,  "epochs": 5, "alpha": 0.3},
    {"experiment_name": "fedavg_e5_alpha0.1",  "mu": 0.0,  "epochs": 5, "alpha": 0.1},
    {"experiment_name": "fedprox_e5_alpha1.0", "mu": 0.01, "epochs": 5, "alpha": 1.0},
    {"experiment_name": "fedprox_e5_alpha0.3", "mu": 0.01, "epochs": 5, "alpha": 0.3},
    {"experiment_name": "fedprox_e5_alpha0.1", "mu": 0.01, "epochs": 5, "alpha": 0.1},
    {"experiment_name": "fedavg_e1_alpha1.0",  "mu": 0.0,  "epochs": 1, "alpha": 1.0},
    {"experiment_name": "fedavg_e1_alpha0.3",  "mu": 0.0,  "epochs": 1, "alpha": 0.3},
    {"experiment_name": "fedavg_e1_alpha0.1",  "mu": 0.0,  "epochs": 1, "alpha": 0.1},
    {"experiment_name": "standalone", "_mode": "standalone"},
]


def run_standalone(cfg: dict):
    """
    Training locale per ogni client, senza aggregazione federata.
    Partizionamento con alpha=0.1 (non-IID forte).
    """
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_epochs = cfg["num_rounds"] * cfg["epochs"]
    standalone_alpha = 0.1

    print(f"\n{'='*60}\n  Experiment : standalone")
    print(f"  local_epochs={total_epochs} | alpha={standalone_alpha} | device={device}")
    print(f"{'='*60}")

    csv_entries = get_all_csv_paths(cfg["base_rw"], cfg.get("base_arc", ""))
    hf_global   = build_global_hf_dataset(csv_entries)
    partitions  = build_partitioner(
        hf_global, cfg["num_clients"],
        alpha=standalone_alpha,
        min_partition_size=cfg.get("min_partition_size", 1),
    )

    client_results = []

    for cid in range(cfg["num_clients"]):
        print(f"\n  --- Client {cid} ---")
        df       = partitions[cid].to_pandas()
        model    = build_model(cfg, device)

        tr = CapacityDataset(df, cfg["n_past"], cfg["m_future"], split="train")
        te = CapacityDataset(df, cfg["n_past"], cfg["m_future"], split="test",
                             norm_params=tr.norm_params)

        trainloader = DataLoader(tr, batch_size=cfg["batch_size"],
                                 shuffle=True, drop_last=True)
        testloader  = DataLoader(te, batch_size=cfg["batch_size"], shuffle=False)

        criterion = torch.nn.HuberLoss(delta=0.5)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )

        model.train()
        log_every = max(1, total_epochs // 4)
        for ep in range(total_epochs):
            for X, y in trainloader:
                X, y = X.to(device), y.to(device)
                optimizer.zero_grad()
                criterion(model(X), y).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                optimizer.step()
            if (ep + 1) % log_every == 0:
                print(f"    epoch {ep+1}/{total_epochs}")

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for X, y in testloader:
                preds.append(model(X.to(device)).cpu().numpy())
                targets.append(y.numpy())
        preds, targets = np.concatenate(preds), np.concatenate(targets)
        mse  = float(mean_squared_error(targets, preds))
        rmse = float(np.sqrt(mse))
        mae  = float(mean_absolute_error(targets, preds))
        print(f"  Client {cid} | MSE={mse:.6f} RMSE={rmse:.6f} MAE={mae:.6f}")
        client_results.append({
            "client_id": cid, "mse": mse, "rmse": rmse,
            "mae": mae, "num_samples": len(te),
        })

    if not client_results:
        raise RuntimeError("Nessun client ha prodotto risultati.")

    total    = sum(r["num_samples"] for r in client_results)
    avg_mse  = sum(r["mse"]  * r["num_samples"] / total for r in client_results)
    avg_rmse = sum(r["rmse"] * r["num_samples"] / total for r in client_results)
    avg_mae  = sum(r["mae"]  * r["num_samples"] / total for r in client_results)
    print(f"\n  GLOBAL | MSE={avg_mse:.6f} RMSE={avg_rmse:.6f} MAE={avg_mae:.6f}")

    class _FakeStrategy:
        pass
    s = _FakeStrategy()
    s.global_history = {"round": [1], "mse": [avg_mse], "rmse": [avg_rmse], "mae": [avg_mae]}
    s.client_history = [{"round": 1, **r} for r in client_results]
    return s


def already_done(cfg):
    return os.path.isfile(
        os.path.join(cfg["results_dir"], cfg["experiment_name"], "global_metrics.csv"))


def last_metrics(gm):
    if gm.empty: return {}
    row = gm.iloc[-1]
    return {"final_mse":  row.get("mse"),
            "final_rmse": row.get("rmse"),
            "final_mae":  row.get("mae"),
            "rounds_run": len(gm)}


def run_sweep(base_cfg, experiments, dry_run=False, resume=False, only=None):
    exps = [copy.deepcopy(e) for e in experiments]
    if only:
        exps = [e for e in exps if e["experiment_name"] == only]
        if not exps:
            print(f"'{only}' non trovato. Disponibili: "
                  f"{[e['experiment_name'] for e in experiments]}")
            return pd.DataFrame()

    print(f"\nSweep: {len(exps)} esperimento/i\n")
    rows = []

    for idx, exp_def in enumerate(exps, 1):
        cfg  = copy.deepcopy(base_cfg)
        mode = exp_def.pop("_mode", "fl")
        cfg.update(exp_def)
        exp_def["_mode"] = mode
        name = cfg["experiment_name"]
        print(f"[{idx}/{len(exps)}] {name}  (mode={mode})")

        if dry_run:
            print(f"  { {k: cfg.get(k) for k in ('mu','epochs','alpha','num_rounds')} }\n")
            continue

        if resume and already_done(cfg):
            gm = pd.read_csv(
                os.path.join(cfg["results_dir"], name, "global_metrics.csv"))
            rows.append({"experiment": name, **last_metrics(gm), "status": "skipped"})
            print("  (skip)\n"); continue

        t0 = time.time()
        try:
            strategy = run_standalone(cfg) if mode == "standalone" else run(cfg)
            save_results(strategy, cfg)
            gm = pd.DataFrame(strategy.global_history)
            rows.append({"experiment": name, **last_metrics(gm),
                         "elapsed_s": round(time.time() - t0, 1), "status": "ok"})
        except Exception as exc:
            rows.append({"experiment": name, "error": str(exc), "status": "error"})
            print(f"  ERROR: {exc}")
        print()

    if not dry_run and rows:
        summary = pd.DataFrame(rows)
        os.makedirs(base_cfg["results_dir"], exist_ok=True)
        path = os.path.join(base_cfg["results_dir"], "sweep_summary.csv")
        summary.to_csv(path, index=False)
        print(f"Done. Summary -> {path}")
        cols = ["experiment", "final_mae", "final_rmse", "final_mse", "status"]
        print(summary[[c for c in cols if c in summary.columns]].to_string(index=False))
        return summary
    return pd.DataFrame()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config",  default="configs/base.yaml")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume",  action="store_true")
    p.add_argument("--only",    default=None)
    args = p.parse_args()
    run_sweep(load_config(args.config), EXPERIMENTS,
              args.dry_run, args.resume, args.only)