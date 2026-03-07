"""
sweep.py -- Run the exact FL comparison experiments.

Experiments
-----------
  fedavg_e5    FedAvg,  E=5  (mu=0)
  fedprox_e5   FedProx, E=5  (mu=0.01)
  fedavg_e1    FedAvg,  E=1  (mu=0)
  standalone   Each client trains locally with no federation

Usage:
  python sweep.py                       # run all 4 experiments
  python sweep.py --dry-run             # print plan only
  python sweep.py --only fedprox_e5     # single experiment by name
  python sweep.py --resume              # skip already-completed runs

Output:
  results/
    sweep_summary.csv
    <experiment_name>/{global,client}_metrics.csv  config.yaml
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


# ─────────────────────────────────────────────────────────────────────────────
#  Experiment definitions  (each dict is merged ON TOP of base.yaml)
#  Use _mode="standalone" to run local-only training (no Flower).
# ─────────────────────────────────────────────────────────────────────────────

EXPERIMENTS = [
    # ── FedAvg E=5 ────────────────────────────────────────────────────────────
    {"experiment_name": "fedavg_e5_alpha1.0",  "mu": 0.0,  "epochs": 5, "alpha": 1.0},
    {"experiment_name": "fedavg_e5_alpha0.3",  "mu": 0.0,  "epochs": 5, "alpha": 0.3},
    {"experiment_name": "fedavg_e5_alpha0.1",  "mu": 0.0,  "epochs": 5, "alpha": 0.1},
    # ── FedProx E=5 ───────────────────────────────────────────────────────────
    {"experiment_name": "fedprox_e5_alpha1.0", "mu": 0.01, "epochs": 5, "alpha": 1.0},
    {"experiment_name": "fedprox_e5_alpha0.3", "mu": 0.01, "epochs": 5, "alpha": 0.3},
    {"experiment_name": "fedprox_e5_alpha0.1", "mu": 0.01, "epochs": 5, "alpha": 0.1},
    # ── FedAvg E=1 ────────────────────────────────────────────────────────────
    {"experiment_name": "fedavg_e1_alpha1.0",  "mu": 0.0,  "epochs": 1, "alpha": 1.0},
    {"experiment_name": "fedavg_e1_alpha0.3",  "mu": 0.0,  "epochs": 1, "alpha": 0.3},
    {"experiment_name": "fedavg_e1_alpha0.1",  "mu": 0.0,  "epochs": 1, "alpha": 0.1},
]


def already_done(cfg: dict) -> bool:
    p = os.path.join(cfg["results_dir"], cfg["experiment_name"], "global_metrics.csv")
    return os.path.isfile(p)


def last_metrics(gm: pd.DataFrame) -> dict:
    if gm.empty:
        return {}
    row = gm.iloc[-1]
    return {"final_mse": row.get("mse"), "final_rmse": row.get("rmse"),
            "final_mae": row.get("mae"), "rounds_run": len(gm)}


def run_sweep(base_cfg: dict, experiments: list,
              dry_run=False, resume=False, only=None):

    exps = [copy.deepcopy(e) for e in experiments]
    if only:
        exps = [e for e in exps if e["experiment_name"] == only]
        if not exps:
            avail = [e["experiment_name"] for e in experiments]
            print(f"Unknown experiment '{only}'. Available: {avail}")
            return pd.DataFrame()

    print(f"\nSweep plan: {len(exps)} experiment(s)\n")
    rows = []

    for idx, exp_def in enumerate(exps, 1):
        cfg  = copy.deepcopy(base_cfg)
        mode = exp_def.pop("_mode", "fl")
        cfg.update(exp_def)
        exp_def["_mode"] = mode 
        name = cfg["experiment_name"]

        print(f"[{idx}/{len(exps)}] {name}  (mode={mode})")

        if dry_run:
            params = {k: cfg.get(k) for k in ("mu", "epochs", "alpha", "num_rounds")}
            print(f"  params: {params}\n"); continue

        if resume and already_done(cfg):
            out = os.path.join(cfg["results_dir"], name)
            gm  = pd.read_csv(f"{out}/global_metrics.csv")
            rows.append({"experiment": name, **last_metrics(gm), "status": "skipped"})
            print("  (already done, skipping)\n"); continue

        t0 = time.time()
        try:
            strategy = run(cfg)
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
        print(f"All done.  Summary -> {path}")
        cols = ["experiment", "final_mae", "final_rmse", "final_mse", "status"]
        print(summary[[c for c in cols if c in summary.columns]].to_string(index=False))
        return summary
    return pd.DataFrame()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run FL comparison experiments")
    p.add_argument("--config",  default="configs/base.yaml")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the plan without running")
    p.add_argument("--resume",  action="store_true",
                   help="Skip runs that already have results on disk")
    p.add_argument("--only",    default=None, metavar="NAME",
                   help="Run a single named experiment, e.g. --only fedprox_e5")
    args = p.parse_args()

    run_sweep(
        base_cfg    = load_config(args.config),
        experiments = EXPERIMENTS,
        dry_run     = args.dry_run,
        resume      = args.resume,
        only        = args.only,
    )