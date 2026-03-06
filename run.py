"""
run.py  –  Run a single federated experiment from a YAML config.

Usage:
  python run.py --config configs/base.yaml
  python run.py --config configs/base.yaml --override mu=0.1 alpha=0.1

Output:
  results/<experiment_name>/global_metrics.csv
  results/<experiment_name>/client_metrics.csv
  results/<experiment_name>/config.yaml

Fix vs previous version
-----------------------
* partition_dfs pre-loaded before Ray starts: DirichletPartitioner is NOT
  Ray-serialisable and was causing the simulation crash.
* client_resources passed explicitly to start_simulation.
* num_cpus_per_client added to base.yaml (default 1).
"""
from __future__ import annotations
import argparse, copy, os, shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
import flwr as fl
from flwr.common import Context
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error

from data     import (get_all_csv_paths, build_global_hf_dataset,
                      build_partitioner, log_partition_summary, CapacityDataset)
from model    import build_model
from strategy import SaveMetricsStrategy


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── FedProx client ────────────────────────────────────────────────────────────

class FedProxClient(fl.client.NumPyClient):
    def __init__(self, model, trainloader, testloader, cfg, device):
        self.model       = model
        self.trainloader = trainloader
        self.testloader  = testloader
        self.cfg         = cfg
        self.device      = device
        self.criterion   = nn.HuberLoss(delta=0.5)
        self.optimizer   = torch.optim.Adam(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )

    def get_parameters(self, config):
        return [v.cpu().numpy() for v in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        sd = {k: torch.tensor(v)
              for k, v in zip(self.model.state_dict().keys(), parameters)}
        self.model.load_state_dict(sd, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        global_model = copy.deepcopy(self.model)
        for p in global_model.parameters():
            p.requires_grad = False
        self.model.train()
        for _ in range(self.cfg["epochs"]):
            for X, y in self.trainloader:
                X, y = X.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                task_loss = self.criterion(self.model(X), y)
                # mu=0 -> FedAvg; mu>0 -> FedProx
                if self.cfg["mu"] > 0:
                    prox = sum(
                        (w - wg).norm(2) ** 2
                        for w, wg in zip(
                            self.model.parameters(), global_model.parameters()
                        )
                    )
                    loss = task_loss + (self.cfg["mu"] / 2) * prox
                else:
                    loss = task_loss
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["grad_clip"])
                self.optimizer.step()
        return self.get_parameters(config), len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for X, y in self.testloader:
                preds.append(self.model(X.to(self.device)).cpu().numpy())
                targets.append(y.numpy())
        preds   = np.concatenate(preds)
        targets = np.concatenate(targets)
        mse  = float(mean_squared_error(targets, preds))
        rmse = float(np.sqrt(mse))
        mae  = float(mean_absolute_error(targets, preds))
        return mse, len(targets), {"rmse": rmse, "mae": mae}


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def apply_overrides(cfg: dict, overrides: list) -> dict:
    for item in overrides:
        key, raw = item.split("=", 1)
        for cast in (int, float, str):
            try:
                cfg[key] = cast(raw); break
            except ValueError:
                continue
        print(f"  [override] {key} = {cfg[key]!r}")
    return cfg


def make_client_fn(partition_dfs: dict, cfg: dict, device):
    """
    Riceve {cid: DataFrame} già caricato in memoria (non il partitioner).
    Il DirichletPartitioner non è serializzabile da Ray: passarlo nella
    closure causa il crash della simulazione.
    """
    def client_fn(context: Context):
        cid = int(context.node_config["partition-id"])
        df  = partition_dfs[cid]
        m   = build_model(cfg, device)
        tr  = CapacityDataset(df, cfg["n_past"], cfg["m_future"], split="train")
        te  = CapacityDataset(df, cfg["n_past"], cfg["m_future"], split="test",
                              norm_min=tr.min, norm_max=tr.max)
        return FedProxClient(
            m,
            DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True,  drop_last=True),
            DataLoader(te, batch_size=cfg["batch_size"], shuffle=False),
            cfg, device,
        ).to_client()
    return client_fn


def run(cfg: dict) -> SaveMetricsStrategy:
    """Core simulation — importabile da sweep.py."""
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}\n  Experiment : {cfg['experiment_name']}")
    print(f"  mu={cfg['mu']} | alpha={cfg['alpha']} | rounds={cfg['num_rounds']}")
    print(f"{'='*60}")

    csv_paths   = get_all_csv_paths(cfg["base_rw"], cfg["base_arc"])
    hf_global   = build_global_hf_dataset(csv_paths)
    partitioner = build_partitioner(
        hf_global, cfg["num_clients"], cfg["alpha"], cfg["min_partition_size"]
    )
    log_partition_summary(partitioner, cfg["num_clients"])

    # Pre-carica tutti i DataFrame prima di avviare Ray.
    # La closure passata a start_simulation deve contenere solo oggetti
    # serializzabili: dict di DataFrame lo sono, il partitioner no.
    partition_dfs = {
        cid: partitioner.load_partition(cid).to_pandas()
        for cid in range(cfg["num_clients"])
    }

    strategy = SaveMetricsStrategy(cfg["fraction_fit"], cfg["fraction_evaluate"])

    fl.simulation.start_simulation(
        client_fn=make_client_fn(partition_dfs, cfg, device),
        num_clients=cfg["num_clients"],
        config=fl.server.ServerConfig(num_rounds=cfg["num_rounds"]),
        strategy=strategy,
        client_resources={
            "num_cpus": cfg.get("num_cpus_per_client", 1),
            "num_gpus": 0.0,
        },
        ray_init_args={"include_dashboard": False, "ignore_reinit_error": True},
    )
    return strategy


def save_results(strategy, cfg: dict, config_path=None) -> str:
    out = os.path.join(cfg["results_dir"], cfg["experiment_name"])
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(strategy.global_history).to_csv(f"{out}/global_metrics.csv", index=False)
    pd.DataFrame(strategy.client_history).to_csv(f"{out}/client_metrics.csv",  index=False)
    dest = f"{out}/config.yaml"
    if config_path and os.path.exists(config_path):
        shutil.copy(config_path, dest)
    else:
        with open(dest, "w") as f:
            yaml.dump(cfg, f)
    print(f"  Results -> {out}/")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config",   default="configs/base.yaml")
    p.add_argument("--override", nargs="*", default=[], metavar="key=value",
                   help="Override config fields: --override mu=0.05 alpha=0.1")
    args = p.parse_args()
    cfg  = apply_overrides(load_config(args.config), args.override or [])
    save_results(run(cfg), cfg, args.config)