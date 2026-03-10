"""
centralized.py
--------------
Training centralizzato su tutto il dataset RW (room-temp + 40C).
Predizione dei prossimi m_future valori di capacità.

Usage:
  python centralized.py
  python centralized.py --config configs/base.yaml
"""
from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, ConcatDataset
from sklearn.metrics import mean_squared_error, mean_absolute_error

from data  import get_all_csv_paths, CapacityDataset
from model import build_model


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def load_rw_dataframes(cfg: dict) -> list[pd.DataFrame]:
    """Carica tutti i CSV RW (group_id 0 e 1), esclude ARC."""
    entries = get_all_csv_paths(cfg["base_rw"], cfg.get("base_arc", ""))
    frames  = []
    for battery_id, entry in enumerate(entries):
        if entry["group_id"] == 2:
            continue  # skip ARC
        path = entry["path"]
        if not os.path.exists(path):
            print(f"  [SKIP] {path}")
            continue
        df = pd.read_csv(path)[["capacity_Ah"]].copy()
        df["battery_id"] = battery_id
        df["group_id"]   = entry["group_id"]
        df["cycle_idx"]  = range(len(df))
        df["capacity_Ah"] = df["capacity_Ah"].astype("float32")
        frames.append(df)
    return frames


def run_centralized(cfg: dict) -> dict:
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_epochs = cfg["num_rounds"] * cfg["epochs"]

    print(f"\n{'='*60}")
    print(f"  Centralized training — tutto il dataset RW")
    print(f"  epochs={total_epochs} | n_past={cfg['n_past']} | "
          f"m_future={cfg['m_future']} | device={device}")
    print(f"{'='*60}\n")

    # ── carica tutti i DataFrame RW in un unico DataFrame ────────────────────
    frames = load_rw_dataframes(cfg)
    if not frames:
        raise RuntimeError("Nessun CSV RW caricato.")
    all_df = pd.concat(frames, ignore_index=True)
    print(f"  Dataset: {len(all_df):,} cicli | "
          f"{all_df['battery_id'].nunique()} batterie\n")

    # ── costruisce i dataset ─────────────────────────────────────────────────
    train_ds = CapacityDataset(all_df, cfg["n_past"], cfg["m_future"], split="train")
    test_ds  = CapacityDataset(all_df, cfg["n_past"], cfg["m_future"], split="test",
                               norm_params=train_ds.norm_params)

    print(f"  Train sequences : {len(train_ds):,}")
    print(f"  Test  sequences : {len(test_ds):,}\n")

    trainloader = DataLoader(train_ds, batch_size=cfg["batch_size"],
                             shuffle=True, drop_last=True)
    testloader  = DataLoader(test_ds,  batch_size=cfg["batch_size"], shuffle=False)

    # ── modello, loss, optimizer ─────────────────────────────────────────────
    model     = build_model(cfg, device)
    criterion = nn.HuberLoss(delta=0.5)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=cfg["learning_rate"],
                                 weight_decay=cfg["weight_decay"])

    # ── early stopping ───────────────────────────────────────────────────────
    patience      = cfg.get("patience", 10)
    min_delta     = cfg.get("min_delta", 1e-6)
    best_val_loss = float("inf")
    best_weights  = None
    no_improve    = 0

    # ── training ─────────────────────────────────────────────────────────────
    log_every = max(1, total_epochs // 10)
    for ep in range(1, total_epochs + 1):
        model.train()
        epoch_loss = 0.0
        for X, y in trainloader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            epoch_loss += loss.item()

        # ── validation loss per early stopping ───────────────────────────────
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X, y in testloader:
                val_loss += criterion(model(X.to(device)), y.to(device)).item()
        val_loss /= len(testloader)

        if ep % log_every == 0:
            print(f"  Epoch {ep:>4}/{total_epochs} | "
                  f"train_loss={epoch_loss/len(trainloader):.6f} | "
                  f"val_loss={val_loss:.6f}")

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_weights  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\n  [EarlyStopping] stop all'epoca {ep} "
                      f"(no improvement for {patience} epochs, "
                      f"best_val_loss={best_val_loss:.6f})")
                break

    # ripristina i pesi migliori
    if best_weights is not None:
        model.load_state_dict(best_weights)

    # ── valutazione ──────────────────────────────────────────────────────────
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for X, y in testloader:
            preds.append(model(X.to(device)).cpu().numpy())
            targets.append(y.numpy())

    preds   = np.concatenate(preds)
    targets = np.concatenate(targets)
    mse     = float(mean_squared_error(targets, preds))
    rmse    = float(np.sqrt(mse))
    mae     = float(mean_absolute_error(targets, preds))

    # ── conversione MAE → cicli RUL ──────────────────────────────────────────
    entries  = get_all_csv_paths(cfg["base_rw"], cfg.get("base_arc", ""))
    cycle_rows = []
    for entry in entries:
        if entry["group_id"] == 2:
            continue  # skip ARC
        path = entry["path"]
        if not os.path.exists(path):
            continue
        df_bat = pd.read_csv(path).dropna(subset=["capacity_Ah"])
        # RW: usa solo reference discharge
        if "is_reference" in df_bat.columns:
            df_bat = df_bat[df_bat["is_reference"] == True]
        if len(df_bat) < 2:
            continue
        cap       = df_bat["capacity_Ah"].values.astype(float)
        split_idx = int(len(cap) * 0.8)
        cap_range = float(cap[:split_idx].max() - cap[:split_idx].min())
        deg_rate  = (cap[0] - cap[-1]) / len(cap)
        if deg_rate <= 0 or cap_range <= 0:
            continue
        mae_ah     = mae * cap_range
        mae_cycles = mae_ah / deg_rate
        cycle_rows.append({"mae_cycles": mae_cycles, "n_cycles": len(cap)})

    if cycle_rows:
        df_conv  = pd.DataFrame(cycle_rows)
        weights  = df_conv["n_cycles"] / df_conv["n_cycles"].sum()
        mae_cycles_mean = float((df_conv["mae_cycles"] * weights).sum())
        mae_cycles_std  = float(df_conv["mae_cycles"].std())
    else:
        mae_cycles_mean = float("nan")
        mae_cycles_std  = float("nan")

    print(f"\n  ── Risultati ──────────────────────────────")
    print(f"  MSE        = {mse:.6f}")
    print(f"  RMSE       = {rmse:.6f}")
    print(f"  MAE (norm) = {mae:.6f}")
    print(f"  MAE (cicli)= {mae_cycles_mean:.1f} ± {mae_cycles_std:.1f}")
    print(f"  {'─'*42}\n")

    return {"mse": mse, "rmse": rmse, "mae": mae,
            "mae_cycles_mean": mae_cycles_mean,
            "mae_cycles_std":  mae_cycles_std}


def save_results(metrics: dict, cfg: dict) -> None:
    out = os.path.join(cfg["results_dir"], "centralized")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(f"{out}/metrics.csv", index=False)
    with open(f"{out}/config.yaml", "w") as f:
        yaml.dump(cfg, f)
    print(f"  Results -> {out}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    metrics = run_centralized(cfg)
    save_results(metrics, cfg)