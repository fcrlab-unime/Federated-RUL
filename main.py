import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error
import flwr as fl
from flwr.common import Context

# ── NEW: Flower datasets + DirichletPartitioner ───────────────────────────────
import datasets as hf_datasets
from flwr_datasets.partitioner import DirichletPartitioner
# ─────────────────────────────────────────────────────────────────────────────

N_PAST      = 10
M_FUTURE    = 5
BATCH_SIZE  = 16
EPOCHS      = 5
NUM_ROUNDS  = 100
MU          = 0.01
ALPHA       = 0.5          # Dirichlet concentration: lower → more heterogeneous
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_RW  = "NASA datasets"
BASE_ARC = "NASA datasets 2"

# Full flat list of all CSV paths with their dataset group label
ALL_CSV_PATHS = [
    # ── group 0 (room-temp, many cycles) ───────────────────────────────────
    f"{BASE_RW}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW9_selected_cycles.csv",
    f"{BASE_RW}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW10_selected_cycles.csv",
    f"{BASE_RW}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW11_selected_cycles.csv",
    f"{BASE_RW}/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW12_selected_cycles.csv",
    f"{BASE_RW}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW1_selected_cycles.csv",
    f"{BASE_RW}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW2_selected_cycles.csv",
    f"{BASE_RW}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW7_selected_cycles.csv",
    f"{BASE_RW}/Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW8_selected_cycles.csv",
    f"{BASE_RW}/RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW17_selected_cycles.csv",
    f"{BASE_RW}/RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW18_selected_cycles.csv",
    # ── group 1 (40 °C) ────────────────────────────────────────────────────
    f"{BASE_RW}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW21_selected_cycles.csv",
    f"{BASE_RW}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW22_selected_cycles.csv",
    f"{BASE_RW}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW23_selected_cycles.csv",
    f"{BASE_RW}/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW24_selected_cycles.csv",
    f"{BASE_RW}/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW25_selected_cycles.csv",
    f"{BASE_RW}/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW26_selected_cycles.csv",
    # ── group 2 (ARC dataset) ──────────────────────────────────────────────
    f"{BASE_ARC}/1. BatteryAgingARC-FY08Q4/B0005_selected_features.csv",
    f"{BASE_ARC}/1. BatteryAgingARC-FY08Q4/B0006_selected_features.csv",
    f"{BASE_ARC}/1. BatteryAgingARC-FY08Q4/B0007_selected_features.csv",
    f"{BASE_ARC}/1. BatteryAgingARC-FY08Q4/B0018_selected_features.csv",
]

NUM_CLIENTS = 3 

def build_global_hf_dataset(csv_paths: list[str]) -> hf_datasets.Dataset:
    frames = []
    for battery_id, path in enumerate(csv_paths):
        if not os.path.exists(path):
            print(f"[SKIP] {path}")
            continue
        df = pd.read_csv(path)[["capacity_Ah"]].copy()
        df["battery_id"] = battery_id          # label for Dirichlet partitioning
        df["cycle_idx"]  = np.arange(len(df))  # preserve temporal order
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined["capacity_Ah"] = combined["capacity_Ah"].astype(np.float32)
    print(f"\nGlobal dataset: {len(combined)} cycles "
          f"from {combined['battery_id'].nunique()} batteries")
    return hf_datasets.Dataset.from_pandas(combined, preserve_index=False)


hf_global = build_global_hf_dataset(ALL_CSV_PATHS)

dirichlet_partitioner = DirichletPartitioner(
    num_partitions=NUM_CLIENTS,
    partition_by="battery_id",   # column used as class label
    alpha=ALPHA,
    min_partition_size=N_PAST + M_FUTURE + 1,  # at least one sequence per client
    self_balancing=True,
)
dirichlet_partitioner.dataset = hf_global


for cid in range(NUM_CLIENTS):
    part = dirichlet_partitioner.load_partition(cid)
    battery_counts = pd.Series(part["battery_id"]).value_counts().to_dict()
    print(f"Client {cid}: {len(part)} cicli | batterie: {battery_counts}")

class CapacityDataset(Dataset):
    """
    Builds sliding-window sequences from a DataFrame that may contain cycles
    from multiple batteries.  Temporal order is preserved *within* each battery
    (battery_id + cycle_idx are used to sort before windowing).
    """

    def __init__(self, partition_df: pd.DataFrame, n_past: int, m_future: int,
                 split: str = "train", norm_min=None, norm_max=None):

        # Sort so that sequences respect the original cycle order inside each battery
        df = (partition_df
              .sort_values(["battery_id", "cycle_idx"])
              .reset_index(drop=True))

        X_all, y_all = [], []

        for battery_id, group in df.groupby("battery_id", sort=False):
            cap = group["capacity_Ah"].values.astype(np.float32)
            split_idx = int(len(cap) * 0.8)

            # Compute normalisation stats from the training portion only
            if norm_min is None or norm_max is None:
                train_cap = cap[:split_idx]
                _min = float(train_cap.min())
                _max = float(train_cap.max())
            else:
                _min, _max = norm_min, norm_max

            portion = cap[:split_idx] if split == "train" else cap[split_idx:]
            if len(portion) < n_past + m_future:
                continue

            cap_norm = (portion - _min) / (_max - _min + 1e-8)
            for i in range(len(cap_norm) - n_past - m_future):
                X_all.append(cap_norm[i : i + n_past])
                y_all.append(cap_norm[i + n_past : i + n_past + m_future])

        if not X_all:
            raise ValueError(f"Nessuna sequenza costruita per split='{split}'.")

        # Normalisation bounds exposed so test split can reuse train stats
        # (here stored as means of per-battery stats; a single global norm
        #  can be passed in explicitly via norm_min / norm_max if preferred)
        self.min = norm_min
        self.max = norm_max

        X = np.array(X_all, dtype=np.float32)
        y = np.array(y_all, dtype=np.float32)

        self.X = torch.from_numpy(X).unsqueeze(-1)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────────────────────────────────────
#  Model
# ─────────────────────────────────────────────────────────────────────────────

class BatteryRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2,
                 dropout=0.2, output_size=M_FUTURE):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size),
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


# ─────────────────────────────────────────────────────────────────────────────
#  Flower client (FedProx)
# ─────────────────────────────────────────────────────────────────────────────

class FedProxClient(fl.client.NumPyClient):
    def __init__(self, model, trainloader, testloader, mu):
        self.model       = model
        self.trainloader = trainloader
        self.testloader  = testloader
        self.mu          = mu
        self.criterion   = nn.HuberLoss(delta=0.5)
        self.optimizer   = torch.optim.Adam(
            self.model.parameters(), lr=1e-3, weight_decay=1e-4
        )

    def get_parameters(self, config):
        return [v.cpu().numpy() for v in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = {
            k: torch.tensor(v)
            for k, v in zip(self.model.state_dict().keys(), parameters)
        }
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        global_model = copy.deepcopy(self.model)
        for p in global_model.parameters():
            p.requires_grad = False

        self.model.train()
        for _ in range(EPOCHS):
            for X, y in self.trainloader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                self.optimizer.zero_grad()

                task_loss = self.criterion(self.model(X), y)
                prox_term = sum(
                    (w - wg).norm(2) ** 2
                    for w, wg in zip(
                        self.model.parameters(), global_model.parameters()
                    )
                )
                loss = task_loss + (self.mu / 2) * prox_term
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

        return self.get_parameters(config), len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for X, y in self.testloader:
                preds.append(self.model(X.to(DEVICE)).cpu().numpy())
                targets.append(y.numpy())
        preds   = np.concatenate(preds)
        targets = np.concatenate(targets)
        mse  = mean_squared_error(targets, preds)
        rmse = np.sqrt(mse)
        mae  = mean_absolute_error(targets, preds)
        return float(mse), len(targets), {"rmse": float(rmse), "mae": float(mae)}


# ─────────────────────────────────────────────────────────────────────────────
#  Strategy
# ─────────────────────────────────────────────────────────────────────────────

class SaveMetricsStrategy(fl.server.strategy.FedAvg):
    def __init__(self):
        super().__init__()
        self.global_history = {"round": [], "mse": [], "rmse": [], "mae": []}
        self.client_history = []

    def aggregate_evaluate(self, rnd, results, failures):
        if not results:
            return None, {}

        total_examples = sum(r.num_examples for _, r in results)
        mse = rmse = mae = 0.0

        for client_proxy, res in results:
            w    = res.num_examples / total_examples
            mse  += res.loss            * w
            rmse += res.metrics["rmse"] * w
            mae  += res.metrics["mae"]  * w

            self.client_history.append({
                "round":       rnd,
                "client_id":   client_proxy.cid,
                "mse":         res.loss,
                "rmse":        res.metrics["rmse"],
                "mae":         res.metrics["mae"],
                "num_samples": res.num_examples,
            })

        self.global_history["round"].append(rnd)
        self.global_history["mse"].append(mse)
        self.global_history["rmse"].append(rmse)
        self.global_history["mae"].append(mae)

        print(f"\nROUND {rnd} GLOBAL | "
              f"MSE: {mse:.6f} | RMSE: {rmse:.6f} | MAE: {mae:.6f}")

        return mse, {"rmse": rmse, "mae": mae}


# ─────────────────────────────────────────────────────────────────────────────
#  client_fn  — now uses DirichletPartitioner instead of client_csv_dict
# ─────────────────────────────────────────────────────────────────────────────

def client_fn(context: Context):
    cid = int(context.node_config["partition-id"])

    # Load this client's Dirichlet partition as a pandas DataFrame
    partition    = dirichlet_partitioner.load_partition(cid)
    partition_df = partition.to_pandas()

    model = BatteryRNN(output_size=M_FUTURE).to(DEVICE)

    train_dataset = CapacityDataset(partition_df, N_PAST, M_FUTURE, split="train")
    test_dataset  = CapacityDataset(
        partition_df, N_PAST, M_FUTURE, split="test",
        norm_min=train_dataset.min,
        norm_max=train_dataset.max,
    )

    trainloader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )
    testloader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    return FedProxClient(model, trainloader, testloader, mu=MU).to_client()


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\nFedProx + DirichletPartitioner | alpha={ALPHA} | mu={MU} | "
          f"rounds={NUM_ROUNDS} | epochs={EPOCHS} | device={DEVICE}\n")

    strategy = SaveMetricsStrategy()

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        ray_init_args={"include_dashboard": False, "ignore_reinit_error": True},
    )

    pd.DataFrame(strategy.global_history).to_csv(
        "global_metrics_5_avg_.csv", index=False
    )
    pd.DataFrame(strategy.client_history).to_csv(
        "client_metrics.csv", index=False
    )