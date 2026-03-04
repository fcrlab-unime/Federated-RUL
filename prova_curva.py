import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error

def load_and_split(battery_files, train_ratio=0.8):

    X_train_list, y_train_list = [], []
    X_val_list,   y_val_list   = [], []

    for file in battery_files:
        data = np.load(file, allow_pickle=True).item()
        X = data["X"]  
        y = data["y"]

        n = len(X)
        split = max(1, int(n * train_ratio))

        X_train_list.append(X[:split])
        y_train_list.append(y[:split])
        X_val_list.append(X[split:])
        y_val_list.append(y[split:])

    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    X_val   = np.concatenate(X_val_list,   axis=0)
    y_val   = np.concatenate(y_val_list,   axis=0)

    return X_train, y_train, X_val, y_val

class BatteryDataset(Dataset):
    def __init__(self, X, y, x_mean=None, x_std=None, y_mean=None, y_std=None):

        if x_mean is not None and x_std is not None:
            self.X_mean = x_mean
            self.X_std  = x_std
        else:
            self.X_mean = X.mean(axis=(0, 1), keepdims=True)
            self.X_std  = X.std(axis=(0, 1),  keepdims=True) + 1e-8

        X_norm = (X - self.X_mean) / self.X_std

        if y_mean is not None and y_std is not None:
            self.y_mean = y_mean
            self.y_std  = y_std
        else:
            self.y_mean = y.mean()
            self.y_std  = y.std() + 1e-8

        y_norm = (y - self.y_mean) / self.y_std

        self.X = torch.tensor(X_norm, dtype=torch.float32)
        self.y = torch.tensor(y_norm, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class BatteryRNN(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super().__init__()

        self.rnn = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        out = out.mean(dim=1)
        return self.fc(out)

def train_model(model, train_loader, val_loader, epochs=50, lr=1e-3,
                device="cpu", patience=10, save_path="best_model.pt"):

    criterion = nn.HuberLoss(delta=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_rmse         = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):

        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            y_pred = model(X_batch).squeeze()
            loss = criterion(y_pred, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_pred  = model(X_batch).squeeze().cpu().numpy()
                val_preds.extend(np.atleast_1d(y_pred))
                val_true.extend(y_batch.numpy())

        y_mean = train_loader.dataset.y_mean
        y_std  = train_loader.dataset.y_std

        val_preds_real = np.array(val_preds) * y_std + y_mean
        val_true_real  = np.array(val_true)  * y_std + y_mean

        rmse = np.sqrt(mean_squared_error(val_true_real, val_preds_real))
        mae  = np.mean(np.abs(val_preds_real - val_true_real))

        print(f"Epoch {epoch:03d}/{epochs} | "
              f"Train Loss: {np.mean(train_losses):.4f} | "
              f"Val RMSE: {rmse:.4f} Ah | MAE: {mae:.4f} Ah | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        scheduler.step(rmse)

        if rmse < best_rmse:
            best_rmse         = rmse
            epochs_no_improve = 0
            torch.save({
                "epoch":             epoch,
                "model_state_dict":  model.state_dict(),
                "val_rmse":          best_rmse,
                "y_mean":            y_mean,
                "y_std":             y_std,
                "x_mean":            train_loader.dataset.X_mean,
                "x_std":             train_loader.dataset.X_std,
            }, save_path)
            print(f"  → Miglior modello salvato (RMSE: {best_rmse:.4f} Ah)")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\nEarly stopping a epoch {epoch}.")
                break

    print(f"\nMiglior Val RMSE: {best_rmse:.4f} Ah")
    return best_rmse


if __name__ == "__main__":

    all_files = [
        "processed_npy/RW1.npy",
        "processed_npy/RW12.npy",
        "processed_npy/RW20.npy",
    ]

    X_train, y_train, X_val, y_val = load_and_split(all_files, train_ratio=0.8)
    print(f"Train: {len(X_train)} cicli | Val: {len(X_val)} cicli")

    train_dataset = BatteryDataset(X_train, y_train)
    val_dataset   = BatteryDataset(
        X_val, y_val,
        x_mean=train_dataset.X_mean,
        x_std=train_dataset.X_std,
        y_mean=train_dataset.y_mean,
        y_std=train_dataset.y_std,
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    input_size = X_train.shape[2]
    print(f"Input size: {input_size} feature | Seq len: {X_train.shape[1]} punti")

    model = BatteryRNN(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.3
    ).to(device)

    print(f"Parametri totali: {sum(p.numel() for p in model.parameters()):,}")

    train_model(
        model,
        train_loader,
        val_loader,
        epochs=50,
        lr=1e-3,
        device=device,
        patience=10,
        save_path="best_battery_model.pt"
    )