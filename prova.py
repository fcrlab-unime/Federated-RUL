import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from CCN1D import CCN1D

class BatteryDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

        # reshape → (N, 1, 6)
        self.X = self.X.unsqueeze(1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def load_all_batteries(root_dir):

    X_all = []
    y_all = []

    for file in os.listdir(root_dir):
        if file.endswith(".npy"):
            data = np.load(os.path.join(root_dir, file), allow_pickle=True).item()
            X_all.append(data["X"])
            y_all.append(data["y"])

    X_all = np.vstack(X_all)
    y_all = np.hstack(y_all)

    return X_all, y_all


def train_model(root_dir="processed_npy_reduced"):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, y = load_all_batteries(root_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)   
    X_test = scaler.transform(X_test)         

    train_dataset = BatteryDataset(X_train, y_train)
    test_dataset = BatteryDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)

    model = CCN1D(
        input_channels=1,
        hidden_channels=32,
        num_layers=4,
        dropout=0.1,
        output_size=1
    ).to(device)

    criterion = nn.HuberLoss(delta=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 50

    for epoch in range(epochs):

        model.train()
        train_loss = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        preds = []
        targets = []

        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(device)
                outputs = model(X_batch)

                preds.extend(outputs.cpu().numpy())
                targets.extend(y_batch.numpy())

        preds = np.array(preds)
        targets = np.array(targets)

        rmse = np.sqrt(mean_squared_error(targets, preds))
        r2 = r2_score(targets, preds)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val RMSE: {rmse:.6f} | "
            f"Val R2: {r2:.4f}"
        )

    return model

if __name__ == "__main__":
    train_model("processed_npy_reduced")