import os
import pandas as pd
import numpy as np


def reduce_csv_to_npy(csv_path, output_root):

    df = pd.read_csv(csv_path)

    required_columns = [
        "cycle_index",
        "discharge_duration_s",
        "min_voltage_V",
        "max_voltage_V",
        "min_current_A",
        "max_current_A",
        "mean_temperature_C",
        "capacity_Ah",
        "battery_id"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Colonna mancante: {col}")

    # ==============================
    # FEATURES (X)
    # ==============================
    feature_columns = [
        "discharge_duration_s",
        "min_voltage_V",
        "max_voltage_V",
        "min_current_A",
        "max_current_A",
        "mean_temperature_C"
    ]

    X_cycles = df[feature_columns].values.astype(np.float32)
    y_cycles = df["capacity_Ah"].values.astype(np.float32)
    cycle_indices = df["cycle_index"].values.astype(np.int32)

    battery_id = df["battery_id"].iloc[0]

    os.makedirs(output_root, exist_ok=True)
    save_path = os.path.join(output_root, f"{battery_id}.npy")

    np.save(save_path, {
        "X": X_cycles,
        "y": y_cycles,
        "cycle_index": cycle_indices
    })

    print(f"[OK] Salvata batteria {battery_id} → {save_path}")
    print("Shape X:", X_cycles.shape)
    print("Shape y:", y_cycles.shape)



def reduce_all_csv_to_battery_npy(root_dir, output_root="processed_npy_reduced"):

    for root, dirs, files in os.walk(root_dir):
        for file in files:

            if not file.endswith(".csv"):
                continue

            if not ("selected_cycles" in file or "selected_features" in file):
                continue

            csv_path = os.path.join(root, file)

            try:
                print(f"[PROCESS] {csv_path}")
                reduce_csv_to_npy(csv_path, output_root)
            except Exception as e:
                print(f"[SKIP] {csv_path} -> {e}")
                

reduce_all_csv_to_battery_npy(".")