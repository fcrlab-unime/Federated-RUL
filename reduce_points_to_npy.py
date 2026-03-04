import os
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d


def reduce_battery_to_npy(csv_path, output_root, n_points=200):

    df = pd.read_csv(csv_path)

    if "voltage_V" in df.columns:
        df["voltage_V"] = df["voltage_V"].apply(eval)
    if "current_A" in df.columns:
        df["current_A"] = df["current_A"].apply(eval)
    if "temperature_C" in df.columns:
        df["temperature_C"] = df["temperature_C"].apply(eval)

    X_cycles = []
    y_cycles = []
    cycle_indices = []

    for _, row in df.iterrows():

        voltage = np.array(row["voltage_V"])
        current = np.abs(np.array(row["current_A"]))
        duration = row["discharge_duration_s"]
        capacity = row["capacity_Ah"]
        cycle_index = row["cycle_index"]

        original_len = len(voltage)

        if original_len >= n_points and original_len > 1:

            time_original = np.linspace(0, duration, original_len)
            new_time = np.linspace(0, duration, n_points)

            f_voltage = interp1d(time_original, voltage, kind="linear")
            f_current = interp1d(time_original, current, kind="linear")

            voltage_new = f_voltage(new_time)
            current_new = f_current(new_time)

            if "temperature_C" in df.columns:
                temp = np.array(row["temperature_C"])
                f_temp = interp1d(time_original, temp, kind="linear")
                temperature_new = f_temp(new_time)
                features = np.stack([voltage_new, current_new, temperature_new], axis=1)
            else:
                features = np.stack([voltage_new, current_new], axis=1)

        else:

            voltage_new = np.zeros(n_points)
            current_new = np.zeros(n_points)

            voltage_new[:original_len] = voltage
            current_new[:original_len] = current

            if "temperature_C" in df.columns:
                temp = np.array(row["temperature_C"])
                temperature_new = np.zeros(n_points)
                temperature_new[:original_len] = temp
                features = np.stack([voltage_new, current_new, temperature_new], axis=1)
            else:
                features = np.stack([voltage_new, current_new], axis=1)

        X_cycles.append(features.astype(np.float32))
        y_cycles.append(np.float32(capacity))
        cycle_indices.append(cycle_index)

    X_cycles = np.array(X_cycles)
    y_cycles = np.array(y_cycles)
    cycle_indices = np.array(cycle_indices)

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


def reduce_all_csv_to_battery_npy(root_dir, output_root="processed_npy", n_points=200):

    for root, dirs, files in os.walk(root_dir):
        for file in files:

            if not file.endswith(".csv"):
                continue

            if not ("sequence_cycles" in file or "cycle_features" in file):
                continue

            csv_path = os.path.join(root, file)

            try:
                print(f"[PROCESS] {csv_path}")
                reduce_battery_to_npy(csv_path, output_root, n_points)
            except Exception as e:
                print(f"[SKIP] {csv_path} -> {e}")


reduce_all_csv_to_battery_npy(".", output_root="processed_npy", n_points=200)