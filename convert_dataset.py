import os
import scipy.io
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid


def nasa_sequence_to_csv(mat_path, csv_path=None):

    mat = scipy.io.loadmat(mat_path)
    raw_data = mat['data'][0][0][0][0]
    df = pd.DataFrame(raw_data)

    # Flatten array MATLAB
    for col in df.columns:
        df[col] = df[col].apply(lambda x: np.array(x).flatten())

    # ===============================
    # Segmentazione cicli
    # ===============================
    cycle_index = 0
    df["cycle"] = 0
    current_type = df.loc[0, "type"]

    for i in range(1, len(df)):
        if ((current_type == "C" and df.loc[i, "type"] == "D") or
            (current_type == "D" and df.loc[i, "type"] == "C") or
            (current_type == "R" and df.loc[i, "type"] != "R")):
            cycle_index += 1
            current_type = df.loc[i, "type"]

        df.loc[i, "cycle"] = cycle_index

    results = []
    discharge_count = 0

    # ===============================
    # Estrazione sequenze discharge
    # ===============================
    for c in sorted(df["cycle"].unique()):

        cycle = df[df["cycle"] == c]

        if cycle["type"].iloc[0] != "D":
            continue

        discharge_count += 1

        voltage = np.hstack(cycle["voltage"].values)
        current = np.hstack(cycle["current"].values)
        temperature = np.hstack(cycle["temperature"].values)
        time = np.hstack(cycle["time"].values)

        capacity = trapezoid(current, time) / 3600

        results.append({
            "cycle_index": discharge_count,
            "discharge_duration_s": float(time[-1] - time[0]),
            "min_voltage_V": np.min(voltage).item(),
            "max_voltage_V": np.max(voltage).item(),
            "min_current_A": np.min(np.abs(current)).item(),
            "max_current_A": np.max(np.abs(current)).item(),
            "mean_temperature_C": np.mean(temperature).item(),
            "capacity_Ah": float(capacity),
            "battery_id": os.path.basename(mat_path).split(".")[0]
        })

    final_df = pd.DataFrame(results)

    if csv_path is None:
        csv_path = os.path.splitext(mat_path)[0] + "_sequence_cycles.csv"

    final_df.to_csv(csv_path, index=False)

    print("Salvato in:", csv_path)
    return csv_path


# ======================================================
# FUNZIONE CHE CONVERTE TUTTI I .mat NEL TREE
# ======================================================

def convert_all_nasa_mat(root_dir):

    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".mat"):

                mat_path = os.path.join(root, file)
                csv_path = os.path.splitext(mat_path)[0] + "_selected_cycles.csv"

                if os.path.exists(csv_path):
                    print(f"[SKIP] {csv_path} già esiste")
                    continue

                try:
                    print(f"[PROCESS] {mat_path}")
                    nasa_sequence_to_csv(mat_path, csv_path)
                except Exception as e:
                    print(f"[ERROR] {mat_path} -> {e}")
                    
convert_all_nasa_mat("NASA datasets")