import scipy.io
import numpy as np
import pandas as pd
import os
from scipy.integrate import trapezoid


def nasa_cycle_features_from_mat(mat_path, csv_path=None):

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
    df["cycle_index"] = 0
    current_type = df.loc[0, "type"]

    for i in range(1, len(df)):
        if ((current_type == "C" and df.loc[i, "type"] == "D") or
            (current_type == "D" and df.loc[i, "type"] == "C") or
            (current_type == "R" and df.loc[i, "type"] != "R")):
            cycle_index += 1
            current_type = df.loc[i, "type"]

        df.loc[i, "cycle_index"] = cycle_index

    results = []
    discharge_capacities = []

    # ===============================
    # Estrazione feature
    # ===============================
    for c in sorted(df["cycle_index"].unique()):

        cycle = df[df["cycle_index"] == c]

        # Solo discharge
        if cycle["type"].iloc[0] != "D":
            continue

        voltage = np.hstack(cycle["voltage"].values)
        current = np.hstack(cycle["current"].values)
        temperature = np.hstack(cycle["temperature"].values)
        time = np.hstack(cycle["time"].values)

        capacity_ah = trapezoid(current, time) / 3600
        discharge_capacities.append(capacity_ah)

        results.append({
            "cycle_index": len(discharge_capacities),

            # Feature coerenti con nomi originali
            "discharge_duration_s": time[-1] - time[0],
            "voltage_max_V": np.max(voltage),
            "voltage_min_V": np.min(voltage),
            "current_mean_A": np.mean(current),
            "temperature_mean_C": np.mean(temperature),
            "capacity_Ah": capacity_ah,

            # Informazioni originali
            "comment": cycle["comment"].iloc[0],
            "battery_id": os.path.basename(mat_path).split(".")[0]
        })

    # ===============================
    # RUL coerente
    # ===============================

    final_df = pd.DataFrame(results)

    if csv_path is None:
        csv_path = os.path.splitext(mat_path)[0] + "_cycle_features.csv"

    final_df.to_csv(csv_path, index=False)

    print("Salvato in:", csv_path)
    return csv_path

nasa_cycle_features_from_mat("/Users/francescorusso/Desktop/Federated RUL/NASA datasets/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW11.mat")