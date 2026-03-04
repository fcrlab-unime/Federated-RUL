import os
import scipy.io
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid


def nasa_ames_discharge_cycle_features(mat_path, csv_path=None):

    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)

    valid_keys = [k for k in mat.keys() if not k.startswith("__")]
    battery = mat[valid_keys[-1]]

    # sicurezza: verifica struttura Ames
    if not hasattr(battery, "cycle"):
        raise ValueError("Non è un file NASA Ames compatibile")

    results = []
    discharge_capacities = []

    for cycle in battery.cycle:

        if cycle.type.lower() != "discharge":
            continue

        data = cycle.data

        voltage = np.array(data.Voltage_measured).flatten()
        current = np.array(data.Current_measured).flatten()
        temperature = np.array(data.Temperature_measured).flatten()
        time = np.array(data.Time).flatten()

        mask = voltage >= 2.7
        capacity_calculated = -trapezoid(current[mask], time[mask]) / 3600

        discharge_capacities.append(capacity_calculated)

        results.append({
            "cycle_index": len(discharge_capacities),
            "discharge_duration_s": float(time[-1] - time[0]),
            "min_voltage_V": np.min(voltage).item(),
            "max_voltage_V": np.max(voltage).item(),
            "min_current_A": np.min(np.abs(current)).item(),
            "max_current_A": np.max(np.abs(current)).item(),
            "mean_temperature_C": np.mean(temperature).item(),
            "capacity_Ah": float(capacity_calculated),
            "battery_id": os.path.basename(mat_path).split(".")[0]
        })

    if len(results) == 0:
        raise ValueError("Nessun ciclo di discharge trovato")

    final_df = pd.DataFrame(results)

    if csv_path is None:
        csv_path = os.path.splitext(mat_path)[0] + "_selected_features.csv"

    final_df.to_csv(csv_path, index=False)

    print("Salvato in:", csv_path)
    return csv_path


# ======================================================
# CONVERSIONE MASSIVA NASA AMES
# ======================================================

def convert_all_ames_mat(root_dir):

    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".mat"):

                mat_path = os.path.join(root, file)
                csv_path = os.path.splitext(mat_path)[0] + "_selected_features.csv"

                """if os.path.exists(csv_path):
                    print(f"[SKIP] {csv_path} già esiste")
                    continue"""

                try:
                    print(f"[PROCESS AMES] {mat_path}")
                    nasa_ames_discharge_cycle_features(mat_path, csv_path)

                except Exception as e:
                    # Silenziosamente ignora file non Ames
                    print(f"[SKIP] {mat_path} -> {e}")
                    
convert_all_ames_mat("NASA datasets 2")