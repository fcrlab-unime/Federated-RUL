import os
import scipy.io
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid


def nasa_ames_discharge_cycle_features(mat_path, csv_path=None):
    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)

    valid_keys = [k for k in mat.keys() if not k.startswith("__")]
    if len(valid_keys) != 1:
        raise ValueError(f"Struttura inattesa: chiavi = {valid_keys}")
    battery = mat[valid_keys[0]]

    if not hasattr(battery, "cycle"):
        raise ValueError("Non è un file NASA Ames compatibile")

    results = []

    for cycle in battery.cycle:
        cycle_type = str(cycle.type).strip().lower()
        if cycle_type != "discharge":
            continue

        data        = cycle.data
        voltage     = np.array(data.Voltage_measured).flatten()
        current     = np.array(data.Current_measured).flatten()
        temperature = np.array(data.Temperature_measured).flatten()
        time        = np.array(data.Time).flatten()

        # ── usa la capacità dichiarata dal dataset, non integrazione numerica ──
        capacity = float(np.array(data.Capacity).flatten()[0])

        results.append({
            "cycle_index":          len(results) + 1,
            "discharge_duration_s": float(time[-1] - time[0]),
            "min_voltage_V":        float(np.min(voltage)),
            "max_voltage_V":        float(np.max(voltage)),
            "min_current_A":        float(np.min(np.abs(current))),
            "max_current_A":        float(np.max(np.abs(current))),
            "mean_temperature_C":   float(np.mean(temperature)),
            "capacity_Ah":          float(capacity),
            "battery_id":           os.path.basename(mat_path).split(".")[0],
        })

    if not results:
        raise ValueError("Nessun ciclo di discharge trovato")

    final_df = pd.DataFrame(results)
    if csv_path is None:
        csv_path = os.path.splitext(mat_path)[0] + "_selected_features.csv"
    final_df.to_csv(csv_path, index=False)
    print(f"  Salvato: {csv_path}  ({len(final_df)} cicli)")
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