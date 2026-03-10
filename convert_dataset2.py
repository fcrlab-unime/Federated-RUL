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
            "rul":                  0,   # calcolato dopo
        })

    if not results:
        raise ValueError("Nessun ciclo di discharge trovato")

    final_df = pd.DataFrame(results)

    # ── Calcolo RUL ───────────────────────────────────────────────────────────
    # EOL per batteria = primo ciclo * 0.70
    # Se EOL non raggiunto → rul = 0 per tutti (batteria ancora in vita)
    first_capacity = 2
    eol_threshold  = first_capacity * 0.70

    below_eol = final_df[final_df["capacity_Ah"] < eol_threshold]

    print(f"  Cap. iniziale: {first_capacity:.4f} Ah  |  "
          f"EOL threshold: {eol_threshold:.4f} Ah")

    if below_eol.empty:
        # EOL non raggiunto → stima per regressione lineare su tutti i cicli
        x = final_df["cycle_index"].values.astype(float)
        y = final_df["capacity_Ah"].values.astype(float)
        b, a = np.polyfit(x, y, 1)   # capacity = a + b * cycle_index
        if b >= 0:
            eol_cycle_est = int(x[-1] * 2)
            print(f"  [WARN] Degrado non monotono (b={b:.6f}), "
                  f"stima conservativa eol_cycle={eol_cycle_est}")
        else:
            eol_cycle_est = int((eol_threshold - a) / b)
            print(f"  [STIMA] EOL non raggiunto → "
                  f"eol_cycle stimato={eol_cycle_est} (regressione lineare)")
        final_df["rul"] = (eol_cycle_est - final_df["cycle_index"]).clip(lower=0)
    else:
        eol_cycle = int(below_eol.iloc[0]["cycle_index"])
        final_df["rul"] = (eol_cycle - final_df["cycle_index"]).clip(lower=0)
        n_zero = (final_df["rul"] == 0).sum()
        print(f"  EOL al cycle_index={eol_cycle} | {n_zero} cicli a rul=0")

    if csv_path is None:
        csv_path = os.path.splitext(mat_path)[0].split("_selected")[0] + "_rul.csv"

    final_df.to_csv(csv_path, index=False)
    print(f"  Salvato: {csv_path}  ({len(final_df)} cicli)")
    return csv_path


def convert_all_ames_mat(root_dir):
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".mat"):
                mat_path = os.path.join(root, file)
                csv_path = os.path.splitext(mat_path)[0].split("_selected")[0] + "_rul.csv"
                try:
                    print(f"[PROCESS AMES] {mat_path}")
                    nasa_ames_discharge_cycle_features(mat_path, csv_path)
                except Exception as e:
                    print(f"[SKIP] {mat_path} -> {e}")


convert_all_ames_mat("NASA datasets 2")