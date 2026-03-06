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

    # ── Segmentazione cicli ───────────────────────────────────────────────────
    # Nuovo ciclo ogni volta che cambia il tipo di operazione
    cycle_index = 0
    df["cycle"] = 0
    for i in range(1, len(df)):
        if df.loc[i, "type"] != df.loc[i-1, "type"]:
            cycle_index += 1
        df.loc[i, "cycle"] = cycle_index

    results = []
    discharge_count = 0

    # ── Estrazione cicli discharge ────────────────────────────────────────────
    for c in sorted(df["cycle"].unique()):

        cycle = df[df["cycle"] == c]

        if cycle["type"].iloc[0] != "D":
            continue

        voltage     = np.hstack(cycle["voltage"].values)
        current     = np.hstack(cycle["current"].values)
        temperature = np.hstack(cycle["temperature"].values)
        time        = np.hstack(cycle["time"].values)

        if not np.all(np.diff(time) >= 0):
            print(f"  [WARN] time non monotono nel ciclo {c}, skip")
            continue

        # ── flag reference discharge ──────────────────────────────────────────
        # I reference discharge sono identificati dal campo comment.
        # Sono scariche a corrente costante 2A fino a 3.2V, eseguite
        # ogni ~50 cicli RW per misurare la vera capacità della batteria.
        comment      = str(cycle["comment"].iloc[0]).strip()
        if comment not in ("['discharge (random walk)']", "['reference discharge']"):
            continue
        is_reference = (comment == "['reference discharge']")
        

        capacity = trapezoid(np.abs(current), time) / 3600

        discharge_count += 1
        results.append({
            "cycle_index":          discharge_count,
            "discharge_duration_s": float(time[-1] - time[0]),
            "min_voltage_V":        float(np.min(voltage)),
            "max_voltage_V":        float(np.max(voltage)),
            "min_current_A":        float(np.min(np.abs(current))),
            "max_current_A":        float(np.max(np.abs(current))),
            "mean_temperature_C":   float(np.mean(temperature)),
            "capacity_Ah":          float(capacity),
            "is_reference":         bool(is_reference),
            "comment":              comment,
            "battery_id":           os.path.basename(mat_path).split(".")[0],
        })

    final_df = pd.DataFrame(results)

    if csv_path is None:
        csv_path = os.path.splitext(mat_path)[0] + "_selected_cycles.csv"

    final_df.to_csv(csv_path, index=False)

    n_ref = final_df["is_reference"].sum()
    print(f"  Salvato: {csv_path}  "
          f"({len(final_df)} cicli totali, {n_ref} reference discharge)")
    return csv_path


# ── Conversione massiva ───────────────────────────────────────────────────────

def convert_all_nasa_mat(root_dir):

    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".mat"):

                mat_path = os.path.join(root, file)
                csv_path = os.path.splitext(mat_path)[0] + "_selected_cycles.csv"

                """if os.path.exists(csv_path):
                    print(f"[SKIP] {csv_path} già esiste")
                    continue"""

                try:
                    print(f"[PROCESS] {mat_path}")
                    nasa_sequence_to_csv(mat_path, csv_path)
                except Exception as e:
                    print(f"[ERROR] {mat_path} -> {e}")


convert_all_nasa_mat("NASA datasets")