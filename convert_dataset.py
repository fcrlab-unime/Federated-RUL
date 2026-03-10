import os
import scipy.io
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid


def nasa_sequence_to_csv(mat_path, csv_path=None):

    mat = scipy.io.loadmat(mat_path)
    raw_data = mat['data'][0][0][0][0]
    df = pd.DataFrame(raw_data)

    for col in df.columns:
        df[col] = df[col].apply(lambda x: np.array(x).flatten())

    # ── Segmentazione cicli ───────────────────────────────────────────────────
    cycle_index = 0
    df["cycle"] = 0
    for i in range(1, len(df)):
        if df.loc[i, "type"] != df.loc[i-1, "type"]:
            cycle_index += 1
        df.loc[i, "cycle"] = cycle_index

    results = []
    discharge_count = 0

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
            "rul":                  0,   # calcolato dopo, in cicli totali
        })

    final_df = pd.DataFrame(results)

    # ── Calcolo RUL in cicli ──────────────────────────────────────────────────
    # Soglia EOL per batteria = primo reference discharge * 0.70
    # RUL[i] = (eol_cycle_index - cycle_index[i]) per tutti i cicli
    # Se EOL non raggiunto → warning, RUL = 0 per tutti
    ref_df = final_df[final_df["is_reference"]].copy()

    if ref_df.empty:
        print(f"  [WARN] Nessun reference discharge in {os.path.basename(mat_path)}")
    else:
        first_ref_capacity = 2.2
        eol_threshold      = first_ref_capacity * 0.70

        below_eol = ref_df[ref_df["capacity_Ah"] < eol_threshold]

        print(f"  Cap. iniziale: {first_ref_capacity:.4f} Ah  |  "
              f"EOL threshold: {eol_threshold:.4f} Ah")

        ref_indices = final_df[final_df["is_reference"]].index

        if below_eol.empty:
            # EOL non raggiunto → stima per regressione lineare sui reference
            x = ref_df["cycle_index"].values.astype(float)
            y = ref_df["capacity_Ah"].values.astype(float)
            b, a = np.polyfit(x, y, 1)   # capacity = a + b * cycle_index
            if b >= 0:
                # degrado non monotono: usa doppio dell'ultimo ciclo come stima conservativa
                eol_cycle_est = int(x[-1] * 2)
                print(f"  [WARN] Degrado non monotono (b={b:.6f}), "
                      f"stima conservativa eol_cycle={eol_cycle_est}")
            else:
                eol_cycle_est = int((eol_threshold - a) / b)
                print(f"  [STIMA] EOL non raggiunto → "
                      f"eol_cycle stimato={eol_cycle_est} (regressione lineare)")
            final_df.loc[ref_indices, "rul"] = (
                eol_cycle_est - final_df.loc[ref_indices, "cycle_index"]
            ).clip(lower=0)
        else:
            # EOL raggiunto → usa il ciclo reale
            eol_cycle = int(below_eol.iloc[0]["cycle_index"])
            final_df.loc[ref_indices, "rul"] = (
                eol_cycle - final_df.loc[ref_indices, "cycle_index"]
            ).clip(lower=0)
            n_ref_eol = (final_df.loc[ref_indices, "rul"] == 0).sum()
            print(f"  EOL al cycle_index={eol_cycle} | "
                  f"{n_ref_eol} reference già a RUL=0")

    if csv_path is None:
        csv_path = os.path.splitext(mat_path)[0].split("_selected")[0] + "_rul.csv"

    final_df.to_csv(csv_path, index=False)

    n_ref = final_df["is_reference"].sum()
    print(f"  Salvato: {csv_path}  "
          f"({len(final_df)} cicli totali, {n_ref} reference discharge)")
    return csv_path


def convert_all_nasa_mat(root_dir):
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".mat"):
                mat_path = os.path.join(root, file)
                csv_path = os.path.splitext(mat_path)[0].split("_selected")[0] + "_rul.csv"
                try:
                    print(f"[PROCESS] {mat_path}")
                    nasa_sequence_to_csv(mat_path, csv_path)
                except Exception as e:
                    print(f"[ERROR] {mat_path} -> {e}")


convert_all_nasa_mat("NASA datasets")