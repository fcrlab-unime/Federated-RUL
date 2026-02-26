import scipy.io
import numpy as np
import pandas as pd
import os


def nasa_ames_discharge_cycle_mean(mat_path, csv_path=None):

    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)

    # ultima chiave valida
    valid_keys = [k for k in mat.keys() if not k.startswith("__")]
    battery = mat[valid_keys[-1]]

    results = []
    cycle_index = 0

    for cycle in battery.cycle:

        if cycle.type.lower() != "discharge":
            continue

        cycle_index += 1
        data = cycle.data

        voltage = np.array(data.Voltage_measured).flatten()
        current = np.array(data.Current_measured).flatten()
        temperature = np.array(data.Temperature_measured).flatten()
        time = np.array(data.Time).flatten()

        capacity = getattr(data, "Capacity", np.nan)
        mask = voltage >= 2.7

        results.append({
            "Cycle_Index": cycle_index,

            # Medie coerenti con nomi originali
            "Voltage_measured_mean": np.mean(voltage),
            "Current_measured_mean": np.abs(np.mean(current)),
            "Temperature_measured_mean": np.mean(temperature),

            # Informazione temporale
            "Discharge_duration_s": time[-1] - time[0],

            # Capacity ufficiale NASA
            "Capacity": capacity,
            "Capacity_calculated" : -scipy.integrate.trapezoid(current[mask], time[mask]) / 3600,

            "Battery_ID": os.path.basename(mat_path)
        })

    df = pd.DataFrame(results)

    if csv_path is None:
        csv_path = os.path.splitext(mat_path)[0] + "_discharge_cycle_mean.csv"

    df.to_csv(csv_path, index=False)

    print("Salvato in:", csv_path)
    return csv_path

nasa_ames_discharge_cycle_mean("NASA datasets 2/2. BatteryAgingARC_25_26_27_28_P1/B0025.mat")