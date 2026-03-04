import os
import pandas as pd


def count_cycles_in_csv(csv_path):

    df = pd.read_csv(csv_path)

    if "cycle_index" not in df.columns:
        print(f"[SKIP] {csv_path} → manca colonna 'cycle_index'")
        return None

    cycle_count = int(df["cycle_index"].max())

    return cycle_count


def count_cycles_in_all_csv(root_dir):

    output_txt = os.path.join(root_dir, "cycle_summary.txt")

    # Puliamo il file se esiste già
    with open(output_txt, "w") as f:
        f.write("=== RIEPILOGO CICLI CSV ===\n\n")

    total_files = 0
    total_cycles = 0

    for root, dirs, files in os.walk(root_dir):
        for file in files:

            if not file.endswith(".csv"):
                continue
            
            if not ("selected_cycles" in file or "selected_features" in file):
                continue

            csv_path = os.path.join(root, file)
            relative_path = os.path.relpath(csv_path, root_dir)

            count = count_cycles_in_csv(csv_path)

            if count is not None:
                print(f"{file} → {count} cicli di scarica")

                with open(output_txt, "a") as f:
                    f.write(f"{relative_path} → {count} cicli\n")

                total_files += 1
                total_cycles += count

    # Scriviamo anche un riepilogo finale
    with open(output_txt, "a") as f:
        f.write("\n=== TOTALE ===\n")
        f.write(f"File analizzati: {total_files}\n")
        f.write(f"Totale cicli: {total_cycles}\n")

    print(f"\n[OK] Riepilogo salvato in: {output_txt}")


if __name__ == "__main__":
    count_cycles_in_all_csv(".")