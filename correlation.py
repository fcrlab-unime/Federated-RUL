import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('NASA datasets/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW25_cycle_features_2.csv')

cols_to_corr = [
    "cycle_index","discharge_duration_s","current_A","temperature_mean_C","capacity_Ah"
]
df_numeric = df[cols_to_corr]

corr_matrix = df_numeric.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)

plt.title('Matrice di Correlazione - Parametri Batteria')
plt.show()

print("Correlazione della Capacità (Ah) con le altre variabili:")
print(corr_matrix['capacity_Ah'].sort_values(ascending=False))