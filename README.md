# Federated Learning for Battery RUL Prediction

## Obiettivo

Sviluppare un ambiente di **Federated Learning (FL)** per la predizione della **Remaining Useful Life (RUL)** di batterie agli ioni di litio, valutandone le performance in condizioni di dati **Non-IID** e con eterogeneità strutturale tra client.

Il task è formulato come un problema di **Time Series Forecasting**: dati gli ultimi `N` valori di capacità (in Ah), il modello predice i successivi `M` valori. L'unità temporale non è il tempo ma il **ciclo di scarica** — per ogni ciclo, la capacità è calcolata come integrale della corrente nel tempo.

---

## Dataset

### NASA RW (28 batterie)
Batterie cilindriche soggette a profili di scarica random walk.

| Gruppo | Batterie | Condizione | Cicli totali | Client |
|--------|----------|------------|-------------|--------|
| group_id=0 | RW1–RW20 | Room temperature | ~77k | 0 e 1 |
| group_id=1 | RW21–RW28 | 40°C | ~5k | 0 e 1 |

Preprocessati via `preprocess_rw.py`. I cicli di riferimento (`reference discharge`) sono identificati dal campo `comment == "reference discharge"` e usati per il calcolo della capacità.

### NASA ARC (32 batterie)
Batterie con cicli di carica/scarica standard, distribuite in 6 cartelle.

| Gruppo | Batterie | Cicli totali | Client |
|--------|----------|-------------|--------|
| group_id=2 | B0005–B0056 | ~2k | 2 |

Preprocessati via `preprocess_arc.py` usando il campo `Capacity` dichiarato nei file MATLAB.

---

## Architettura del progetto

```
/
├── data.py           # Caricamento CSV, build dataset, partitioner
├── model.py          # Architettura LSTM
├── strategy.py       # SaveMetricsStrategy (estende FedAvg)
├── run.py            # Singolo esperimento FL da YAML config
├── sweep.py          # Sweep completo (9 esperimenti)
├── configs/
│   └── base.yaml     # Configurazione base
└── results/
    ├── sweep_summary.csv
    └── <experiment_name>/
        ├── global_metrics.csv
        ├── client_metrics.csv
        └── config.yaml
```

---

## Partizionamento Non-IID

Il partizionamento è gestito da `build_partitioner()` in `data.py` tramite `DirichletPartitioner` di Flower.

### Logica a due livelli

**alpha = 1.0** → Solo dataset RW distribuito tra tutti e 3 i client via Dirichlet. Scenario quasi-IID: tutti i client vedono mix simili di room-temp e 40°C. ARC escluso.

**alpha = 0.3 / 0.1** → Schema a due livelli:
- **Client 2** riceve l'intero dataset ARC — fisso, invariante rispetto ad alpha
- **Client 0 e 1** si dividono il dataset RW via Dirichlet(alpha)
  - alpha=0.3 → dominanza moderata di un gruppo per client
  - alpha=0.1 → client 0 ≈ solo room-temp, client 1 ≈ solo 40°C

| Alpha | Client 0 | Client 1 | Client 2 |
|-------|----------|----------|----------|
| 1.0 | RW (mix equilibrato) | RW (mix equilibrato) | RW (mix equilibrato) |
| 0.3 | RW (dominanza room-temp) | RW (dominanza 40°C) | ARC (fisso) |
| 0.1 | RW (quasi solo room-temp) | RW (quasi solo 40°C) | ARC (fisso) |

> **Nota `self_balancing`**: con `self_balancing=True` (default attuale), Flower bilancia i totali per partizione indipendentemente da alpha, riducendo l'effetto di quantity imbalance. Con `self_balancing=False`, alpha controlla sia la distribuzione delle classi che la quantità di dati.

---

## Modello

**LSTM** con architettura:
- Input: sequenza di `n_past=10` valori di capacità normalizzata, shape `(batch, 10, 1)`
- Hidden layers: 2 layer LSTM con `hidden_size=64`
- Dropout: 0.2
- Output: `m_future=5` valori futuri di capacità normalizzata

La normalizzazione avviene **per batteria** sul training set (80% dei cicli), con `cap_min` e `cap_max` calcolati sui cicli di training e riusati sul test set.

---

## Training

### Loss
**Huber Loss** con `delta=0.5` — robusta agli outlier rispetto a MSE, meno sensibile al rumore di misura della capacità.

### Ottimizzatore
Adam con `lr=0.001`, `weight_decay=0.0001`, gradient clipping a `1.0`.

### FedProx
Il termine prossimale è:

```
loss = huber_loss + (mu/2) * Σ ||w_k - w_global||²
```

Con `mu=0` si riduce a FedAvg standard.

---

## Esperimenti (sweep)

9 esperimenti totali definiti in `sweep.py`:

| Esperimento | Algoritmo | Epoche locali (E) | Alpha | mu |
|------------|-----------|-------------------|-------|-----|
| fedavg_e5_alpha1.0 | FedAvg | 5 | 1.0 | 0.0 |
| fedavg_e5_alpha0.3 | FedAvg | 5 | 0.3 | 0.0 |
| fedavg_e5_alpha0.1 | FedAvg | 5 | 0.1 | 0.0 |
| fedprox_e5_alpha1.0 | FedProx | 5 | 1.0 | 0.01 |
| fedprox_e5_alpha0.3 | FedProx | 5 | 0.3 | 0.01 |
| fedprox_e5_alpha0.1 | FedProx | 5 | 0.1 | 0.01 |
| fedavg_e1_alpha1.0 | FedAvg | 1 | 1.0 | 0.0 |
| fedavg_e1_alpha0.3 | FedAvg | 1 | 0.3 | 0.0 |
| fedavg_e1_alpha0.1 | FedAvg | 1 | 0.1 | 0.0 |

Tutti i run usano `T=100` round di comunicazione e `num_clients=3`.

---

## Configurazione (`base.yaml`)

```yaml
seed: 42
num_clients: 3
num_rounds: 100
fraction_fit: 1.0       # frazione client selezionati per training
fraction_evaluate: 1.0

mu: 0.01                # proximal term FedProx (0.0 = FedAvg)
alpha: 1.0              # eterogeneità Dirichlet
min_partition_size: 1

epochs: 5               # epoche locali per round
batch_size: 16
learning_rate: 0.001
weight_decay: 0.0001
grad_clip: 1.0

n_past: 10              # lunghezza finestra input
m_future: 5             # orizzonte di predizione

hidden_size: 64
num_layers: 2
dropout: 0.2

base_rw:  "NASA datasets"
base_arc: "NASA datasets 2"
results_dir: "results"
num_cpus_per_client: 1
```

---

## Utilizzo

### Singolo esperimento
```bash
python run.py --config configs/base.yaml
python run.py --config configs/base.yaml --override mu=0.01 alpha=0.1 epochs=1
```

### Sweep completo
```bash
python sweep.py                              # tutti gli esperimenti
python sweep.py --dry-run                    # mostra il piano senza eseguire
python sweep.py --only fedprox_e5_alpha0.1   # singolo esperimento
python sweep.py --resume                     # salta run già completati
```

---

## Output

Per ogni esperimento vengono salvati:

**`global_metrics.csv`** — metriche aggregate per round:
```
round, mse, rmse, mae
```

**`client_metrics.csv`** — metriche per client per round:
```
round, client_id, mse, rmse, mae, num_samples
```

**`config.yaml`** — copia della configurazione usata.

**`results/sweep_summary.csv`** — riepilogo finale di tutti gli esperimenti.

---

## Dipendenze

```
torch
flwr
flwr-datasets
datasets          # HuggingFace
scikit-learn
pandas
numpy
pyyaml
```
