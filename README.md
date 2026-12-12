# Federated Learning for Battery RUL Prediction

## Objective

Develop a **Federated Learning (FL)** environment for predicting the **Remaining Useful Life (RUL)** of lithium-ion batteries, and evaluate its performance under **Non-IID** data conditions and with structural heterogeneity across clients.

The task is formulated as a **Time Series Forecasting** problem: given the last `N` capacity values (in Ah), the model predicts the next `M` values. The time unit is not time itself but the **discharge cycle**: for each cycle, capacity is computed as the integral of current over time.

---

## Dataset

### NASA RW (28 batteries)
Cylindrical batteries subjected to random walk discharge profiles.

| Group | Batteries | Condition | Total cycles | Client |
|--------|----------|------------|-------------|--------|
| group_id=0 | RW1–RW20 | Room temperature | ~77k | 0 and 1 |
| group_id=1 | RW21–RW28 | 40°C | ~5k | 0 and 1 |

Preprocessed via `preprocess_rw.py`. Reference cycles (`reference discharge`) are identified by the field `comment == "reference discharge"` and used to compute capacity.

### NASA ARC (32 batteries)
Batteries with standard charge/discharge cycles, spread across 6 folders.

| Group | Batteries | Total cycles | Client |
|--------|----------|-------------|--------|
| group_id=2 | B0005–B0056 | ~2k | 2 |

Preprocessed via `preprocess_arc.py` using the `Capacity` field declared in the MATLAB files.

---

## Project structure

```
/
├── data.py           # CSV loading, dataset building, partitioner
├── model.py          # LSTM architecture
├── strategy.py       # SaveMetricsStrategy (extends FedAvg)
├── run.py            # Single FL experiment from YAML config
├── sweep.py          # Full sweep (9 experiments)
├── configs/
│   └── base.yaml     # Base configuration
└── results/
    ├── sweep_summary.csv
    └── <experiment_name>/
        ├── global_metrics.csv
        ├── client_metrics.csv
        └── config.yaml
```

---

## Non-IID partitioning

Partitioning is handled by `build_partitioner()` in `data.py` using Flower's `DirichletPartitioner`.

### Two-level logic

**alpha = 1.0** → Only the RW dataset, distributed across all 3 clients via Dirichlet. Quasi-IID scenario: all clients see similar mixes of room-temperature and 40°C data. ARC is excluded.

**alpha = 0.3 / 0.1** → Two-level scheme:
- **Client 2** receives the entire ARC dataset (fixed, independent of alpha)
- **Clients 0 and 1** split the RW dataset via Dirichlet(alpha)
  - alpha=0.3 → moderate dominance of one group per client
  - alpha=0.1 → client 0 ≈ room-temperature only, client 1 ≈ 40°C only

| Alpha | Client 0 | Client 1 | Client 2 |
|-------|----------|----------|----------|
| 1.0 | RW (balanced mix) | RW (balanced mix) | RW (balanced mix) |
| 0.3 | RW (room-temp dominant) | RW (40°C dominant) | ARC (fixed) |
| 0.1 | RW (almost only room-temp) | RW (almost only 40°C) | ARC (fixed) |

---

## Model

**LSTM** with the following architecture:
- Input: sequence of `n_past=10` normalized capacity values, shape `(batch, 10, 1)`
- Hidden layers: 2 LSTM layers with `hidden_size=64`
- Dropout: 0.2
- Output: `m_future=5` future normalized capacity values

Normalization is done **per battery** on the training set (80% of cycles), with `cap_min` and `cap_max` computed on the training cycles and reused on the test set.

---

## Training

### Loss
**Huber Loss** with `delta=0.5`: more robust to outliers than MSE and less sensitive to capacity measurement noise.

### Optimizer
Adam with `lr=0.001`, `weight_decay=0.0001`, gradient clipping at `1.0`.

### FedProx
The proximal term is:

```
loss = huber_loss + (mu/2) * Σ ||w_k - w_global||²
```

With `mu=0` it reduces to standard FedAvg.

---

## Experiments (sweep)

9 experiments in total, defined in `sweep.py`:

| Experiment | Algorithm | Local epochs (E) | Alpha | mu |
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

All runs use `T=100` communication rounds and `num_clients=3`.

---

## Configuration (`base.yaml`)

```yaml
seed: 42
num_clients: 3
num_rounds: 100
fraction_fit: 1.0       # fraction of clients selected for training
fraction_evaluate: 1.0

mu: 0.01                # FedProx proximal term (0.0 = FedAvg)
alpha: 1.0              # Dirichlet heterogeneity
min_partition_size: 1

epochs: 5               # local epochs per round
batch_size: 16
learning_rate: 0.001
weight_decay: 0.0001
grad_clip: 1.0

n_past: 10              # input window length
m_future: 5             # prediction horizon

hidden_size: 64
num_layers: 2
dropout: 0.2

base_rw:  "NASA datasets"
base_arc: "NASA datasets 2"
results_dir: "results"
num_cpus_per_client: 1
```

---

## Usage

### Single experiment
```bash
python run.py --config configs/base.yaml
python run.py --config configs/base.yaml --override mu=0.01 alpha=0.1 epochs=1
```

### Full sweep
```bash
python sweep.py                              # all experiments
python sweep.py --dry-run                    # show the plan without running
python sweep.py --only fedprox_e5_alpha0.1   # single experiment
python sweep.py --resume                     # skip already completed runs
```

---

## Output

For each experiment the following are saved:

**`global_metrics.csv`**: aggregated metrics per round:
```
round, mse, rmse, mae
```

**`client_metrics.csv`**: per-client metrics per round:
```
round, client_id, mse, rmse, mae, num_samples
```

**`config.yaml`**: copy of the configuration used.

**`results/sweep_summary.csv`**: final summary of all experiments.

---

## Dependencies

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
