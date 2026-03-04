"""
strategy.py
───────────
Flower aggregation strategy with per-round metric logging.
"""

from __future__ import annotations

import flwr as fl


class SaveMetricsStrategy(fl.server.strategy.FedAvg):
    """
    FedAvg with weighted metric aggregation and full history logging.

    Attributes
    ----------
    global_history : dict  – aggregated metrics per round
    client_history : list  – per-client metrics per round
    """

    def __init__(self, fraction_fit: float = 1.0, fraction_evaluate: float = 1.0):
        super().__init__(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
        )
        self.global_history: dict[str, list] = {
            "round": [], "mse": [], "rmse": [], "mae": []
        }
        self.client_history: list[dict] = []

    def aggregate_evaluate(self, rnd, results, failures):
        if not results:
            return None, {}

        total_examples = sum(r.num_examples for _, r in results)
        mse = rmse = mae = 0.0

        for client_proxy, res in results:
            w     = res.num_examples / total_examples
            mse  += res.loss             * w
            rmse += res.metrics["rmse"]  * w
            mae  += res.metrics["mae"]   * w

            self.client_history.append({
                "round":       rnd,
                "client_id":   client_proxy.cid,
                "mse":         res.loss,
                "rmse":        res.metrics["rmse"],
                "mae":         res.metrics["mae"],
                "num_samples": res.num_examples,
            })

        self.global_history["round"].append(rnd)
        self.global_history["mse"].append(mse)
        self.global_history["rmse"].append(rmse)
        self.global_history["mae"].append(mae)

        print(f"  ROUND {rnd:>3} | MSE={mse:.6f} | RMSE={rmse:.6f} | MAE={mae:.6f}")
        return mse, {"rmse": rmse, "mae": mae}
