"""swarmsense: A Flower Baseline.

Hierarchical, trust-weighted aggregation (Section III of the paper):
nodes are grouped into clusters; inside each cluster, updates are weighted by a
pheromone-scaled agreement score (GAT-style softmax) and the pheromone decays at
rate rho; the global model averages the cluster models.
"""

import numpy as np
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg


class SwarmSenseStrategy(FedAvg):
    """Pheromone x agreement weighted cluster aggregation."""

    def __init__(self, *args, cluster_size=10, rho=0.1, beta=1.0, temperature=5.0, **kw):
        super().__init__(*args, **kw)
        self.cluster_size, self.rho, self.beta, self.temp = cluster_size, rho, beta, temperature
        self.global_weights = parameters_to_ndarrays(kw["initial_parameters"])
        self.tau: dict[int, float] = {}

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}
        g = self.global_weights
        floats = [w.dtype.kind == "f" for w in g]
        clusters: dict[int, list] = {}
        for _, res in results:
            pid = int(res.metrics["partition_id"])
            w = parameters_to_ndarrays(res.parameters)
            u = np.concatenate([(a - b).ravel() for a, b, f in zip(w, g, floats) if f])
            clusters.setdefault(pid // self.cluster_size, []).append((pid, w, u))
        cluster_models = []
        for members in clusters.values():
            U = np.stack([m[2] for m in members])
            mean = U.mean(0)
            agree = (U @ mean) / (np.linalg.norm(U, axis=1) * np.linalg.norm(mean) + 1e-12)
            tau = np.array([self.tau.get(m[0], 1.0) for m in members])
            logits = tau * agree * self.temp
            a = np.exp(logits - logits.max())
            a /= a.sum()
            for (pid, _, _), s in zip(members, agree):
                self.tau[pid] = (1 - self.rho) * self.tau.get(pid, 1.0) + self.beta * max(s, 0.0)
            model = [
                sum(ai * m[1][i] for ai, m in zip(a, members)) if f else members[0][1][i]
                for i, f in enumerate(floats)
            ]
            cluster_models.append(model)
        new = [
            np.mean([cm[i] for cm in cluster_models], axis=0).astype(g[i].dtype) if f
            else cluster_models[0][i]
            for i, f in enumerate(floats)
        ]
        self.global_weights = new
        return ndarrays_to_parameters(new), {}
