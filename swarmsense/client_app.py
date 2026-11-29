"""swarmsense: A Flower Baseline."""

import math

import numpy as np
import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

from .dataset import load_partition
from .model import SwarmSenseNode, get_weights, set_weights, train


def byzantine_ids(num_partitions: int, fraction: float, seed: int) -> set[int]:
    """Node ids that act as Byzantine (model-poisoning) attackers."""
    k = int(fraction * num_partitions)
    rng = np.random.default_rng(seed + 7)
    return set(rng.choice(num_partitions, k, replace=False).tolist())


class SwarmSenseClient(NumPyClient):
    """One edge node: local training, optional poisoning, optional Gaussian DP."""

    def __init__(self, pid, x, y, cfg, malicious):
        self.pid, self.x, self.y, self.cfg, self.malicious = pid, x, y, cfg, malicious
        self.net = SwarmSenseNode()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def fit(self, parameters, config):
        """Train locally and return the (possibly noised / poisoned) model."""
        set_weights(self.net, parameters)
        train(
            self.net, self.x, self.y,
            epochs=int(self.cfg["local-epochs"]),
            batch_size=int(self.cfg["batch-size"]),
            lr=float(self.cfg["learning-rate"]),
            weight_decay=float(self.cfg["weight-decay"]),
            device=self.device,
        )
        new = get_weights(self.net)
        upd = [n - o for n, o in zip(new, parameters)]
        floats = [u.dtype.kind == "f" for u in upd]
        if self.malicious:  # scaled sign-flip model poisoning
            upd = [-3.0 * u if f else u for u, f in zip(upd, floats)]
        if bool(self.cfg["dp-enabled"]):
            # Clip the update to norm C, then add Gaussian noise with
            # sigma = sqrt(2 ln(1.25/delta)) * Delta / eps, Delta = 2C / n_k.
            c = float(self.cfg["dp-clip"])
            norm = math.sqrt(sum(float((u**2).sum()) for u, f in zip(upd, floats) if f))
            scale = min(1.0, c / (norm + 1e-12))
            sens = 2 * c / len(self.y)
            sigma = (
                math.sqrt(2 * math.log(1.25 / float(self.cfg["dp-delta"])))
                * sens / float(self.cfg["dp-epsilon"])
            )
            upd = [
                (u * scale + np.random.normal(0, sigma, u.shape)).astype(u.dtype) if f else u
                for u, f in zip(upd, floats)
            ]
        out = [o + u for o, u in zip(parameters, upd)]
        return out, len(self.y), {"partition_id": self.pid}


def client_fn(context: Context):
    """Construct a SwarmSense node."""
    cfg = context.run_config
    pid = int(context.node_config["partition-id"])
    n = int(context.node_config["num-partitions"])
    dcfg = {k.split(".", 1)[1]: v for k, v in cfg.items() if k.startswith("dataset.")}
    x, y = load_partition(dcfg, pid, n)
    bad = byzantine_ids(n, float(cfg["byzantine-fraction"]), int(dcfg["seed"]))
    return SwarmSenseClient(pid, x, y, cfg, pid in bad).to_client()


app = ClientApp(client_fn)
