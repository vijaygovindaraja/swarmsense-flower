"""swarmsense: A Flower Baseline."""

import json
from pathlib import Path

import torch
from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

from .dataset import load_eval
from .model import SwarmSenseNode, get_weights, set_weights, test
from .strategy import SwarmSenseStrategy


def server_fn(context: Context):
    """Build the strategy (SwarmSense or FedAvg) with centralized evaluation."""
    cfg = context.run_config
    dcfg = {k.split(".", 1)[1]: v for k, v in cfg.items() if k.startswith("dataset.")}
    torch.manual_seed(int(dcfg["seed"]))
    params = ndarrays_to_parameters(get_weights(SwarmSenseNode()))
    history: list = []
    out = Path(cfg["results-dir"])
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{cfg['strategy']}_{dcfg['name']}_byz{cfg['byzantine-fraction']}_dp{int(bool(cfg['dp-enabled']))}_s{dcfg['seed']}"
    rounds = int(cfg["num-server-rounds"])

    def evaluate(server_round, weights, _config):
        split = "test" if server_round == rounds else "val"
        x, y = load_eval(dcfg, split)
        net = SwarmSenseNode()
        set_weights(net, weights)
        loss, metrics = test(net, x, y, torch.device("cpu"))
        history.append({"round": server_round, "split": split, "loss": loss, **metrics})
        (out / f"{tag}.json").write_text(json.dumps(history, indent=1))
        return loss, metrics

    common = dict(
        fraction_fit=1.0, fraction_evaluate=0.0, min_available_clients=int(cfg["num-nodes"]),
        min_fit_clients=int(cfg["num-nodes"]), initial_parameters=params, evaluate_fn=evaluate,
    )
    if cfg["strategy"] == "swarmsense":
        strategy = SwarmSenseStrategy(
            cluster_size=int(cfg["cluster-size"]), rho=float(cfg["pheromone-decay"]), **common
        )
    else:
        strategy = FedAvg(**common)
    return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=rounds))


app = ServerApp(server_fn=server_fn)
