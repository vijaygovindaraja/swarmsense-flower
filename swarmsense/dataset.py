"""swarmsense: A Flower Baseline.

Loads NSL-KDD or UNSW-NB15, one-hot encodes the categorical columns, applies
log1p + standardization, and makes the paper's 70/15/15 split. The training split
is divided IID across `num-partitions` nodes.

Data comes from the Hugging Face Hub through Flower Datasets when
`dataset.hf-path` is set; otherwise from a local CSV at `dataset.local-path`.
"""

import numpy as np
import pandas as pd
import torch

_CACHE: dict = {}

CATEGORICAL = {"nslkdd": ["protocol_type", "service", "flag"],
               "unsw": ["proto", "service", "state"]}
NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]


def _read(cfg) -> pd.DataFrame:
    if cfg.get("hf-path"):
        from flwr_datasets import FederatedDataset  # pylint: disable=C0415
        from flwr_datasets.partitioner import IidPartitioner  # pylint: disable=C0415

        fds = FederatedDataset(
            dataset=cfg["hf-path"], partitioners={"train": IidPartitioner(1)}
        )
        return fds.load_split("train").to_pandas()
    if cfg["name"] == "nslkdd":
        return pd.read_csv(cfg["local-path"], header=None, names=NSL_COLUMNS)
    return pd.read_csv(cfg["local-path"], encoding="utf-8-sig")


def _prepare(cfg):
    key = (cfg["name"], cfg.get("hf-path"), cfg.get("local-path"), int(cfg["seed"]))
    if key in _CACHE:
        return _CACHE[key]
    df = _read(cfg)
    if cfg["name"] == "nslkdd":
        y = (df["label"] != "normal").astype(np.float32).values
        x = df.drop(columns=["label", "difficulty"])
    else:
        y = df["label"].astype(np.float32).values
        x = df.drop(columns=[c for c in ("id", "attack_cat", "label") if c in df])
    x = pd.get_dummies(x, columns=CATEGORICAL[cfg["name"]]).astype(np.float32)
    x = np.log1p(x.clip(lower=0).values)
    rng = np.random.default_rng(int(cfg["seed"]))
    idx = rng.permutation(len(y))
    n = len(y)
    tr, va, te = idx[: int(0.7 * n)], idx[int(0.7 * n) : int(0.85 * n)], idx[int(0.85 * n) :]
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    x = (x - mu) / sd
    out = (torch.tensor(x), torch.tensor(y), tr, va, te, rng)
    _CACHE[key] = out
    return out


def load_partition(cfg, partition_id: int, num_partitions: int):
    """Return (x, y) tensors for one node's training partition."""
    x, y, tr, _, _, _ = _prepare(cfg)
    order = np.random.default_rng(int(cfg["seed"]) + 1).permutation(tr)
    part = np.array_split(order, num_partitions)[partition_id]
    return x[part], y[part]


def load_eval(cfg, split: str = "test"):
    """Return (x, y) for the validation or test split (server-side evaluation)."""
    x, y, _, va, te, _ = _prepare(cfg)
    ids = te if split == "test" else va
    return x[ids], y[ids]


def num_features(cfg) -> int:
    """Number of input features after encoding."""
    return _prepare(cfg)[0].shape[1]
