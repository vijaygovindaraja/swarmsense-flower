---
title: "SwarmSense-DNN: A Trustworthy and Decentralized Neural Framework for Proactive Anomaly Defense in Consumer IoT"
url: https://arxiv.org/abs/2606.11803
labels: [anomaly detection, intrusion detection, IoT, Byzantine robustness, differential privacy]
dataset: [NSL-KDD, UNSW-NB15]
---

# SwarmSense-DNN

> Note: If you use this baseline in your work, please cite the original paper as well as the Flower paper.

**Paper:** J. Yang, V. Govindarajan, et al. IEEE Transactions on Consumer Electronics, 2026. [arXiv:2606.11803](https://arxiv.org/abs/2606.11803)

**Abstract (short):** SwarmSense-DNN detects anomalies in consumer IoT networks with federated learning. Nodes are grouped into clusters; inside each cluster, model updates are weighted by a pheromone-scaled agreement score, so nodes that send inconsistent or malicious updates lose influence. Cluster models are averaged into a global model, and nodes add differential-privacy noise to their updates.

## About this baseline

**What's implemented:** The aggregation strategy (`SwarmSenseStrategy`), the node model (residual Conv1D + BatchNorm, Eq. 5, and 8-head self-attention, Eqs. 7-9), Gaussian differential privacy on client updates, and a Byzantine model-poisoning attack for robustness experiments. Compared against FedAvg using the same model.

**This is a reimplementation from the paper, by one of its authors.** The original training code is not available. Details the paper does not specify are listed under "Differences from the paper".

**Datasets:** NSL-KDD (KDDTrain+), UNSW-NB15 (training set). Binary task: normal vs. attack. 70/15/15 train/validation/test split; training data split IID across 100 nodes.

**Hardware:** CPU only (2 cores). One 15-round run of the standalone script takes about 5-8 minutes. The Flower simulation is slower on 2 cores because every node runs as its own simulated client.

**Contributors:** Vijay Govindarajan

## Experimental setup

| Setting | Value |
|---|---|
| Nodes / cluster size | 100 / 10 |
| Rounds | 15 (30 for clean runs) |
| Local epochs | 1 |
| Optimizer | AdamW, lr 1e-3, weight decay 0.01, batch 32 |
| Pheromone decay (rho) | 0.1 |
| Differential privacy | Gaussian, epsilon 1.0, delta 1e-5, clip 1.0 |
| Byzantine nodes | 0% or 20%, sending a sign-flipped update scaled by 3 |

## Running

```bash
pip install -e .
# put KDDTrain+.txt (NSL-KDD) or UNSW_NB15_training-set.csv in data/
flwr run .                                                     # SwarmSense, NSL-KDD, 20% Byzantine
flwr run . --run-config "strategy='fedavg' dp-enabled=false"   # FedAvg baseline
flwr run . --run-config "dataset.name='unsw' dataset.local-path='data/UNSW_NB15_training-set.csv'"
flwr run . --run-config "byzantine-fraction=0.0"               # clean setting
```

## Results (test set accuracy)

| Dataset | Byzantine nodes | FedAvg | SwarmSense (with DP) | Seeds |
|---|---|---|---|---|
| NSL-KDD | 0% | 98.9% | 98.8% | 1 |
| NSL-KDD | 20% | 91.4% (93.2 / 91.5 / 89.6) | **97.7%** (98.0 / 97.9 / 97.3) | 3 |
| UNSW-NB15 | 20% | 90.7% | **93.1%** | 1 |

**Where these numbers come from:** `results_reference/standalone_experiment.py`, a single-file script with the same model, aggregation rule, privacy noise and attack as the Flower app. Its logs are in `results_reference/`. The Flower app in `swarmsense/` has been run end to end with `flwr run`, but the full table has not yet been regenerated through Flower. That is the next step before this is proposed as an official baseline.

- With no attackers, SwarmSense matches FedAvg.
- With 20% attackers, SwarmSense keeps its accuracy while FedAvg drops, and FedAvg recovers much more slowly (NSL-KDD, round 10: about 70% vs. 95%).
- The paper reports 91.4% for SwarmSense under a 20% Byzantine attack.

## Differences from the paper

- 1 local epoch per round (paper: 50), for CPU run time.
- The paper does not give the exact graph construction; agreement with the cluster mean, scaled by pheromone and passed through a softmax, stands in for the graph attention weights.
- DP sensitivity is taken as 2C/n per node; the paper states a global sensitivity without its value.
- The paper's FedAvg comparison used FedAvg-AD (a different model). Here FedAvg uses the same model as SwarmSense, which is a stricter comparison.
- The paper's fifth dataset ("Industrial IoT") is not named, so it is not included.
- Data loads from a local CSV here; Flower Datasets loading is supported through `dataset.hf-path` once the datasets are on the Hugging Face Hub.

## Citation

```bibtex
@article{yang2026swarmsense,
  title   = {SwarmSense-DNN: A Trustworthy and Decentralized Neural Framework for Proactive Anomaly Defense in Consumer IoT},
  author  = {Yang, J. and Govindarajan, V. and others},
  journal = {IEEE Transactions on Consumer Electronics},
  year    = {2026},
  note    = {arXiv:2606.11803}
}
```

## License

Apache-2.0. See `LICENSE`.
