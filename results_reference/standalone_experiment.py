"""Private feasibility test: SwarmSense-DNN re-implemented from the paper (arXiv 2606.11803) on NSL-KDD.

Follows the paper where it gives details:
  - 100 nodes, clusters of 10 (paper: 10-15 per cluster), 70/15/15 split
  - node model: residual Conv1D + BatchNorm blocks (Eq. 5) and 8-head self-attention (Eqs. 7-9)
  - AdamW lr=1e-3, weight decay=0.01, batch 32
  - cluster aggregation weighted by pheromone x model agreement (GAT-style softmax), pheromone decay rho=0.1
  - global layer averages cluster models
  - Gaussian DP: sigma = sqrt(2 ln(1.25/delta)) * Delta / eps, eps=1.0, delta=1e-5
Deviations (CPU only, details missing from the paper) are listed in RESULTS.md.
"""
import sys, json, math, time, copy, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(2)
A = dict(nodes=100, cluster=10, rounds=int(sys.argv[2]) if len(sys.argv) > 2 else 15, local_epochs=1,
         bs=32, lr=1e-3, wd=0.01, eps=1.0, delta=1e-5, clip=1.0, rho=0.1, beta=1.0, seed=int(sys.argv[3]) if len(sys.argv) > 3 else 0, byz=float(sys.argv[4]) if len(sys.argv) > 4 else 0.0)
MODE = sys.argv[1] if len(sys.argv) > 1 else "swarm"  # swarm | swarm_nodp | fedavg
rng = np.random.default_rng(A["seed"]); torch.manual_seed(A["seed"]); random.seed(A["seed"])

import os
DATASET = os.environ.get("DATASET", "nslkdd")
if DATASET == "unsw":
    df = pd.read_csv("data/UNSW_NB15_training-set.csv", encoding="utf-8-sig")
    y = df["label"].astype(np.float32).values
    X = df.drop(columns=["id", "attack_cat", "label"])
    X = pd.get_dummies(X, columns=["proto", "service", "state"]).astype(np.float32)
else:
    df = pd.read_csv("data/KDDTrain+.txt", header=None)
    y = (df[41] != "normal").astype(np.float32).values
    X = df.drop(columns=[41, 42])
    X = pd.get_dummies(X, columns=[1, 2, 3]).astype(np.float32)
X = np.log1p(X.clip(lower=0).values)
idx = rng.permutation(len(y)); n = len(y)
tr, va, te = idx[: int(.7 * n)], idx[int(.7 * n): int(.85 * n)], idx[int(.85 * n):]
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
X = (X - mu) / sd
Xt, yt = torch.tensor(X), torch.tensor(y)
parts = np.array_split(rng.permutation(tr), A["nodes"])
BAD = set(rng.choice(A["nodes"], int(A["byz"] * A["nodes"]), replace=False).tolist())  # Byzantine nodes (paper: up to N/3)
D = X.shape[1]

class Node(nn.Module):
    def __init__(s, c=32, heads=8):
        super().__init__()
        s.stem = nn.Conv1d(1, c, 5, stride=4, padding=2)
        s.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c)) for _ in range(2)])
        s.att = nn.MultiheadAttention(c, heads, batch_first=True)
        s.head = nn.Sequential(nn.Linear(c, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x):
        h = s.stem(x.unsqueeze(1))
        for b in s.blocks: h = F.relu(b(h)) + h          # Eq. 5
        h = h.transpose(1, 2)
        a, _ = s.att(h, h, h); h = h + a                  # Eqs. 7-9
        return s.head(h.mean(1)).squeeze(-1)

def vec(m): return torch.cat([p.data.view(-1) for p in m.state_dict().values() if p.dtype.is_floating_point])
def setvec(m, v):
    sd = m.state_dict(); i = 0
    for k, p in sd.items():
        if p.dtype.is_floating_point: sd[k] = v[i:i + p.numel()].view_as(p); i += p.numel()
    m.load_state_dict(sd)

def evaluate(m, ids):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(ids), 4096): out.append(torch.sigmoid(m(Xt[ids[i:i+4096]])))
    p = torch.cat(out) > .5; t = yt[ids] > .5
    tp = (p & t).sum().item(); fp = (p & ~t).sum().item(); fn = (~p & t).sum().item()
    acc = (p == t).float().mean().item(); pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return dict(acc=acc, prec=pr, rec=rc, f1=2 * pr * rc / max(pr + rc, 1e-9))

def local_train(m, ids):
    m.train(); opt = torch.optim.AdamW(m.parameters(), lr=A["lr"], weight_decay=A["wd"])
    for _ in range(A["local_epochs"]):
        perm = ids[torch.randperm(len(ids)).numpy()]
        for i in range(0, len(perm), A["bs"]):
            b = perm[i:i + A["bs"]]
            if len(b) < 2: continue
            opt.zero_grad(); F.binary_cross_entropy_with_logits(m(Xt[b]), yt[b]).backward(); opt.step()

glob = Node(); g = vec(glob)
clusters = [list(range(c, c + A["cluster"])) for c in range(0, A["nodes"], A["cluster"])]
tau = {c: torch.ones(A["cluster"]) for c in range(len(clusters))}
sigma_mult = math.sqrt(2 * math.log(1.25 / A["delta"])) / A["eps"]
log = []; t0 = time.time()
for r in range(1, A["rounds"] + 1):
    cluster_models = []
    for ci, cl in enumerate(clusters):
        ups = []
        for k in cl:
            m = Node(); setvec(m, g.clone()); local_train(m, parts[k])
            u = vec(m) - g
            if k in BAD: u = -3.0 * u  # model-poisoning: scaled sign-flipped update
            if MODE in ("swarm",):  # clip + Gaussian DP; sensitivity of a mean over n_k samples
                u = u * min(1.0, A["clip"] / (u.norm().item() + 1e-12))
                delta_s = 2 * A["clip"] / len(parts[k])
                u = u + torch.randn_like(u) * sigma_mult * delta_s
            ups.append(u)
        U = torch.stack(ups)
        if MODE == "fedavg":
            w = torch.tensor([len(parts[k]) for k in cl], dtype=torch.float32); w = w / w.sum()
        else:  # pheromone x agreement attention (GAT-style softmax), then pheromone update + decay
            cm = U.mean(0)
            agree = F.cosine_similarity(U, cm.unsqueeze(0), dim=1)
            w = torch.softmax(tau[ci] * agree * 5.0, 0)
            tau[ci] = (1 - A["rho"]) * tau[ci] + A["beta"] * agree.clamp(min=0)
        cluster_models.append((w.unsqueeze(1) * U).sum(0))
    g = g + torch.stack(cluster_models).mean(0)
    setvec(glob, g)
    v = evaluate(glob, va); log.append(dict(round=r, val=v, sec=round(time.time() - t0)))
    print(MODE, r, {k: round(x, 4) for k, x in v.items()}, f"{time.time()-t0:.0f}s", flush=True)

res = dict(mode=MODE, args=A, test=evaluate(glob, te), log=log)
print("TEST", MODE, res["test"], flush=True)
json.dump(res, open(f"res_{DATASET}_{MODE}_s{A['seed']}_byz{A['byz']}.json", "w"), indent=1)
