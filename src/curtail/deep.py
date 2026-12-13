"""Deep learning day-ahead models: forecast all 48 half hours of tomorrow at once.

Each training example is one UTC day: a sequence of 48 half hours, each with the same inputs the tree model uses
(known a day ahead), and 48 targets. Seeing the whole day lets a sequence model share information across hours,
for example a front arriving in the afternoon.

Models (PyTorch, CPU):
    mlp          a feed-forward network applied to each half hour on its own (deep learning without sequence)
    lstm         bidirectional LSTM over the 48 half hours
    transformer  Transformer encoder with learned position embeddings over the 48 half hours

Trained with mean absolute error on the target in GWh, early stopping on the validation period, averaged over
3 random seeds.

    PYTHONPATH=src python -m curtail.deep
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import modeling as M

torch.set_num_threads(2)
STEPS = 48


def day_tensors(d: pd.DataFrame, feats: list[str], mu=None, sd=None):
    """(days, 48, features) inputs and (days, 48) targets for complete UTC days."""
    g = d.groupby("day")
    full = g.size()
    days = full[full == STEPS].index
    x = d[d.day.isin(days)].sort_values("start")
    X = x[feats].to_numpy(np.float32)
    if mu is None:
        mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
    X = np.nan_to_num((X - mu) / sd).reshape(len(days), STEPS, len(feats))
    y = x.curtail_mwh.to_numpy(np.float32).reshape(len(days), STEPS) / 1000.0
    return torch.tensor(X), torch.tensor(y), days, mu, sd


class MLP(nn.Module):
    def __init__(self, f, h=128, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, h), nn.GELU(),
                                 nn.Dropout(drop), nn.Linear(h, 1))

    def forward(self, x):
        return nn.functional.softplus(self.net(x).squeeze(-1))


class LSTM(nn.Module):
    def __init__(self, f, h=64, layers=2, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(f, h)
        self.rnn = nn.LSTM(h, h, num_layers=layers, batch_first=True, bidirectional=True, dropout=drop)
        self.out = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, x):
        z, _ = self.rnn(torch.relu(self.inp(x)))
        return nn.functional.softplus(self.out(z).squeeze(-1))


class Transformer(nn.Module):
    def __init__(self, f, d=64, heads=4, layers=2, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(f, d)
        self.pos = nn.Parameter(torch.zeros(1, STEPS, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, dropout=drop, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        z = self.enc(self.inp(x) + self.pos)
        return nn.functional.softplus(self.out(z).squeeze(-1))


ARCH = {"mlp": MLP, "lstm": LSTM, "transformer": Transformer}


def train_one(arch, Xtr, ytr, Xva, yva, seed=0, epochs=300, patience=30, lr=1e-3, batch=32, wd=1e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ARCH[arch](Xtr.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    best, best_state, wait, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss = (model(Xtr[idx]) - ytr[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = (model(Xva) - yva).abs().mean().item()
        sched.step(v)
        hist.append(v)
        if v < best - 1e-5:
            best, best_state, wait = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, len(hist)


def run(seeds=(0, 1, 2)):
    d = M.load()
    tr, va, te = M.split(d)
    preds = pd.read_parquet(M.TABLES / "predictions.parquet")
    log = []
    for setname, feats in (("strict", M.STRICT), ("weather", M.WEATHER)):
        Xtr, ytr, _, mu, sd = day_tensors(tr, feats)
        Xva, yva, dva, _, _ = day_tensors(va, feats, mu, sd)
        Xall, _, dall, _, _ = day_tensors(d, feats, mu, sd)
        for arch in ARCH:
            t0 = time.time()
            outs = []
            for s in seeds:
                model, best, n_ep = train_one(arch, Xtr, ytr, Xva, yva, seed=s)
                with torch.no_grad():
                    outs.append(model(Xall).numpy() * 1000)
                log.append({"model": f"{arch}_{setname}", "seed": s, "valid_mae_mwh": best * 1000, "epochs": n_ep})
                torch.save(model.state_dict(), M.MODELS / f"{arch}_{setname}_seed{s}.pt")
            p = np.mean(outs, 0)
            s_pred = pd.Series(p.reshape(-1), index=pd.MultiIndex.from_product([dall, range(STEPS)]))
            key = preds.assign(k=preds.groupby("day").cumcount())
            preds[f"{arch}_{setname}"] = [s_pred.get((dd, k), np.nan) for dd, k in zip(key.day, key.k)]
            print(f"  {arch} {setname}: valid MAE by seed "
                  f"{[round(r['valid_mae_mwh'], 1) for r in log[-len(seeds):]]}, {time.time() - t0:.0f}s", flush=True)
        json.dump({"mu": mu.tolist(), "sd": sd.tolist(), "features": feats},
                  open(M.MODELS / f"scaler_{setname}.json", "w"))
    preds.to_parquet(M.TABLES / "predictions.parquet", index=False)
    pd.DataFrame(log).to_csv(M.TABLES / "deep_training_log.csv", index=False)
    b = M.benchmark()
    print(b[b.split == "test"].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
