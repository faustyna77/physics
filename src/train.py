"""Trening CWoLa z 5-krotną walidacją krzyżową.

Każde zdarzenie jest oceniane wyłącznie przez sieci, które nie widziały go w treningu.

    python -m src.train            wszystko (ok. 3 min)
    python -m src.train os_perm    tylko wybrana próbka
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from .model import ARCHITECTURES, UpsilonNet
from .preprocessing import FEATURES, cwola_weights, folds, in_sr, select, to_inputs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/dimuons.parquet"
MODELS = ROOT / "models"
CONFIG = dict(lr=1e-3, batch_size=256, epochs=50, dropout=0.1, k=5, n_seeds=5, val_frac=0.2, n_perm=40)


def fit_one(x, mass, hidden, seed, cfg=CONFIG, on_epoch=None):
    """Uczy jedną sieć: SR (etykieta 1) kontra pasma boczne (0). Masa nie jest wejściem.

    Zostaje stan z epoki o najniższej stracie walidacyjnej.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    n_val = int(cfg["val_frac"] * len(x))
    parts = {}
    for name, idx in (("val", order[:n_val]), ("train", order[n_val:])):
        parts[name] = (torch.from_numpy(x[idx]), torch.from_numpy(in_sr(mass[idx]).astype(np.float32)),
                       torch.from_numpy(cwola_weights(mass[idx])))
    xt, yt, wt = parts["train"]
    net = UpsilonNet(x.shape[1], hidden, cfg["dropout"])
    net.mean.copy_(xt.mean(0))
    net.std.copy_(xt.std(0))
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    hist, best, state = {"train": [], "val": []}, np.inf, None
    for epoch in range(cfg["epochs"]):
        net.train()
        for b in torch.randperm(len(xt)).split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            bce(net(xt[b]), yt[b], wt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            for name, (xx, yy, ww) in parts.items():
                hist[name].append(bce(net(xx), yy, ww).item())
        if hist["val"][-1] < best:
            best, state = hist["val"][-1], {k: v.clone() for k, v in net.state_dict().items()}
            hist["best_epoch"] = epoch + 1
        if on_epoch:
            on_epoch(epoch + 1, hist)
    net.load_state_dict(state)
    return net.eval(), hist


def predict(net, x):
    with torch.no_grad():
        return torch.sigmoid(net(torch.as_tensor(x))).numpy()


def job(args):
    """Jedna inicjalizacja (seed) jednej architektury: k sieci i wyniki spoza treningu."""
    sample, arch, seed = args
    torch.set_num_threads(1)
    df = select(pd.read_parquet(DATA), sample.split("_")[0])
    x, mass = to_inputs(df), df.mass.to_numpy()
    if sample.endswith("_perm"):   # test H0: masa wymieszana, brak czegokolwiek do nauczenia
        mass = np.random.default_rng(1000 + seed).permutation(mass)
    f = folds(len(df), CONFIG["k"])
    score, states, hists = np.empty(len(df)), [], []
    for i in range(CONFIG["k"]):
        net, h = fit_one(x[f != i], mass[f != i], ARCHITECTURES[arch], seed * 100 + i)
        score[f == i] = predict(net, x[f == i])
        states.append(net.state_dict())
        hists.append(h)
    return args, score, states, hists


def main(samples=("os", "ss", "os_perm"), workers=8):
    t = time.time()
    seeds = range(CONFIG["n_seeds"])
    jobs = [(s, a, k) for s in ("os", "ss") if s in samples for a in ARCHITECTURES for k in seeds]
    if "os_perm" in samples:
        jobs += [("os_perm", "MLP-3", k) for k in range(CONFIG["n_perm"])]
    scores, states, hists = {}, {}, {}
    with ProcessPoolExecutor(workers) as ex:
        for (s, a, k), sc, st, h in ex.map(job, jobs):
            scores.setdefault(s, {})[f"{a}|{k}"] = sc
            states.setdefault(s, {}).setdefault(a, []).append(st)
            hists.setdefault(s, {}).setdefault(a, []).append(h)
    out = ROOT / "results/metrics"
    out.mkdir(parents=True, exist_ok=True)
    if {"os", "ss"} <= set(samples):
        MODELS.mkdir(exist_ok=True)
        torch.save({"config": CONFIG, "features": FEATURES, "architectures": ARCHITECTURES,
                    "states": {s: states[s] for s in ("os", "ss")}}, MODELS / "upsilonnet.pt")
        (out / "history.json").write_text(json.dumps({s: hists[s] for s in ("os", "ss")}))
    for s, d in scores.items():
        pd.DataFrame(d).to_parquet(out / f"scores_{s}.parquet")
    print(f"{len(jobs) * CONFIG['k']} sieci w {time.time() - t:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:] or ("os", "ss", "os_perm"))
