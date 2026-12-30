"""Wczytanie zapisanych sieci i ocena zdarzeń."""
import numpy as np
import torch

from .evaluate import rejection
from .model import UpsilonNet
from .preprocessing import folds, to_inputs
from .train import CONFIG, MODELS, predict


def load(path=MODELS / "upsilonnet.pt", trained_on="os"):
    """{architektura: [seed][fold] -> sieć}"""
    d = torch.load(path, weights_only=True)
    out = {}
    for arch, seeds in d["states"][trained_on].items():
        out[arch] = []
        for states in seeds:
            nets = []
            for st in states:
                net = UpsilonNet(len(d["features"]), d["architectures"][arch], d["config"]["dropout"])
                net.load_state_dict(st)
                nets.append(net.eval())
            out[arch].append(nets)
    return out


def score(nets, df, out_of_fold):
    """Średni wynik zespołu sieci oraz odpowiadający mu ułamek odrzuconego tła.

    out_of_fold=True dla próbki treningowej: zdarzenie oceniają tylko sieci, które go nie widziały.
    """
    x = to_inputs(df)
    if not out_of_fold:
        p = np.mean([predict(n, x) for seed in nets for n in seed], axis=0)
        return p, rejection(p, df.mass)
    f, p = folds(len(df), CONFIG["k"]), np.empty(len(df))
    for i in range(CONFIG["k"]):
        p[f == i] = np.mean([predict(seed[i], x[f == i]) for seed in nets], axis=0)
    return p, rejection(p, df.mass, f)


def shapley(fn, x, background):
    """Dokładne wartości Shapleya dla jednego zdarzenia (3 cechy = 8 podzbiorów)."""
    from itertools import combinations
    from math import factorial
    n = len(x)
    value = {}
    for r in range(n + 1):
        for s in combinations(range(n), r):
            z = background.copy()
            z[:, list(s)] = x[list(s)]
            value[s] = float(fn(z).mean())
    phi = np.zeros(n)
    for i in range(n):
        for s in value:
            if i not in s:
                w = factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
                phi[i] += w * (value[tuple(sorted(s + (i,)))] - value[s])
    return phi, value[()]
