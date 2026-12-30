import numpy as np
import torch

from src.evaluate import CENTERS, EDGES, IS_SR, bump_hunt, rejection
from src.model import UpsilonNet
from src.physics import MUON_MASS, dimuon
from src.preprocessing import SB, SR, cwola_weights, in_sr


def test_invariant_mass_of_boosted_decay():
    """Υ -> μμ w spoczynku, potem pchnięcie wzdłuż x: masa musi zostać 9,4604."""
    M = 9.4604
    e, p = M / 2, np.sqrt((M / 2) ** 2 - MUON_MASS**2)
    th, ph, g = 1.1, 0.7, 5.0
    n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]) * p
    bg, out = np.sqrt(g**2 - 1), []
    for s in (1, -1):
        px, py, pz = s * n
        px = g * px + bg * e
        pt = np.hypot(px, py)
        out += [pt, np.arcsinh(pz / pt), np.arctan2(py, px)]
    m, pt, _, _ = dimuon(*out)
    assert abs(m - M) < 1e-6 and abs(pt - bg * M) < 1e-6


def test_bins_match_regions():
    assert IS_SR.sum() == 11 and EDGES[0] >= SB[0] and EDGES[-1] <= SB[1]
    assert np.isclose(EDGES, SR[0]).any() and np.isclose(EDGES, SR[1]).any()


def _toy(rng, n=8000, s=0):
    m = 5 + rng.exponential(6, 4 * n)
    return np.concatenate([m[m < 16][:n], rng.normal(9.46, 0.1, s)])


def test_significance_calibrated_on_background_only():
    rng = np.random.default_rng(1)
    z = np.array([bump_hunt(_toy(rng))["Z"] for _ in range(400)])
    assert abs(z.mean()) < 0.2 and 0.88 < z.std() < 1.12


def test_injected_signal_is_recovered():
    rng = np.random.default_rng(2)
    r = [bump_hunt(_toy(rng, s=400)) for _ in range(50)]
    assert abs(np.mean([x["S"] for x in r]) - 400) < 40
    assert np.mean([x["Z"] for x in r]) > 5


def test_few_events_do_not_crash():
    assert np.isnan(bump_hunt(np.array([9.5, 9.6]))["Z"])


def test_weights_and_rejection():
    m = np.random.default_rng(0).uniform(5, 16, 5000)
    w = cwola_weights(m)
    assert np.isclose(w[in_sr(m)].sum(), w[~in_sr(m)].sum(), rtol=1e-3)
    r = rejection(np.random.default_rng(1).random(5000), m)
    assert abs((r[~in_sr(m)] >= 0.9).mean() - 0.1) < 0.002


def test_hooks_return_every_hidden_layer():
    net = UpsilonNet(3, (64, 32, 16)).eval()
    acts, p = net.activations(torch.randn(2, 3))
    assert [a.shape[1] for a in acts] == [64, 32, 16] and ((p > 0) & (p < 1)).all()


def test_saved_networks_reproduce_published_result():
    """Zapisane wagi + dane w repo muszą dać tę samą istotność co results.json."""
    import json

    import pandas as pd

    from src.inference import load, score
    from src.preprocessing import FEATURES, select
    from src.train import DATA, ROOT

    assert "mass" not in FEATURES
    df = select(pd.read_parquet(DATA), "os")
    _, rej = score(load()["MLP-3"], df, out_of_fold=True)
    z = bump_hunt(df.mass[rej >= 0.9])["Z"]
    saved = json.loads((ROOT / "results/metrics/results.json").read_text())
    ref = next(r for r in saved["NN_os"]["MLP-3"]["ensemble"] if r["cut"] == 0.9)
    assert abs(z - ref["Z"]) < 0.02
