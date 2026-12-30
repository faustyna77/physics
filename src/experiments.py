"""Eksperymenty E1-E4, próbki kontrolne i zapis wyników do results/metrics/results.json

    python -m src.experiments
"""
import json

import numpy as np
import pandas as pd

from .evaluate import bump_hunt, rejection
from .inference import load, score
from .model import ARCHITECTURES
from .preprocessing import folds, select
from .train import CONFIG, DATA, ROOT

GRID = [0, .1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .925, .95, .97, .98, .99]
WORKING_POINT = 0.9   # ustalony z góry (10% FPR), a nie wybrany po obejrzeniu wyniku


def summary(mass, rej, cut, base=None, degree=5):
    r = bump_hunt(mass[rej >= cut], degree)
    keys = ("n_sr", "S", "S_err", "B", "B_err", "Z", "SB_ratio", "chi2_ndf")
    out = {k: float(r[k]) for k in keys} | {"cut": cut}
    if base:
        out["bkg_eff"] = out["B"] / base["B"]
        out["sig_eff"] = out["S"] / base["S"]
    return out


def scan(mass, rej):
    base = summary(mass, rej, 0)
    return [summary(mass, rej, c, base) for c in GRID]


def main():
    df = pd.read_parquet(DATA)
    out_dir = ROOT / "results/metrics"
    smp = {s: select(df, s) for s in ("os", "ss", "iso")}
    m = {s: d.mass.to_numpy() for s, d in smp.items()}
    f = {s: folds(len(d), CONFIG["k"]) for s, d in smp.items()}
    sc = {s: pd.read_parquet(out_dir / f"scores_{s}.parquet") for s in ("os", "ss", "os_perm")}
    seeds = range(CONFIG["n_seeds"])
    res = {"working_point": WORKING_POINT, "counts": {s: len(d) for s, d in smp.items()}}

    # E1: bez sieci i proste cięcia na jednej zmiennej (kierunek ustalony fizycznie)
    d = smp["os"]
    res["E1"] = {"bez selekcji": scan(m["os"], np.ones(len(d)))[:1]}
    for name, col, sign in (("IP3D μ1", "mu0_ip3d", -1), ("IP3D μ2", "mu1_ip3d", -1), ("pT pary", "dimu_pt", 1)):
        res["E1"][name] = scan(m["os"], rejection(sign * d[col], m["os"]))

    # E2-E4: zespół 5 inicjalizacji oraz każda inicjalizacja osobno
    def networks(sample, scores, archs):
        out = {}
        for a in archs:
            cols = [scores[f"{a}|{k}"].to_numpy() for k in seeds]
            out[a] = {"ensemble": scan(m[sample], rejection(np.mean(cols, 0), m[sample], f[sample])),
                      "seeds": [scan(m[sample], rejection(c, m[sample], f[sample])) for c in cols]}
        return out

    res["NN_os"] = networks("os", sc["os"], ARCHITECTURES)
    res["NN_ss"] = networks("ss", sc["ss"], ARCHITECTURES)       # H0: brak sygnału w danych
    # H0: etykiety bez informacji. Każda kolumna to osobne wymieszanie masy i pojedyncza sieć.
    res["perm_Z"] = [summary(m["os"], rejection(c, m["os"], f["os"]), WORKING_POINT)["Z"]
                     for c in sc["os_perm"].to_numpy().T]

    # sieci z próbki sygnałowej zastosowane do danych, których nigdy nie widziały
    nets = load()
    res["transfer_ss"], res["transfer_iso"], res["sculpting"] = {}, {}, {}
    for a in ARCHITECTURES:
        for s in ("ss", "iso"):
            _, r = score(nets[a], smp[s], out_of_fold=False)
            res[f"transfer_{s}"][a] = scan(m[s], r)
            if s == "ss":
                side = (m[s] < 9) | (m[s] >= 10.6)
                res["sculpting"][a] = float(np.corrcoef(r[side], m[s][side])[0, 1])

    # niepewność systematyczna od stopnia wielomianu tła
    ens = np.mean([sc["os"][f"MLP-3|{k}"] for k in seeds], 0)
    r = rejection(ens, m["os"], f["os"])
    res["degree"] = {str(g): {"before": summary(m["os"], r, 0, degree=g),
                              "after": summary(m["os"], r, WORKING_POINT, degree=g)} for g in (3, 4, 5, 6)}

    # czy przewaga sieci jest większa niż fluktuacje danych? bootstrap zdarzeń
    rng = np.random.default_rng(0)
    sel = {"bez selekcji": np.ones(len(d), bool), "sieć": r >= WORKING_POINT}
    for name, col, sign in (("IP3D μ1", "mu0_ip3d", -1), ("pT pary", "dimu_pt", 1)):
        sel[name] = rejection(sign * d[col], m["os"]) >= WORKING_POINT
    boot = []
    for _ in range(1000):
        i = rng.integers(len(d), size=len(d))
        boot.append([bump_hunt(m["os"][i][k[i]])["Z"] for k in sel.values()])
    boot = pd.DataFrame(boot, columns=list(sel))
    res["bootstrap"] = {k: {"diff": float((boot["sieć"] - boot[k]).mean()), "lo": float((boot["sieć"] - boot[k]).quantile(.025)),
                            "hi": float((boot["sieć"] - boot[k]).quantile(.975))} for k in sel if k != "sieć"}
    (out_dir / "results.json").write_text(json.dumps(res, indent=1))

    def show(name, scans):
        w = next(x for x in scans if x["cut"] == WORKING_POINT)
        b = scans[0]
        print(f"{name:26s} Z {b['Z']:5.2f} -> {w['Z']:5.2f}  S/B {b['SB_ratio']:.3f} -> {w['SB_ratio']:.3f}  "
              f"S {w['S']:.0f}±{w['S_err']:.0f} B {w['B']:.0f}")

    print(res["counts"])
    for k, v in res["E1"].items():
        if len(v) > 1:
            show(k, v)
    for g in ("NN_os", "NN_ss"):
        for a, v in res[g].items():
            show(f"{g} {a}", v["ensemble"])
            z = [s[GRID.index(WORKING_POINT)]["Z"] for s in v["seeds"]]
            print(f"{'':26s} pojedyncze sieci: Z = {np.mean(z):.2f} ± {np.std(z, ddof=1):.2f}")
    for g in ("transfer_ss", "transfer_iso"):
        for a, v in res[g].items():
            show(f"{g} {a}", v)
    q = np.array(res["perm_Z"])
    print(f"wymieszana masa: {len(q)} sieci, Z = {q.mean():.2f} ± {q.std(ddof=1):.2f}, max {q.max():.2f}")
    print("bootstrap różnicy Z:", res["bootstrap"])
    print("korelacja wynik-masa (SS, pasma boczne)", res["sculpting"])
    print({g: (round(v["before"]["Z"], 2), round(v["after"]["Z"], 2)) for g, v in res["degree"].items()})


if __name__ == "__main__":
    main()
