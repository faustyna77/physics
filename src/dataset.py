"""Pobranie danych CMS (Zenodo 10.5281/zenodo.14618719) i wybór par mionów.

Pliki źródłowe (11,2 GB) są pobierane pojedynczo, sprawdzane sumą MD5, redukowane
do par mionów w oknie 5-16 GeV i usuwane. Wynik: data/processed/dimuons.parquet

    python -m src.dataset
"""
import hashlib
import json
import pickle
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import awkward as ak
import numpy as np
import pandas as pd

from .physics import delta_r, dimuon

ROOT = Path(__file__).resolve().parents[1]
RAW, PROCESSED = ROOT / "data/raw", ROOT / "data/processed"
OUT = PROCESSED / "dimuons.parquet"
RECORD = "https://zenodo.org/api/records/14618719"
TRIGGER = "HLT_TrkMu15_DoubleTrkMu5NoFiltersNoVtx"
MASS_WINDOW = (5.0, 16.0)
FIELDS = {"pt": "Muon_pt", "eta": "Muon_eta", "phi": "Muon_phi", "charge": "Muon_charge",
          "ip3d": "Muon_ip3d", "iso04": "Muon_pfRelIso04_all"}


def _array(form, length, container, behavior=None, *rest):
    return ak.from_buffers(ak.forms.from_dict(form) if isinstance(form, dict) else form,
                           length, container)


class SafeUnpickler(pickle.Unpickler):
    """Pickle może wykonać dowolny kod - dopuszczamy tylko konstruktory tablic."""

    def find_class(self, module, name):
        if (module, name) == ("dask_awkward.pickle", "_unpickle_array_schema_1"):
            return _array
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return np._core.multiarray._reconstruct
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise pickle.UnpicklingError(f"niedozwolony obiekt w pliku: {module}.{name}")


def skim(path):
    """Dwa najtwardsze miony z tight ID, wyzwalacz, okno masy 5-16 GeV."""
    with open(path, "rb") as f:
        d = SafeUnpickler(f).load()
    counts = {"events": len(d["Muon_pt"])}
    tight = d["Muon_tightId"] == 1
    two = ak.to_numpy(ak.sum(tight, axis=1) >= 2)
    counts["two_tight"] = int(two.sum())
    trig = ak.to_numpy(d[TRIGGER])[two].astype(bool) if TRIGGER in d else np.zeros(two.sum(), bool)
    col = {}
    for k, src in FIELDS.items():
        a = d[src][tight][two]
        for i in (0, 1):
            col[f"mu{i}_{k}"] = ak.to_numpy(a[:, i])
    df = pd.DataFrame(col)
    df = df[trig]
    counts["trigger"] = len(df)
    v = [df[f"mu{i}_{k}"] for i in (0, 1) for k in ("pt", "eta", "phi")]
    df["mass"], df["dimu_pt"], df["dimu_eta"], _ = dimuon(*v)
    df["delta_r"] = delta_r(v[1], v[2], v[4], v[5])
    df["os"] = df.mu0_charge * df.mu1_charge < 0
    df = df[df.mass.between(*MASS_WINDOW) & (df.mu0_pt > 17) & (df.mu1_pt > 8)]
    counts["mass_and_pt"] = len(df)
    return df.drop(columns=["mu0_charge", "mu1_charge"]).reset_index(drop=True), counts


def fetch(item):
    """Pobierz -> MD5 -> redukcja -> usuń surowy plik. Wznawialne."""
    out = PROCESSED / "parts" / f"{item['key']}.parquet"
    if not out.exists():
        raw = RAW / item["key"]
        md5 = hashlib.md5()
        with urllib.request.urlopen(item["links"]["self"], timeout=120) as r, open(raw, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                md5.update(chunk)
        if f"md5:{md5.hexdigest()}" != item["checksum"]:
            raw.unlink()
            raise OSError(f"zła suma kontrolna: {item['key']}")
        df, counts = skim(raw)
        out.with_suffix(".json").write_text(json.dumps(counts))
        df.to_parquet(out)
        raw.unlink()
    return item["key"]


def main(workers=4):
    for p in (RAW, PROCESSED / "parts"):
        p.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD, timeout=60) as r:
        items = [f for f in json.load(r)["files"] if f["key"].startswith("all_mu_")]
    items.sort(key=lambda f: f["size"])
    failed = []
    with ProcessPoolExecutor(workers) as ex:
        jobs = {ex.submit(fetch, i): i["key"] for i in items}
        for n, j in enumerate(as_completed(jobs), 1):
            try:
                print(f"[{n}/{len(items)}] {j.result()}", flush=True)
            except Exception as e:
                failed.append(jobs[j])
                print(f"[{n}/{len(items)}] BŁĄD {jobs[j]}: {e}", flush=True)
    if failed:
        sys.exit(f"{len(failed)} plików nie pobrano - uruchom ponownie, gotowe zostaną pominięte")
    parts = sorted((PROCESSED / "parts").glob("*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_parquet(OUT)
    flow = pd.DataFrame([json.loads(p.with_suffix(".json").read_text()) for p in parts]).sum()
    (ROOT / "results/metrics").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/metrics/cutflow.json").write_text(json.dumps({k: int(v) for k, v in flow.items()}, indent=1))
    print(flow, len(df))


if __name__ == "__main__":
    main()
