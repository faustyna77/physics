"""Wybór próbek, cechy wejściowe i podział na regiony masy."""
import numpy as np
import pandas as pd

SR = (9.0, 10.6)       # region sygnałowy: Υ(1S), Υ(2S), Υ(3S)
SB = (5.0, 16.0)       # pełne okno; poza SR to pasma boczne (tło)
ISO_CUT = 0.55         # anty-izolacja jak w publikacji
FEATURES = ["dimu_pt", "mu0_ip3d", "mu1_ip3d"]   # wybór z publikacji, ustalony przed treningiem
FEATURE_LABELS = {"dimu_pt": "pT pary mionów [GeV]",
                  "mu0_ip3d": "IP3D twardszego mionu [cm]",
                  "mu1_ip3d": "IP3D miększego mionu [cm]"}
SAMPLES = {"os": "Sygnałowa: μ⁺μ⁻, nieizolowane",
           "ss": "Kontrolna: μ±μ±, nieizolowane",
           "iso": "Niezależna: μ⁺μ⁻, pozostałe (izolowane)"}


def select(df, sample):
    anti = (df.mu0_iso04 >= ISO_CUT) & (df.mu1_iso04 >= ISO_CUT)
    mask = {"os": anti & df.os, "ss": anti & ~df.os, "iso": ~anti & df.os}[sample]
    return df[mask].reset_index(drop=True)


def in_sr(mass):
    m = np.asarray(mass)
    return (m >= SR[0]) & (m < SR[1])


def to_inputs(df):
    """Wszystkie cechy są dodatnie i mają długie ogony, więc bierzemy logarytm."""
    x = df[FEATURES].to_numpy(np.float64)
    return np.log10(np.maximum(x, 1e-5)).astype(np.float32)


def cwola_weights(mass):
    """SR, lewe i prawe pasmo mają wagi 1/2, 1/4, 1/4.

    Równe wagi obu pasm znoszą w pierwszym rzędzie liniową korelację cech z masą.
    """
    m = np.asarray(mass)
    sr = in_sr(m)
    w = np.zeros(len(m), np.float32)
    for region, share in ((sr, 0.5), (m < SR[0], 0.25), (m >= SR[1], 0.25)):
        w[region] = share / max(region.sum(), 1)
    return w * len(m)


def folds(n, k=5, seed=2016):
    f = np.arange(n) % k
    np.random.default_rng(seed).shuffle(f)
    return f
