"""Statystyka: dopasowanie tła w pasmach bocznych i istotność nadwyżki w SR.

Tło: exp(wielomian) w masie, dopasowane największą wiarygodnością (Poisson) tylko do
pasm bocznych i interpolowane do SR. Istotność: test ilorazu wiarygodności, w którym
parametry tła są profilowane, więc niepewność interpolacji wchodzi do wyniku.
"""
import numpy as np

from .preprocessing import SB, SR

BIN_RATIO = (SR[1] / SR[0]) ** (1 / 11)   # szerokość względna ok. 1,5% jak w publikacji
DEGREE = 5


def mass_bins():
    left = SR[0] / BIN_RATIO ** np.arange(int(np.log(SR[0] / SB[0]) / np.log(BIN_RATIO)), 0, -1)
    sr = SR[0] * BIN_RATIO ** np.arange(12)
    right = SR[1] * BIN_RATIO ** np.arange(1, int(np.log(SB[1] / SR[1]) / np.log(BIN_RATIO)) + 1)
    return np.concatenate([left, sr, right])


EDGES = mass_bins()
CENTERS = np.sqrt(EDGES[1:] * EDGES[:-1])
IS_SR = (CENTERS > SR[0]) & (CENTERS < SR[1])


def _design(degree):
    t = np.log(CENTERS)
    t = 2 * (t - t.min()) / (t.max() - t.min()) - 1
    return np.polynomial.chebyshev.chebvander(t, degree)


def _poisson_fit(X, y, beta=None):
    """Regresja Poissona metodą Newtona. Problem wypukły, więc minimum jest jedno."""
    if beta is None:
        beta = np.zeros(X.shape[1])
        beta[0] = np.log(max(y.mean(), 1e-3))
    ridge = 1e-6 * np.eye(X.shape[1])

    def nll(b):
        eta = np.clip(X @ b, -50, 50)
        return np.exp(eta).sum() - y @ eta + 0.5e-6 * b @ b

    cur = nll(beta)
    for _ in range(200):
        mu = np.exp(np.clip(X @ beta, -50, 50))
        H = X.T @ (mu[:, None] * X) + ridge
        g = X.T @ (y - mu) - 1e-6 * beta
        step = np.linalg.solve(H, g)
        a = 1.0
        while (new := nll(beta + a * step)) > cur and a > 1e-8:
            a /= 2
        if a <= 1e-8:
            break
        beta, done = beta + a * step, cur - new < 1e-10
        cur = new
        if done:
            break
    return beta, np.linalg.inv(H)


def _pois_ll(n, mu):
    mu = np.maximum(mu, 1e-300)
    return np.sum(np.where(n > 0, n * np.log(mu), 0) - mu)


def bump_hunt(mass, degree=DEGREE):
    """Zwraca S, B, niepewności, istotność Z i krzywą tła dla podanych mas."""
    counts = np.histogram(mass, EDGES)[0].astype(float)
    X = _design(degree)
    n_sr = counts[IS_SR].sum()
    res = {"counts": counts, "n_sr": n_sr}
    if (counts[~IS_SR] > 0).sum() <= degree + 1:
        return res | {"S": np.nan, "B": np.nan, "S_err": np.nan, "B_err": np.nan, "Z": np.nan,
                      "SB_ratio": np.nan, "bkg": np.full(len(counts), np.nan), "chi2_ndf": np.nan}
    Xs, ys = X[~IS_SR], counts[~IS_SR]
    b1, cov = _poisson_fit(Xs, ys)
    bkg = np.exp(np.clip(X @ b1, -50, 50))
    B = bkg[IS_SR].sum()
    grad = (bkg[IS_SR, None] * X[IS_SR]).sum(0)
    B_err = float(np.sqrt(grad @ cov @ grad))
    S = n_sr - B

    # hipoteza zerowa: ta sama krzywa musi opisać pasma boczne i sumę zliczeń w SR
    Z = 0.0
    if S != 0:
        ll1 = _pois_ll(ys, bkg[~IS_SR]) + _pois_ll(np.array([n_sr]), np.array([n_sr]))
        b0 = _fit_null(X, ys, n_sr, b1)
        mu0 = np.exp(np.clip(X @ b0, -50, 50))
        ll0 = _pois_ll(ys, mu0[~IS_SR]) + _pois_ll(np.array([n_sr]), np.array([mu0[IS_SR].sum()]))
        Z = float(np.sign(S) * np.sqrt(max(2 * (ll1 - ll0), 0)))
    chi2 = np.sum((ys - bkg[~IS_SR]) ** 2 / np.maximum(bkg[~IS_SR], 1e-9))
    return res | {"S": S, "B": B, "S_err": float(np.sqrt(n_sr + B_err**2)), "B_err": B_err, "Z": Z,
                  "SB_ratio": S / B, "bkg": bkg, "chi2_ndf": chi2 / (len(ys) - degree - 1)}


def _fit_null(X, ys, n_sr, beta):
    """Maksimum wiarygodności, gdy SR jest jednym zliczeniem o średniej równej sumie tła (EM).

    Podział n_sr między biny proporcjonalnie do bieżącego tła daje zwykłą regresję Poissona;
    iteracja zbiega do profilu dokładnej wiarygodności.
    """
    y = np.empty(len(X))
    y[~IS_SR] = ys
    for _ in range(50):
        mu = np.exp(np.clip(X[IS_SR] @ beta, -50, 50))
        y[IS_SR] = n_sr * mu / mu.sum()
        new, _ = _poisson_fit(X, y, beta)
        if np.max(np.abs(new - beta)) < 1e-7:
            return new
        beta = new
    return beta


def rejection(score, mass, fold=None):
    """Zamienia wynik sieci na ułamek zdarzeń z pasm bocznych o niższym wyniku (0-1).

    Liczone osobno w każdym foldzie, bo każdy ma własne sieci. Próg 0,90 oznacza więc
    "odrzuć 90% tła".
    """
    score, mass = np.asarray(score), np.asarray(mass)
    fold = np.zeros(len(score), int) if fold is None else np.asarray(fold)
    side = (mass < SR[0]) | (mass >= SR[1])
    out = np.empty(len(score))
    for f in np.unique(fold):
        i = fold == f
        ref = np.sort(score[i & side])
        out[i] = np.searchsorted(ref, score[i], side="left") / len(ref)
    return out
