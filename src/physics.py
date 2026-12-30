"""Kinematyka relatywistyczna par mionów (jednostki naturalne, c = 1, GeV)."""
import numpy as np

MUON_MASS = 0.1056583755  # GeV
UPSILON_MASSES = {"Υ(1S)": 9.4604, "Υ(2S)": 10.0234, "Υ(3S)": 10.3551}


def dimuon(pt1, eta1, phi1, pt2, eta2, phi2, m=MUON_MASS):
    """M² = (E1+E2)² - |p1+p2|². Zwraca (masa, pT, eta, phi) pary."""
    pt1, eta1, phi1, pt2, eta2, phi2 = (
        np.asarray(a, dtype=np.float64) for a in (pt1, eta1, phi1, pt2, eta2, phi2)
    )
    e = np.sqrt(m**2 + (pt1 * np.cosh(eta1)) ** 2) + np.sqrt(m**2 + (pt2 * np.cosh(eta2)) ** 2)
    px = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
    py = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
    pz = pt1 * np.sinh(eta1) + pt2 * np.sinh(eta2)
    pt = np.hypot(px, py)
    mass = np.sqrt(np.maximum(e**2 - px**2 - py**2 - pz**2, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = np.arcsinh(pz / pt)
    return mass, pt, eta, np.arctan2(py, px)


def delta_r(eta1, phi1, eta2, phi2):
    dphi = np.abs(np.asarray(phi1, float) - np.asarray(phi2, float))
    dphi = np.where(dphi > np.pi, 2 * np.pi - dphi, dphi)
    return np.hypot(dphi, np.asarray(eta1, float) - np.asarray(eta2, float))
