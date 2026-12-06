"""Temperature scaling and calibration metrics for a binary classifier.

Calibration of P(effusion), the positive-class probability.

ece_sweep follows Roelofs et al. (AISTATS 2022): equal-mass bins, using the
largest number of bins for which the bin-wise label means are still
monotonically non-decreasing in confidence. Optional sample weights allow
prevalence-reweighted ECE for subgroups."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

EPS = 1e-12


def sigmoid(z):
    return expit(np.asarray(z, dtype=float))


def nll(p, y, w=None):
    p = np.clip(p, EPS, 1 - EPS)
    return float(np.average(-(y * np.log(p) + (1 - y) * np.log(1 - p)), weights=w))


def brier(p, y, w=None):
    return float(np.average((p - y) ** 2, weights=w))


def fit_temperature(logits, labels, bounds=(-3.0, 3.0)):
    """T > 0 minimising NLL of sigmoid(logits / T). Searched on log T."""
    z, y = np.asarray(logits, float), np.asarray(labels, float)
    res = minimize_scalar(lambda lt: nll(sigmoid(z / np.exp(lt)), y),
                          bounds=bounds, method="bounded", options={"xatol": 1e-6})
    return float(np.exp(res.x))


def _bin_stats(p, y, w, edges_idx):
    """Weighted mean confidence, mean label and weight of each index chunk."""
    conf, acc, mass = [], [], []
    for idx in edges_idx:
        ww = w[idx]
        s = ww.sum()
        conf.append((p[idx] * ww).sum() / s)
        acc.append((y[idx] * ww).sum() / s)
        mass.append(s)
    return np.array(conf), np.array(acc), np.array(mass)


class _Sorted:
    """Cumulative sums over confidence-sorted data, so any equal-mass binning
    costs O(bins) instead of O(n)."""

    def __init__(self, p, y, w=None):
        p, y = np.asarray(p, float), np.asarray(y, float)
        w = np.ones_like(p) if w is None else np.asarray(w, float)
        o = np.argsort(p, kind="stable")
        self.n = len(p)
        self.cw = np.concatenate([[0.0], np.cumsum(w[o])])
        self.cpw = np.concatenate([[0.0], np.cumsum(p[o] * w[o])])
        self.cyw = np.concatenate([[0.0], np.cumsum(y[o] * w[o])])

    def bins(self, n_bins):
        # Same boundaries as np.array_split(range(n), n_bins).
        q, r = divmod(self.n, n_bins)
        sizes = np.full(n_bins, q)
        sizes[:r] += 1
        edges = np.concatenate([[0], np.cumsum(sizes)])
        mass = np.diff(self.cw[edges])
        safe = np.where(mass > 0, mass, 1.0)
        conf = np.diff(self.cpw[edges]) / safe
        acc = np.diff(self.cyw[edges]) / safe
        return conf, acc, mass


def ece_equal_mass(p, y, n_bins, w=None, _s=None):
    s = _Sorted(p, y, w) if _s is None else _s
    conf, acc, mass = s.bins(n_bins)
    return float((mass * np.abs(conf - acc)).sum() / mass.sum()), acc


def ece_sweep(p, y, w=None, max_bins=None):
    """ECE_sweep (equal mass, L1). Returns (ece, n_bins)."""
    s = _Sorted(p, y, w)
    max_bins = s.n if max_bins is None else min(max_bins, s.n)
    best = ece_equal_mass(None, None, 1, _s=s)[0], 1
    for b in range(2, max_bins + 1):
        ece, acc = ece_equal_mass(None, None, b, _s=s)
        if np.any(np.diff(acc) < 0):
            break
        best = ece, b
    return best


def ece_equal_width(p, y, n_bins=15, w=None):
    p, y = np.asarray(p, float), np.asarray(y, float)
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += w[m].sum() * abs(np.average(p[m], weights=w[m]) - np.average(y[m], weights=w[m]))
    return float(total / w.sum())


def reliability(p, y, n_bins=10):
    """Equal-mass reliability diagram data: mean confidence vs observed rate."""
    order = np.argsort(p, kind="stable")
    conf, acc, mass = _bin_stats(np.asarray(p, float), np.asarray(y, float),
                                 np.ones(len(p)), np.array_split(order, n_bins))
    return {"confidence": conf.tolist(), "observed": acc.tolist(), "count": mass.tolist()}


def prevalence_weights(y, target_prevalence):
    """Importance weights so a group's weighted prevalence equals the target.
    Used for group ECE / PPV comparisons (FNR and FPR do not need it)."""
    y = np.asarray(y, int)
    pi = y.mean()
    if pi in (0.0, 1.0):
        return np.ones(len(y))
    return np.where(y == 1, target_prevalence / pi, (1 - target_prevalence) / (1 - pi))
