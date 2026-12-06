"""Other MCDM methods, to check the TOPSIS choice does not depend on the method.

benefit_form, vikor, promethee, borda, entropy_weights and critic_weights are
copied unchanged from the accused-by-default project
(human_ai/src/method_agreement.py). They min-max scale over the options
being compared, so they are run on the feasible set only.

VIKOR here returns -Q (higher = better) and does not apply VIKOR's
acceptable-advantage / stability conditions; PROMETHEE II uses a linear
preference function over each criterion's range."""

import numpy as np
from scipy.stats import kendalltau


def benefit_form(x, is_benefit):
    """Min-max scale every column to [0, 1] with 1 best."""
    lo, hi = x.min(axis=0), x.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return np.where(is_benefit, (x - lo) / span, (hi - x) / span)


def entropy_weights(x):
    p = x / x.sum(axis=0)
    e = -(p * np.log(np.where(p > 0, p, 1.0))).sum(axis=0) / np.log(len(x))
    d = 1.0 - e
    return d / d.sum()


def critic_weights(x, is_benefit):
    z = benefit_form(x, is_benefit)
    sd = z.std(axis=0, ddof=1)
    corr = np.nan_to_num(np.corrcoef(z, rowvar=False), nan=0.0)
    c = sd * (1.0 - corr).sum(axis=0)
    return c / c.sum()


def vikor(x, w, is_benefit, v=0.5):
    z = benefit_form(x, is_benefit)          # 1 = best, 0 = worst
    gap = w * (1.0 - z)
    s, r = gap.sum(axis=1), gap.max(axis=1)
    q = (v * (s - s.min()) / max(s.max() - s.min(), 1e-12)
         + (1 - v) * (r - r.min()) / max(r.max() - r.min(), 1e-12))
    return -q                                # higher = better


def promethee(x, w, is_benefit):
    z = benefit_form(x, is_benefit)
    m = len(x)
    pref = np.clip(z[:, None, :] - z[None, :, :], 0.0, 1.0)   # P_j(a, b), linear over the range
    pi = (pref * w).sum(axis=2)
    return (pi.sum(axis=1) - pi.sum(axis=0)) / (m - 1)          # net flow


def borda(x, w, is_benefit):
    z = benefit_form(x, is_benefit)
    points = np.argsort(np.argsort(z, axis=0), axis=0)          # 0 for worst, m-1 for best
    return (points * w).sum(axis=1)


def tau(score_a, score_b):
    """Kendall's tau between two score vectors (higher = better in both)."""
    if len(score_a) < 2:
        return float("nan")
    return float(kendalltau(-np.asarray(score_a), -np.asarray(score_b)).statistic)
