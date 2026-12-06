"""Fast group x view counting, used inside the bootstrap loop.

Equivalent to metrics.by_group / metrics.standardised (tested against them),
but with np.bincount so 1,000 draws x several options stay fast."""

import numpy as np


class Coder:
    """Integer codes for groups and views, fixed for the whole analysis."""

    def __init__(self, groups, views):
        self.groups = sorted(set(groups))
        self.views = sorted(set(views))
        self.g = np.searchsorted(self.groups, np.asarray(groups))
        self.v = np.searchsorted(self.views, np.asarray(views))
        self.G, self.V = len(self.groups), len(self.views)


def counts(y, pred, gcode, vcode, G, V):
    """tp, pos, fp, neg as (G, V) arrays."""
    cell = gcode * V + vcode
    y = np.asarray(y, int)
    pred = np.asarray(pred, float)
    n = G * V
    pos = np.bincount(cell, weights=(y == 1).astype(float), minlength=n)
    tp = np.bincount(cell, weights=(y == 1) * pred, minlength=n)
    neg = np.bincount(cell, weights=(y == 0).astype(float), minlength=n)
    fp = np.bincount(cell, weights=(y == 0) * pred, minlength=n)
    return [a.reshape(G, V) for a in (tp, pos, fp, neg)]


def _div(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b > 0)


def raw(tp, pos, fp, neg):
    """Per-group sensitivity and FPR, all views pooled."""
    return _div(tp.sum(1), pos.sum(1)), _div(fp.sum(1), neg.sum(1))


def within_view(tp, pos, fp, neg):
    """(G, V) sensitivity and FPR."""
    return _div(tp, pos), _div(fp, neg)


def standardise(cell_rate, ref):
    """Combine (G, V) rates with reference view weights `ref` (length V);
    views with no cases in a group are dropped and weights renormalised."""
    ref = np.asarray(ref, float)
    ok = ~np.isnan(cell_rate)
    w = np.where(ok, ref[None, :], 0.0)
    total = (np.where(ok, cell_rate, 0.0) * w).sum(1)
    return _div(total, w.sum(1))


def worst_gap(values, worst="min"):
    v = values[~np.isnan(values)]
    if len(v) == 0:
        return np.nan, np.nan
    return (v.min() if worst == "min" else v.max()), v.max() - v.min()
