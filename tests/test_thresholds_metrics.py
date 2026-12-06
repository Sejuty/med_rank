import numpy as np
from sklearn.metrics import confusion_matrix

from medrank import metrics, subgroups, thresholds


def data(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=n) < 0.15).astype(int)
    views = np.where(rng.uniform(size=n) < 0.4, "AP", "PA")
    groups = rng.choice(["F|<40", "F|>=80", "M|<40", "M|>=80"], size=n)
    s = rng.normal(0, 1, n) + 1.5 * y - 0.7 * (views == "AP")
    return y, s, views, groups


def test_threshold_reaches_target():
    y, s, v, _ = data()
    for target in (0.85, 0.9, 0.95):
        t = thresholds.fit("global", s, y, v, target)
        pred = thresholds.apply(t, s, v)
        assert pred[y == 1].mean() >= target
        # And it is the highest such threshold: a hair higher would miss more.
        k = int(np.floor((1 - target) * (y == 1).sum()))
        assert (s[y == 1] < t["global"]).sum() <= k


def test_per_view_threshold_each_view():
    y, s, v, _ = data()
    t = thresholds.fit("per_view", s, y, v, 0.9)
    assert set(t) == {"AP", "PA"}
    pred = thresholds.apply(t, s, v)
    for view in ("AP", "PA"):
        m = (v == view) & (y == 1)
        assert pred[m].mean() >= 0.9


def test_rates_match_sklearn():
    y, s, v, _ = data()
    pred = s > 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    r = metrics.rates(y, pred)
    assert np.isclose(r["sens"], tp / (tp + fn))
    assert np.isclose(r["fpr"], fp / (fp + tn))
    assert np.isclose(r["ppv"], tp / (tp + fp))
    assert np.isclose(r["fnr"], 1 - r["sens"])


def test_fast_counts_match_slow():
    y, s, v, g = data()
    pred = s > 0.5
    coder = subgroups.Coder(g, v)
    tp, pos, fp, neg = subgroups.counts(y, pred, coder.g, coder.v, coder.G, coder.V)
    sens_raw, fpr_raw = subgroups.raw(tp, pos, fp, neg)
    slow = metrics.by_group(y, pred, g)
    for i, name in enumerate(coder.groups):
        assert np.isclose(sens_raw[i], slow[name]["sens"])
        assert np.isclose(fpr_raw[i], slow[name]["fpr"])
    mix = metrics.view_mix(y, v, positive=True)
    ref = np.array([mix[x] for x in coder.views])
    sens_cell, _ = subgroups.within_view(tp, pos, fp, neg)
    fast_std = subgroups.standardise(sens_cell, ref)
    slow_std, incomplete = metrics.standardised(y, pred, g, v, "sens", mix)
    assert not incomplete
    for i, name in enumerate(coder.groups):
        assert np.isclose(fast_std[i], slow_std[name])


def test_standardisation_removes_pure_view_mix_gap():
    """Two groups with identical within-view sensitivity but different view
    mixes: raw sensitivities differ, standardised ones are equal."""
    rows = []
    # Within PA sensitivity 0.9, within AP 0.6, in both groups.
    for group, n_pa, n_ap in (("young", 900, 100), ("old", 300, 700)):
        for view, n, sens in (("PA", n_pa, 0.9), ("AP", n_ap, 0.6)):
            hits = int(round(sens * n))
            rows += [(group, view, 1, True)] * hits + [(group, view, 1, False)] * (n - hits)
    g, v, y, pred = map(np.array, zip(*rows))
    coder = subgroups.Coder(g, v)
    tp, pos, fp, neg = subgroups.counts(y, pred, coder.g, coder.v, coder.G, coder.V)
    raw, _ = subgroups.raw(tp, pos, fp, neg)
    assert abs(raw[0] - raw[1]) > 0.1
    cell, _ = subgroups.within_view(tp, pos, fp, neg)
    std = subgroups.standardise(cell, np.array([0.5, 0.5]))
    assert np.isclose(std[0], std[1])
    assert subgroups.worst_gap(std)[1] < 1e-12
