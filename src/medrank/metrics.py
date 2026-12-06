"""Error rates, overall and by group, including view standardisation.

FNR = 1 - sensitivity (missed effusions); FPR = false alarms among negatives.
Both are computed within positives / within negatives, so they do not depend
directly on a group's prevalence; PPV does.

View standardisation (RQ3): a group's sensitivity is recomputed as if its
positives had the reference view mix (the PA/AP share of all test positives):
    sens_std(g) = sum_v  ref_pos(v) * sens(g, v)
and likewise FPR with the negatives' view mix. This removes differences that
come only from one group having more lying-down (AP) X-rays."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def rates(y, pred, w=None):
    y = np.asarray(y, int)
    pred = np.asarray(pred, bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    tp = w[(y == 1) & pred].sum()
    fn = w[(y == 1) & ~pred].sum()
    fp = w[(y == 0) & pred].sum()
    tn = w[(y == 0) & ~pred].sum()
    pos, neg = tp + fn, fp + tn
    nan = float("nan")
    return {
        "n": int(len(y)), "n_pos": int((y == 1).sum()),
        "prevalence": float(pos / (pos + neg)) if pos + neg else nan,
        "sens": float(tp / pos) if pos else nan,
        "fnr": float(fn / pos) if pos else nan,
        "fpr": float(fp / neg) if neg else nan,
        "spec": float(tn / neg) if neg else nan,
        "ppv": float(tp / (tp + fp)) if tp + fp else nan,
    }


def ranking(y, score):
    y = np.asarray(y, int)
    if len(np.unique(y)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {"auroc": float(roc_auc_score(y, score)),
            "auprc": float(average_precision_score(y, score))}


def by_group(y, pred, groups):
    groups = np.asarray(groups)
    return {g: rates(np.asarray(y)[groups == g], np.asarray(pred)[groups == g])
            for g in sorted(set(groups))}


def view_mix(y, views, positive):
    """Share of each view among positives (positive=True) or negatives."""
    y, views = np.asarray(y, int), np.asarray(views)
    sel = views[y == (1 if positive else 0)]
    vs, counts = np.unique(sel, return_counts=True)
    return dict(zip(vs, counts / counts.sum()))


def standardised(y, pred, groups, views, metric, ref_mix):
    """Per-group metric ('sens' or 'fpr') standardised to `ref_mix` over views.
    If a group has no cases for a view, the remaining views' weights are
    renormalised and the group is listed in `incomplete`."""
    y, pred = np.asarray(y, int), np.asarray(pred, bool)
    groups, views = np.asarray(groups), np.asarray(views)
    out, incomplete = {}, []
    for g in sorted(set(groups)):
        total, wsum = 0.0, 0.0
        for v, wv in ref_mix.items():
            m = (groups == g) & (views == v)
            val = rates(y[m], pred[m])[metric] if m.any() else float("nan")
            if np.isnan(val):
                continue
            total += wv * val
            wsum += wv
        if wsum < 1 - 1e-9:
            incomplete.append(g)
        out[g] = total / wsum if wsum > 0 else float("nan")
    return out, incomplete


def worst_and_gap(per_group, worst="min"):
    vals = np.array([v for v in per_group.values() if not np.isnan(v)])
    if len(vals) == 0:
        return float("nan"), float("nan")
    w = vals.min() if worst == "min" else vals.max()
    return float(w), float(vals.max() - vals.min())
