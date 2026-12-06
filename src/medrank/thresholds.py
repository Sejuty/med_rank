"""Threshold rules, fitted on the calibration split only.

A case is called positive when score >= threshold. The threshold for a target
sensitivity s is the k-th smallest positive score, where k = floor((1 - s) * n_pos):
at most k positives fall below it, so calibration sensitivity >= s
(ties only raise it). Mirrors human_ai's fixed_far.fit_threshold, but on the
positive class.

Rules:
  global    one threshold for everyone;
  per_view  one threshold for PA and one for AP, each at the target."""

import numpy as np

RULES = ("global", "per_view")


def for_sensitivity(scores, labels, target):
    pos = np.sort(np.asarray(scores, float)[np.asarray(labels) == 1])
    if len(pos) == 0:
        raise ValueError("no positives to fit a threshold on")
    k = int(np.floor((1.0 - target) * len(pos) + 1e-9))
    return float(pos[min(k, len(pos) - 1)])


def fit(rule, scores, labels, views, target):
    if rule == "global":
        return {"global": for_sensitivity(scores, labels, target)}
    if rule == "per_view":
        views = np.asarray(views)
        return {v: for_sensitivity(np.asarray(scores)[views == v],
                                   np.asarray(labels)[views == v], target)
                for v in sorted(set(views))}
    raise ValueError(f"unknown rule {rule!r}")


def apply(thresholds, scores, views):
    scores = np.asarray(scores, float)
    if "global" in thresholds:
        return scores >= thresholds["global"]
    t = np.array([thresholds[v] for v in np.asarray(views)])
    return scores >= t
