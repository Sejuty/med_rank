"""Patient-cluster bootstrap.

Each draw resamples test PATIENTS with replacement and keeps all of a
patient's images together (images of one patient are not independent).
Draws are generated from one seed and used for every option, so option
comparisons are paired. Thresholds and temperatures are fitted on the
calibration split and held fixed: the bootstrap measures test-set
uncertainty only."""

import numpy as np


def draws(patient_ids, n_draws, seed):
    """Yield image-index arrays, one per draw."""
    patient_ids = np.asarray(patient_ids)
    uniq, inverse = np.unique(patient_ids, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    starts = np.searchsorted(inverse[order], np.arange(len(uniq)))
    ends = np.append(starts[1:], len(order))
    rng = np.random.default_rng(seed)
    for _ in range(n_draws):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        yield np.concatenate([order[starts[p]:ends[p]] for p in pick])


def percentile_ci(values, alpha=0.05):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))
