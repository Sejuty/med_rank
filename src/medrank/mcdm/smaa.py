"""SMAA-2 (Lahdelma and Salminen 2001) with fixed-bounds TOPSIS as the
ranking rule and the hard rule applied inside every draw.

Modes (RQ2):
  weights      flat Dirichlet weights; criteria at their point values
  measurement  equal (config) weights; criteria from bootstrap x seed draws
  both         flat Dirichlet weights and measurement draws

Per option: feasibility probability (share of draws passing the hard rule),
rank acceptability (share of draws at each rank; infeasible options are
ranked after all feasible ones, and their 'rank' is reported separately as
infeasible), central weight vector and confidence factor (weights mode and
both mode)."""

import numpy as np

from medrank.mcdm.constraints import feasible
from medrank.mcdm.topsis import topsis_bounds_batch


def ranks(score):
    """Rank (0 = first) per draw. score: (n, m)."""
    return np.argsort(np.argsort(-score, axis=1, kind="stable"), axis=1, kind="stable")


def rank_draws(x, w, dec, rule):
    """x: (n, m, k); w: (n, k) or (k,). Returns ranks (n, m), feasible (n, m)."""
    cc = topsis_bounds_batch(x, w, dec.bounds, dec.directions)
    ok = feasible(x, dec.criteria, dec.directions, rule)
    score = np.where(ok, cc, cc - 2.0)       # infeasible always below feasible
    return ranks(score), ok


def run(dec, rule, weights, n, seed, modes=("weights", "measurement", "both")):
    rng = np.random.default_rng(seed)
    k, m = len(dec.criteria), len(dec.options)
    point = np.broadcast_to(dec.point, (n, m, k))
    meas = dec.draws(rng, n)
    dirichlet = rng.dirichlet(np.ones(k), size=n)
    fixed_w = np.asarray(weights, float)
    setups = {"weights": (point, dirichlet), "measurement": (meas, fixed_w),
              "both": (meas, dirichlet)}
    out = {}
    for mode in modes:
        x, w = setups[mode]
        r, ok = rank_draws(x, w, dec, rule)
        res = {"feasibility": {o: float(ok[:, i].mean()) for i, o in enumerate(dec.options)},
               "rank_acceptability": {o: [float(np.mean((r[:, i] == q) & ok[:, i])) for q in range(m)]
                                      for i, o in enumerate(dec.options)},
               "first_rank": {o: float(np.mean((r[:, i] == 0) & ok[:, i]))
                              for i, o in enumerate(dec.options)},
               "no_feasible_option": float(np.mean(~ok.any(axis=1)))}
        if w.ndim == 2:
            central, confidence = {}, {}
            for i, o in enumerate(dec.options):
                first = (r[:, i] == 0) & ok[:, i]
                if not first.any():
                    central[o], confidence[o] = None, 0.0
                    continue
                wc = w[first].mean(axis=0)
                central[o] = dict(zip(dec.criteria, map(float, wc)))
                # Confidence factor: share of measurement draws in which the
                # option ranks first under its own central weights.
                rc, okc = rank_draws(meas, wc, dec, rule)
                confidence[o] = float(np.mean((rc[:, i] == 0) & okc[:, i]))
            res["central_weights"], res["confidence_factor"] = central, confidence
        out[mode] = res
    return out
