"""Hard rules: pass/fail checks applied BEFORE ranking.

A rule {criterion: level} passes when the option's value is >= level for a
benefit criterion and <= level for a cost criterion. Only options that pass
are ranked; this stops a cheap model from "buying back" missed diagnoses."""

import numpy as np

from medrank.mcdm.topsis import BENEFIT


def feasible(x, criteria, directions, rule):
    """x: (..., m, k). Returns bool (..., m)."""
    x = np.asarray(x, float)
    ok = np.ones(x.shape[:-1], dtype=bool)
    for name, level in rule.items():
        j = criteria.index(name)
        col = x[..., j]
        passed = col >= level if directions[j] == BENEFIT else col <= level
        ok &= passed & ~np.isnan(col)
    return ok
