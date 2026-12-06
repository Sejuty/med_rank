"""Decision matrix: options x ranked criteria, plus its uncertainty draws.

Criteria and directions come from the config. Values come from
analyse.py (criteria_point.csv, criteria_boot.npz) and benchmark_cost.py
(cost.json). `variant="raw"` swaps the view-standardised worst-group
sensitivity for the unadjusted one (the RQ3 link)."""

import json

import numpy as np
import pandas as pd

COST_KEYS = {"ms_per_image": "ms_per_image_b32", "params": "params",
             "train_seconds": "train_seconds"}
RAW_SWAP = {"worst_group_sens": "worst_group_sens_raw", "gap_sens": "gap_sens_raw",
            "worst_group_fpr": "worst_group_fpr_raw", "gap_fpr": "gap_fpr_raw"}


class Decision:
    def __init__(self, paths, cfg, variant="adjusted", point_file="criteria_point.csv"):
        mc = cfg["mcdm"]
        self.criteria = list(mc["criteria"])
        self.directions = list(mc["directions"])
        self.variant = variant
        src = {c: (RAW_SWAP.get(c, c) if variant == "raw" else c) for c in self.criteria}

        point = pd.read_csv(paths.results / point_file)
        z = np.load(paths.results / "criteria_boot.npz")
        self.options = [str(o) for o in z["options"]]
        boot_crit = [str(c) for c in z["criteria"]]
        cost = json.loads((paths.results / "cost.json").read_text())["models"]
        self.models = [o.split("|")[0] for o in self.options]

        m, k = len(self.options), len(self.criteria)
        self.point = np.full((m, k), np.nan)
        boot = z["boot"]                                   # (B, m, S, C)
        self.boot = np.full(boot.shape[:3] + (k,), np.nan)
        for j, c in enumerate(self.criteria):
            s = src[c]
            if c in COST_KEYS:
                vals = np.array([cost[mm][COST_KEYS[c]] for mm in self.models], dtype=float)
                self.point[:, j] = vals
                self.boot[..., j] = vals[None, :, None]
                continue
            means = point.groupby("option")[s].mean()
            self.point[:, j] = [means[o] for o in self.options]
            self.boot[..., j] = boot[..., boot_crit.index(s)]
        # Seeds actually present per option (NaN slots are missing seeds).
        self.seed_ok = ~np.isnan(self.boot[0, :, :, 0])   # (m, S)

        self.bounds = []
        for j, c in enumerate(self.criteria):
            lo, hi = mc["bounds"][c]
            if hi is None:
                hi = 1.2 * np.nanmax(self.point[:, j])
            self.bounds.append((float(lo), float(hi)))
        self.out_of_bounds = {
            c: [o for o, v in zip(self.options, self.point[:, j])
                if not (self.bounds[j][0] <= v <= self.bounds[j][1])]
            for j, c in enumerate(self.criteria)}

        # Same seed for both rules of one model within a draw.
        self.model_names = sorted(set(self.models))
        self.model_of = np.array([self.model_names.index(mm) for mm in self.models])

    def draws(self, rng, n):
        """(n, m, k) measurement draws: a random bootstrap replicate and, per
        model, a random available seed."""
        B, m, S, k = self.boot.shape
        b = rng.integers(0, B, size=n)
        out = np.empty((n, m, k))
        seed_choice = np.empty((n, len(self.model_names)), dtype=int)
        for mi, name in enumerate(self.model_names):
            opts = np.where(self.model_of == mi)[0]
            avail = np.where(self.seed_ok[opts[0]])[0]
            seed_choice[:, mi] = rng.choice(avail, size=n)
        for i in range(m):
            s = seed_choice[:, self.model_of[i]]
            out[:, i, :] = self.boot[b, i, s, :]
        return out

    def fuzzy(self, alpha=0.05):
        """Triangles (lo, point, hi) per option and criterion from the
        bootstrap of the seed-mean. Constant criteria get (v, v, v)."""
        seed_mean = np.nanmean(self.boot, axis=2)          # (B, m, k)
        lo = np.nanpercentile(seed_mean, 100 * alpha / 2, axis=0)
        hi = np.nanpercentile(seed_mean, 100 * (1 - alpha / 2), axis=0)
        mid = self.point
        return np.stack([np.minimum(lo, mid), mid, np.maximum(hi, mid)], axis=-1)
