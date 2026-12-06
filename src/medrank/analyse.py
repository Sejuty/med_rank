"""Steps 4-5: calibration, thresholds, criteria, subgroups (RQ3), bootstrap.

    python -m medrank.analyse [--quick] [--B 1000]

Reads only the prediction files. For each (model, seed):
  temperature T fitted on calib; thresholds per rule fitted on calib logits.
For each option = (model, threshold rule) and seed, on test:
  overall sens / FPR / PPV, calibration (after T), AUROC,
  per sex x age group sensitivity and FPR: raw, within PA, within AP,
  and view-standardised (RQ3); worst group and gap.
Then a paired patient-cluster bootstrap over the test set.

Outputs (results/): calibration.csv, reliability.json, thresholds.json,
criteria_point.csv, criteria_summary.csv, criteria_boot.npz, rq3_groups.csv,
group_calibration.csv, criteria_point_target*.csv (threshold-target sweep)."""

import time
import warnings

import numpy as np
import pandas as pd

from medrank import bootstrap, calibration as cal, config, metrics, predict, subgroups, thresholds

MODEL_LEVEL = ["ece_sweep", "ece_sweep_raw", "brier", "nll", "auroc"]
OPTION_LEVEL = ["sens", "fpr", "ppv",
                "worst_group_sens", "gap_sens", "worst_group_sens_raw", "gap_sens_raw",
                "worst_group_fpr", "gap_fpr", "worst_group_fpr_raw", "gap_fpr_raw"]
CRITERIA = OPTION_LEVEL + MODEL_LEVEL
GROUP_METRICS = ["sens_raw", "sens_std", "fpr_raw", "fpr_std"]


class Run:
    """One trained model (model, seed), with T and thresholds fitted on calib."""

    def __init__(self, model, seed, df, rules, targets):
        self.model, self.seed = model, seed
        df = df.sort_values(["split", "image_id"]).reset_index(drop=True)
        cb, te = df[df["split"] == "calib"], df[df["split"] == "test"]
        self.T = cal.fit_temperature(cb["logit"].values, cb["label"].values)
        self.thresholds = {t: {r: thresholds.fit(r, cb["logit"].values, cb["label"].values,
                                                  cb["view"].values, t) for r in rules}
                           for t in targets}
        self.test = te.reset_index(drop=True)
        self.logit = self.test["logit"].values
        self.p_raw = cal.sigmoid(self.logit)
        self.p_cal = cal.sigmoid(self.logit / self.T)


def model_level(y, logit, p_raw, p_cal):
    return {"ece_sweep": cal.ece_sweep(p_cal, y)[0],
            "ece_sweep_raw": cal.ece_sweep(p_raw, y)[0],
            "brier": cal.brier(p_cal, y), "nll": cal.nll(p_cal, y),
            "auroc": metrics.ranking(y, logit)["auroc"]}


def option_level(y, pred, g, v, coder, ref_pos, ref_neg):
    tp, pos, fp, neg = subgroups.counts(y, pred, g, v, coder.G, coder.V)
    sens_raw, fpr_raw = subgroups.raw(tp, pos, fp, neg)
    sens_cell, fpr_cell = subgroups.within_view(tp, pos, fp, neg)
    sens_std = subgroups.standardise(sens_cell, ref_pos)
    fpr_std = subgroups.standardise(fpr_cell, ref_neg)
    out = {"sens": tp.sum() / pos.sum(), "fpr": fp.sum() / neg.sum(),
           "ppv": tp.sum() / max(tp.sum() + fp.sum(), 1e-12)}
    out["worst_group_sens"], out["gap_sens"] = subgroups.worst_gap(sens_std, "min")
    out["worst_group_sens_raw"], out["gap_sens_raw"] = subgroups.worst_gap(sens_raw, "min")
    out["worst_group_fpr"], out["gap_fpr"] = subgroups.worst_gap(fpr_std, "max")
    out["worst_group_fpr_raw"], out["gap_fpr_raw"] = subgroups.worst_gap(fpr_raw, "max")
    groups = {"sens_raw": sens_raw, "sens_std": sens_std, "fpr_raw": fpr_raw,
              "fpr_std": fpr_std, "sens_cell": sens_cell, "fpr_cell": fpr_cell,
              "pos_cell": pos, "neg_cell": neg}
    return out, groups


def load_runs(paths, cfg):
    preds = predict.load_all(paths)
    a = cfg["analysis"]
    targets = sorted(set([a["target_sensitivity"]] + list(cfg["mcdm"]["sensitivity"]["target_sensitivity"])))
    runs = [Run(m, s, df, a["threshold_rules"], targets) for (m, s), df in preds.items()]
    ref = runs[0].test["image_id"].values
    for r in runs[1:]:
        if not np.array_equal(r.test["image_id"].values, ref):
            raise SystemExit(f"{r.model} s{r.seed}: test images differ from {runs[0].model}")
    return runs


def main():
    ap = config.parser("Criteria, subgroups and bootstrap")
    ap.add_argument("--B", type=int, default=None)
    args = ap.parse_args()
    cfg, paths = config.setup(args)
    a = cfg["analysis"]
    B = args.B or (50 if args.quick else a["bootstrap_B"])
    target = a["target_sensitivity"]
    rules = a["threshold_rules"]

    runs = load_runs(paths, cfg)
    test = runs[0].test
    y = test["label"].values.astype(int)
    coder = subgroups.Coder(test["group"].values, test["view"].values)
    mix_pos = metrics.view_mix(y, test["view"].values, positive=True)
    mix_neg = metrics.view_mix(y, test["view"].values, positive=False)
    ref_pos = np.array([mix_pos.get(v, 0.0) for v in coder.views])
    ref_neg = np.array([mix_neg.get(v, 0.0) for v in coder.views])
    prevalence = float(y.mean())
    print(f"test: {len(y)} images, {test['patient_id'].nunique()} patients, "
          f"prevalence {prevalence:.3f}; positives' view mix {mix_pos}")

    models = sorted({r.model for r in runs})
    options = [(m, rule) for m in models for rule in rules]
    seeds = {m: sorted(r.seed for r in runs if r.model == m) for m in models}
    max_seeds = max(len(s) for s in seeds.values())
    seed_slot = {(r.model, r.seed): seeds[r.model].index(r.seed) for r in runs}

    # ---- calibration table + reliability -----------------------------------
    cal_rows, rel = [], {}
    for r in runs:
        row = {"model": r.model, "seed": r.seed, "temperature": r.T}
        for tag, p in (("raw", r.p_raw), ("cal", r.p_cal)):
            row[f"ece_sweep_{tag}"], row[f"ece_bins_{tag}"] = cal.ece_sweep(p, y)
            row[f"ece_ew_{tag}"] = cal.ece_equal_width(p, y, a["ece_equal_width_bins"])
            row[f"brier_{tag}"] = cal.brier(p, y)
            row[f"nll_{tag}"] = cal.nll(p, y)
            rel[f"{r.model}_s{r.seed}_{tag}"] = cal.reliability(p, y)
        row.update(metrics.ranking(y, r.logit))
        cal_rows.append(row)
    pd.DataFrame(cal_rows).to_csv(paths.results / "calibration.csv", index=False)
    config.write_json(paths.results / "reliability.json", rel)
    config.write_json(paths.results / "thresholds.json",
                      {f"{r.model}_s{r.seed}": {"temperature": r.T,
                                                 "thresholds": {str(t): v for t, v in r.thresholds.items()}}
                       for r in runs})

    # ---- point criteria (main target + target sweep) -------------------------
    point_rows, group_rows = [], []
    ml_point = {(r.model, r.seed): model_level(y, r.logit, r.p_raw, r.p_cal) for r in runs}
    for t in sorted(runs[0].thresholds):
        rows_t = []
        for r in runs:
            for rule in rules:
                pred = thresholds.apply(r.thresholds[t][rule], r.logit, test["view"].values)
                ol, grp = option_level(y, pred, coder.g, coder.v, coder, ref_pos, ref_neg)
                rows_t.append({"option": f"{r.model}|{rule}", "model": r.model, "rule": rule,
                               "seed": r.seed, "target": t, **ol, **ml_point[(r.model, r.seed)]})
                if t == target:
                    for gi, gname in enumerate(coder.groups):
                        gr = {"option": f"{r.model}|{rule}", "model": r.model, "rule": rule,
                              "seed": r.seed, "group": gname,
                              "n_pos": int(grp["pos_cell"][gi].sum()),
                              "n_neg": int(grp["neg_cell"][gi].sum()),
                              "prevalence": grp["pos_cell"][gi].sum() /
                              max(grp["pos_cell"][gi].sum() + grp["neg_cell"][gi].sum(), 1)}
                        for k in GROUP_METRICS:
                            gr[k] = grp[k][gi]
                        for vi, vname in enumerate(coder.views):
                            gr[f"sens_{vname}"] = grp["sens_cell"][gi, vi]
                            gr[f"fpr_{vname}"] = grp["fpr_cell"][gi, vi]
                            gr[f"n_pos_{vname}"] = int(grp["pos_cell"][gi, vi])
                        # Share of the group's positives that are lying-down (AP).
                        gr["ap_share_pos"] = (grp["pos_cell"][gi, coder.views.index("AP")] /
                                              max(grp["pos_cell"][gi].sum(), 1)
                                              if "AP" in coder.views else np.nan)
                        group_rows.append(gr)
        df_t = pd.DataFrame(rows_t)
        if t == target:
            point_rows = df_t
        else:
            df_t.to_csv(paths.results / f"criteria_point_target{t:.2f}.csv", index=False)
    point_rows.to_csv(paths.results / "criteria_point.csv", index=False)

    # ---- group calibration and PPV, prevalence-reweighted --------------------
    gc_rows = []
    for r in runs:
        for gname in coder.groups:
            m = test["group"].values == gname
            yg = y[m]
            if yg.sum() == 0 or yg.sum() == len(yg):
                continue
            w = cal.prevalence_weights(yg, prevalence)
            row = {"model": r.model, "seed": r.seed, "group": gname, "n": int(m.sum()),
                   "prevalence": float(yg.mean()),
                   "ece_sweep": cal.ece_sweep(r.p_cal[m], yg)[0],
                   "ece_sweep_prev_matched": cal.ece_sweep(r.p_cal[m], yg, w)[0]}
            for rule in rules:
                pred = thresholds.apply(r.thresholds[target][rule], r.logit[m], test["view"].values[m])
                row[f"ppv_{rule}"] = metrics.rates(yg, pred)["ppv"]
                row[f"ppv_{rule}_prev_matched"] = metrics.rates(yg, pred, w)["ppv"]
            gc_rows.append(row)
    pd.DataFrame(gc_rows).to_csv(paths.results / "group_calibration.csv", index=False)

    # ---- bootstrap ------------------------------------------------------------
    t0 = time.time()
    boot = np.full((B, len(options), max_seeds, len(CRITERIA)), np.nan, dtype=np.float32)
    gboot = np.full((B, len(options), max_seeds, len(GROUP_METRICS), coder.G), np.nan, dtype=np.float32)
    views_all = test["view"].values
    opt_index = {o: i for i, o in enumerate(options)}
    for b, idx in enumerate(bootstrap.draws(test["patient_id"].values, B, a["bootstrap_seed"])):
        yb, gb, vb = y[idx], coder.g[idx], coder.v[idx]
        for r in runs:
            ml = model_level(yb, r.logit[idx], r.p_raw[idx], r.p_cal[idx])
            s = seed_slot[(r.model, r.seed)]
            for rule in rules:
                pred = thresholds.apply(r.thresholds[target][rule], r.logit[idx], views_all[idx])
                ol, grp = option_level(yb, pred, gb, vb, coder, ref_pos, ref_neg)
                o = opt_index[(r.model, rule)]
                boot[b, o, s] = [{**ol, **ml}[c] for c in CRITERIA]
                for k, gm in enumerate(GROUP_METRICS):
                    gboot[b, o, s, k] = grp[gm]
        if b % 100 == 0:
            print(f"  bootstrap {b}/{B}  {time.time() - t0:.0f}s")
    np.savez_compressed(paths.results / "criteria_boot.npz", boot=boot, gboot=gboot,
                        options=np.array([f"{m}|{r}" for m, r in options]),
                        criteria=np.array(CRITERIA), group_metrics=np.array(GROUP_METRICS),
                        groups=np.array(coder.groups),
                        seeds=np.array([str(seeds[m]) for m, _ in options]))

    # ---- summary: mean over seeds, CI from the seed-mean in each draw ----------
    seed_mean = np.nanmean(boot, axis=2)             # (B, options, criteria)
    summary = []
    for o, (m, rule) in enumerate(options):
        pr = point_rows[point_rows["option"] == f"{m}|{rule}"]
        row = {"option": f"{m}|{rule}", "model": m, "rule": rule, "n_seeds": len(seeds[m])}
        for c_i, c in enumerate(CRITERIA):
            lo, hi = bootstrap.percentile_ci(seed_mean[:, o, c_i])
            row[c], row[f"{c}_lo"], row[f"{c}_hi"] = float(pr[c].mean()), lo, hi
            row[f"{c}_seed_sd"] = float(pr[c].std(ddof=1)) if len(pr) > 1 else 0.0
        summary.append(row)
    pd.DataFrame(summary).to_csv(paths.results / "criteria_summary.csv", index=False)

    # ---- RQ3 group table with CIs --------------------------------------------
    gdf = pd.DataFrame(group_rows)
    with warnings.catch_warnings():                  # groups with no cases in a draw
        warnings.simplefilter("ignore", RuntimeWarning)
        gseed_mean = np.nanmean(gboot, axis=2)       # (B, options, metrics, G)
    ci_rows = []
    for o, (m, rule) in enumerate(options):
        for gi, gname in enumerate(coder.groups):
            row = {"option": f"{m}|{rule}", "group": gname}
            for k, gm in enumerate(GROUP_METRICS):
                row[f"{gm}_lo"], row[f"{gm}_hi"] = bootstrap.percentile_ci(gseed_mean[:, o, k, gi])
            ci_rows.append(row)
    mean_cols = [c for c in gdf.columns if c not in ("option", "model", "rule", "seed", "group")]
    gmean = gdf.groupby(["option", "group"], as_index=False)[mean_cols].mean()
    gmean.merge(pd.DataFrame(ci_rows), on=["option", "group"]).to_csv(
        paths.results / "rq3_groups.csv", index=False)

    config.write_json(paths.results / "analyse_meta.json",
                      {"B": B, "target": target, "options": [f"{m}|{r}" for m, r in options],
                       "seeds": seeds, "groups": coder.groups, "views": coder.views,
                       "ref_view_mix_pos": mix_pos, "ref_view_mix_neg": mix_neg,
                       "test_images": len(y), "test_patients": int(test["patient_id"].nunique()),
                       "prevalence": prevalence, "bootstrap_seconds": time.time() - t0,
                       **config.provenance(cfg, args.quick)})
    print(pd.DataFrame(summary)[["option", "sens", "fpr", "ece_sweep", "worst_group_sens",
                                 "worst_group_sens_raw", "auroc"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
