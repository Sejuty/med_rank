"""Step 6: choose an option (RQ1), measure how sure the choice is (RQ2), and
check whether view adjustment changes it (RQ3 link).

    python -m medrank.choose [--quick]

1. Hard rule first; rank only the feasible options.
2. Main ranking: TOPSIS on fixed bounds with fixed ideals (config weights).
   Checks: classic vector TOPSIS, fuzzy TOPSIS (bootstrap triangles), VIKOR,
   PROMETHEE II, Borda (all on the feasible set), Pareto front, Kendall's tau.
3. Compare with the "best AUROC" pick (highest-AUROC model, global threshold).
4. SMAA-2 in three modes, for the adjusted and the raw (unadjusted) variant.
5. Sensitivity: hard-rule level, threshold target, leave-one-criterion-out.

Outputs: results/selection.json, results/smaa.json, results/sensitivity.json."""

import numpy as np
import pandas as pd

from medrank import config
from medrank.mcdm import method_agreement as ma
from medrank.mcdm.constraints import feasible
from medrank.mcdm.matrix import Decision
from medrank.mcdm.smaa import run as smaa_run
from medrank.mcdm.topsis import BENEFIT, fuzzy_topsis, pareto_front, topsis, topsis_bounds


def rank_once(dec, x, weights, rule):
    """Everything for one crisp matrix x (m, k)."""
    ok = feasible(x, dec.criteria, dec.directions, rule)
    names = [o for o, f in zip(dec.options, ok) if f]
    out = {"feasible": dict(zip(dec.options, map(bool, ok))), "feasible_options": names}
    if not names:
        out["winner"] = None
        return out
    xf = x[ok]
    is_benefit = np.array(dec.directions) == BENEFIT
    w = np.asarray(weights, float) / np.sum(weights)
    main = topsis_bounds(xf, w, dec.bounds, dec.directions)["closeness"]
    scores = {"TOPSIS_bounds": main}
    if len(names) >= 2:
        scores["TOPSIS_vector"] = topsis(xf, w, dec.directions)["closeness"]
        scores["VIKOR"] = ma.vikor(xf, w, is_benefit)
        scores["PROMETHEE_II"] = ma.promethee(xf, w, is_benefit)
        scores["Borda"] = ma.borda(xf, w, is_benefit).astype(float)
    out["scores"] = {k: dict(zip(names, map(float, v))) for k, v in scores.items()}
    out["rankings"] = {k: [names[i] for i in np.argsort(-v, kind="stable")] for k, v in scores.items()}
    out["kendall_tau_vs_main"] = {k: ma.tau(main, v) for k, v in scores.items()}
    out["winner"] = out["rankings"]["TOPSIS_bounds"][0]
    out["pareto_front"] = [names[i] for i in pareto_front(xf, dec.directions)]
    return out


def fuzzy_ranking(dec, weights, rule):
    ok = feasible(dec.point, dec.criteria, dec.directions, rule)
    names = [o for o, f in zip(dec.options, ok) if f]
    if len(names) < 2:
        return None
    tri = dec.fuzzy()[ok]
    # fuzzy_topsis divides cost values: keep them strictly positive.
    tri = np.where(tri <= 0, 1e-6, tri)
    cc = fuzzy_topsis(tri, np.asarray(weights, float), dec.directions)["closeness"]
    return {"closeness": dict(zip(names, map(float, cc))),
            "ranking": [names[i] for i in np.argsort(-cc, kind="stable")]}


def best_auroc_pick(paths, dec):
    s = pd.read_csv(paths.results / "criteria_summary.csv")
    s = s[s["rule"] == "global"].sort_values("auroc", ascending=False)
    return {"option": s.iloc[0]["option"],
            "auroc": {r["option"]: float(r["auroc"]) for _, r in s.iterrows()}}


def main():
    ap = config.parser("MCDM selection, SMAA and sensitivity")
    args = ap.parse_args()
    cfg, paths = config.setup(args)
    mc = cfg["mcdm"]
    rule = dict(mc["hard_rule"])
    weights = mc["weights"]
    n_smaa = 2000 if args.quick else mc["smaa"]["n"]

    selection, smaa_out = {}, {}
    for variant in ("adjusted", "raw"):
        dec = Decision(paths, cfg, variant=variant)
        res = rank_once(dec, dec.point, weights, rule)
        res["fuzzy_TOPSIS"] = fuzzy_ranking(dec, weights, rule)
        res["matrix"] = {o: dict(zip(dec.criteria, map(float, row)))
                         for o, row in zip(dec.options, dec.point)}
        res["bounds"] = dict(zip(dec.criteria, dec.bounds))
        res["out_of_bounds"] = dec.out_of_bounds
        selection[variant] = res
        smaa_out[variant] = smaa_run(dec, rule, weights, n_smaa, mc["smaa"]["seed"])
        print(f"[{variant}] feasible: {res['feasible_options']}  winner: {res['winner']}")

    adj = Decision(paths, cfg, "adjusted")
    selection["best_auroc"] = best_auroc_pick(paths, adj)
    selection["rq1_winner_differs_from_best_auroc"] = (
        selection["adjusted"]["winner"] != selection["best_auroc"]["option"])
    selection["rq3_winner_changes_with_view_adjustment"] = (
        selection["adjusted"]["winner"] != selection["raw"]["winner"])
    selection["hard_rule"] = rule
    selection["weights"] = dict(zip(adj.criteria, weights))
    selection.update(config.provenance(cfg, args.quick))
    config.write_json(paths.results / "selection.json", selection)
    config.write_json(paths.results / "smaa.json",
                      {"n": n_smaa, "hard_rule": rule, "options": adj.options,
                       "criteria": adj.criteria, "variants": smaa_out})

    # ---- sensitivity analyses --------------------------------------------------
    sens = {"hard_rule": {}, "target_sensitivity": {}, "leave_one_criterion_out": {}}
    crit_name = next(iter(rule))
    for level in mc["sensitivity"]["hard_rule"]:
        r = rank_once(adj, adj.point, weights, {crit_name: level})
        sens["hard_rule"][str(level)] = {"feasible": r["feasible_options"], "winner": r["winner"]}
    main_t = cfg["analysis"]["target_sensitivity"]
    for t in mc["sensitivity"]["target_sensitivity"]:
        f = "criteria_point.csv" if t == main_t else f"criteria_point_target{t:.2f}.csv"
        if not (paths.results / f).exists():
            continue
        d = Decision(paths, cfg, "adjusted", point_file=f)
        r = rank_once(d, d.point, weights, rule)
        sens["target_sensitivity"][str(t)] = {"feasible": r["feasible_options"], "winner": r["winner"]}
    for j, c in enumerate(adj.criteria):
        w = np.array(weights, float)
        w[j] = 0.0
        if w.sum() == 0:
            continue
        r = rank_once(adj, adj.point, w, rule)
        sens["leave_one_criterion_out"][c] = {"winner": r["winner"],
                                              "ranking": r.get("rankings", {}).get("TOPSIS_bounds")}
    config.write_json(paths.results / "sensitivity.json", sens)

    print(f"best-AUROC pick: {selection['best_auroc']['option']}")
    print(f"RQ1 winner differs from best AUROC: {selection['rq1_winner_differs_from_best_auroc']}")
    print(f"RQ3 winner changes with view adjustment: {selection['rq3_winner_changes_with_view_adjustment']}")
    for mode, res in smaa_out["adjusted"].items():
        print(f"SMAA [{mode}] first-rank: " +
              ", ".join(f"{o} {v:.2f}" for o, v in res["first_rank"].items()))


if __name__ == "__main__":
    main()
