"""Print every number the write-up uses, from the result files only.

    python -m medrank.numbers [--quick]"""

import json

import pandas as pd

from medrank import config


def main():
    args = config.parser("Numbers for the write-up").parse_args()
    _, paths = config.setup(args)
    r = paths.results
    meta = json.loads((r / "analyse_meta.json").read_text())
    print(f"== Data\ntest images {meta['test_images']}, patients {meta['test_patients']}, "
          f"prevalence {meta['prevalence']:.3f}, bootstrap B={meta['B']}")
    print(f"positives' view mix {meta['ref_view_mix_pos']}")
    groups = json.loads((r / "groups.json").read_text())
    print(f"group merges: {groups['merges'] or 'none'}")

    print("\n== Calibration (test)")
    c = pd.read_csv(r / "calibration.csv")
    print(c[["model", "seed", "temperature", "auroc", "ece_sweep_raw", "ece_sweep_cal",
             "brier_cal", "nll_cal"]].round(4).to_string(index=False))

    print("\n== Criteria (mean over seeds, 95% CI)")
    s = pd.read_csv(r / "criteria_summary.csv")
    for _, row in s.iterrows():
        parts = [f"{k} {row[k]:.3f} [{row[k + '_lo']:.3f}, {row[k + '_hi']:.3f}]"
                 for k in ("sens", "fpr", "ece_sweep", "worst_group_sens", "worst_group_sens_raw",
                           "gap_sens", "gap_sens_raw", "auroc")]
        print(f"{row['option']}: " + "; ".join(parts))

    sel = json.loads((r / "selection.json").read_text())
    print("\n== Selection")
    for v in ("adjusted", "raw"):
        print(f"[{v}] feasible {sel[v]['feasible_options']}; winner {sel[v]['winner']}")
        if sel[v].get("kendall_tau_vs_main"):
            print("   tau vs main: " + ", ".join(f"{k} {t:.2f}" for k, t in sel[v]["kendall_tau_vs_main"].items()))
    print(f"best-AUROC pick {sel['best_auroc']['option']}; "
          f"RQ1 differs: {sel['rq1_winner_differs_from_best_auroc']}; "
          f"RQ3 changes: {sel['rq3_winner_changes_with_view_adjustment']}")

    sm = json.loads((r / "smaa.json").read_text())
    print("\n== SMAA first-rank acceptability (feasibility)")
    for v, modes in sm["variants"].items():
        for mode, res in modes.items():
            print(f"[{v}/{mode}] " + ", ".join(
                f"{o} {res['first_rank'][o]:.2f} ({res['feasibility'][o]:.2f})" for o in sm["options"]))

    sens = json.loads((r / "sensitivity.json").read_text())
    print("\n== Sensitivity")
    for k, d in sens.items():
        print(f"{k}: " + "; ".join(f"{kk} -> {vv['winner']}" for kk, vv in d.items()))

    cost = json.loads((r / "cost.json").read_text())["models"]
    print("\n== Cost")
    for m, row in cost.items():
        print(f"{m}: params {row['params']:,}, ms/image b32 {row['ms_per_image_b32']:.2f}, "
              f"b1 {row['ms_per_image_b1']:.2f}, train s {row['train_seconds']}")


if __name__ == "__main__":
    main()
