"""Step 8: figures from the result files.

    python -m medrank.figures [--quick]

reliability.png      reliability diagrams, before and after temperature scaling
rq3_groups.png       per-group sensitivity: raw vs view-standardised, with 95% CIs
decision_matrix.png  criteria per option with 95% CIs, hard-rule line
smaa.png             rank acceptability, three modes x (adjusted, raw)
sensitivity.png      winner under each sensitivity setting (text table)"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from medrank import config  # noqa: E402

GREY = "#9a9a9a"


def _err(mid, lo, hi):
    """Error-bar lengths. The point (mean over seeds) can fall just outside the
    bootstrap interval of small groups; clip at 0 rather than fail."""
    return [np.clip(mid - lo, 0, None), np.clip(hi - mid, 0, None)]


def reliability(paths):
    rel = json.loads((paths.results / "reliability.json").read_text())
    runs = sorted({k.rsplit("_", 1)[0] for k in rel})
    fig, axes = plt.subplots(1, len(runs), figsize=(3.2 * len(runs), 3.2), squeeze=False)
    for ax, run in zip(axes[0], runs):
        ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
        for tag, style in (("raw", ":"), ("cal", "-")):
            r = rel[f"{run}_{tag}"]
            ax.plot(r["confidence"], r["observed"], style, marker="o", ms=3,
                    label="before" if tag == "raw" else "after T-scaling")
        ax.set_title(run, fontsize=8)
        ax.set_xlabel("mean predicted P(effusion)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("observed rate")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(paths.figures / "reliability.png", dpi=150)
    plt.close(fig)


def rq3(paths):
    g = pd.read_csv(paths.results / "rq3_groups.csv")
    options = list(dict.fromkeys(g["option"]))
    groups = list(dict.fromkeys(g["group"]))
    fig, axes = plt.subplots(1, len(options), figsize=(3.4 * len(options), 3.6),
                             sharey=True, squeeze=False)
    xs = np.arange(len(groups))
    for ax, o in zip(axes[0], options):
        d = g[g["option"] == o].set_index("group").loc[groups]
        for off, (col, label) in zip((-0.15, 0.15), (("sens_raw", "raw"),
                                                     ("sens_std", "view-standardised"))):
            ax.errorbar(xs + off, d[col], yerr=_err(d[col], d[f"{col}_lo"], d[f"{col}_hi"]),
                        fmt="o", ms=3, capsize=2, label=label)
        ax.set_xticks(xs)
        ax.set_xticklabels(groups, rotation=60, fontsize=6)
        ax.set_title(o, fontsize=8)
    axes[0][0].set_ylabel("sensitivity")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(paths.figures / "rq3_groups.png", dpi=150)
    plt.close(fig)


def decision_matrix(paths, cfg):
    s = pd.read_csv(paths.results / "criteria_summary.csv")
    crit = [c for c in cfg["mcdm"]["criteria"] if c in s.columns] + ["worst_group_sens_raw", "auroc"]
    fig, axes = plt.subplots(1, len(crit), figsize=(2.8 * len(crit), 3.0), squeeze=False)
    ys = np.arange(len(s))
    for ax, c in zip(axes[0], crit):
        ax.errorbar(s[c], ys, xerr=_err(s[c], s[f"{c}_lo"], s[f"{c}_hi"]), fmt="o", ms=3, capsize=2)
        ax.set_title(c, fontsize=8)
        ax.set_yticks(ys)
        ax.set_yticklabels(s["option"] if ax is axes[0][0] else [], fontsize=7)
        rule = cfg["mcdm"]["hard_rule"]
        if c in rule:
            ax.axvline(rule[c], color="crimson", lw=1, ls="--")
    fig.tight_layout()
    fig.savefig(paths.figures / "decision_matrix.png", dpi=150)
    plt.close(fig)


def smaa(paths):
    sm = json.loads((paths.results / "smaa.json").read_text())
    options = sm["options"]
    variants = list(sm["variants"])
    modes = list(sm["variants"][variants[0]])
    fig, axes = plt.subplots(len(variants), len(modes), figsize=(3.4 * len(modes), 2.8 * len(variants)),
                             squeeze=False, sharex=True)
    for i, v in enumerate(variants):
        for j, mode in enumerate(modes):
            ax = axes[i][j]
            ra = sm["variants"][v][mode]["rank_acceptability"]
            left = np.zeros(len(options))
            for q in range(len(options)):
                vals = np.array([ra[o][q] for o in options])
                ax.barh(options, vals, left=left, label=f"rank {q + 1}")
                left += vals
            infeas = np.array([1 - sm["variants"][v][mode]["feasibility"][o] for o in options])
            ax.barh(options, infeas, left=left, color=GREY, label="fails hard rule")
            ax.set_title(f"{v} / {mode}", fontsize=8)
            ax.tick_params(labelsize=6)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(paths.figures / "smaa.png", dpi=150)
    plt.close(fig)


def main():
    args = config.parser("Figures").parse_args()
    cfg, paths = config.setup(args)
    for name, fn in (("reliability", lambda: reliability(paths)), ("rq3", lambda: rq3(paths)),
                     ("decision_matrix", lambda: decision_matrix(paths, cfg)),
                     ("smaa", lambda: smaa(paths))):
        fn()
        print(f"figure: {name}")


if __name__ == "__main__":
    main()
