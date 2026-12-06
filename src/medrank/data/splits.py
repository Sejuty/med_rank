"""Patient-level split and analysis groups.

    python -m medrank.data.splits [--quick]

test  = NIH's official test list.
train / val / calib = NIH's train_val list split by PATIENT (80 / 10 / 10).
  val   : early stopping and learning-rate choice
  calib : temperature scaling and threshold fitting only

Analysis group = sex x age band. A band with too few effusion-positive test
images is merged with its neighbour (within the same sex), and the merge is
logged, so worst-group numbers are not driven by a handful of patients."""

import numpy as np
import pandas as pd

from medrank import config
from medrank.data import preprocess

SPLITS = ("train", "val", "calib", "test")


def patient_split(meta, fractions, seed):
    """Pure function (tested). Returns a Series split name per image."""
    out = pd.Series("test", index=meta.index, dtype=object)
    tv = meta[meta["official"] == "train_val"]
    patients = np.sort(tv["patient_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n = len(patients)
    cut1 = int(round(fractions["train"] * n))
    cut2 = cut1 + int(round(fractions["val"] * n))
    assign = {**{p: "train" for p in patients[:cut1]},
              **{p: "val" for p in patients[cut1:cut2]},
              **{p: "calib" for p in patients[cut2:]}}
    out.loc[tv.index] = tv["patient_id"].map(assign).values
    return out


def quick_subset(meta, available, fraction, seed):
    """Smoke-test subset: whole patients with all images available, about
    `fraction` of the dataset's images."""
    ok_patients = meta.groupby("patient_id")["row"].apply(lambda r: available[r.values].all())
    ok_patients = np.array(sorted(ok_patients[ok_patients].index))
    rng = np.random.default_rng(seed)
    rng.shuffle(ok_patients)
    sizes = meta.groupby("patient_id").size()
    target = fraction * len(meta)
    keep, total = [], 0
    for p in ok_patients:
        if total >= target:
            break
        keep.append(p)
        total += sizes[p]
    return meta["patient_id"].isin(keep).values


def merge_groups(test, labels_order, min_pos):
    """Pure function (tested). Map 'sex|band' -> merged group name, so every
    merged group has at least `min_pos` positives in `test` (if possible).
    Bands are merged with the next band up; a short last run merges back."""
    mapping, log = {}, []
    for sex in sorted(test["sex"].unique()):
        pos = (test[test["sex"] == sex].groupby("age_band")["label"].sum()
               .reindex(labels_order, fill_value=0))
        runs, cur = [], []
        for band in labels_order:
            cur.append(band)
            if pos[cur].sum() >= min_pos:
                runs.append(cur)
                cur = []
        if cur:
            if runs:
                runs[-1] = runs[-1] + cur
            else:
                runs.append(cur)
        for run in runs:
            name = f"{sex}|{run[0]}" if len(run) == 1 else f"{sex}|{run[0]}..{run[-1]}"
            if len(run) > 1:
                log.append(f"merged {sex} {run} ({int(pos[run].sum())} positives)")
            for band in run:
                mapping[f"{sex}|{band}"] = name
    return mapping, log


def group_sizes(df):
    rows = []
    for keys, g in df.groupby(["split", "sex", "age_band", "view"], observed=True):
        rows.append(dict(zip(["split", "sex", "age_band", "view"], keys),
                         images=len(g), patients=g["patient_id"].nunique(),
                         positives=int(g["label"].sum()),
                         prevalence=float(g["label"].mean())))
    return pd.DataFrame(rows)


def build(cfg, paths, quick=False):
    d = cfg["data"]
    meta = pd.read_parquet(paths.metadata)
    available = preprocess.available_rows(cfg, paths, meta)
    if quick:
        keep = quick_subset(meta, available, d["quick_fraction"], d["split_seed"])
    else:
        if not available.all():
            raise SystemExit(f"only {available.sum()} / {len(meta)} images available; "
                             "finish the download or use --quick")
        keep = np.ones(len(meta), dtype=bool)
    meta = meta[keep & (meta["age_band"] != "unknown").values].copy()
    meta["split"] = patient_split(meta, d["split_fractions"], d["split_seed"])

    # Leakage check: no patient in two splits.
    n_splits = meta.groupby("patient_id")["split"].nunique()
    assert (n_splits == 1).all(), "patient in more than one split"

    min_pos = d["min_positives_per_group"]
    if quick:
        min_pos = max(1, min_pos // 25)
    mapping, log = merge_groups(meta[meta["split"] == "test"], d["age_labels"], min_pos)
    meta["group"] = meta["group"].map(mapping)
    for line in log:
        print(line)

    meta.to_parquet(paths.splits, index=False)
    sizes = group_sizes(meta)
    sizes.to_csv(paths.results / "group_sizes.csv", index=False)
    config.write_json(paths.results / "groups.json",
                      {"mapping": mapping, "merges": log, "min_positives": min_pos})
    summary = meta.groupby("split").agg(images=("row", "size"),
                                        patients=("patient_id", "nunique"),
                                        prevalence=("label", "mean"))
    print(summary.loc[list(SPLITS)].to_string())
    return meta


def main():
    args = config.parser("Patient-level split").parse_args()
    cfg, paths = config.setup(args)
    build(cfg, paths, quick=args.quick)


if __name__ == "__main__":
    main()
