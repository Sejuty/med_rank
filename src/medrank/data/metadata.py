"""One row per image: ids, age, sex, view, effusion label, official split.

The memmap row of an image is its row number in the NIH label CSV (`row`)."""

import numpy as np
import pandas as pd

CSV_COLUMNS = {
    "Image Index": "image_id",
    "Finding Labels": "findings",
    "Follow-up #": "follow_up",
    "Patient ID": "patient_id",
    "Patient Age": "age",
    "View Position": "view",
}
# The v2020 file says "Patient Sex"; the 2017 file said "Patient Gender".
SEX_COLUMNS = ("Patient Sex", "Patient Gender")


def read_list(path):
    return [line.strip() for line in open(path) if line.strip()]


def tidy(raw, cfg, train_val, test):
    """Pure function (tested): NIH CSV frame + split lists -> metadata frame."""
    d = cfg["data"]
    sex_col = next(c for c in SEX_COLUMNS if c in raw.columns)
    df = raw.rename(columns={**CSV_COLUMNS, sex_col: "sex"})[
        list(CSV_COLUMNS.values()) + ["sex"]].copy()
    df.insert(0, "row", np.arange(len(df)))

    finding = d["finding"]
    df["label"] = df["findings"].str.split("|").apply(lambda xs: int(finding in xs))

    age = pd.to_numeric(df["age"], errors="coerce").astype(float)
    df["age_invalid"] = age > d["max_valid_age"]
    df["age"] = age.where(~df["age_invalid"])
    df["age_band"] = (pd.cut(df["age"], bins=d["age_bins"], labels=d["age_labels"], right=False)
                      .astype(object).where(df["age"].notna(), "unknown").astype(str))
    df["sex"] = df["sex"].str.upper().str[0]
    df["view"] = df["view"].str.upper()
    df["group"] = df["sex"] + "|" + df["age_band"]

    tv, te = set(train_val), set(test)
    df["official"] = np.where(df["image_id"].isin(te), "test",
                              np.where(df["image_id"].isin(tv), "train_val", "none"))
    return df


def check(df, cfg, train_val, test):
    """Fail loudly if the data is not what the paper describes."""
    problems = []
    if len(df) != cfg["data"]["n_images"]:
        problems.append(f"{len(df)} images in CSV, expected {cfg['data']['n_images']}")
    if df["image_id"].duplicated().any():
        problems.append("duplicate image ids")
    if (df["official"] == "none").any():
        problems.append(f"{(df['official'] == 'none').sum()} images in neither split list")
    if len(set(train_val) & set(test)):
        problems.append("images in both split lists")
    pat = df.groupby("patient_id")["official"].nunique()
    if (pat > 1).any():
        problems.append(f"{(pat > 1).sum()} patients in both train_val and test")
    if not set(df["view"]) <= {"PA", "AP"}:
        problems.append(f"unexpected views {set(df['view']) - {'PA', 'AP'}}")
    if not set(df["sex"]) <= {"M", "F"}:
        problems.append(f"unexpected sex codes {set(df['sex']) - {'M', 'F'}}")
    if problems:
        raise SystemExit("metadata check failed:\n  " + "\n  ".join(problems))


def build(cfg, paths):
    raw = pd.read_csv(paths.label_csv)
    train_val, test = read_list(paths.train_val_list), read_list(paths.test_list)
    print(f"split lists: train_val {len(train_val)}, test {len(test)}")
    df = tidy(raw, cfg, train_val, test)
    check(df, cfg, train_val, test)
    if df["age_invalid"].any():
        print(f"note: {df['age_invalid'].sum()} images with age > "
              f"{cfg['data']['max_valid_age']} set to missing")
    df.to_parquet(paths.metadata, index=False)
    return df
