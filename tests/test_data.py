import numpy as np
import pandas as pd

from medrank import bootstrap
from medrank.config import load
from medrank.data import metadata, splits

CFG = load()


def fake_meta(n_patients=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(1, n_patients + 1):
        for k in range(rng.integers(1, 5)):
            rows.append({"patient_id": p, "image_id": f"{p:08d}_{k:03d}.png",
                         "official": "test" if p % 5 == 0 else "train_val",
                         "label": int(rng.uniform() < 0.15),
                         "sex": "M" if p % 2 else "F",
                         "age_band": CFG["data"]["age_labels"][p % 4]})
    df = pd.DataFrame(rows)
    df["row"] = np.arange(len(df))
    return df


def test_patient_split_no_leakage_and_fractions():
    meta = fake_meta()
    meta["split"] = splits.patient_split(meta, CFG["data"]["split_fractions"], 0)
    assert (meta.groupby("patient_id")["split"].nunique() == 1).all()
    assert set(meta.loc[meta["official"] == "test", "split"]) == {"test"}
    tv = meta[meta["official"] == "train_val"].groupby("patient_id")["split"].first()
    share = tv.value_counts(normalize=True)
    assert abs(share["train"] - 0.8) < 0.02


def test_split_is_deterministic():
    meta = fake_meta()
    a = splits.patient_split(meta, CFG["data"]["split_fractions"], 0)
    b = splits.patient_split(meta, CFG["data"]["split_fractions"], 0)
    assert a.equals(b)


def test_merge_groups_reaches_minimum():
    labels = CFG["data"]["age_labels"]
    test = pd.DataFrame({"sex": ["F"] * 4 + ["M"] * 4, "age_band": labels * 2,
                         "label": [1] * 8})
    test = test.loc[test.index.repeat([60, 60, 60, 10, 60, 5, 5, 60])]
    mapping, log = splits.merge_groups(test, labels, 50)
    assert mapping["F|>=80"] == mapping["F|60-79"]      # 10 positives merged back
    assert mapping["M|40-59"] == mapping["M|60-79"] == mapping["M|>=80"]
    assert len(set(mapping.values())) == 5
    assert log


def test_tidy_metadata():
    raw = pd.DataFrame({
        "Image Index": ["a.png", "b.png", "c.png"],
        "Finding Labels": ["Effusion|Mass", "No Finding", "Effusion"],
        "Follow-up #": [0, 0, 1], "Patient ID": [1, 2, 1],
        "Patient Age": [45, 150, 81], "Patient Sex": ["F", "M", "F"],
        "View Position": ["PA", "AP", "AP"]})
    df = metadata.tidy(raw, CFG, ["a.png", "c.png"], ["b.png"])
    assert df["label"].tolist() == [1, 0, 1]
    assert np.isnan(df.loc[1, "age"]) and df.loc[1, "age_invalid"]
    assert df["age_band"].tolist() == ["40-59", "unknown", ">=80"]
    assert df["group"].tolist() == ["F|40-59", "M|unknown", "F|>=80"]
    assert df["official"].tolist() == ["train_val", "test", "train_val"]


def test_bootstrap_keeps_patients_whole_and_is_paired():
    pid = np.repeat(np.arange(50), np.arange(1, 51) % 4 + 1)
    d1 = list(bootstrap.draws(pid, 5, seed=3))
    d2 = list(bootstrap.draws(pid, 5, seed=3))
    for a, b in zip(d1, d2):
        assert np.array_equal(a, b)                      # same draws for every option
        sizes = pd.Series(pid).value_counts()
        drawn = pd.Series(pid[a]).value_counts()
        for p, c in drawn.items():
            assert c % sizes[p] == 0                     # whole patients only
