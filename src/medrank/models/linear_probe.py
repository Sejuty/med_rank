"""Linear probe: frozen ImageNet ResNet-50 features + L2 logistic regression.

    python -m medrank.models.linear_probe [--quick]

Step 1 (slow, once): extract 2048-d features for train/val/calib/test with the
frozen network (centre crop, no augmentation) -> features/resnet50_frozen.npz.
Step 2 (minutes): standardise on train, fit LogisticRegression for each C in
the config, keep the best val AUROC, write predictions as linear_probe_s0.

Deterministic given the features, so there is one run (seed 0). Test
embeddings are the frozen features themselves."""

import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from medrank import config, predict
from medrank.data import dataset
from medrank.models.build import build
from medrank.seed import device as get_device, seed_everything
from medrank.train import load_splits

NAME = "linear_probe"


def extract(cfg, paths, meta, n_total):
    out = paths.features / "resnet50_frozen.npz"
    if out.exists():
        z = np.load(out, allow_pickle=False)
        if len(z["row"]) == len(meta) and np.array_equal(z["row"], meta["row"].values):
            return z["feat"], float(z["seconds"])
    seed_everything(0)
    dev = get_device()
    model = build("resnet50_frozen").to(dev).eval()
    lp = cfg["train"]["linear_probe"]
    ld = predict.loader(dataset.make(cfg, paths, meta, n_total, train=False),
                        lp["batch_size"], cfg["train"]["num_workers"])
    t0 = time.time()
    import torch
    feats = []
    with torch.no_grad():
        for i, (x, _) in enumerate(ld):
            feats.append(model.features(x.to(dev)).half().cpu().numpy())
            if i % 100 == 0:
                print(f"  batch {i}/{len(ld)}  {time.time() - t0:.0f}s")
    feat = np.concatenate(feats)
    secs = time.time() - t0
    np.savez(out, row=meta["row"].values, feat=feat, seconds=secs)
    print(f"features {feat.shape} in {secs / 60:.1f} min -> {out}")
    return feat, secs


def fit(cfg, meta, feat):
    lp = cfg["train"]["linear_probe"]
    split = meta["split"].values
    y = meta["label"].values
    x = feat.astype(np.float32)
    scaler = StandardScaler().fit(x[split == "train"])
    xs = scaler.transform(x)
    grid, best = [], None
    for c in lp["Cs"]:
        clf = LogisticRegression(C=c, max_iter=lp["max_iter"])
        clf.fit(xs[split == "train"], y[split == "train"])
        auc = roc_auc_score(y[split == "val"], clf.decision_function(xs[split == "val"]))
        grid.append({"C": c, "val_auroc": float(auc)})
        print(f"  C={c:g}  val AUROC {auc:.4f}")
        if best is None or auc > best[0]:
            best = (auc, c, clf)
    _, c, clf = best
    return clf.decision_function(xs), c, grid


def main():
    args = config.parser("Linear probe on frozen ResNet-50 features").parse_args()
    cfg, paths = config.setup(args)
    meta, n_total = load_splits(paths)
    meta = meta.reset_index(drop=True)
    feat, extract_secs = extract(cfg, paths, meta, n_total)
    t0 = time.time()
    logits, c, grid = fit(cfg, meta, feat)
    fit_secs = time.time() - t0
    parts = [predict.frame(meta[meta["split"] == s], logits[(meta["split"] == s).values])
             for s in ("val", "calib", "test")]
    out = predict.save(paths, NAME, 0, parts)
    test = (meta["split"] == "test").values
    predict.save_embeddings(paths, NAME, 0, meta.loc[test, "image_id"].values, feat[test])
    config.write_json(paths.results / f"run_{NAME}_s0.json",
                      {"model": NAME, "seed": 0, "best_C": c, "grid": grid,
                       "extract_seconds": extract_secs, "fit_seconds": fit_secs,
                       "train_seconds_total": extract_secs + fit_secs,
                       **config.provenance(cfg, args.quick)})
    print(f"best C {c}; predictions -> {out}")


if __name__ == "__main__":
    main()
