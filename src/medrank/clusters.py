"""Step 7 (exploratory): do each model's misses bunch up by view, sex or age?

    python -m medrank.clusters [--quick]

For each (model, seed): take test false negatives at the main global
threshold, standardise their embeddings, PCA to <= 50 dimensions, k-means with
k = 2..10 chosen by silhouette, then compare clusters with view, sex and age
band (ARI, NMI) and tabulate each cluster's make-up next to all positives.
Exploratory only: not used in the selection."""

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from medrank import config, predict, thresholds

ATTRS = ("view", "sex", "age_band")


def cluster_misses(emb, seed=0, k_range=range(2, 11), max_sil=5000):
    if len(emb) < 20:
        return None, None, {}
    x = StandardScaler().fit_transform(emb.astype(np.float32))
    x = PCA(n_components=min(50, x.shape[0] - 1, x.shape[1]), random_state=seed).fit_transform(x)
    rng = np.random.default_rng(seed)
    sil_idx = rng.choice(len(x), size=min(max_sil, len(x)), replace=False)
    sils, best = {}, None
    for k in k_range:
        if k >= len(x):
            break
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)
        s = float(silhouette_score(x[sil_idx], lab[sil_idx]))
        sils[k] = s
        if best is None or s > best[0]:
            best = (s, k, lab)
    return best[1], best[2], sils


def main():
    args = config.parser("Error clusters (exploratory)").parse_args()
    cfg, paths = config.setup(args)
    target = cfg["analysis"]["target_sensitivity"]
    th = json.loads((paths.results / "thresholds.json").read_text())
    preds = predict.load_all(paths)
    out, comp_rows = {}, []
    for (model, seed), df in preds.items():
        f = paths.embeddings / f"{model}_s{seed}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        test = df[df["split"] == "test"].set_index("image_id").loc[z["image_id"]].reset_index()
        t = th[f"{model}_s{seed}"]["thresholds"][str(target)]["global"]
        pred = thresholds.apply(t, test["logit"].values, test["view"].values)
        fn = (test["label"].values == 1) & ~pred
        k, lab, sils = cluster_misses(z["emb"][fn], seed=0)
        key = f"{model}_s{seed}"
        if lab is None:
            out[key] = {"n_misses": int(fn.sum()), "note": "too few misses to cluster"}
            continue
        miss = test[fn].reset_index(drop=True)
        res = {"n_misses": int(fn.sum()), "k": k, "silhouette": sils}
        for a in ATTRS:
            res[f"ARI_{a}"] = float(adjusted_rand_score(miss[a], lab))
            res[f"NMI_{a}"] = float(normalized_mutual_info_score(miss[a], lab))
        out[key] = res
        positives = test[test["label"] == 1]
        for a in ATTRS:
            base = positives[a].value_counts(normalize=True)
            for c in range(k):
                share = miss.loc[lab == c, a].value_counts(normalize=True)
                for level in base.index:
                    comp_rows.append({"run": key, "cluster": c, "cluster_size": int((lab == c).sum()),
                                      "attribute": a, "level": level,
                                      "share_in_cluster": float(share.get(level, 0.0)),
                                      "share_in_all_positives": float(base[level])})
        print(key, json.dumps({kk: v for kk, v in res.items() if kk != "silhouette"}))
    config.write_json(paths.results / "clusters.json", out)
    pd.DataFrame(comp_rows).to_csv(paths.results / "clusters_composition.csv", index=False)


if __name__ == "__main__":
    main()
