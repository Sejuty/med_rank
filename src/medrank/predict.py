"""Model outputs -> prediction files. Everything after training reads only these.

outputs/<run>/preds/{model}_s{seed}.parquet columns:
  image_id, patient_id, split, logit, label, age, age_band, sex, view, group
outputs/<run>/embeddings/{model}_s{seed}.npz: test-set penultimate features + image ids."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PRED_COLUMNS = ["image_id", "patient_id", "split", "label", "age", "age_band",
                "sex", "view", "group"]


@torch.no_grad()
def run(model, loader, device, embeddings=False, amp=False):
    model.eval()
    logits, feats = [], []
    for x, _ in loader:
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            f = model.features(x)
            z = model.net.fc(f).squeeze(1)
        logits.append(z.float().cpu())
        if embeddings:
            feats.append(f.half().cpu())
    out = torch.cat(logits).numpy().astype(np.float64)
    return (out, torch.cat(feats).numpy()) if embeddings else (out, None)


def loader(ds, batch_size, num_workers, shuffle=False, generator=None):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      persistent_workers=num_workers > 0, generator=generator,
                      drop_last=False)


def frame(meta, logits):
    df = meta[PRED_COLUMNS].copy().reset_index(drop=True)
    df.insert(3, "logit", logits)
    return df


def save(paths, model_name, seed, parts):
    """parts: list of DataFrames (one per split) from `frame`."""
    df = pd.concat(parts, ignore_index=True)
    out = paths.preds / f"{model_name}_s{seed}.parquet"
    df.to_parquet(out, index=False)
    return out


def save_embeddings(paths, model_name, seed, image_ids, feats):
    out = paths.embeddings / f"{model_name}_s{seed}.npz"
    np.savez_compressed(out, image_id=np.asarray(image_ids), emb=feats)
    return out


def load_all(paths):
    """{(model, seed): DataFrame} for every prediction file."""
    out = {}
    for f in sorted(paths.preds.glob("*_s*.parquet")):
        model, seed = f.stem.rsplit("_s", 1)
        out[(model, int(seed))] = pd.read_parquet(f)
    if not out:
        raise SystemExit(f"no prediction files in {paths.preds}")
    return out
