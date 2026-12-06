"""Train the two CNNs on the Mac GPU (MPS), resumably.

    python -m medrank.train --model resnet50_ft --benchmark       # speed test only
    python -m medrank.train --model resnet50_ft --tune            # learning-rate grid
    python -m medrank.train --model resnet50_ft --seed 0          # full run (+ predictions)
    python -m medrank.train --model resnet50_ft --seed 0 --resume # continue after a stop

Tuning: every learning rate in the config gets the same budget (a share of the
training patients, a few epochs, one seed); the best val AUROC wins and is
saved to results/tune_{model}.json, which full runs read.
Full runs: early stopping on val AUROC; the best epoch is used for predictions
on val, calib and test, plus test embeddings."""

import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from medrank import config, predict
from medrank.data import dataset
from medrank.models.build import build, n_params, param_groups
from medrank.seed import device as get_device, seed_everything

CNN_MODELS = ("resnet18_scratch", "resnet50_ft")


def load_splits(paths):
    meta = pd.read_parquet(paths.splits)
    n_total = pd.read_parquet(paths.metadata, columns=["row"]).shape[0]
    return meta, n_total


def train_epoch(model, loader, opt, dev, amp, max_batches=None):
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    total, n, t0 = 0.0, 0, time.time()
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            loss = loss_fn(model(x).float(), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss (try without --amp)")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1), time.time() - t0, n


def val_auroc(model, loader, labels, dev, amp):
    logits, _ = predict.run(model, loader, dev, amp=amp)
    return float(roc_auc_score(labels, logits)) if len(np.unique(labels)) == 2 else float("nan")


def subset_patients(frame, share, seed):
    pats = np.sort(frame["patient_id"].unique())
    rng = np.random.default_rng(seed)
    keep = rng.choice(pats, size=max(1, int(round(share * len(pats)))), replace=False)
    return frame[frame["patient_id"].isin(keep)]


def fit(cfg, paths, name, seed, lr, max_epochs, patience, train_frame, val_frame,
        n_total, ckpt=None, resume=False, amp=False, log=None):
    """Train with early stopping. Returns (best_state_dict, history)."""
    mc = cfg["train"]["models"][name]
    dev = get_device()
    seed_everything(seed)
    model = build(name).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(param_groups(model, name, lr, mc.get("head_lr_mult", 1.0)),
                            weight_decay=mc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    nw = cfg["train"]["num_workers"]
    train_ds = dataset.make(cfg, paths, train_frame, n_total, train=True)
    val_loader = predict.loader(dataset.make(cfg, paths, val_frame, n_total, train=False),
                                mc["batch_size"] * 2, nw)
    val_labels = val_frame["label"].values

    start, best_auc, best_state, bad, history = 0, -1.0, None, 0, []
    if resume and ckpt is not None and ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start, best_auc, bad, history = state["epoch"] + 1, state["best_auc"], state["bad"], state["history"]
        best_state = state["best_state"]
        print(f"resumed at epoch {start}, best val AUROC {best_auc:.4f}")

    for epoch in range(start, max_epochs):
        # Shuffle order depends only on (seed, epoch): resume gives the same run.
        gen = torch.Generator().manual_seed(seed * 1000 + epoch)
        tl = predict.loader(train_ds, mc["batch_size"], nw, shuffle=True, generator=gen)
        lr_used = opt.param_groups[0]["lr"]
        loss, secs, n = train_epoch(model, tl, opt, dev, amp)
        sched.step()
        auc = val_auroc(model, val_loader, val_labels, dev, amp)
        improved = auc > best_auc
        if improved:
            best_auc, bad = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        row = {"epoch": epoch, "loss": loss, "val_auroc": auc, "train_seconds": secs,
               "images": n, "lr": lr_used, "best": improved}
        history.append(row)
        print(json.dumps(row))
        if log is not None:
            with open(log, "a") as fh:
                fh.write(json.dumps({"model": name, "seed": seed, **row}) + "\n")
        if ckpt is not None:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "epoch": epoch, "best_auc": best_auc,
                        "bad": bad, "history": history, "best_state": best_state}, ckpt)
        if bad >= patience:
            print(f"early stop at epoch {epoch} (best val AUROC {best_auc:.4f})")
            break
    return best_state, history


def benchmark(cfg, paths, name, meta, n_total, amp, batches=200, warmup=10):
    mc = cfg["train"]["models"][name]
    dev = get_device()
    seed_everything(0)
    model = build(name).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(param_groups(model, name, 1e-4), weight_decay=0)
    tr = meta[meta["split"] == "train"]
    ds = dataset.make(cfg, paths, tr, n_total, train=True)
    gen = torch.Generator().manual_seed(0)
    tl = predict.loader(ds, mc["batch_size"], cfg["train"]["num_workers"], shuffle=True, generator=gen)
    train_epoch(model, tl, opt, dev, amp, max_batches=warmup)
    if dev.type == "mps":
        torch.mps.synchronize()
    batches = min(batches, len(tl))
    _, secs, n = train_epoch(model, tl, opt, dev, amp, max_batches=batches)
    if dev.type == "mps":
        torch.mps.synchronize()
    full_train = int((meta["split"] == "train").sum()) if not cfg.get("_quick") else None
    per_img = secs / max(n, 1)
    out = {"model": name, "device": dev.type, "amp": amp, "batch_size": mc["batch_size"],
           "images_timed": n, "seconds": secs, "ms_per_train_image": 1000 * per_img,
           "params": n_params(model)}
    if full_train:
        out["est_minutes_per_epoch"] = per_img * full_train / 60
    print(json.dumps(out, indent=1))
    config.write_json(paths.results / f"benchmark_{name}.json", out)


def tune(cfg, paths, name, meta, n_total, quick, amp):
    t = cfg["train"]["tune"]
    mc = cfg["train"]["models"][name]
    tr = meta[meta["split"] == "train"]
    tr = tr if quick else subset_patients(tr, t["subset"], t["seed"])
    va = meta[meta["split"] == "val"]
    epochs = 1 if quick else t["epochs"]
    results = []
    for lr in mc["lrs"]:
        print(f"--- {name}: lr {lr}")
        _, hist = fit(cfg, paths, name, t["seed"], lr, epochs, patience=epochs,
                      train_frame=tr, val_frame=va, n_total=n_total, amp=amp,
                      log=paths.logs / f"tune_{name}.jsonl")
        results.append({"lr": lr, "best_val_auroc": max(h["val_auroc"] for h in hist)})
    best = max(results, key=lambda r: (np.nan_to_num(r["best_val_auroc"], nan=-1), -r["lr"]))
    out = {"model": name, "grid": results, "best_lr": best["lr"], "epochs": epochs,
           "train_images": len(tr), **config.provenance(cfg, quick)}
    config.write_json(paths.results / f"tune_{name}.json", out)
    print(f"best lr for {name}: {best['lr']}")
    return best["lr"]


def full_run(cfg, paths, name, seed, lr, meta, n_total, quick, resume, amp):
    mc = cfg["train"]["models"][name]
    if lr is None:
        tf = paths.results / f"tune_{name}.json"
        if not tf.exists():
            raise SystemExit(f"no {tf.name}; run with --tune first or pass --lr")
        lr = json.loads(tf.read_text())["best_lr"]
    max_epochs = 1 if quick else mc["max_epochs"]
    ckpt = paths.checkpoints / f"{name}_s{seed}.pt"
    t0 = time.time()
    best_state, history = fit(cfg, paths, name, seed, lr, max_epochs, mc["patience"],
                              meta[meta["split"] == "train"], meta[meta["split"] == "val"],
                              n_total, ckpt=ckpt, resume=resume, amp=amp,
                              log=paths.logs / f"train_{name}_s{seed}.jsonl")
    dev = get_device()
    model = build(name).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(best_state)
    torch.save(best_state, paths.checkpoints / f"{name}_s{seed}_best.pt")

    parts = []
    for split in ("val", "calib", "test"):
        fr = meta[meta["split"] == split]
        ld = predict.loader(dataset.make(cfg, paths, fr, n_total, train=False),
                            mc["batch_size"] * 2, cfg["train"]["num_workers"])
        logits, emb = predict.run(model, ld, dev, embeddings=(split == "test"), amp=amp)
        parts.append(predict.frame(fr, logits))
        if split == "test":
            predict.save_embeddings(paths, name, seed, fr["image_id"].values, emb)
    out = predict.save(paths, name, seed, parts)
    config.write_json(paths.results / f"run_{name}_s{seed}.json",
                      {"model": name, "seed": seed, "lr": lr, "history": history,
                       "train_seconds_total": sum(h["train_seconds"] for h in history),
                       "wall_seconds_this_call": time.time() - t0,
                       **config.provenance(cfg, quick)})
    print(f"predictions -> {out}")


def main():
    ap = config.parser("Train a CNN candidate")
    ap.add_argument("--model", required=True, choices=CNN_MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--amp", action="store_true", default=None)
    args = ap.parse_args()
    cfg, paths = config.setup(args)
    cfg["_quick"] = args.quick
    amp = cfg["train"]["amp"] if args.amp is None else args.amp
    if args.quick:
        cfg["train"]["num_workers"] = min(cfg["train"]["num_workers"], 2)
    meta, n_total = load_splits(paths)
    if args.benchmark:
        benchmark(cfg, paths, args.model, meta, n_total, amp,
                  batches=20 if args.quick else 200, warmup=3 if args.quick else 10)
    elif args.tune:
        tune(cfg, paths, args.model, meta, n_total, args.quick, amp)
    else:
        full_run(cfg, paths, args.model, args.seed, args.lr, meta, n_total,
                 args.quick, args.resume, amp)


if __name__ == "__main__":
    main()
