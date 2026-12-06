"""Cost of each candidate: parameters, inference time, training time.

    python -m medrank.benchmark_cost [--quick]

Inference: median ms per image over `repeats` timed calls after `warmup`
calls, at batch 1 and batch 32, on the training device (MPS), random input.
The linear probe runs the full frozen ResNet-50 at inference, so its inference
cost is close to the fine-tuned ResNet-50; its advantage is training cost.
Training time is read from results/run_*.json (mean over seeds)."""

import json
import time

import numpy as np
import torch

from medrank import config
from medrank.models.build import NAMES, build, n_params
from medrank.seed import device as get_device, seed_everything

BUILD_NAME = {"linear_probe": "resnet50_frozen", "resnet18_scratch": "resnet18_scratch",
              "resnet50_ft": "resnet50_ft"}


def _sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def time_inference(model, dev, batch, crop, warmup, repeats):
    x = torch.rand(batch, 1, crop, crop, device=dev).contiguous(memory_format=torch.channels_last)
    model.eval()
    for _ in range(warmup):
        model.features(x)
    _sync(dev)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.features(x)
        _sync(dev)
        times.append((time.perf_counter() - t0) * 1000 / batch)
    return float(np.median(times)), float(np.percentile(times, 25)), float(np.percentile(times, 75))


def training_seconds(paths, name):
    runs = [json.loads(f.read_text()) for f in paths.results.glob(f"run_{name}_s*.json")]
    secs = [r["train_seconds_total"] for r in runs if "train_seconds_total" in r]
    return float(np.mean(secs)) if secs else None


def main():
    args = config.parser("Cost benchmark").parse_args()
    cfg, paths = config.setup(args)
    seed_everything(0)
    dev = get_device()
    warmup, repeats = (3, 10) if args.quick else (20, 100)
    out = {"device": dev.type, "warmup": warmup, "repeats": repeats, "models": {}}
    for name in NAMES:
        model = build(BUILD_NAME[name]).to(dev).to(memory_format=torch.channels_last)
        params = n_params(model) + (2049 if name == "linear_probe" else 0)
        row = {"params": params}
        for b in (1, 32):
            med, q1, q3 = time_inference(model, dev, b, cfg["data"]["crop"], warmup, repeats)
            row[f"ms_per_image_b{b}"] = med
            row[f"ms_per_image_b{b}_iqr"] = [q1, q3]
        row["train_seconds"] = training_seconds(paths, name)
        out["models"][name] = row
        print(name, json.dumps(row))
        del model
    out.update(config.provenance(cfg, args.quick))
    config.write_json(paths.results / "cost.json", out)


if __name__ == "__main__":
    main()
