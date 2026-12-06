"""Load the YAML config and resolve project paths.

Every script takes `--config` (default configs/default.yaml) and `--quick`
(smoke-test mode: a small share of patients, one epoch)."""

import argparse
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


class Paths:
    """All file locations, derived from the config. `quick` runs write to a
    separate outputs folder so they never overwrite real results."""

    def __init__(self, cfg, quick=False):
        p = cfg["paths"]
        self.raw = ROOT / p["raw"]
        self.processed = ROOT / p["processed"]
        self.outputs = ROOT / p["outputs"] / ("quick" if quick else "full")
        self.metadata = self.processed / "metadata.parquet"
        self.splits = self.processed / ("splits_quick.parquet" if quick else "splits.parquet")
        self.images = self.processed / f"nih_{cfg['data']['image_size']}.u8"
        self.image_done = self.processed / "parts_done.json"
        self.label_csv = self.raw / "Data_Entry_2017_v2020.csv"
        self.train_val_list = self.raw / "train_val_list.txt"
        self.test_list = self.raw / "test_list.txt"
        self.checkpoints = self.outputs / "checkpoints"
        self.preds = self.outputs / "preds"
        self.features = self.outputs / "features"
        self.embeddings = self.outputs / "embeddings"
        self.results = self.outputs / "results"
        self.figures = self.outputs / "figures"
        self.logs = self.outputs / "logs"

    def ensure(self):
        for d in (self.raw, self.processed, self.checkpoints, self.preds, self.features,
                  self.embeddings, self.results, self.figures, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        return self


def load(path=None):
    with open(path or DEFAULT_CONFIG) as fh:
        return yaml.safe_load(fh)


def parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: small share of patients, 1 epoch")
    return ap


def setup(args):
    """(cfg, paths) from parsed args."""
    cfg = load(args.config)
    return cfg, Paths(cfg, quick=args.quick).ensure()


def git_hash():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-git"


def provenance(cfg, quick):
    """Stamped into every result file: which config and code made it."""
    return {"git": git_hash(), "quick": bool(quick), "config": cfg}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=_jsonable)


def _jsonable(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
