# med_rank

This project chooses a chest X-ray AI model with hard rules, **TOPSIS** and **SMAA**.

Three models learn to spot **pleural effusion** (fluid around the lung) on NIH ChestX-ray14:
- a linear probe on frozen ResNet-50 features;
- ResNet-18 trained from scratch;
- ResNet-50 fine-tuned.

Each is tried with two threshold rules (one global cut-off, or one per view), giving 6 options. The project then:
1. throws out options that fail a hard rule (worst-group sensitivity ≥ 0.85);
2. ranks the rest on false alarms, calibration, worst-group sensitivity and speed;
3. checks how sure that choice is.

**Status: the full run is finished.** Results and the write-up are in `REPORT.md`. The research plan is in `PLAN.md`, and the parked follow-up idea is in `FUTURE_PLAN.md`.

## Main result (short)

- **Winner: ResNet-18 from scratch with one global threshold.** It is nearly as accurate as ResNet-50 (test AUROC 0.808 vs 0.816), best calibrated, and about 3× faster. The best-AUROC model (ResNet-50) is not the best choice.
- SMAA: ResNet-18 comes first in about 86% of runs. With a stricter hard rule (worst-group sensitivity ≥ 0.90) ResNet-50 wins instead.
- Correcting for PA/AP view mix changes almost nothing. The worst group is women under 40.
- Test AUROC is about 0.08 lower than validation for every CNN. The official NIH test set is harder, and view mix explains only a small part of that.

See `REPORT.md` for the tables, the sensitivity checks and the limits.

**Model weights:** the 6 final CNN checkpoints (ResNet-18 and ResNet-50, 3 seeds each) are on Hugging Face: https://huggingface.co/author00/med_rank-cxr-effusion. The model card is kept in `docs/MODEL_CARD.md`.

## Setup (once)

```zsh
brew install python@3.12
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
source scripts/00_env.sh
pytest -q                      # 28 unit tests, about 1 second
```

## Run

| Step | Command | Time on a MacBook Air M4 |
|---|---|---|
| Data | `scripts/01_data.sh` | download speed (~45 GB in, ~7.3 GB kept) |
| Train | `scripts/02_train_all.sh` | about 31 h of training in our run (linear probe 0.3 h, ResNet-18 about 13 h, ResNet-50 about 17 h), over 2–3 days. It is safe to stop and re-run. |
| Analyse | `scripts/03_analyse.sh` | about 1.5 minutes |

Add `--quick` to any step for a smoke test. It uses image part 1 only, about 2% of patients and 1 epoch, and writes to `outputs/quick/` so it never touches real results.

**Before the long training runs,** check the speed test written to `outputs/full/results/benchmark_*.json` (`est_minutes_per_epoch`). If ResNet-50 is too slow, lower `max_epochs` in `configs/default.yaml` or train fewer seeds.

**Tips from the real run:**
- Keep the Mac plugged in and awake. The script holds it awake with `caffeinate`, but the run slows down a lot if the Mac sleeps (seed 2 of ResNet-18 lost about 5 hours this way).
- Real epochs took about 13 min (ResNet-18) and 37–49 min (ResNet-50), slower when the laptop got hot.
- Run it detached so it survives a closed terminal: `nohup scripts/02_train_all.sh > outputs/full/logs/train_all.out 2>&1 &`
- Follow progress with `tail -f outputs/full/logs/train_all.out` or the per-epoch files `outputs/full/logs/train_*.jsonl`.

## What each step writes (`outputs/full/`)

- `preds/{model}_s{seed}.parquet`: a score for every val/calib/test image. Everything after training uses only these files.
- `results/`:
  - `calibration.csv`, `criteria_summary.csv` (mean over seeds + 95% bootstrap CI), `rq3_groups.csv`;
  - `selection.json` (RQ1 + the RQ3 link), `smaa.json` (RQ2), `sensitivity.json`, `clusters.json`;
  - `numbers.txt` (every number for the write-up).
- `figures/`: reliability diagrams, RQ3 group plot, decision matrix, SMAA.
- `outputs/` is not in git. `REPORT.md` holds the numbers.

## Design rules

- **Patients, not images.** Splits and the bootstrap work on whole patients, so the same person never appears in both training and testing (**leakage**).
- **Thresholds and temperature scaling** are fitted on the calib split only; test is touched once.
- **TOPSIS uses fixed bounds** set in the config before seeing results, with fixed ideal points. An option's score therefore doesn't change when other options are added or removed (no **rank reversal**).
- **Hard rule before ranking.** A model can't make up for missed diagnoses by being cheap.
- **View standardisation:** group sensitivity is recomputed as if every group had the same standing (PA) / lying-down (AP) mix.
- **Copied code.** The TOPSIS, fuzzy TOPSIS, VIKOR, PROMETHEE and Borda code is copied from the accused-by-default project (`human_ai/src`), together with its published-example tests.

## Data facts (checked 2026-12-05)

- **Size:** 112,120 images, 30,805 patients.
- **Effusion:** 13,317 positives (11.9%). The official test split has 25,596 images with 18.2% prevalence; train_val has 10.0%.
- **Views:** PA 67,310, AP 44,810.
- **Over-80s:** test has only 39 effusion positives aged 80+ (31 F, 8 M). They are merged with ages 60–79 by the min-50-positives rule.
- **Labels:** text-mined from radiology reports and partly wrong (Oakden-Rayner 2020).
- **Licence:** NIH asks for a link to its download site and a citation of Wang et al., CVPR 2017. Share code and image IDs, not images.

## Licence

Code and model weights: MIT (see `LICENSE`). The NIH images and labels are not covered by it; follow NIH's terms and cite Wang et al., CVPR 2017.
