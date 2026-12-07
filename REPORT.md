# Report: which chest X-ray model should we pick?

Results of the full run, on NIH ChestX-ray14, for one finding: **pleural effusion** (fluid around the lung).
Every number comes from `outputs/full/results/numbers.txt`. Figures are in `outputs/full/figures/`.
Code: https://github.com/Sejuty/med_rank. Model weights: https://huggingface.co/author00/med_rank-cxr-effusion.

## 1. What we did

We trained three models:

| Model | What it is |
|---|---|
| **Linear probe** | A frozen ImageNet ResNet-50 turns each X-ray into numbers. A simple linear model decides. |
| **ResNet-18 from scratch** | A small network trained from random weights. |
| **ResNet-50 fine-tuned** | An ImageNet network, with all layers adjusted to X-rays. |

Each model has 3 seeds (random starting points), except the linear probe, which is deterministic (one run is enough).
Each model was tried with two **threshold rules** (the cut-off that turns a score into "sick"): one global cut-off, or one per view (PA / AP). That gives **6 options**.

Rules we followed:

- Patients were split by person, never by image. Train, validation, calibration and test have no patient in common.
- **Temperature scaling** (a one-number fix for overconfidence) and the thresholds were fitted on the calibration split only. The test set was used once.
- Thresholds target **90% sensitivity** (catch 90% of sick people) on the calibration split.
- Error bars come from a **bootstrap** (re-drawing the test set 1,000 times, patient by patient).

## 2. How good are the models?

**Validation AUROC** (AUROC: how well a model ranks sick X-rays above healthy ones; 0.5 is a coin flip, 1 is perfect). It was used to pick the best epoch.

| Model | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Linear probe | 0.834 | n/a | n/a |
| ResNet-18 | 0.888 | 0.890 | 0.889 |
| ResNet-50 | 0.895 | 0.897 | 0.897 |

**Test results** (mean over seeds, with 95% intervals; global threshold):

| Option | AUROC | FPR (false alarms) | ECE_sweep (calibration, lower is better) | Worst-group sensitivity | ms per image |
|---|---|---|---|---|---|
| Linear probe | 0.731 [0.718, 0.744] | 0.700 | 0.037 | 0.907 | 6.5 |
| ResNet-18 | 0.808 [0.796, 0.819] | 0.579 | **0.020** | 0.892 | **2.1** |
| ResNet-50 | **0.816** [0.805, 0.826] | **0.573** | 0.036 | **0.918** | 6.5 |

The per-view rule gives nearly the same picture. For the two CNNs it lowers FPR a little (by 0.015–0.02) and lowers worst-group sensitivity by about 0.015. For the linear probe it changes almost nothing.

- ResNet-50 is better than ResNet-18 by only about 0.008 AUROC, and the intervals overlap. It is about 3× slower.
- ResNet-18 has the best calibration (ECE_sweep 0.020 vs 0.036).
- The linear probe is clearly the weakest.

## 3. The choice (RQ1)

First, the **hard rule**: worst-group sensitivity must be at least 0.85. All 6 options pass.
Then we rank them on FPR, calibration, worst-group sensitivity and speed with **TOPSIS** (it ranks options by closeness to the ideal and distance from the worst).

- **Winner: ResNet-18 with the global threshold.**
- The model with the best AUROC is **ResNet-50**. So the best-AUROC model and the best choice **differ**.
- TOPSIS, VIKOR and PROMETHEE II all give the same winner (rank agreement, Kendall's tau, = 1.00). Vector-normalised TOPSIS and Borda agree less (tau 0.73 and 0.69), but pick the same winner.

## 4. How sure is the choice? (RQ2)

**SMAA** re-runs the ranking thousands of times with random weights and noisy measurements. Share of runs where each option comes first (both kinds of uncertainty together):

| Option | First place |
|---|---|
| ResNet-18, global threshold | 41% |
| ResNet-18, per-view thresholds | 45% |
| ResNet-50, global threshold | 8% |
| ResNet-50, per-view thresholds | 4% |
| Linear probe | 2% |

- **ResNet-18 wins about 86% of the time**, so the model choice is fairly solid.
- The choice between the two threshold rules is close to a tie.
- Weight uncertainty (people disagree on what matters) and measurement uncertainty (test-set noise) lead to nearly the same answer.

**The choice is not fully stable.** It changes with the rules:

| Change | Winner |
|---|---|
| Hard rule 0.80 or 0.85 | ResNet-18, global |
| Hard rule **0.90** | **ResNet-50, global** (ResNet-18 fails the rule: its worst group is at 0.892) |
| Target sensitivity 0.90 or 0.95 | ResNet-18, global |
| Target sensitivity **0.85** | **ResNet-50, per-view** |
| Leave out any one criterion | ResNet-18 each time (global threshold, except per-view when worst-group sensitivity is left out) |

## 5. Do the sex and age gaps survive a fair comparison? (RQ3)

The idea: AP (lying-down) X-rays are blurrier and are more common among older and sicker people. So a gap between groups might be the camera, not the model. We compared groups as if they had the same PA/AP mix (**view standardisation**).

- **The correction changes almost nothing.** For example, ResNet-18 worst-group sensitivity is 0.892 raw and 0.892 standardised. The winner does not change.
- The gap between the best and worst group is **0.05–0.09**, with wide intervals (for ResNet-18: 0.070 [0.045, 0.110]).
- The worst group is **women under 40** for every model (sensitivity 0.89–0.92). Women under 40 have the fewest effusion cases (473 in the test set), so this group is also the least certain.
- **View matters more than sex or age.** Within every group, AP images are flagged more often than PA images (for ResNet-18, FPR is about 0.64–0.74 for AP and 0.34–0.55 for PA). So the global threshold flags lying-down patients more.
- AP images are harder: AUROC is about 0.05–0.09 lower than for PA in every split and for every model.

## 6. Where do the misses cluster? (extra, exploratory)

For ResNet-18, missed cases (false negatives) group partly by **view** (ARI 0.16–0.23; ARI measures how well clusters match a label, with 0 meaning no match). They do not group by sex or age. For the linear probe they do not group by anything.

## 7. Limits and cautions

1. **Test is harder than validation.** AUROC drops from about 0.89 to 0.81 for the CNNs (the linear probe: 0.83 to 0.73). The drop is as large inside PA (−0.06) and inside AP (−0.07 to −0.08), so a different view mix explains only about 0.01–0.02 of it. The calibration split (never used to pick an epoch) matches validation, so this is not overfitting to validation. The official NIH test set simply differs from the train/val data (for example, 18% effusion vs 10%). We have not found out why.
2. **Sensitivity on test is 0.93–0.95, not 0.90.** The thresholds were fitted on calibration, which looks different from test. All options are affected the same way, so the comparison is fair, but the numbers are not "at 90%".
3. **FPR is high (0.55–0.70).** Catching about 94% of sick people costs many false alarms at this AUROC. None of these models is ready for clinical use.
4. **Labels are noisy.** NIH labels were text-mined from reports and are partly wrong (Oakden-Rayner 2020). AP images also have burned-in "AP / PORTABLE" text, which a model could use as a shortcut.
5. **Only 3 models** and 3 seeds. The linear probe's best setting (C = 0.001) and ResNet-50's best learning rate (0.0003) were at the edge of their search grids, so a wider search might help them a little.
6. **Small groups.** The over-80s had too few cases (39 effusion positives in test), so they were merged with ages 60–79.
7. The 0.85 hard rule and the 0.90 target are choices made in advance. The tables above show how the answer moves when they change.
8. We did **not** run the clean-label check on Google's 810 expert-labelled images.

## 8. Bottom line

On this data, **ResNet-18 trained from scratch with one global threshold** is the best trade-off. It is nearly as accurate as ResNet-50, best calibrated, and about 3× faster. ResNet-50 gives the best AUROC and the best worst-group sensitivity, so it wins when the sensitivity rules are strict (hard rule 0.90). The choice depends on how strict the safety rule is.
