# Plan: Accurate, but for whom?

Choosing a chest X-ray AI model with **MCDM**, done carefully.

> This is the original idea, revisited on 2026-12-05. **Focus for now: build the project, not novelty.** The A + B + D idea is parked in `FUTURE_PLAN.md`.

Written simply on purpose. Key words are kept and explained the first time they appear. The full list is in the glossary at the bottom.

---

## 1. The idea, and what was improved

**Original idea:**
- Train a few classifiers on chest X-rays.
- Compare them on **calibration**, missed diagnoses (**FNR**), false alarms (**FPR**) and sex/age gaps.
- Pick one with **TOPSIS / fuzzy TOPSIS**, as in the accused-by-default paper.

**Improvements kept from the literature check:**

| Problem | Fix |
|---|---|
| LR on raw pixels is a **strawman** (a deliberately weak opponent) | Use a **linear probe** instead (section 3) |
| Accuracy + FNR + FPR counts the same thing twice | Drop accuracy as a criterion |
| A weighted score lets a model "buy back" missed diagnoses by being cheap (it is **compensatory**) | **Hard rules first** (e.g. sensitivity ≥ 90%), then rank only the models that pass |
| The sex/age gap may be the **camera, not the model**: lying-down (AP) X-rays are blurrier, and older and sicker people get more of them | Measure gaps **within each view**, then **view-standardise** them (compare groups as if they had the same PA/AP mix). Report **prevalence** per group: it doesn't change FNR/FPR directly, but it does change PPV and calibration, so those are compared prevalence-matched |
| Shrinking a gap can make everyone worse (**levelling down**) | Fairness criterion = **worst-group sensitivity**, with the gap reported as a side number |
| Raw ECE is a biased ruler | **Temperature-scale** every model first, then use ECE_sweep + Brier with error bars |

---

## 2. Research questions

| | Question (simply) |
|---|---|
| **RQ1** | Is the model with the best **AUROC** (overall ranking skill) still the best choice once it must pass a sensitivity rule and is then ranked on calibration, false alarms, worst-group sensitivity and cost? |
| **RQ2** | How sure is that choice? How much comes from **weight uncertainty** (people disagree on what matters) vs **measurement uncertainty** (test-set noise)? Do other methods (**VIKOR**, **PROMETHEE II**) agree? |
| **RQ3** | Do sex and age gaps survive when we compare PA with PA and AP with AP (view-standardised)? Does that change the winning model? |
| *Extra* | Where do each model's mistakes bunch up? (embedding clusters vs view, age and sex) |

---

## 3. Setup

**Finding:** one yes/no label, **pleural effusion** (fluid around the lung). It appears in about 12% of NIH images.

**Data (fits your Mac):**
- **NIH ChestX-ray14** is the main set. It has age, sex and view, and an official **patient-level split** (each patient is only in train or only in test).
  - It comes as 12 zip parts of about 4 GB each. Download one, shrink it to 256 px, delete the original, then do the next. The final size is about 5 GB, so your 24 GB of free space is enough.
- **Clean-label check:** Google's expert labels on 810 NIH PA images include effusion. Use them to check whether noisy NIH labels change the ranking.

**The three models:**

| Model | What it is | Cost |
|---|---|---|
| **Linear probe** | A frozen ImageNet ResNet-50 turns each image into numbers; a simple linear model decides | Cheap (minutes) |
| **ResNet-18 from scratch** | Small network trained from random weights | Medium |
| **ResNet-50 fine-tuned** | ImageNet network, all layers adjusted to X-rays | High (longest) |

All three get 224 px images, temperature scaling, the same tuning effort and **3 seeds** each.

Each model is tried with 2 **threshold rules**: one global threshold, or one threshold per view. That gives 3 × 2 = **6 options** to rank. If you want exactly 3 options, use only the global threshold.

**Criteria:**

| Criterion | Type | Direction |
|---|---|---|
| Sensitivity ≥ 90% overall **and** ≥ 85% in every sex × age group | **Hard rule** (pass/fail) | — |
| FPR at that operating point (false alarms) | Ranked | Lower is better |
| Calibration: ECE_sweep + Brier, after temperature scaling | Ranked | Lower is better |
| Worst-group sensitivity, view-standardised | Ranked | Higher is better |
| Cost: inference time / parameters | Ranked, and reported separately | Lower is better |

The 90% and 85% numbers are placeholders. Test 85-95% as a **sensitivity analysis** (checking whether the answer changes when the rule changes).

---

## 4. Steps and rough timeline (one person, Apple M4)

| Week | Step | Output |
|---|---|---|
| 1 | Download NIH part by part, shrink, delete originals. Clean age, sex and view. Use the official patient split, and carve a **calibration set** out of training (by patient). | `data/`, group-size table |
| 2-3 | Train 3 models × 3 seeds. | Saved models + test scores |
| 3 | Temperature scaling; ECE_sweep, Brier, NLL before and after. | Calibration table |
| 4 | **RQ3:** FNR/FPR and worst-group sensitivity per sex × age, (a) overall, (b) within PA and within AP, (c) view-standardised. Per-group calibration and PPV compared prevalence-matched. **Bootstrap** 1,000 times for error bars. | "Do gaps survive?" figure |
| 5 | **RQ1:** apply hard rules, then TOPSIS + fuzzy TOPSIS on the survivors. Show the **Pareto set**. Compare the winner with the "best AUROC" pick. Re-run with the unadjusted fairness criterion: does the winner change? | Ranking table |
| 6 | **RQ2:** SMAA-2 with random weights + bootstrap criterion values; VIKOR and PROMETHEE II; repeat over 3 seeds; check on the Google expert-label subset. | Acceptability chart + agreement table |
| 6 | *Extra:* embeddings → PCA → k-means; do misses cluster by view, age or sex? | Exploratory figure |
| 7-8 | Write up. | Draft |

---

## 5. Rules so the results can be trusted

- Split by patient, never by image.
- Show group sizes and bootstrap error bars everywhere. NIH has few patients over 80.
- Report prevalence per group. Note: FNR and FPR are worked out within sick and within healthy patients, so prevalence does not change them directly; it changes PPV and calibration.
- Use fixed normalisation bounds in TOPSIS (e.g. FPR from 0 to 1), so adding or removing a model can't flip the order (**rank reversal**).
- Say clearly that NIH labels are text-mined and partly wrong (Oakden-Rayner 2020).

---

## 6. Biggest risks

| Risk | Backup |
|---|---|
| With only 3 models, the ranking is obvious or fragile | Use the 6-option version (two threshold rules); lean on SMAA to show how sure the choice is. |
| All models pass the rules and SMAA says "any of them" | That is still a finding. Tighten the rules in the sensitivity analysis. |
| No model passes the worst-group rule | Report it; relax to 80% as a check. |
| Disk fills up | Shrink as you go; use an external SSD if needed. |
| ResNet-50 too slow on M4 | Fewer epochs or seeds for ResNet-50; train it last. |

---

## 7. Glossary

- **MCDM (multi-criteria decision making):** methods for choosing between options when you care about several things at once.
- **TOPSIS:** ranks options by how close each is to the ideal option and how far from the worst. **Fuzzy TOPSIS** does the same with ranges instead of exact numbers.
- **VIKOR / PROMETHEE II:** two other MCDM methods, used to check whether the methods agree.
- **SMAA (stochastic multicriteria acceptability analysis):** re-runs the ranking thousands of times with random weights and slightly noisy measurements, to see how often each option wins.
- **Compensatory:** a score where being great at one thing can make up for being bad at another.
- **Hard rule / constraint:** a pass/fail test applied before ranking.
- **Pareto set:** options that no other option beats on every criterion at once.
- **Rank reversal:** when adding or removing an option flips the order of the others.
- **AUROC:** how well the model ranks sick patients above healthy ones (0.5 = coin flip, 1 = perfect).
- **Sensitivity / FNR / FPR:** share of sick people caught / missed / share of healthy people wrongly flagged.
- **Threshold / operating point:** the cut-off line that turns a score into "sick" or "healthy".
- **Calibration, ECE, Brier, temperature scaling:** whether confidence is honest / a number for how dishonest it is / another probability score (lower is better) / a one-number fix for overconfidence.
- **Worst-group sensitivity:** sensitivity in the patient group the model does worst on.
- **Levelling down:** shrinking a gap by making the better group worse.
- **PA / AP view:** standing-up X-ray / front-facing, often lying-down portable X-ray (blurrier).
- **Prevalence:** how common the disease is in a group.
- **Bootstrap:** re-drawing the test set many times to get error bars.
- **Linear probe / fine-tuning / from scratch:** frozen pretrained network + simple last layer / adjusting the whole pretrained network / training from random weights.
- **Seed:** the random starting point of training. Different seeds show how much results wobble.
- **Strawman:** a deliberately weak opponent.
