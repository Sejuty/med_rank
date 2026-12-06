# Future plan: The threshold, not the model

> **Status (2026-12-05): parked for later.** The current plan is `PLAN.md` (choosing a chest X-ray model with MCDM). This idea (A + B + D) is kept as a follow-up project. Before starting it, re-run the novelty search: the field moves fast.

Where chest X-ray AI becomes unfair, and how cheaply it can be fixed.

Written simply on purpose. Every key word is kept and explained the first time it shows up. The full list is in the glossary at the bottom.

---

## 1. The idea in one paragraph

A chest X-ray AI gives every X-ray a **score** (0 to 1), and a **threshold** (a cut-off line, like 0.5) turns the score into "sick" or "healthy". My earlier AI-text paper found that most false accusations came from **where the threshold was set**, not from a bad model. This project tests whether the same is true for chest X-ray AI and fairness, using three questions:

- **D. Is the unfairness real?** Maybe the AI only looks worse for older people or women because they more often get **lying-down (AP)** X-rays, which are blurrier than **standing-up (PA)** ones.
- **A. How cheaply can it be fixed?** How many doctor-checked X-rays from a new group (say, people over 80) are needed to move the threshold back to the right place? Is there a way that needs **no** doctor checks at all?
- **B. Does "ask a doctor when unsure" stay fair?** If the AI passes its unsure cases to a human (this is called **abstention**), does that help every group equally, or does it widen the gap?

At the end (optional), a decision method (**TOPSIS**, which ranks options by how close they are to the ideal) picks the best combination of model and threshold strategy.

---

## 2. Research questions

| | Question | Why it isn't already answered (from the literature audit) |
|---|---|---|
| **RQ-D** | On NIH ChestX-ray14, do sex and age gaps in **FNR** (missed sick patients) and **FPR** (false alarms) stay after we compare standing-up X-rays only with each other and lying-down X-rays only with each other, and after we correct for **prevalence** (how common the disease is in each group)? Does this change which model looks fairest? | Farquhar 2026 says view position explains most of the gap, but it is a preprint (read from the abstract only) and does not compare models. Lotter 2024 did this for race, not sex or age. |
| **RQ-A** | For a group the model wasn't tuned on (an age band, children, or a new hospital), how many labelled X-rays (5, 10, 20, 50) are needed to re-fit the threshold so **sensitivity** (share of sick people caught) is back on target? How does that compare with a **label-free** fix, and what does it cost in false alarms? | Earlier work used 10% of a hospital's data or 163+ labels, and site or ward groups, not age or sex groups (Kumar 2026, Nazim-E-Alam 2026, Rudolph 2025). |
| **RQ-B** | When the AI abstains on low-confidence cases, does the gap between groups shrink or grow (seen in a **risk-coverage curve**, which shows how error changes as the AI answers fewer cases)? Does **calibration** (making confidence honest) change that? | Shown in theory on non-medical data (Jones 2021). X-ray deferral papers (CoDoC 2023, Bungert 2023) never checked subgroups. |

**Before starting (step 0):** run one more "try to prove it's already done" search focused on RQ-A and RQ-B. The earlier audit was designed for a different idea.

---

## 3. Data

The verified details (size, fields, access) are in the **Datasets** sheet of `Literature_Tracker.xlsx`.

**Start with (no long approval needed):**

| Dataset | Why | Used for |
|---|---|---|
| **NIH ChestX-ray14** (112,120 images, 30,805 patients, USA) | Main training set. Has `Patient Age`, `Patient Gender`, `View Position`. Free to use and share with credit. | A, B, D |
| **CheXpert** (224,316 images, 65,240 patients, Stanford USA) | Second US hospital. Has `Age`, `Sex`, `AP/PA`. Its test set (500 patients) was labelled by 5 radiologists, so it doubles as a clean-label check. Registration + research use agreement. | A, B, D |
| **PadChest** (160,868 images, ~67,600 patients, Spain) | Different country. **Best set for D**, because `Projection` separates standing-up AP from **lying-down AP (`AP_horizontal`)**. Age comes as birth year. Google form + agreement, ~1 TB. | D, A |
| **RSNA Pneumonia** (30,000 NIH images: 16,248 PA, 13,752 AP) | The same NIH images re-labelled by **18 radiologists**, with age, sex and view. **Main clean-label check for D.** Not a new hospital. | D (check) |
| **Google expert labels for NIH** (4,374 images; 810 PA images for all findings) | Radiologist labels on NIH test images. The 4-finding set does **not** include effusion. | D (check) |
| **Pediatric pneumonia (Kermany)** (5,856 images, China) | Children, as the most extreme "new group". No age or sex fields. CC BY 4.0. | A |

**Apply now, add later.** **PhysioNet credentialing** means an online ethics course (CITI) plus a signed data use agreement, which takes days to weeks. It unlocks:
- **MIMIC-CXR** (377,110 images, Boston). Age and sex come from joining MIMIC-IV. It has a `PORTABLE AP` description, which is good for D.
- **BRAX** (40,967 images, Brazil). Age in 5-year bins, has `ViewPosition`. Good for A and D.
- **VinDr-CXR** (18,000 images, Vietnam). Radiologist labels, but **all standing-up (PA)**, so it's useless for D. Age and sex are partly missing. Good for A.
- **VinDr-PCXR** (9,125 children, Vietnam). Needs a sign-up and agreement but no ethics course. Useful for A.

**Skip for now:** SIIM-ACR (availability unclear), MIDRC (COVID-era labels, repository under review), Shenzhen/Montgomery (tiny, TB only).

**Which finding to study.** There's a trade-off:
- **Pleural effusion** (fluid around the lung) is labelled in every dataset, so it's the best for moving between hospitals (A, B). Its clean-label check on NIH is weak: only 810 standing-up images in Google's set, plus CheXpert's radiologist test set.
- **Pneumonia / lung opacity** has the best clean labels for D: RSNA's 30,000 radiologist-labelled images in **both** views. But NIH's own pneumonia label is rare (about 1.3%) and noisy, and the label names differ across datasets.
- **Suggestion:** use **effusion as the main finding**, and repeat D with **RSNA lung opacity** to check that the view result isn't caused by bad labels.

---

## 4. Models (not strawmen)

The audit showed that logistic regression on raw pixels is too weak to be a fair comparison. Instead, use three models across a cost range:

1. **Linear probe.** A frozen pretrained network turns the image into numbers, and a simple linear model decides. Cheap.
2. **ResNet-18 trained from scratch.** Small and medium cost.
3. **ResNet-50 fine-tuned from ImageNet.** Biggest and most expensive.

Same image size (224 px), same tuning effort, and **3 seeds** each (different random starts) to see how much results wobble.

---

## 5. Steps and rough timeline

Time estimates are guesses for one person on an Apple M4.

| Week | Step | What you do | Output |
|---|---|---|---|
| 0 | **Novelty check** | Falsification search for RQ-A and RQ-B; read Farquhar, MCDA4AI and Fermanian in full | Updated Gap Analysis sheet |
| 0 | **Apply for PhysioNet** | Do the CITI course; request MIMIC-CXR, BRAX and VinDr | Access later |
| 1 | **Get and clean data** | Download NIH, CheXpert, PadChest, RSNA and Google labels (link RSNA/Google back to NIH image IDs). Convert age (PadChest: study year minus birth year), sex and view codes (PA / AP / AP-lying) to one format. Drop side views. Map each dataset's effusion label to one yes/no; treat CheXpert-style "uncertain" (-1) explicitly. | `data/` + a table of patients per group, view and dataset |
| 1 | **Patient-level split** | Split by patient, never by image (otherwise the same person is in training and testing = **leakage**) | train / calibration / test lists |
| 2-3 | **Train models** | 3 models x 3 seeds on NIH | Saved models + test scores |
| 3 | **Calibration** | **Temperature scaling** (a one-number fix that makes confidence honest) on the calibration split. Measure **ECE** (calibration error) with a less biased version (ECE_sweep), plus **Brier score** and **NLL** | Before/after calibration table |
| 4 | **RQ-D** | Compute FNR and FPR by sex and age: (1) overall, (2) within PA only and AP only, (3) after **resampling** the test set so groups have equal prevalence. Use **bootstrap** (re-drawing the test set 1,000 times) for error bars. Repeat on PadChest and CheXpert | "Do gaps survive?" figure + ranking change |
| 5 | **RQ-A** | Fix the threshold for 90-95% sensitivity on NIH. Test on an unseen age band, CheXpert, PadChest and children. Re-fit the threshold with 5/10/20/50 labels (200 random draws each) vs **label-free alignment** (matching score distributions, Roschewitz 2023) | Label-budget curve (sensitivity and false alarms vs number of labels) |
| 6 | **RQ-B** | Risk-coverage curves per group, before and after calibration; check the worst group at 80% and 90% **coverage** (share of cases the AI answers) | "Does abstention widen gaps?" figure |
| 7 | **Optional: pick a strategy** | Apply hard rules first (e.g. sensitivity >= 90% for every group), then rank model + threshold strategy with TOPSIS; test stability with **SMAA** (re-run the ranking thousands of times with random weights and noisy measurements) | Final choice + how sure we are |
| 7 | **Error clusters (extra)** | **Embeddings** (the model's internal numbers for each image) -> PCA -> k-means; do the misses bunch up by view, age or sex? | Exploratory figure |
| 8-9 | **Write** | Paper in the same layout as accused-by-default | Draft |

---

## 6. Rules so the results can be trusted

- **Split by patient, never by image.**
- **Report group sizes.** Small groups (e.g. over-80s) give shaky numbers, so always show bootstrap error bars.
- **Report prevalence per group and dataset.** A different disease rate alone changes FNR and FPR (Bernhardt 2022).
- **Use worst-group performance, not just the gap.** Shrinking a gap by making everyone worse is called **levelling down** (Zhang 2022).
- **Say clearly** that NIH labels are text-mined and partly wrong (Oakden-Rayner 2020). Use the RSNA/Google clean labels to check whether this changes the conclusions.
- **Don't count NIH-derived sets as new hospitals.**
- **Licences:** CheXpert, MIMIC and PadChest images can't be shared. Share code and image IDs only.

---

## 7. Biggest risks

| Risk | What happens | Backup |
|---|---|---|
| Gaps disappear after view and prevalence adjustment | RQ-D's answer is "no", and that is still a finding: "most of the gap was the camera, not the model" | Focus the paper on RQ-A and RQ-B |
| The falsification search finds RQ-A or RQ-B already done | Less novelty | Narrow the claim (e.g. demographic groups + label-free comparison) |
| PhysioNet access is slow | No MIMIC, BRAX or VinDr | NIH + CheXpert + PadChest are enough |
| Training too slow on M4 | Delay | Use 224 px, ResNet-18 first, fewer seeds for ResNet-50 |

---

## 8. Glossary (key words, simply)

- **Threshold:** the cut-off line that turns a score into "sick" or "healthy".
- **Sensitivity (TPR):** out of all sick people, the share the AI catches.
- **FNR (false negative rate):** out of all sick people, the share the AI **misses**. FNR = 1 - sensitivity.
- **FPR (false positive rate):** out of all healthy people, the share the AI wrongly calls sick (false alarms).
- **Prevalence:** how common the disease is in a group.
- **Calibration:** whether the AI's confidence is honest. If it says "80% sure" many times, it should be right about 80% of those times.
- **ECE (expected calibration error):** a number for how dishonest the confidence is (0 = perfect).
- **Temperature scaling:** a simple fix that turns the AI's confidence up or down to make it honest.
- **Brier score / NLL:** two other ways to score how good the probabilities are (lower is better).
- **Subgroup / worst group:** a slice of patients (e.g. women over 60); the worst group is the one the AI does worst on.
- **PA / AP view:** PA = standing up, back to the machine (the normal X-ray); AP = front to the machine, often lying in bed with a portable machine (blurrier, heart looks bigger).
- **Label noise:** wrong labels, here because NIH labels were made by software reading reports.
- **Abstention (selective prediction):** the AI says "I'm not sure" and passes the case to a doctor.
- **Coverage:** the share of cases the AI answers itself (the rest go to doctors).
- **Risk-coverage curve:** a graph of how many mistakes the AI makes as it answers fewer, easier cases.
- **Label-free alignment:** fixing the threshold at a new hospital by matching the score distributions, without needing doctor labels.
- **Bootstrap:** re-drawing the test set many times to see how much a number wobbles (gives error bars).
- **Patient-level split / leakage:** keeping each patient's X-rays in only one of train or test; mixing them lets the AI "cheat" (leakage).
- **Linear probe / fine-tuning / from scratch:** using a pretrained network as-is with a simple last layer / adjusting the whole pretrained network / training a network from random starting weights.
- **Embeddings, PCA, k-means:** the model's internal numbers for an image / a way to shrink those numbers to fewer / a way to group similar images into clusters.
- **TOPSIS:** a method that ranks options by how close each is to the ideal option and how far from the worst.
- **SMAA:** re-running a ranking thousands of times with random weights and slightly noisy measurements, to see how often each option wins.
- **Levelling down:** making a gap smaller by making the better group worse, not the worse group better.
