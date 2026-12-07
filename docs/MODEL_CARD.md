---
license: mit
library_name: pytorch
pipeline_tag: image-classification
tags:
- chest-x-ray
- pleural-effusion
- medical-imaging
- resnet
- research
---

# med_rank: chest X-ray models for pleural effusion (research use only)

Weights for the models compared in the **med_rank** project. The project chooses a chest X-ray model with hard rules, TOPSIS and SMAA, not just by AUROC.
Code, full report and all result tables: https://github.com/Sejuty/med_rank

**Not for clinical use.** These are research models. On the NIH test set they raise many false alarms (false positive rate 0.55–0.70 when catching about 94% of sick patients).

## What is here

| File | Model | Seeds |
|---|---|---|
| `resnet18_scratch_s{0,1,2}_best.pt` | ResNet-18 trained from scratch, 1 grey input channel | 3 |
| `resnet50_ft_s{0,1,2}_best.pt` | ImageNet ResNet-50 (IMAGENET1K_V2), all layers fine-tuned | 3 |

Each file is a PyTorch `state_dict` taken at the epoch with the best validation AUROC. Task: one yes/no label, **pleural effusion** (fluid around the lung).
The third model in the project, a linear probe on frozen ResNet-50 features, is a scikit-learn model and is not included. It is the weakest model.

## Results on the official NIH test set

Mean over seeds, with 95% bootstrap intervals (patients resampled, 1,000 draws).

| Model | Test AUROC | Val AUROC (3 seeds) | ms per image (batch 32, Apple M4) |
|---|---|---|---|
| ResNet-18 from scratch | 0.808 [0.796, 0.819] | 0.888, 0.890, 0.889 | 2.1 |
| ResNet-50 fine-tuned | 0.816 [0.805, 0.826] | 0.895, 0.897, 0.897 | 6.5 |

In the project's multi-criteria ranking (false alarms, calibration, worst-group sensitivity, speed), ResNet-18 with one global threshold came first, in about 86% of SMAA runs. ResNet-50 has the best AUROC and wins when the worst-group sensitivity rule is set to 0.90. See the report for the details.

## How to use

The input is a 224 × 224 centre crop of a grey image resized to 256 × 256, as a float tensor in [0, 1], shape `(N, 1, 224, 224)`. Normalisation (and the channel repeat for ResNet-50) happens inside the model. The output is one **logit** per image. Apply a sigmoid for a probability, ideally after temperature scaling and with a threshold fitted on your own data.

```python
import torch
from medrank.models.build import build   # from the GitHub repo

model = build("resnet50_ft")              # or "resnet18_scratch"
model.load_state_dict(torch.load("resnet50_ft_s0_best.pt", map_location="cpu"))
model.eval()
with torch.no_grad():
    logit = model(x)                       # x: (N, 1, 224, 224) in [0, 1]
```

## Training data and setup

- **Data:** NIH ChestX-ray14 (Wang et al., CVPR 2017), 112,120 images, 30,805 patients. Download site: https://nihcc.app.box.com/v/ChestXray-NIHCC
- **Split:** by patient. 80/10/10 train/val/calibration from the official train_val list; the official test list is the test set.
- **Training:** AdamW, cosine schedule, early stopping on validation AUROC, no horizontal flip. ResNet-18 learning rate 3e-4, ResNet-50 3e-4 (head 10×).
- **Images are not included here.** Get them from NIH.

## Limits

- NIH labels are text-mined from radiology reports and partly wrong (Oakden-Rayner 2020).
- The test set is harder than validation: AUROC is about 0.08 lower on test, inside both PA and AP views. The cause is not established.
- AP (lying-down) images carry burned-in "AP / PORTABLE" text, which a model could use as a shortcut.
- The worst-performing group is women under 40 (sensitivity 0.89–0.92 on test); the over-80s are too few to analyse alone.
- No clean-label check on expert-labelled images was done.

## Licence

Code and weights: MIT. The NIH ChestX-ray14 images and labels are not covered by this licence; they have their own terms (see the NIH download site).

## Citation

Please cite the NIH dataset: Wang et al., "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases", CVPR 2017.
