# Forklift load-state classification

## Dataset A and Dataset B

We curated **1,250 images across two datasets** and manually labeled each target forklift as **empty** or **loaded** under a shared set of criteria. We used Dataset A for training, model selection and internal testing, and reserved Dataset B for external evaluation.

| Dataset | Images | Empty | Loaded | Evaluation design |
|---|---:|---:|---:|---|
| **A** · Roboflow Universe | 834 | 455 | 379 | 584 training, 125 validation and 125 test images. Each scene belongs to one split. |
| **B** · DVIDS | 416 | 168 | 248 | External test set covering 376 events. |

Dataset A contains 620 images from [forklift v1 by Pedro Gabriel](https://universe.roboflow.com/pedro-gabriel/forklift-nq17r/dataset/1) and 214 from [forklift-person v2 by inoueak](https://universe.roboflow.com/inoueak/forklift-person/dataset/2). For Dataset B, we selected U.S. military photographs from the [Defense Visual Information Distribution Service (DVIDS)](https://www.dvidshub.net/).

### Download the datasets

[Download all 1,250 annotations and 1,237 images](https://github.com/hmitm/forklift-load-state/releases/tag/datasets-v1.0). The study retains all 1,250 examples. We withheld 12 images from A and one from B when preparing the public files.

| Dataset | Study records | Images available | Annotations | Image downloads | Checksums |
|---|---:|---:|---|---|---|
| A | 834 | 822 | [Records](https://github.com/hmitm/forklift-load-state/releases/download/datasets-v1.0/Dataset_A_records.zip) | [Images](https://github.com/hmitm/forklift-load-state/releases/download/datasets-v1.0/Dataset_A_images.zip) | [SHA-256](https://github.com/hmitm/forklift-load-state/releases/download/datasets-v1.0/SHA256SUMS_A.txt) |
| B | 416 | 415 | [Records](https://github.com/hmitm/forklift-load-state/releases/download/datasets-v1.0/Dataset_B_records.zip) | [Part 1](https://github.com/hmitm/forklift-load-state/releases/download/datasets-v1.0/Dataset_B_images_001.zip) · [Part 2](https://github.com/hmitm/forklift-load-state/releases/download/datasets-v1.0/Dataset_B_images_002.zip) · [Part 3](https://github.com/hmitm/forklift-load-state/releases/download/datasets-v1.0/Dataset_B_images_003.zip) · [Part 4](https://github.com/hmitm/forklift-load-state/releases/download/datasets-v1.0/Dataset_B_images_004.zip) | [SHA-256](https://github.com/hmitm/forklift-load-state/releases/download/datasets-v1.0/SHA256SUMS_B.txt) |

Download every image part for the chosen dataset. See [extraction and usage](EXPERIMENTS.md#availability) and [full study counts](results/tables/cohorts.csv).

## Research question

How much of an image should a classifier see after a detector locates a forklift? This study compares the original image (**Raw**), the selected detector box (**DD**) and the same box expanded on all four sides (**Exp**).

[![Eight forklifts from Dataset A and Dataset B. Loaded examples appear on the left and empty examples on the right. Each triplet shows Raw, DD and Exp.](figures/Forklift_README_4plus4.jpg)](figures/Forklift_README_4plus4.jpg)

Each triplet shows the full image, the GLIP-T detection crop and the expanded crop (α = 0.50 per side). In A0616 the expansion brings the crate back into view. In B0042 it reveals the empty forks. The labels show the ground truth. [Image credits](figures/README_image_credits.md)

## What did we find?

**Expanding the detection box improved mean Macro-F1 on both test sets at both resolutions.** On Dataset B, the gain over tight crops was **18.55 percentage points at 224 px** and **22.90 points at 448 px**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme_macro_f1_dark.png">
  <img src="figures/readme_macro_f1.png" alt="Mean Macro-F1 for full images, tight crops and expanded crops at 224 and 448 px. Tight crops scored lowest in all four comparisons. Expanded crops scored highest in three. The table below gives all scores.">
</picture>

At 224 px, expanded crops also scored higher than full images on both test sets. At 448 px, **full images caught up on Dataset A** (90.07% for Raw vs. 89.64% for Exp), while **Exp still led Raw by 5.08 percentage points on Dataset B**.

<details>
<summary>View scores and paired 95% confidence intervals</summary>

Raw, DD and Exp show mean Macro-F1 (%) across five classifiers with five seeds each. Differences use unrounded scores and are in percentage points.

| Test set | Pixels | Raw | DD | Exp | Exp − DD (95% CI) | Exp − Raw (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| A test | 224 | 84.93 | 82.35 | 88.25 | +5.89 [3.29, 8.86] | +3.32 [1.53, 5.21] |
| A test | 448 | 90.07 | 81.76 | 89.64 | +7.88 [4.15, 11.90] | −0.42 [−1.98, 1.10] |
| B416 | 224 | 71.25 | 57.28 | 75.83 | +18.55 [15.75, 21.28] | +4.58 [3.21, 5.99] |
| B416 | 448 | 73.30 | 55.47 | 78.37 | +22.90 [19.69, 26.13] | +5.08 [3.41, 6.82] |

We computed paired 95% confidence intervals using 10,000 bootstrap draws over 115 scenes on A and 376 events on B.

[Interval plot](figures/02_paired_contrasts.png) · [Scores](results/tables/metrics.csv) · [Confidence intervals](results/tables/intervals.csv)

</details>

## Run the checks

Use Python 3.11 from the repository root. The first command runs offline with the standard library. It checks the [18 table digests](results/SHA256SUMS.txt), reconstructs confusion counts and Macro-F1 for 300 scores, and checks the model averages, 392 interval centers and supporting contrasts. The interval endpoints in this check come from the archive.

```sh
python3 -I -B scripts/verify_results.py
python3 -B -m forklift --help
```

To rebuild the figures and run the tests, use a separate environment. The following shell commands create a temporary parent outside the repository. The plotter creates four PNGs and four SVGs in a new directory. Rendering can vary with fonts and library versions.

```sh
python3 -m pip install -r requirements-figures.txt -r requirements-analysis.txt
export PYTHONNOUSERSITE=1
NEW="$(mktemp -d)"
NEW_FIGURES="$NEW/figures"
python3 -B scripts/plot_results.py "$NEW_FIGURES"
python3 -B -m unittest discover -s tests -v
```

## What you can reproduce

| Available inputs | Commands and scope |
|---|---|
| This repository | Check the aggregates, rebuild the figures and test the implementation with synthetic examples. No model runtime is needed. |
| Authorized records | `screen` scores stored detector outputs. `rank` recomputes validation curves. `paired` rebuilds four tables. `replay` also checks interval endpoints with a second implementation and reproduces the 224-pixel diagnostics. |
| Authorized images and weights | `views` constructs crops and masks. `train` fits a classifier on A. `infer` evaluates a selected checkpoint on both test sets. The classifier commands require CUDA. |

The [experiment guide](EXPERIMENTS.md) lists input schemas, commands and sampling rules. The public images support crop and mask construction. Full training and evaluation require the 13 withheld images and additional inputs. Individual predictions, model weights and native detector runtimes remain separate. Fresh training equivalence remains unverified.

## Study design

The initial five-detector screen evaluated 878 candidate images for Dataset A. GLIP-T produced 834 eligible matches at IoU ≥ 0.50. After 38 exclusions from 454 photographs, the primary external evaluation (B416) retained 416 images, including nine with inadequate localization. The 407 localization-adequate cases form a sensitivity analysis only.

The expansion per side was chosen on A validation from 20 ratios. The selected ratio of 0.50 doubles nominal width and height before clipping. The same ratio was used at 224 and 448 pixels. The final classification panel includes EfficientNetV2-S, ResNet-50, DenseNet-121, RegNetY-8GF and FastViT-SA24 with seeds 1009, 2027, 4099, 12289 and 16381. Each view and resolution used a separate fit. All 150 fits were evaluated on both test cohorts. Fifty additional fits examined complementary masks at 224 pixels.

## Scope and interpretation

- The paired change in Exp minus Raw from 224 to 448 pixels was −3.74 pp on A (95% interval −5.65 to −1.95) and +0.49 pp on B416 (−1.11 to +2.07). The external results leave the direction of the change uncertain.
- Relative to Raw at 448 pixels on B416, Exp raised empty recall by 17.17 pp and reduced loaded recall by 6.82 pp. Selecting an input strategy requires considering both error types.
- Manual coverage groups did not establish a larger gain under visible truncation. The mechanism remains open.
- These results describe classification of an identified target. The internal set conditions on successful localization. The study does not measure performance for all missed detections or crowded scenes.
