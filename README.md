# Forklift load-state classification

**[Download Datasets A and B](#download-the-datasets)**

## Does the default detector crop help?

We started with the **full image (Raw)**. We expected that detecting the forklift first and cropping away background clutter would make it easier to tell whether it was loaded or empty.

We [compared five detectors](results/tables/detector_screen.csv) on 878 candidate images for Dataset A. We chose **GLIP-T** because it matched the reference box at IoU ≥ 0.50 in **834 images**, the highest count among the five. The **Default Detector (DD) crop** uses the selected GLIP-T box without adding a margin.

On Dataset A’s test set at 224 px, mean Macro-F1 fell from **84.93% with Raw** to **82.35% with DD**. DD scored lower in [19 of 25 matched comparisons](results/tables/runs.csv), with one tie. Averaged over seeds, DD scored lower for four of the five architectures.

Comparing the crops with the original images, we noticed a recurring pattern. DD sometimes showed the cab and mast clearly while cutting off the forks, making it hard to see whether they were bare or supporting a load. Would an **expanded crop (Exp)** bring those clues back into view and improve classification?

[![Eight forklifts from Dataset A and Dataset B. Loaded examples appear on the left and empty examples on the right. Each triplet shows Raw, DD and Exp.](figures/Forklift_README_4plus4.jpg)](figures/Forklift_README_4plus4.jpg)

In **A0616**, Exp brings the crate back into view. In **B0042**, it reveals the empty forks. Each triplet shows Raw, DD and Exp. The labels give the ground truth. [Image credits](figures/README_image_credits.md)

**How far should we expand the box?** We compared 20 margins using only Dataset A’s validation set. **α = 0.50 per side** ranked first. With that margin fixed, mean Macro-F1 reached **88.25%** on Dataset A’s test set at 224 px when we trained and tested on Exp. [Would changing only the inference crop give the same benefit?](#does-a-wider-crop-help-an-existing-classifier)

<details>
<summary>How we chose the margin on Dataset A</summary>

![Validation Macro-F1 peaks near 0.50 across the 20 tested margins on A.](figures/01_validation.png)

At α = 0.50, we extend the box by half its width on the left and right and by half its height above and below. This doubles both dimensions before clipping to the image.

We averaged validation Macro-F1 over seeds for each classifier, then ranked the margins by the geometric mean across the five classifiers. The score at 0.50 was 85.64%. The two neighboring margins, 0.45 and 0.55, both scored 85.34% after rounding.

We repeated the ranking on the same validation images using the five seeds from the final experiments. The second curve shows that α = 0.50 again ranked first, just 0.052 percentage points ahead of 0.55. [Validation scores](results/tables/validation_sweep.csv)

</details>

## What did we find?

**The gain carried over to an external dataset without retuning.** In this comparison, training and inference used the same view. We trained the classifiers and selected checkpoints on A. We applied those checkpoints to **Dataset B**, a separate collection of 416 DVIDS photographs, with the decision threshold and crop margin (α = 0.50) unchanged.

At 224 px on B, mean Macro-F1 was **71.25% for Raw, 57.28% for DD and 75.83% for Exp**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme_macro_f1_dark.png">
  <img src="figures/readme_macro_f1.png" alt="Mean Macro-F1 for full images (Raw), Default Detector (DD) crops and expanded crops (Exp) at 224 and 448 px. DD scored lowest in all four comparisons. Exp scored highest in three. The table below gives all scores.">
</picture>

**Exp outscored DD for all five classifiers** on both test sets at both resolutions, averaging over five seeds each. On B, the gains were **18.55 percentage points at 224 px** and **22.90 at 448 px**. Both 95% confidence intervals stayed above zero when we resampled whole events.

<details>
<summary>Scores and paired bootstrap intervals by scene or event</summary>

Photographs from the same event can show nearly identical scenes. We kept related images together in 10,000 paired bootstrap draws, sampling **115 scenes on A** and **376 events on B**. Each draw used the same sampled groups for every input, classifier and seed.

| Test set | Pixels | Raw | DD | Exp | Exp − DD (95% CI) | Exp − Raw (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| A test | 224 | 84.93 | 82.35 | 88.25 | +5.89 [3.29, 8.86] | +3.32 [1.53, 5.21] |
| A test | 448 | 90.07 | 81.76 | 89.64 | +7.88 [4.15, 11.90] | −0.42 [−1.98, 1.10] |
| B416 | 224 | 71.25 | 57.28 | 75.83 | +18.55 [15.75, 21.28] | +4.58 [3.21, 5.99] |
| B416 | 448 | 73.30 | 55.47 | 78.37 | +22.90 [19.69, 26.13] | +5.08 [3.41, 6.82] |

Raw, DD and Exp are mean Macro-F1 scores (%). We averaged five seeds within each classifier, then averaged the five classifiers equally. Differences use unrounded scores and are in percentage points. Intervals reflect uncertainty from sampling scenes or events with the trained models held fixed.

In a separate 224 px check, merging potentially related events left 369 groups. The 95% interval for Exp minus DD on B was **15.76 to 21.34 points**, close to the main interval of **15.75 to 21.28**.

[Scores](results/tables/metrics.csv) · [Paired intervals](results/tables/intervals.csv) · [Interval plot](figures/02_paired_contrasts.png) · [Merged events](results/tables/merged_events_224.csv)

</details>

**Could full images catch up at higher resolution?** At 448 px, Raw and Exp scored similarly on A (90.07% vs. 89.64%). On B, Exp still led Raw by **5.08 percentage points**.

## Does a wider crop help an existing classifier?

**The answer depended on how the classifier was trained.** We kept each of the 150 selected classifiers fixed and evaluated it on Raw, DD and Exp at its original resolution. No classifier was retrained for this follow-up.

On **Dataset B at 448 px**, switching the input from DD to Exp lowered mean Macro-F1 from **55.47% to 50.61%** for classifiers trained on DD. The same switch raised it from **70.82% to 78.37%** for classifiers trained on Exp. After averaging over seeds, we saw this reversal for every architecture on both test sets at both resolutions.

![Changing only the inference crop from DD to Exp lowered mean Macro-F1 for DD-trained classifiers and raised it for Exp-trained and Raw-trained classifiers on both test sets at both resolutions.](figures/05_inference_switch.png)

Each bar shows the change in Macro-F1 in percentage points with weights fixed. Whiskers show paired 95% intervals over scenes or events. The hatched bars show the post hoc comparison for Raw-trained classifiers.

<details>
<summary>Compare all nine training and inference combinations</summary>

For each test set and resolution, read across a row to change the input while keeping the weights fixed. Read down a column to compare independently trained classifiers on the same test inputs. **Bold** marks matching views. Scores are mean Macro-F1 (%).

| Test set | Trained on | Raw 224 | DD 224 | Exp 224 | Raw 448 | DD 448 | Exp 448 |
|---|---|---:|---:|---:|---:|---:|---:|
| A test | Raw | **84.93** | 80.06 | 85.76 | **90.07** | 81.39 | 90.01 |
| A test | DD | 75.31 | **82.35** | 75.90 | 72.46 | **81.76** | 76.16 |
| A test | Exp | 87.61 | 82.58 | **88.25** | 90.39 | 83.29 | **89.64** |
| B416 | Raw | **71.25** | 70.69 | 72.84 | **73.30** | 67.21 | 75.63 |
| B416 | DD | 52.94 | **57.28** | 53.43 | 48.89 | **55.47** | 50.61 |
| B416 | Exp | 73.96 | 71.94 | **75.83** | 76.64 | 70.82 | **78.37** |

At 448 px on B416, 24 of 25 DD-trained classifiers scored lower after the switch, while all 25 Exp-trained classifiers scored higher. The difference between the two changes was **12.41 points** (95% CI 10.40 to 14.44). All differences use unrounded values.

</details>

[Crossed evaluation](EXPERIMENTS.md#crossed-training-and-inference-views) · [All scores](results/crossed/matrices.csv) · [Paired changes](results/crossed/contrasts.csv) · [Additional comparisons](results/crossed/posthoc.csv)

## Why might a wider crop help?

**Masking either region reduced performance.** We trained separate classifiers on the same expanded canvas at 224 px. On B, mean Macro-F1 was **65.76% with only the box interior visible**, **56.57% with only the surrounding area visible** and **75.83% with both**.

<details>
<summary>See the fixed-canvas masking controls and their results</summary>

For DD, we resize the selected GLIP-T crop to fill the input. The inside-only control keeps the pixels inside the box at their original position and scale within Exp. The outside-only control keeps the complementary region. Both replace the hidden area with the same constant color before resizing.

![B0239 and B0042 with only the interior visible, only the surrounding area visible and the unmasked expanded crop.](figures/readme_masking.png)

B0239 and B0042 illustrate the three inputs. The table summarizes all test images in each dataset. [Image credits](figures/README_image_credits.md)

| Test set | Inside only | Outside only | Exp | Exp − Inside (95% CI) | Exp − Outside (95% CI) |
|---|---:|---:|---:|---:|---:|
| A test | 80.48 | 71.27 | 88.25 | +7.77 [5.16, 10.86] | +16.98 [12.00, 22.52] |
| B416 | 65.76 | 56.57 | 75.83 | +10.06 [8.12, 11.98] | +19.25 [15.87, 22.66] |

Scores are mean Macro-F1 (%) at 224 px. Differences use unrounded scores and are in percentage points with paired 95% scene or event bootstrap intervals. The unmasked crop outperformed both controls. The comparison supports a role for information from both regions but does not identify the particular cues the classifiers used.

[Masking results](results/tables/masking_comparisons.csv) · [Input construction](forklift/views.py)

</details>

**Did visibly truncated forklifts benefit more?** Expansion improved mean Macro-F1 in both coverage groups on both test sets at 224 and 448 px. The differences between groups were too imprecise to establish which benefited more. At 224 px on B407, empty recall fell by 12.76 points for substantially covered forklifts and rose by 5.06 points for clearly truncated ones.

<details>
<summary>Compare coverage groups and class recall</summary>

The main evaluation retains all 416 external images. Removing the nine inadequate localizations changed the 224 px expansion gain from 18.55 to 18.81 points. This separate localization check uses a paired image interval.

We compared the visible structure of each forklift in the default crop with the original frame. The two groups contain 56 and 69 images on A test and 273 and 134 on B407. A box can cover the vehicle while omitting its load. Inter-rater agreement has not been measured.

| Test set | Pixels | Substantially covered | Clearly truncated | Truncated − covered (95% CI) |
|---|---:|---:|---:|---:|
| A test | 224 | +5.02 | +6.70 | +1.68 [−3.62, 7.40] |
| A test | 448 | +7.51 | +8.18 | +0.68 [−6.95, 8.34] |
| B407 | 224 | +18.74 | +20.51 | +1.78 [−3.22, 6.88] |
| B407 | 448 | +24.13 | +23.40 | −0.73 [−6.82, 5.59] |

Entries are gains in mean Macro-F1 (percentage points) from matched DD to matched Exp. Each of 10,000 paired draws samples the same scenes or events for both groups and resolutions. We compute differences before rounding. All four intervals for the difference include zero. They do not establish equivalence.

On B407 the truncated group gained less in loaded recall and fared better in empty recall than the covered group at both resolutions. These exploratory differences were less clear on A test. The intervals are pointwise.

[Coverage results](results/coverage/coverage.csv) · [Class recall](results/coverage/recall.csv) · [Sampling and sensitivity checks](EXPERIMENTS.md#coverage-by-scene-or-event) · [Earlier image intervals](results/tables/diagnostics_224.csv)

</details>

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

## Reproducibility

### Run the checks

Use Python 3.11 from the repository root. The first command runs offline with the standard library. It checks the [29 table digests](results/SHA256SUMS.txt), reconstructs Macro-F1 for all 900 training and inference scores, and verifies that the 300 matched scores agree with the original tables. It also checks the paired changes, direction counts, 348 coverage endpoints and 63 derived sensitivity comparisons. Interval endpoints come from the archived tables.

```sh
python3 -I -B scripts/verify_results.py
python3 -B -m forklift --help
```

To rebuild the figures and run the tests, use a separate environment. The following shell commands create a temporary parent outside the repository. The plotter creates five PNGs and five SVGs in a new directory. Rendering can vary with fonts and library versions.

```sh
python3 -m pip install -r requirements-figures.txt -r requirements-analysis.txt
export PYTHONNOUSERSITE=1
NEW="$(mktemp -d)"
NEW_FIGURES="$NEW/figures"
python3 -B scripts/plot_results.py "$NEW_FIGURES"
python3 -B -m unittest discover -s tests -v
```

### What you can reproduce

| Available inputs | Commands and scope |
|---|---|
| This repository | Check the aggregates, rebuild the figures and test the implementation with synthetic examples. No model runtime is needed. |
| Authorized records | `screen` scores stored detector outputs. `rank` recomputes validation curves. `paired` rebuilds four tables. `replay` also checks interval endpoints with a second implementation and reproduces the 224-pixel diagnostics. [`crossed`](EXPERIMENTS.md#crossed-analysis-from-saved-predictions) rebuilds all six crossed tables. [`coverage`](EXPERIMENTS.md#recomputing-coverage) estimates coverage contrasts from the matched records and subgroup annotations. |
| Authorized images and weights | `views` constructs crops and masks. `train` fits a classifier on A. `infer` evaluates a selected checkpoint on both test sets, with an optional `--test-view` to change the inference crop. The classifier commands require CUDA. |

The [experiment guide](EXPERIMENTS.md) lists input schemas, commands and sampling rules. The public images support crop and mask construction. Exact reproduction of the full training and evaluation protocol requires the 13 withheld images and the original model inputs. The release excludes model weights and native detector runtimes. We have not verified that retraining reproduces the reported scores.

The public tables provide per-run metrics and aggregate results. Recomputing the paired bootstrap intervals requires image-level predictions, which are not included in the release.

## Study design

The 834 images that met the GLIP-T localization criterion formed Dataset A. The primary external evaluation used all 416 photographs in Dataset B (B416), including nine with inadequate localization. The 407 adequate localizations form B407 for the localization sensitivity check and coverage analysis.

The final classification panel includes EfficientNetV2-S, ResNet-50, DenseNet-121, RegNetY-8GF and FastViT-SA24 with seeds 1009, 2027, 4099, 12289 and 16381. We trained separate classifiers for Raw, DD and Exp at 224 × 224 and 448 × 448 pixels. Each resolution contributed 75 fits. We evaluated all 150 classifiers on both test sets. The crossed analysis reused those same 150 classifiers. Fifty additional fits examined complementary masks at 224 pixels.

## Scope and interpretation

- The paired change in Exp minus Raw from 224 to 448 pixels was −3.74 pp on A (95% interval −5.65 to −1.95) and +0.49 pp on B416 (−1.11 to +2.07). The external results leave the direction of the change uncertain.
- Relative to Raw at 448 pixels on B416, Exp raised empty recall by 17.17 pp and reduced loaded recall by 6.82 pp. Selecting an input strategy requires considering both error types.
- Manual coverage groups did not establish a larger gain under visible truncation. The mechanism remains open.
- These results describe classification of an identified target. The internal set conditions on successful localization. The study does not measure performance for all missed detections or crowded scenes.
