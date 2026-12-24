# Experimental design and evidence

## Data sources and access

### Dataset A

Two object detection datasets on Roboflow Universe supplied the candidate images. Both project pages list [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) for the source material.

| Creator | Source and version | Screened | Retained | Empty | Loaded |
|---|---|---:|---:|---:|---:|
| Pedro Gabriel | [forklift v1](https://universe.roboflow.com/pedro-gabriel/forklift-nq17r/dataset/1), August 2022 | 659 | 620 | 398 | 222 |
| inoueak | [forklift-person v2](https://universe.roboflow.com/inoueak/forklift-person/dataset/2), April 2023 | 219 | 214 | 57 | 157 |
| **Total** | | **878** | **834** | **455** | **379** |

We assigned a manual load-state label to each candidate and evaluated the selected detection against its reference box. The 834 images that met the localization criterion entered the scene-based split. The last two columns count retained images only. We constructed the Raw, DD and Exp inputs and the two masking controls from these images.

We verified the source of each candidate by matching both the image and its detection annotation to the original versioned exports. This corrected an earlier attribution of the first 659 candidates to siemav. The correction leaves the study images, labels, splits, group assignments and results unchanged.

### Dataset B

The study author manually selected U.S. military photographs from the [Defense Visual Information Distribution Service](https://www.dvidshub.net/) and labeled the target forklift in each image using the same criteria as for Dataset A. The external evaluation includes 416 images across 376 event groups, with 168 empty and 248 loaded examples. All nine images judged to have inadequate localization remain in the primary analysis.

### Availability

The [data release](README.md#download-the-datasets) includes every annotation, 822 of 834 A images and 415 of 416 B images. The full records retain the frozen labels, splits, anonymized groups and selected detector boxes. Rows with `availability=withheld` have blank file paths and digests. The published subset contains 575 A training images, 123 A validation images, 124 A test images and 415 external images. All original results use the full study cohorts.

Download the records, checksum lists and all image parts. Verify them with `sha256sum -c SHA256SUMS_A.txt` and `sha256sum -c SHA256SUMS_B.txt`. Extract the ZIPs into the same empty directory. The complete annotation files are `records/A.csv` and `records/B.csv`. The two `*_available.csv` files include only distributed images. From the repository root, set `IMAGES` to the extraction directory and run the following example.

```sh
NEW="$(mktemp -d)"
python3 -B -m forklift views --cases "$IMAGES/records/A_available.csv" --images "$IMAGES" --view exp050 --output "$NEW/views_A"
python3 -B -m forklift views --cases "$IMAGES/records/B_available.csv" --images "$IMAGES" --view exp050 --output "$NEW/views_B"
```

Exact reproduction of the full training and evaluation protocol requires the 13 withheld images and the original model inputs. Use complete manifests for the full-cohort commands below and report any subset results separately.

The public tables provide per-run metrics and aggregate results. Recomputing the paired bootstrap intervals requires image-level predictions, which are not included in the release. The release also excludes private identifiers, training logs, checkpoints, rendered views and bootstrap draws. Read the dataset cards, `records/A_sources.csv`, `records/B_sources.csv` and the [DVIDS use notice](https://www.dvidshub.net/about/copyright) before reuse.

> The appearance of U.S. Department of War (DoW) visual information does not imply or constitute DoW endorsement.

## Inputs and selection

The detector screen clips coordinates to the image and discards boxes with nonpositive area or invalid scores. It selects the highest confidence at or above the cutoff, breaking ties by increasing clipped `x1, y1, x2, y2` and then original index. Ground truth enters only when scoring that choice. Missing detections count as failures over all 878 candidates. The [initial thresholds and counts](results/tables/detector_screen.csv) refer to that screen. The GLIP-T selection cutoff was 0.30. The overlap criterion for Dataset A was 0.50.

Raw uses the entire RGB image. The **Default Detector (DD) crop** uses the selected GLIP-T bounding box without an added margin (α = 0). Exp extends the same box to the left and right by half the box width and to the top and bottom by half its height. Coordinates are rounded to nearest with ties to even and clipped to the image. Right and bottom bounds are exclusive. The input is resized directly to a square with bilinear antialiasing, followed by ImageNet normalization.

For each candidate expansion, average validation Macro-F1 within each architecture and take the geometric mean of those five averages. Break exact ties in favor of the smaller expansion. The selected margin was α = 0.50 per side. We repeated the ranking on the same validation images using the five seeds from the final experiments. The margin of 0.50 again ranked first, 0.052 percentage points ahead of 0.55. We used α = 0.50 at both resolutions on both test sets.

![Validation scores for the 20 margins. Both rankings peak at α = 0.50.](figures/01_validation.png)

## Training and evaluation

Each classifier was fitted separately for each view and resolution on A with pretrained initialization, FP32, batch size 32, class-weighted cross-entropy and AdamW with learning rate and weight decay of 0.0001. The checkpoint rule prioritizes validation Macro-F1, balanced accuracy, lower validation loss and then earlier epoch. A strictly positive loaded-minus-empty logit margin predicts loaded. A tie predicts empty. All model selection used A. At each resolution (224 × 224 or 448 × 448 pixels), three views, five architectures and five seeds yielded 75 fits. We evaluated all 150 classifiers on both test sets. The 50 masking controls at 224 pixels and the validation sweep are separate from this count.

Macro-F1 averages the F1 scores of the empty and loaded classes. AUROC ranks the loaded-minus-empty margin with loaded as positive. Test scores weight the five seeds equally within each architecture and then weight the five architectures equally. Each paired draw uses the same sampled observations across conditions. The main intervals use 10,000 bootstrap draws over 115 A scenes or 376 B events. Group multiplicity is retained. The unadjusted percentile intervals describe uncertainty conditional on the fitted classifiers. Rows marked `extension_four` summarize the four architectures other than ResNet-50 for descriptive comparison.

![Change in the expansion advantage over Raw by architecture](figures/03_resolution_by_architecture.png)

## Crossed training and inference views

The original comparison changed the training and test crops together. The follow-up asks what happens if we change only the test crop of an existing classifier. Each of the 150 checkpoints selected on A validation received three views at its training resolution. We kept GLIP-T boxes, α = 0.50, preprocessing, weights and the decision rule fixed. The follow-up reused the same A test and B416 images.

The grid contains 450 combinations of checkpoint and inference view and 900 test scores. Of 243,450 image predictions, 81,150 used the training view and 162,300 used a different view. The matched cells reproduced the original 300 scores. The separately trained masking controls do not enter this grid.

### Reading the comparisons

The first letter identifies the training view and the second identifies the inference view. R denotes Raw, D denotes DD and E denotes Exp. For example, DE evaluates a DD-trained classifier on Exp. In the [matrices](results/crossed/matrices.csv), each row of a 3 × 3 grid holds the weights fixed and each column holds the inference view fixed.

| Test set | Pixels | DD training, DE − DD | Exp training, EE − ED | Raw training, RE − RD | Interaction |
|---|---:|---:|---:|---:|---:|
| A test | 224 | −6.46 [−10.07, −3.00] | +5.67 [3.07, 8.52] | +5.70 [2.60, 8.95] | +12.13 [8.70, 15.87] |
| A test | 448 | −5.59 [−9.34, −2.03] | +6.36 [3.53, 9.43] | +8.61 [5.43, 12.17] | +11.95 [8.72, 15.57] |
| B416 | 224 | −3.84 [−5.52, −2.13] | +3.89 [1.96, 5.83] | +2.14 [0.23, 4.07] | +7.73 [5.83, 9.78] |
| B416 | 448 | −4.86 [−6.56, −3.15] | +7.55 [5.45, 9.71] | +8.41 [6.09, 10.71] | +12.41 [10.40, 14.44] |

Values are mean changes in Macro-F1 in percentage points with paired 95% cluster bootstrap intervals. For each training view, we subtract the score on DD from the score on Exp before rounding. The interaction is (EE − ED) − (DE − DD). We compute each contrast within each of the same 10,000 draws used for the matched comparisons. Counts of increases, ties and decreases describe paired fits sharing the same evaluation images.

The main follow-up contrast was DE − DD. We added RE − RD and the change in interaction with resolution after the initial analysis. Subtracting the 224 px interaction from the 448 px interaction within each draw gave −0.18 points on A [−3.09, 2.73] and +4.68 on B416 [2.62, 6.76].

**Why the distinction matters.** At 448 px on B416, EE exceeded DD by 22.90 points. Changing the inference crop first cost 4.86 points. Switching to the Exp-trained classifier on that same input then added 27.76 points. In the opposite order, changing the trained classifier added 15.35 points and changing the crop added 7.55. Both comparisons connect the same endpoints.

**Which errors changed?** For DD-trained models at 448 px on B416, expanding the input corrected 285 loaded decisions and introduced 897 errors across 6,200 loaded decisions. It corrected 414 empty decisions and introduced 175 errors across 4,200 empty decisions. Each image contributes 25 decisions. The transition table also counts distinct affected images within each direction.

**When Exp is the full frame.** Clipping gives identical Raw and Exp inputs on 58 A test and 174 B416 images. For every fixed checkpoint, the predicted class agreed across those two inputs in all 34,800 checks. Classifiers trained on different views can still produce different predictions on identical pixels.

### Crossed results

| Public file | Rows | Contents |
|---|---:|---|
| [runs.csv](results/crossed/runs.csv) | 900 | Scores by classifier, seed, training view, inference view, resolution and test set |
| [matrices.csv](results/crossed/matrices.csv) | 216 | All nine cells for each architecture and the fixed five, with paired-draw intervals for four metrics |
| [contrasts.csv](results/crossed/contrasts.csv) | 240 | Ten contrasts per setting and scope, including the interaction and matched references |
| [posthoc.csv](results/crossed/posthoc.csv) | 26 | RE − RD by scope and the change in the panel interaction between resolutions |
| [transitions.csv](results/crossed/transitions.csv) | 96 | Corrected and introduced errors by true class when DD-trained models switch from DD to Exp |
| [subsets.csv](results/crossed/subsets.csv) | 48 | Raw and Exp comparisons with identical or different inference regions |

Filter on `scope=fixed_five` for panel results. The view names are `raw`, `dd` and `exp050`. Macro-F1 and recalls are percentages. AUROC uses the unit scale. In the matrix table, `low95` and `high95` refer to Macro-F1. Other limits carry the metric name. In a contrast, DD denotes training and testing on the Default Detector crop.

## Diagnostic analyses

We assessed coverage at both resolutions. We retain the original 224 px image-based diagnostics for comparison, including localization and same-input analyses. The masking experiments used 224 px only. The 407 adequate external localizations comprise 273 substantially covered and 134 clearly truncated examples. The change in Exp minus DD after restricting to adequate localizations is +0.26 pp with a paired image interval of −0.37 to +1.04. The nine inadequate cases remain in the main evaluation. Coverage refers to visible mechanical structure. Second-rater agreement has not been estimated.

Clipping made Exp and Raw identical for 58 of 125 A test images and 174 of 416 B images. The two classifiers were trained separately. On the expanded canvas, use the floor of the two lower box coordinates and the ceiling of the upper coordinates. The inside-only view fills the exterior with RGB (124, 116, 104). The outside-only view fills the interior with the same value. On B416 the unmasked Exp view led the two separately trained controls by 10.06 and 19.25 pp respectively. These comparisons cannot isolate a single effect of context, image scale or training.

![Class recall by input and resolution in the external cohort](figures/04_class_recall.png)

### Coverage by scene or event

This retrospective analysis uses the original matched predictions. The focal comparison was B407 at 224 px. We also examined A test and repeated the analysis at 448 px. For each resolution and coverage group, D is the mean Macro-F1 gain from matched DD to matched Exp. The coverage interaction I is D for clearly truncated forklifts (T) minus D for substantially covered forklifts (C). J subtracts I at 224 from I at 448 within each draw. The training-by-inference interaction in the crossed analysis answers a separate question.

We drew 115 scenes on A or 376 parent events on B with replacement. All members of a sampled unit inherit its multiplicity. On B we applied the localization and coverage filters **after** drawing the full frame. Among the 376 events, 238 contributed only C, 116 only T, 14 both and eight neither. Thus B407 contains images from 368 events. On A three scenes span both coverage groups. Sharing draws preserves the dependence between groups. The 25 fits, two resolutions, two classes and two views use the same weights within each plan.

We computed each fit's Macro-F1 from its weighted confusion counts and averaged the 25 scores with equal weight. Every plan had 10,000 valid draws. Limits are the linear 2.5th and 97.5th percentiles, excluding the observed point. These pointwise intervals condition on the fitted panel. The original image-level estimates use separate draws within C and T.

| Split | px | D in C [95% CI] | D in T [95% CI] | I [95% CI] | Loaded recall contrast | Empty recall contrast |
|---|---:|---:|---:|---:|---:|---:|
| A test | 224 | +5.02 [1.19, 8.99] | +6.70 [3.03, 10.99] | +1.68 [−3.62, 7.40] | +0.47 [−8.60, 10.49] | +3.14 [−3.45, 10.09] |
| A test | 448 | +7.51 [2.28, 13.14] | +8.18 [2.88, 13.89] | +0.68 [−6.95, 8.34] | −2.31 [−13.33, 8.97] | +5.92 [−4.11, 16.98] |
| B407 | 224 | +18.74 [15.16, 22.18] | +20.51 [16.86, 24.34] | +1.78 [−3.22, 6.88] | −9.50 [−15.67, −3.36] | +17.82 [12.23, 23.55] |
| B407 | 448 | +24.13 [20.28, 28.00] | +23.40 [18.49, 28.50] | −0.73 [−6.82, 5.59] | −16.06 [−22.00, −10.06] | +19.40 [11.07, 27.74] |

All entries are in percentage points. The last two columns compare T with C in the change in true-class recall. A gain equals the percentage of decisions corrected minus the percentage newly wrong among all images in that class and group. The positive empty recall contrast on B407 at 448 reflects a 17.03-point drop in C. The T estimate alone was +2.37 [−4.59, 9.62]. The four B407 class contrasts excluded zero, while all four A intervals contained zero. These comparisons are exploratory, with no adjustment for multiple comparisons. They do not identify which visual cues the classifiers used.

The paired change J was −1.00 [−6.50, 4.25] on A and −2.51 [−7.26, 2.27] on B407. Neither interval supports a reliable shift with resolution. The sign change on B407 alone does not establish a reversal.

**Sensitivity checks.** We repeated the analysis with 369 merged parent events and with the 368 or 361 events containing eligible images in the two maps. We compared widths across plans without pairing draws between maps. Separately, we reweighted the two true-class rows of each fit's confusion matrix in each draw to the eligible cohort's loaded fraction (57/125 or 242/407) and to 1/2. This preserves the within-class rates. The observed unweighted population remains the main comparison. No fixed mixture or alternate map established a stable ordering of coverage gains.

| Public file | Rows | How to read it |
|---|---:|---|
| [coverage.csv](results/coverage/coverage.csv) | 98 | Matched scores, gains D and interaction I by plan and resolution |
| [resolution.csv](results/coverage/resolution.csv) | 13 | Paired change J for observed and standardized mixtures |
| [composition.csv](results/coverage/composition.csv) | 105 | Loaded shares, reweighted scores, gains, interactions and shifts from the observed mixture |
| [recall.csv](results/coverage/recall.csv) | 132 | Recall, corrected and introduced errors, gains and T minus C contrasts by true class |
| [sensitivity.csv](results/coverage/sensitivity.csv) | 63 | Derived comparisons of interval endpoints and widths. The IDs refer to the first four files. |

Use `plan=A115` or `B376` for the main intervals, and `target=natural` for the observed mixtures. `B369` merges potentially related events. The suffix `_eligible` restricts the sampling frame first. `A_image` and `B_image` reproduce the separate within-group image draws. Only the 224 px image comparison was previously reported. `frame_units` counts sampling units before the mask, `n` counts analyzed images and `support` counts units contributing to that endpoint. `units` distinguishes percentages from percentage points. `formula` links paired contrasts to their components by ID. The sensitivity table repeats source rows and adds a comparator and width difference.

## Table guide

| File in [results/tables](results/tables/) | Contents |
|---|---|
| cohorts.csv | Split sizes and class counts |
| validation_sweep.csv | Both validation curves |
| runs.csv | Per-fit test scores and class recall in percent, plus AUROC on a unit scale |
| metrics.csv | Individual architecture and panel means |
| intervals.csv | Point estimates and stored 95% limits. Use fixed_five and cluster for the main results. |
| class_tradeoffs.csv | Changes in per-class recall, Macro-F1 and AUROC |
| diagnostics_224.csv | Historical image-level coverage interactions, same-input comparisons and localization sensitivity |
| masking_comparisons.csv | Contrasts with separately trained masking controls |
| seeds.csv and contrast_directions.csv | Seed variation and pairwise directions |
| subgroup_profiles_224.csv and transitions_224.csv | Composition, rescue and harm by coverage group |
| merged_events_224.csv | Full B416 sensitivity to an alternative event grouping |
| validation_selected_25.csv and masking_per_seed.csv | Selected validation scores and masking results by seed |
| detector_screen.csv | Operating points, hits and cases without eligible boxes |

The [verification tables](results/verification/) contain confusion totals and leave-one-architecture-out comparisons. The [aggregate scripts](scripts/) verify the tables and rebuild the figures without importing the classifier.

## Running with external inputs

Use Python 3.11.14 and the direct dependencies in [requirements-analysis.txt](requirements-analysis.txt) for CPU replay and tests. Only plotting requires [requirements-figures.txt](requirements-figures.txt). The detector screen and validation ranking use the standard library. Run from the repository root. Choose a new output directory for each invocation. Keep inputs and outputs outside the repository. Some outputs contain individual observations and require the same protections as the inputs.

Set `RECORDS` to the directory of authorized records and `NEW` to a separate temporary parent as in the [quick start](README.md). CSVs have UTF-8 headers. Use a consistent, unique `image_id`, the original numeric precision and the original ordering of identifiers under lexical sorting. Replacing identifiers can change draw assignments. A label of `0` means empty and `1` means loaded. The words `empty` and `loaded` are also accepted.

### Detector screen

```sh
python3 -B -m forklift screen --candidates "$RECORDS/candidates.csv" \
  --detections "$RECORDS/boxes.jsonl.gz" --members "$RECORDS/members.csv" \
  --verify --output "$NEW/screen"
```

- `candidates.csv` has `image_id,width,height,image_sha256,gt_box`. Supply pixel dimensions, a lowercase SHA-256 and a JSON object with numeric `x1,y1,x2,y2` keys for the ground truth.
- Supply plain or gzipped JSON Lines with one object per candidate and detector. Each has `candidate,image_id,image_sha256,processed,error,detections`. Use `true` for processed, `null` for error, and an array of objects with unique nonnegative integer `index`, `score` in [0, 1] and pixel `x1,y1,x2,y2`. An empty array records a miss. An absent record fails the completeness check.
- The optional `members.csv` has `image_id,box,sha256` for expected GLIP-T matches. Each `box` is a JSON array of four pixel coordinates in the same order. The command writes `screen.csv` and, when matches exist, `a_boxes.csv`. The latter can be joined to image paths by ID.

[Detector settings and conversion](forklift/detectors.py) define `glip_tiny`, `grounding_dino_b`, `omdet_turbo`, `yoloe_11l` and `yolo_world_v2_x`. Use `detection_record` with one-category detector output in source order, before applying the study cutoff. It retains scores from 0.001, accepts pixel boxes or normalized center-width-height tuples, and preserves the input index. Apply any detector-specific postprocessing upstream. The [screen](forklift/screen.py) performs confidence selection separately from overlap scoring.

Fresh detection is external. GLIP-T needs its compatible runtime, legacy Transformers, YACS and BERT tokenizer. Grounding DINO needs its code and language assets. OmDet needs a compatible Transformers processor and model. The YOLO runs used Ultralytics 8.4.14 with MobileCLIP for YOLOE and CLIP for YOLO-World. These implementations, compatibility patches, model assets and their permissions must be obtained separately.

### Validation ranking and paired analysis from stored observations

```sh
python3 -B -m forklift rank --validation "$RECORDS/validation.csv" --verify --output "$NEW/rank"
python3 -B -m forklift paired --records "$RECORDS" --verify --output "$NEW/paired"
python3 -B -m forklift replay --records "$RECORDS" --draws "$RECORDS/draws.npz" \
  --output "$NEW/replay"
```

[Study definitions](forklift/study.py) fix the five model names, five final seeds and cohort counts. Use model names exactly as in [runs.csv](results/tables/runs.csv). The following schemas specify the inputs for each command.

| File | Columns and constraints |
|---|---|
| `validation.csv` for `rank` | `roster,model,view,seed,macro_f1` as a fraction. Use the `selection` and `retrospective` seed lists defined in [ROSTERS](forklift/validation.py) and [study constants](forklift/study.py). Each roster has 550 rows for five models, five seeds and 22 views. Use `raw`, `dd`, `exp005` to `exp090` in steps of five, `exp125` and `exp160`. Scores for identical fits must agree. |
| `manifest.csv` for `paired` | `split,image_id,label,cluster_id`. Use 125 `A_test` cases with 57 loaded in 115 scenes and 416 `B416` cases with 248 loaded in 376 events. Keep all nine inadequate localizations in B416. |
| `predictions.csv` for `paired` | `split,image_id,architecture,seed,resolution,region,logit_empty,logit_loaded`. Supply one row for every case and fit, 81,150 rows. Regions are `Raw`, `DD` and `Exp` at 224 and 448. Optional `label` and `prediction` must agree with the manifest and margin rule. |
| `subgroups.csv` for `replay` | `split,image_id,coverage,identical,merged` for all 541 cases. Use `substantially_covered`, `clearly_truncated` or, on B416 only, `inadequate`. Set `identical` to `True` or `False` for matching Raw and Exp bounds. Supply the alternative 369-event grouping in `merged` for B416. Leave it blank for A. |
| `masks.csv` for `replay` | `split,image_id,architecture,seed,resolution,region,label,prediction` for 50 fits at 224, giving 27,050 rows. Use `inside_box_only_exp050` and `outside_box_only_exp050` as regions. Optional logits use both names from `predictions.csv`. Exp decisions come from the main panel. |

[Validation](forklift/validation.py) writes `validation_sweep.csv`. [Paired analysis](forklift/paired.py) writes `runs.csv`, `metrics.csv`, `seeds.csv` and `intervals.csv`. Use `--verify` to compare against frozen tables. [Replay](forklift/replay.py) requires all five CSVs and always verifies the results. It runs the [diagnostics](forklift/diagnostics.py) and a [second calculation](forklift/independent.py) using direct draws of group confusion counts, rank-based AUROC and interpolated order statistics. Outputs include `paired/`, the validation curve, masking, transition, merged-event and diagnostic tables, and `checks.json`. The numerical tolerance is 10⁻⁹ in the stored units.

### Crossed analysis from saved predictions

The [crossed analysis](forklift/crossed.py) runs on a CPU with the analysis dependencies. Supply the full checkpoint roster and individual predictions in a private directory `CROSS`. The [public verifier](scripts/verify_results.py) needs neither file. It recomputes the cell means, direction counts and contrasts and checks the matched scores and limits against the original tables. Recomputing interval endpoints from scratch requires the private records.

| File in `CROSS` | Required columns |
|---|---|
| `checkpoints.csv` | `checkpoint_id,architecture,seed,resolution,train_view,sha256` with one unique ID and weight digest per fit |
| `predictions.csv.gz` | `split,image_id,architecture,seed,resolution,train_view,test_view,cluster_id,label,prediction,logit_empty,logit_loaded,checkpoint_id,identical` with one row per image, fit and test view |

Use the original scene and event ordering for `cluster_id`. Encode loaded as 1 and empty as 0. Set `identical` to `True` if the clipped Exp bounds equal the full frame, otherwise `False`. The analysis joins by ID and reconstructs shared cluster draws. It rejects duplicate or missing cells, changed case metadata and inconsistent decisions.

```sh
python3 -B -m forklift crossed --records "$CROSS" --output "$NEW/crossed" --verify
```

The command writes six aggregate CSVs to a new directory. The optional `--verify` checks every field against [results/crossed](results/crossed/) with an absolute numerical tolerance of 10⁻⁹. Keep the two input files private.

### Pairing and interval provenance

[Sampling plans](forklift/plans.py) use PCG64 with signed 32-bit draws, sorted IDs and sorted group names. Let `j` be 0 for A test and 1 for B416. The image seeds are `[20261005, j]`. Cluster seeds are `2026092403` for A and `[20261004, 0]` for B416. A repeated group repeats every member, so the image count in a cluster draw can vary. Calculate each fit's score within the draw, then average scores and take paired contrasts before computing linear 2.5th and 97.5th percentiles.

The `paired` and `replay` commands can reconstruct the draws. Omit `--draws` if no archive is available. To check a saved NPZ, provide `A_test_ids` and `B416_ids` as one-dimensional string arrays. For each split use the same prefix followed by `_image` and `_cluster` for integer multiplicity matrices of shape (10000, number of images), with columns aligned to those IDs. Both must equal the reconstructed plans. Object arrays are unsupported.

For the historical image-based coverage analysis, use four children of `SeedSequence([20261002, j])`. Children 1 and 2 sample the covered and truncated subsets. Child 3 samples B407 directly. The paired change from B416 to B407 uses child 0 of the Round 2 external stream and restricts each full draw to adequate cases, retaining multiplicities. Matching and nonmatching inputs use `[20261003, j, 0]` and `[20261003, j, 1]`. Merged events use `[20261004, 1]`.

### Recomputing coverage

The [coverage command](forklift/coverage.py) uses the same `manifest.csv`, `predictions.csv` and `subgroups.csv` described above. It needs matched DD and Exp decisions from the full 81,150-row panel. Keep the original identifier order under lexical sorting. The merged map must be a coarsening of the primary map. No crossed predictions, model weights or images are required.

```sh
python3 -B -m forklift coverage --records "$RECORDS" --output "$NEW/coverage" --verify
```

The parent plans use the same cluster streams as the main analysis. The 369-event plan uses `[20261004, 1]`. Direct eligible plans use `[20261223, G, 407]` with the parent count G of 376 or 369. Image draws use the two child streams above and share the resulting weights across resolutions. An empty class in a draw stops replay. For each class, the standardized analysis multiplies its observed weighted row by the target share divided by its weighted count before scoring.

The command regenerates five CSVs. `--verify` compares keys, design fields, observed scores, interval limits and widths to the frozen summaries with absolute tolerance 1e-9 for numerical values. The auxiliary bootstrap SD is descriptive and is excluded from this comparison. The public [aggregate verifier](scripts/verify_results.py) checks identities, digests and historical anchors without private records. It cannot regenerate the bootstrap limits. Run the [coverage tests](tests/test_coverage.py) with `python3 -B -m unittest discover -s tests -p 'test_coverage.py' -v` using NumPy alone.

## Images and classifier commands

[View construction](forklift/views.py) accepts `image_id,relative_file,sha256,box` in a CSV. Use unique IDs, paths beneath `IMAGES`, the file SHA-256 and a quoted JSON array `[x1,y1,x2,y2]` for the selected box. Use RGB-compatible files in the coordinate frame of the boxes. The command exports numbered PNGs and `views.csv` containing the corresponding IDs, bounds and output hashes.

```sh
python3 -B -m forklift views --cases "$RECORDS/cases.csv" --images "$IMAGES" \
  --view exp050 --output "$NEW/views"
```

[Classifier execution](forklift/classifier.py) additionally needs `split,label,group`, unique image digests and disjoint groups across the supplied splits. Prepare separate files. `development.csv` contains only `A_train` and `A_validation` and `test.csv` only `A_test` and `B416`. Follow [cohort totals](results/tables/cohorts.csv) and preserve the scene split across files. The commands check each supplied file separately. They cannot establish the provenance of a new split.

The historical environment used PyTorch `2.11.0.dev20260211+cu128` and torchvision `0.26.0.dev20260211+cu128` with compatible CUDA. FastViT-SA24 used `timm==1.0.15` and `safetensors==0.5.3`. Use separately obtained, trusted model assets. Training takes the 1,000-class initialization as a state dictionary or FastViT safetensors file and checks the supplied SHA-256. Inference takes a selected two-class state dictionary and a JSON object with `architecture,view,seed,resolution,selected_epoch,sha256`. PyTorch files use restricted weights-only loading.

Set the variables for the image directory, weight files, initialization digest and selection JSON to the corresponding paths or value. The following examples show the model interface. They require external assets and were excluded from CPU reproduction.

```sh
python3 -B -m forklift train --cases "$RECORDS/development.csv" --images "$IMAGES" \
  --model resnet50 --seed 1009 --view exp050 --size 448 --weights "$INITIAL" \
  --sha256 "$INITIAL_SHA256" --output "$NEW/fit"
python3 -B -m forklift infer --cases "$RECORDS/test.csv" --images "$IMAGES" \
  --model resnet50 --seed 1009 --view exp050 --size 448 --weights "$SELECTED" \
  --selection "$SELECTION_JSON" --output "$NEW/evaluation"
```

[Transforms and metrics](forklift/training_core.py) use a 0.5 horizontal flip probability and color jitter during training. The scheduler halves the learning rate after a plateau with patience 3 and a minimum of 10⁻⁷. Training allows up to 50 epochs with a minimum of eight and early stopping after ten epochs without improvement. [Activation recomputation](forklift/memory_mode.py) applies at 448 pixels to all architectures except ResNet-50. Training writes `best.pt`, `selection.json`, epoch metrics and selected validation predictions. By default, inference uses the training view and writes `predictions.csv` for one fit. Combine files under one header by panel, keeping the 50 control fits separate. The [tests](tests/test_study.py) check geometry, ordering, pairing, completeness and other invariants without a trained model.

### Changing the inference view

The optional `--test-view` changes the crop shown to the classifier. Keep `--view` equal to the training view in the selection JSON. For example, use the DD checkpoint and its selection file for all three evaluations below.

```sh
for crop in raw dd exp050; do
  python3 -B -m forklift infer --cases "$RECORDS/test.csv" --images "$IMAGES" \
    --model resnet50 --seed 1009 --view dd --test-view "$crop" --size 448 \
    --weights "$DD_WEIGHTS" --selection "$DD_SELECTION_JSON" \
    --output "$NEW/resnet50_1009_dd_448_$crop"
done
```

When the option is present, inference writes both view names, cluster IDs and the same-input flag in `predictions.csv`, plus a one-row `checkpoints.csv`. The selection check always uses the training recipe and the digest of the supplied weights. Crossed evaluation accepts Raw, DD and Exp only.

For a complete panel, repeat for each selected classifier, with one new output directory per combination. Concatenate the prediction files under one header and gzip the result. Combine the checkpoint files under one header, retaining one row per identical triplet of checkpoint records. The resulting inputs for [crossed analysis](#crossed-analysis-from-saved-predictions) contain 243,450 predictions and 150 checkpoint rows. Keep them separate from the matched and masking exports.
