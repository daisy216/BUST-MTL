# Data, evaluation protocol and reported results

This document records what the released numbers mean, where they come from, and what the
package does **not** claim. It is a companion to `EVALUATION.md` (how to run) and the paper.

## 1. Datasets

| Dataset | Country | Role | Images used | Patients | Source / license |
|---|---|---|---:|---:|---|
| BUS-BRA | Brazil | training + internal model selection only | 1,875 (1,501 train / 374 validation) | 1,064 | Gómez-Flores et al., *Med. Phys.* 2024;51(4):3110–3123; doi:10.1002/mp.16812; CC BY 4.0 |
| BUSI | Egypt | external test | 647 lesion images (133 normal excluded) | 600 | Al-Dhabyani et al., *Data Brief* 2020;28:104863; doi:10.1016/j.dib.2019.104863; CC BY 4.0 |
| BUS-UCLM | Spain | external test | 264 lesion images (419 normal excluded) | 38 | Vallez et al., *Sci. Data* 2025;12:242; doi:10.1038/s41597-025-04562-3; dataset doi:10.17632/7fvgj4jsp7.3; CC BY 4.0 |
| BUSI-WHU | China | external test | 927 lesion images | 816* | Huang et al., Mendeley Data V3; doi:10.17632/k6cpmwybk3.3; CC BY 4.0 |

\* BUSI-WHU patient count is reported as 816 in a 2026 radiomics analysis and 774 in the
original release description; we use 816 and note the discrepancy in the paper.

The four datasets contain 4,265 images in total; 3,713 lesion images are used. BUSI and
BUS-UCLM normal-only images are not used. Dataset files are **not** redistributed in this
repository; download them from the original sources under their licenses.

## 2. Evaluation protocol

- One frozen checkpoint, `best_multitask.pth` (epoch 57, selected by minimum validation
  loss on BUS-BRA; 403,423,907 bytes; SHA-256
  `13d621ab5de9f719dc62f10e61e9e4b5542e0f170d571627362f596095f57e75`).
- **Batch evaluation:** six views = three scales (0.85, 1.00, 1.15) × {original, horizontal
  flip}; predicted mask and malignancy probability are averaged over the six views and
  then thresholded. Classification threshold 0.50; segmentation threshold 0.50 for all
  three external sets in the reported main results.
- **GUI:** single forward pass at the native image resolution, segmentation 0.50,
  classification 0.50. GUI and batch results are not interchangeable.
- **No target-domain training or fine-tuning**; external labels are used only for scoring.
- **No test-time threshold tuning.** The 0.50 segmentation threshold is the default; a
  post-hoc 0.44 sensitivity analysis is reported in the paper (Table 3) and is not used
  for the main results.
- **Public datasets only.** BUS-BRA train/validation split is image-level and shares
  patients; the encoder was also pretrained on BUS-BRA. Internal validation numbers are
  therefore **not** an independent generalization estimate and are not reported as such.
- **Duplicates.** The BUSI benchmark contains label-conflicting/near-duplicate images;
  near-duplicates also occur in BUS-UCLM and BUSI-WHU. We retain the released test sets
  and report this as a limitation. The released external metrics may therefore be
  slightly optimistic.
- **No single-task/cascaded baseline comparison** and no claim that multi-task learning is
  superior.

## 3. Reported external results (batch, six-view MS-TTA, 0.50 thresholds)

| Metric | BUSI (n=647) | BUS-UCLM (n=264) | BUSI-WHU (n=927) | Sample-weighted mean | Unweighted mean |
|---|---:|---:|---:|---:|---:|
| Dice | 0.704 | 0.711 | 0.834 | 0.771 | 0.750 |
| AUC | 0.861 | 0.880 | 0.753 | 0.809 | 0.831 |
| Accuracy | 0.785 | 0.807 | 0.693 | 0.742 | 0.762 |
| Sensitivity | 0.610 | 0.733 | 0.447 | 0.545 | 0.597 |
| Specificity | 0.870 | 0.845 | 0.854 | 0.858 | 0.856 |
| PPV | 0.692 | 0.710 | 0.667 | 0.682 | 0.689 |
| F1 | 0.648 | 0.721 | 0.535 | 0.602 | 0.635 |

- Dice and AUC: 95% percentile bootstrap CI (2,000 resamples within each dataset);
  sensitivity: Wilson 95% CI. See paper Table 2 for intervals.
- The weighted mean is weighted by the number of images; it is **not** a pooled AUC.
  Weighted PPV/F1 are .682/.602; a pooled micro-average over all 1,838 images gives
  PPV .683 and F1 .601 (paper Table 2 footnote).
- Per-dataset values are the primary results; between-cohort heterogeneity is substantial
  (Dice 0.704–0.834; AUC 0.753–0.880; sensitivity 0.447–0.733).
- Internal validation (epoch 57): Dice 0.899, accuracy 0.869 — training-time soft Dice and
  accuracy only; no AUC; **not** an independent estimate (see §2).

## 4. Where the numbers live

- `results/busi_evaluation_ms_thr50.json` — BUSI main result, 0.50 thresholds, includes
  `per_sample` for all 647 images (Dice .703566; high-Dice FN 41/82; low-Dice correct
  80/131).
- `results/busi_evaluation_ms_thr44_sensitivity.json` — BUSI post-hoc 0.44 sensitivity
  run (Dice .703923; high-Dice FN 43/82; low-Dice correct 83/135; classification/AUC
  unchanged); used only for Table 3.
- `results/busi_evaluation_uclm.json`, `results/busi_evaluation_busiwu.json` — aggregate-only external results
  (no per-image records; label mapping/COCO annotation files are not redistributed).
- `results/training_history.json` — 100 epochs of train/val loss, soft Dice and accuracy.
- `results/README.md` — files, thresholds and provenance.
- `figures/` — Fig. 1–6 source images and `figures/README.md` (exact values, caveats).
- `tools/` — release-part joiner; figure-generation scripts are in the paper artifact, not
  in this repository.

## 5. What we do not claim

- No state-of-the-art or ranking claim; training sets, cohort definitions, preprocessing
  and fine-tuning differ across published studies.
- No clinical, diagnostic, or BI-RADS claim. The GUI grade is a research heuristic
  (2, 3, 4A, 4B, 4C, 5) and the confidence value is the uncalibrated maximum class
  probability.
- No multi-lesion instance segmentation; one binary lesion mask per image.
- No multi-reader, prospective, or clinical-utility evaluation.
- No 12-ablation table; the released evidence supports the final model and the external
  results only.
