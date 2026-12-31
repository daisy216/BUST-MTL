# figures — camera-ready figures (2026-12-31)

Current manuscript figures for the SoftwareX original software publication. All six
are PNG; Figures 1, 2, 4, 5 and 6 were supplied by the author in the 2026-12-31 revision
(Figs. 4 and 6 are now raster only; the older vector exports were removed). Values and
caveats behind the figures are in [`../docs/DATA_AND_RESULTS.md`](../docs/DATA_AND_RESULTS.md).

| Figure | File | Origin | Status |
|---|---|---|---|
| Fig. 1 | `fig1_software_overview.png` | Author diagram, 2026-12-31 (`1774×832` JPG source) | current; panels (a)–(c) |
| Fig. 2 | `fig2_architecture.png` | Author diagram, 2026-12-31 (`1427×679` JPG source) | current; skip labels are E0→D0 … E5→D5 |
| Fig. 3 | `fig3_software_interface.png` | Real GUI screenshots (`软著/截图预览/01, 02`) | unchanged |
| Fig. 4 | `fig4_external_validation.png` | Author diagram, 2026-12-31 (`3900×2814` JPG source) | current; CM / metric bars / ROC |
| Fig. 5 | `fig5_qualitative.png` | Author figure, 2026-12-31 (`2201×1604` JPG source) | current; three BUSI examples |
| Fig. 6 | `fig6_error_structure.png` | Author figure, 2026-12-31 (`3900×2652` JPG source) | current; dumbbell / strata / per-image scatter |

## Notes

- **Fig. 1** — (a) offline training on BUS-BRA: 1,501 training / 374 internal-validation
  images, 100 epochs, batch size 20, AdamW (lr 0.001, weight decay 0.0001), cosine schedule,
  checkpoint at epoch 57 (minimum validation loss), 33.60 M parameters; (b) interactive
  single forward pass, no TTA, segmentation and classification thresholds 0.50; (c) batch
  evaluation on the three external cohorts: six-view multi-scale TTA (0.85 / 1.00 / 1.15 ×
  original/flipped), 0.50 thresholds, 1,838 images in total. The internal 374 images are
  not an independent validation set: they share patients with training and the encoder was
  pretrained on BUS-BRA.
- **Fig. 2** — E0–E6 (32–512 channels, 14.16 M parameters), D0–D5 (19.31 M), classification
  head (0.132 M), total 33.60 M. Red arrows are U-Net skip connections; they are
  **E0→D0, E1→D1, E2→D2, E3→D3, E4→D4, E5→D5** (D0 is the high-resolution decoder end).
  Input `320×384` is the training patch; inference runs at native resolution with padding
  to multiples of 64. One wording caveat remains in the author source image: the label
  `2 Output Logits` sits below the Softmax box, where `2 Output Probabilities` is technically
  exact; the manuscript text and caption describe the two pre-softmax logits.
- **Fig. 3** — two full 1920×1080 screenshots. Interactive single-pass values are not
  directly comparable with the six-view batch results. The illustrated benign case
  (`benign (10)`) shows a 4A research grade and 57% confidence, and the malignant case
  (`malignant (1)`) a 4B grade and 64% confidence; the manuscript explains that the
  BI-RADS-style grade is a heuristic display and that confidence is uncalibrated.
- **Fig. 4** — (a) row-normalised confusion matrices (counts and row percentages);
  (b) per-cohort and sample-weighted Dice, AUC, accuracy, sensitivity and specificity;
  (c) ROC curves with the 0.50 operating point. Weighted PPV/F1 are 0.682/0.602
  (sample-size weighted), while the pooled micro-average over all 1,838 images is
  0.683/0.601; the figure does not plot PPV/F1. The weighted mean is not a pooled AUC.
- **Fig. 5** — deliberately selected BUSI examples, not a random sample: benign (`Dice 0.970`,
  TN), high-Dice false negative (malignant, `Dice 0.932`, p(malignant) 0.06), and segmentation
  failure with correct classification (malignant, `Dice 0.000`, p(malignant) 0.73, TP).
  Masks use the 0.50 operating point.
- **Fig. 6** — (a) among false negatives, the proportion with Dice > 0.70 is 50.0% (BUSI),
  45.8% (BUS-UCLM), 87.7% (BUSI-WHU) and 74.4% pooled, against base rates of 65.7%, 64.0%,
  88.8% and 77.1%; high-Dice false negatives are not enriched. (b) Classification accuracy
  by Dice band (<0.5, 0.5–0.7, >0.7). (c) All 210 malignant BUSI cases: 41 high-Dice false
  negatives, 16 low-Dice true positives. These are descriptive associations, not a causal
  claim that segmentation prevents classification errors.

## SHA-256 (current files)

| File | Bytes | SHA-256 |
|---|---:|---|
| `fig1_software_overview.png` | 1,375,964 | `53DAC7B59183248794EB02537D3B402A5BE96B867B417FAF120AEBE0E5167D02` |
| `fig2_architecture.png` | 902,565 | `62A0E9A07BB087838835E5EF97CA356BC053C0B38D79110941C01B2536336089` |
| `fig3_software_interface.png` | 2,709,119 | `55DE552F811CD559EAE6427745C6F1F685DB2CA40C4210151E108E909068F81E` |
| `fig4_external_validation.png` | 883,853 | `8B164A8FE010D7B1644B189B9B1CC00F4FB807DFCCC80A25A07AABF7A9AA13CB` |
| `fig5_qualitative.png` | 808,216 | `BA9C34E76B20F54BB381459C8D23A0A46CF4013F11CD16BC02DFCB8C9592DE9F` |
| `fig6_error_structure.png` | 925,135 | `3541F0DED71652FCCF8D6A10398F568C88503F3219BF2977D87B8A54E9DBAA1E` |

Earlier figure versions remain in git history. Fig. 3 and the software are unchanged; the
paper-only figure-generation scripts are kept with the paper artifact, not in this repo.
