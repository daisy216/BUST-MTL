# BUST-MTL evaluation notes (v1.0.0)

These notes describe the **research evaluation scripts** in `eval/` and the exact
protocol behind the paper's external results. The GUI is separate: it uses one forward
pass and must not be compared with the six-view batch values.

## 1. Repository layout expected by the scripts

The scripts use `Path(__file__).resolve().parent.parent` as `_BASE_DIR`. With `eval/`
at the repository root, the expected layout is:

```text
BUST-MTL/
  desktop_bme/
  eval/
    eval_multitask.py
    eval_uclm.py
    eval_busiwu.py
    infer_seg_masks.py
    multitask_model.py
    logs_multitask/
      best_multitask.pth            # release asset, 403,423,907 bytes
  Dataset_BUSI_with_GT/
    benign/  malignant/  normal/    # BUSI (647 lesion images used)
  BUSBRA/
    Images/  GT/  bus_data.csv      # BUS-BRA (only for the threshold scan)
  BUS-UCLM Breast ultrasound lesion segmentation dataset/
    BUS-UCLM/
      INFO.csv  images/  masks/     # BUS-UCLM (264 lesion images used)
  BUSI-WHU/
    img/  gt/  Patient_infos_BUSI-WHU.xlsx
  results/
```

If the layout differs, edit the path constants at the top of each script (`_BASE_DIR`,
`BUSI_DIR`, `UCLM_DIR`, `BUSIWU_DIR`, `MODEL_PATH`).

Datasets are **not** redistributed. Obtain them from the original sources:

- BUSI: <https://doi.org/10.1016/j.dib.2019.104863>
- BUS-BRA: <https://doi.org/10.1002/mp.16812>
- BUS-UCLM: <https://doi.org/10.17632/7fvgj4jsp7.3>
- BUSI-WHU: <https://doi.org/10.17632/k6cpmwybk3.3>

## 2. Checkpoints

| File | Role |
|---|---|
| `eval/logs_multitask/best_multitask.pth` | Epoch-57 multi-task model (403,423,907 bytes). Required by all scripts. |

Only one checkpoint is used. The v1.0.0 release stores it as 16 `.partNN` files; reassemble
with `python tools/join_release.py --parts-dir <dir> --out eval/logs_multitask/best_multitask.pth`
(SHA-256 `13d621ab5de9f719dc62f10e61e9e4b5542e0f170d571627362f596095f57e75`). The eval
scripts load the multi-task state dict directly with
`MultiTaskUNet.from_multitask_checkpoint`; no nnU-Net initialization checkpoint is needed.
The GUI uses the same file.

The multi-task model is a shared PlainConvUNet encoder (7 stages, 32/64/128/256/512/512/512
channels; 14.16 M parameters), a six-stage segmentation decoder (19.31 M), and a
classification head (GAP → FC(256) → ReLU → dropout 0.3 → FC(2); 0.132 M). Total:
33.60 M parameters.

## 3. Commands

Run from `eval/` with the repository root as the base path.

```bash
# BUSI: per-image JSON; main result uses six-view MS-TTA and seg. threshold 0.50
python eval_multitask.py --ms 1 --tta 0 --segthr-val 0.50

# BUS-UCLM: aggregate JSON; MS-TTA, seg. threshold 0.50, cls. threshold 0.50
python eval_uclm.py

# BUSI-WHU: aggregate JSON; MS-TTA, seg. threshold 0.50, cls. threshold 0.50
python eval_busiwu.py

# BUSI masks for qualitative/error analysis (seg. threshold 0.50)
python infer_seg_masks.py --seg-thr 0.50
```

Notes:

- With `--ms 1`, `eval_multitask.py` calls the six-view path (three scales × original and
  horizontal flip). The `--tta` flag controls only the single-scale path; the recorded
  run used `--ms 1 --tta 0`, which is still six views. This is why `config.tta: false` in
  the BUSI JSON does not mean TTA was absent.
- `--segthr-val 0.50` fixes the segmentation threshold. `--segthr-val 0.44` reproduces the
  post-hoc BUSI sensitivity analysis. `--segthr-val 0.0` runs
  `find_seg_threshold_from_val` inside `eval_multitask.py` (BUSBRA, single-scale, no TTA)
  and returns 0.44; there is no separate `find_seg_threshold_from_val.py` file.
- `--segthr 1` (test-set scan) and `--scan-threshold 1` are analysis-only and were **not**
  used for the reported main results.
- `eval_uclm.py` and `eval_busiwu.py` hard-code MS-TTA, segmentation threshold 0.50 and
  classification threshold 0.50. They collect only benign/malignant images (UCLM normal
  images are skipped).
- `infer_seg_masks.py` defaults to MS-TTA and threshold 0.44. Use `--seg-thr 0.50` for
  the main configuration; `--no-ms --no-tta` gives the single-pass variant.

## 4. Thresholds

| Task | Main results | Sensitivity / GUI |
|---|---|---|
| Segmentation | 0.50 for BUSI, BUS-UCLM and BUSI-WHU | 0.44 post-hoc on BUSI (Table 3); GUI 0.50 |
| Classification | 0.50 | GUI 0.50 |

At 0.44 the BUSI Dice is 0.7039 vs 0.7036 at 0.50; high-Dice FN is 43/82 (52.4%) vs
41/82 (50.0%); low-Dice correct is 83/135 (61.5%) vs 80/131 (61.1%); classification/AUC
is unchanged because the classification head does not use the mask. The main table uses
0.50 for all three cohorts. The GUI also uses 0.50 but performs one forward pass.

## 5. Output files and schema

`eval_multitask.py` writes `eval/logs_multitask/busi_evaluation_ms_thr50.json` by default
when invoked as above. Important fields:

- `classification`: threshold 0.50; `auc`, `accuracy`, `sensitivity`, `specificity`,
  `precision`, `f1`, `confusion_matrix` with rows `[TN, FP, FN, TP]` and
  `classes = ["benign", "malignant"]`, plus `per_sample` records
  (`image`, `label`, `prob`, `pred`, `dice`, `iou`, `correct`, ...).
- `segmentation`: `dice_mean`, `dice_median`, `iou_mean`, `dice_lt_05`, etc.; `per_sample`
  records carry `dice` and thresholded Dice.
- `config`: `threshold`, `seg_threshold`, `multiscale`, `tta`, `preprocess`, `morphology`.
  The BUSI run recorded `multiscale: true`, `tta: false`, `preprocess: false`; because
  `--ms 1` uses the six-view path, `tta: false` here only means the single-scale TTA flag
  was off. Treat `config.tta` as incomplete metadata, not as proof that no flip was used.

`eval_uclm.py` writes `eval/logs_multitask/busi_evaluation_uclm.json`; `eval_busiwu.py`
writes `eval/logs_multitask/busi_evaluation_busiwu.json`. These are aggregate JSONs only:
they contain `classification` and `segmentation` summaries but **no per-image records**.
Per-image records for those two cohorts were not released; the paper's figures therefore
use aggregate metrics and per-image BUSI only.

`infer_seg_masks.py` writes binary PNG masks under
`eval/logs_multitask/seg_masks/{benign,malignant}/`.

## 6. Metrics and reporting

- Segmentation Dice: Dice similarity coefficient between the predicted and reference
  masks after binarisation at the segmentation threshold (main: 0.50).
- AUC: area under the ROC curve computed from `p(malignant)` at the image level; AUC is
  threshold-independent.
- Accuracy, sensitivity, specificity, PPV and F1: computed at classification threshold
  0.50.
- 95% CIs in the paper: 2,000 bootstrap resamples within each cohort for Dice and AUC;
  Wilson intervals for proportions. They are within-dataset intervals, not a pooled
  external confidence interval.
- The "weighted mean" is weighted by number of images; it is **not** a pooled AUC. The
  unweighted mean treats the three cohorts equally. Per-cohort reporting is preferred.
- The internal BUS-BRA split (1,501/374) is image-level and has patient-level and
  pretraining overlap; it is **not** reported as an independent generalization estimate.

## 7. Reproducibility notes and known gaps

- The scripts are the as-run research code; they assume the original directory names and
  use hard-coded path constants. They are not a general-purpose inference service.
- A single released checkpoint (`best_multitask.pth`) is required by both the GUI and the
  scripts (see §2); the release stores it as 16 parts that are joined and SHA-256-verified
  with `tools/join_release.py`.
- UCLM and BUSI-WHU per-image records are not included; only aggregate JSONs.
- The released results are the ones in `results/`:
  `busi_evaluation_ms_thr50.json` (main 0.50), `busi_evaluation_ms_thr44_sensitivity.json`
  (post-hoc 0.44, Table 3), `busi_evaluation_uclm.json`,
  `busi_evaluation_busiwu.json`, `training_history.json`.
- External images were never used for training, model selection, threshold selection or
  calibration. BUSI, BUS-UCLM and BUSI-WHU contain duplicate or near-duplicate images and
  were retained to preserve the released cohorts; see the paper's Limitations.
- BUSI-WHU's scanner is not documented; patient counts differ between sources (774 vs
  816); 816 is used.

## 8. Environment

Python 3.13, PyTorch 2.11, FastAPI, Uvicorn, WebSockets, NumPy, OpenCV, Pillow,
scikit-learn, pandas, openpyxl, dynamic-network-architectures 0.4.3. Windows 10/11
(64-bit) was used; CPU timings are approximate and not a benchmark. No compilation is
required.

Contact: Qiang Wang, Tianjin Medical University — wang_qiang@tmu.edu.cn.
