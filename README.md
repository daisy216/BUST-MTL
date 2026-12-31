# BUST-MTL

Open-source research software for joint breast-ultrasound lesion segmentation and
benign/malignant classification, with a local browser interface and a reproducible
external-evaluation workflow.

This repository accompanies the SoftwareX original software publication:

> **BUST-MTL: An open-source multi-task software for breast ultrasound lesion
> segmentation, malignancy classification, and external validation**
> Qiang Wang (Tianjin Medical University). Author list to be completed. `[paper DOI]`

**Status:** v1.0.0. The software is for research, teaching and benchmarking only. It is
not a medical device and must not be used for clinical decision-making.

**Figures:** updated 2026-12-31 to the manuscript's current Fig. 1–6 (Fig. 2 skip
connections are E0→D0 … E5→D5). See [`figures/README.md`](figures/README.md) for
provenance, caveats and SHA-256 checksums.

## What is in this repository

| Path | Content |
|---|---|
| `desktop_bme/` | Local FastAPI + WebSocket application and browser interface (`server.py`, `index.html`, `start.bat`, `model/multitask_model.py`) |
| `eval/` | Research evaluation scripts: `eval_multitask.py` (BUSI), `eval_uclm.py` (BUS-UCLM), `eval_busiwu.py` (BUSI-WHU), `infer_seg_masks.py` (BUSI masks), and the model definition `multitask_model.py` |
| `docs/USER_MANUAL.md` | GUI operation, report symbols, thresholds and documented limitations |
| `docs/EVALUATION.md` | Data layout, checkpoint reassembly, commands, thresholds and output files |
| `docs/DATA_AND_RESULTS.md` | Dataset sources, protocol, reported external results and limitations |
| `results/` | Aggregate external-cohort JSONs, the per-image BUSI JSON and the training history |
| `figures/` | Camera-ready PNG figures used in the paper |
| `desktop_bme/model/` | Model definition; weights are release assets, not git objects |

Datasets and model weights are **not** committed. Download the four public datasets from
their original sources and follow their licenses.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Python 3.13 and PyTorch 2.11 were used for the reported results. No compilation is
required. The local copy bundles a Windows Python runtime; it is not committed to git.

## Start the local application

1. Download the 16 release parts `best_multitask.pth.part00` … `best_multitask.pth.part15`
   from the [v1.0.0 release](https://github.com/daisy216/BUST-MTL/releases/tag/v1.0.0)
   into one directory, then reassemble and verify them:

   ```bash
   python tools/join_release.py --parts-dir <download-dir> --out desktop_bme/model/best_multitask.pth
   ```

   The script concatenates the parts in order and checks the SHA-256 below. Copy the
   resulting file to `eval/logs_multitask/best_multitask.pth` as well if you want to run
   the batch evaluation.
2. Run:

   ```bat
   cd desktop_bme
   start.bat
   ```

3. Open <http://127.0.0.1:61253>. The GUI performs one forward pass at native
   resolution with fixed 0.50 thresholds. It is for interactive inspection; the
   aggregate results in the paper use six-view test-time augmentation and are **not**
   directly comparable to GUI values.

`start.bat` uses the bundled `python_runtime` if present, otherwise `python` on PATH.
Only one checkpoint is required: `best_multitask.pth` (403 MB, epoch 57).

## Checkpoint

| File | Size | Used by | Where |
|---|---:|---|---|
| `best_multitask.pth` | 403,423,907 bytes | GUI and all evaluation scripts | [v1.0.0 release](https://github.com/daisy216/BUST-MTL/releases/tag/v1.0.0), as 16 parts |

SHA-256: `13d621ab5de9f719dc62f10e61e9e4b5542e0f170d571627362f596095f57e75`

The checkpoint is split into 16 `.partNN` assets because the upload path from our network
throttles a single connection; the parts are a byte-for-byte split, not an archive.
`tools/join_release.py` concatenates them and verifies the SHA-256. There is **no** second
nnU-Net checkpoint: `eval/` builds the network directly from `best_multitask.pth` via
`MultiTaskUNet.from_multitask_checkpoint` (the same state dict as the reported runs).

Expected locations (defaults in the scripts):

```text
desktop_bme/model/best_multitask.pth
eval/logs_multitask/best_multitask.pth
```

## Evaluation

The scripts assume the original research layout rooted at the repository directory.
They use `Path(__file__).resolve().parent.parent` as the base, so keep `eval/` and the
dataset folders at the repository root; otherwise edit the path constants at the top of
each script.

| Script | Role | Invocation (from `eval/`) | Output |
|---|---|---|---|
| `eval_multitask.py` | BUSI external evaluation; per-image JSON | `python eval_multitask.py --ms 1 --tta 0 --segthr-val 0.50` | `eval/logs_multitask/busi_evaluation_ms_thr50.json` |
| `eval_uclm.py` | BUS-UCLM external evaluation; aggregate JSON | `python eval_uclm.py` | `eval/logs_multitask/busi_evaluation_uclm.json` |
| `eval_busiwu.py` | BUSI-WHU external evaluation; aggregate JSON | `python eval_busiwu.py` | `eval/logs_multitask/busi_evaluation_busiwu.json` |
| `infer_seg_masks.py` | BUSI predicted masks | `python infer_seg_masks.py --seg-thr 0.50` | `eval/logs_multitask/seg_masks/` |

The BUSBRA validation threshold scan is a function inside `eval_multitask.py`
(`find_seg_threshold_from_val`), not a separate script. Passing `--segthr-val 0.44`
reproduces the post-hoc sensitivity analysis; `--segthr-val 0.0` runs the scan using
BUSBRA. The main results use **0.50 for all three external cohorts**, classification
threshold 0.50, and six-view test-time augmentation (scales 0.85, 1.0, 1.15; original and
horizontally flipped). The GUI uses a single forward pass and is not interchangeable with
the six-view batch values. See `docs/EVALUATION.md` for the full protocol and output
schema.

## Data and reported results

- BUSI: 647 lesion images used (437 benign, 210 malignant; 133 normal images unused).
- BUS-BRA: 1,875 images; 1,501 training / 374 internal validation; 1,064 patients.
- BUS-UCLM: 264 lesion images used (174 benign, 90 malignant; 419 normal unused).
- BUSI-WHU: 927 images (560 benign, 367 malignant).
- External total: 1,838 lesion images.

Main aggregate results (six-view, segmentation threshold 0.50, classification threshold
0.50): sample-weighted mean Dice **0.771**, weighted mean AUC **0.809**; per-cohort Dice
0.704 / 0.711 / 0.834 and AUC 0.861 / 0.880 / 0.753. See `results/` and the paper.
The weighted mean is weighted by image count and is not a pooled AUC.

These are **not** clinical performance claims. The internal BUS-BRA split has known
patient-level and pretraining overlap; it is not reported as an independent
generalization estimate. The external cohorts were never used for training, model
selection, threshold selection or calibration. BUSI, BUS-UCLM and BUSI-WHU contain
duplicate or near-duplicate images; they were retained to preserve the released cohorts,
so external metrics may be slightly optimistic. BUSI-WHU's scanner is not documented and
its patient count differs between sources (774 vs 816); we use 816.

## License

- Code: MIT (`LICENSE`).
- Model weights: CC BY 4.0 (see the release page for the weight license statement).
- Datasets: original dataset licenses; not redistributed here.

The datasets remain subject to their original licenses and must be cited accordingly.
The BUST-MTL code and weights are released for non-clinical research use.

## Citation

If you use BUST-MTL, please cite the SoftwareX article once published and the archived
release:

```text
Wang Q. BUST-MTL: An open-source multi-task software for breast ultrasound lesion
segmentation, malignancy classification, and external validation. SoftwareX (under review).
https://github.com/daisy216/BUST-MTL
```

## Contact

Qiang Wang, Tianjin Medical University — wang_qiang@tmu.edu.cn
