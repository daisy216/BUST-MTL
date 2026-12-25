# BUST-MTL user manual (v1.0.0)

BUST-MTL is a local, browser-based research tool for joint breast-ultrasound lesion
segmentation and benign/malignant classification. It runs offline after installation and
does not upload images. It is **not** a medical device and must not be used for clinical
diagnosis.

## 1. Requirements and start-up

- Windows 10/11 (64-bit), Python 3.13, PyTorch 2.11; CPU or CUDA GPU.
- Install Python dependencies from the repository root: `pip install -r requirements.txt`.
- Download `best_multitask.pth` from the v1.0.0 GitHub release and place it at
  `desktop_bme/model/best_multitask.pth`.
- From `desktop_bme/`, run `start.bat` (or `start_debug.bat` for a console with logs).
  The launcher uses the bundled `python_runtime` when present, otherwise `python`.
- Open <http://127.0.0.1:61253>. The status indicator should read “分析服务就绪”
  (analysis service ready). The default port is 61253; see `start.bat` to change it.

The GUI does not need the nnU-Net initialization checkpoint; that file is only for the
research evaluation scripts in `eval/`.

## 2. Importing images

Use **文件** (file), **文件夹** (folder) or drag-and-drop to import PNG/JPG/JPEG/BMP
images. A reference mask is paired automatically when a file with the same stem plus
`_mask` is imported, or when a mask is supplied through **加载标注**. An image and its
mask form one item in the image list.

When a reference mask is present, the report also shows image-level Dice, IoU,
sensitivity and specificity against that reference. These are **pixel-level** values for
the displayed image and are not the classification metrics in the paper. Without a
reference mask, only the predicted class, probability, morphology and segmentation
display are available.

## 3. Viewing and navigation

- **预测** (prediction): predicted lesion contour over the image.
- **GT**: reference contour, when available.
- **热力图** (heatmap): segmentation-probability map, not a Grad-CAM or attention map.
- **原图** (original image): unmodified input.
- **开始分析 / 重新分析** runs inference; **删除当前** removes the current item.
- Arrow keys, Enter and 1/2/3 switch images/views; the on-screen controls provide the
  same functions.

## 4. Report panel

The report contains:

- **Classification result**: benign/malignant tendency and the malignancy probability
  `p(malignant)`. The class is “malignant” when `p(malignant) >= 0.50`.
- **Model confidence**: the maximum of the two class probabilities. It is an
  **uncalibrated** maximum class probability, not a validated clinical confidence.
- **BI-RADS reference grade**: a research-grade heuristic mapping of `p(malignant)`:
  `< 0.05` → 2; `0.05–0.20` → 3; `0.20–0.50` → 4A; `0.50–0.80` → 4B; `>= 0.80` → 4C.
  It is **not** a clinical BI-RADS assessment and has a known boundary ambiguity at
  exactly 0.50 (the class is benign while the heuristic returns 4B). Use it only as a
  display aid.
- **Morphology**: area, perimeter, equivalent diameter, aspect ratio and circularity.
  These assume a nominal pixel spacing of **0.008 cm/pixel** and are display-only; no
  calibration is provided.
- **Reference-mask evaluation**: Dice, IoU, sensitivity and specificity for the current
  image, when a reference mask is available.

The **segmentation threshold** and **classification threshold** are both 0.50 in the GUI.
The GUI uses a **single forward pass** at native resolution after per-image z-score
normalisation and padding to a multiple of 64. By contrast, the external results in the
paper use six-view test-time augmentation (scales 0.85, 1.0, 1.15; original and
horizontal flip). Per-image GUI values therefore are not directly comparable with the
batch results in the paper.

## 5. Inputs, outputs and scope

- Accepted: single-channel grayscale/raster images in the formats above, and optional
  single-lesion binary masks. Multi-frame DICOM series and PACS integration are not
  supported.
- The software predicts one foreground lesion region per image. Multiple lesions are
  evaluated as one foreground; morphology uses the largest contour.
- There is no training or fine-tuning interface, no patient-level data management, no
  multi-lesion instance separation, and no calibrated malignancy risk.
- Images and results stay on the local machine. The interface does not export batch JSON;
  the batch JSON files are produced by the scripts in `eval/`.

## 6. Troubleshooting

- **Port already in use**: close the previous server or change the port in `start.bat`.
- **Model missing**: confirm `desktop_bme/model/best_multitask.pth` exists and is the
  release asset (not an LFS pointer or a partial download).
- **First analysis slow**: the first request loads the model; later requests are faster.
- **No images listed from the folder button**: the packaged GUI expects images in the
  configured dataset folder; use file import or drag-and-drop if the dataset is absent.

## 7. Data and citation

The public datasets (BUSI, BUS-BRA, BUS-UCLM, BUSI-WHU) are not redistributed with the
software. Cite the dataset papers and the BUST-MTL article. See `README.md` and the
paper for the evaluation protocol, results and limitations.

## 8. Research-use limitations

The software is for research, teaching and benchmarking. The external results are not
clinical performance claims. The BUS-BRA internal split has patient-level and
pretraining overlap and is not an independent generalization estimate. The external
cohorts were never used for training, model selection, threshold selection or
calibration. The software does not provide a calibrated risk and does not replace a
radiologist.

Contact: Qiang Wang, Tianjin Medical University — wang_qiang@tmu.edu.cn.
