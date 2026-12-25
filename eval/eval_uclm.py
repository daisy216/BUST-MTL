"""
BUS-UCLM 测试集评估
===================
用法: python eval_uclm.py
"""

import json
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, precision_score, f1_score, confusion_matrix

from multitask_model import MultiTaskUNet

# ── 路径 ──
_BASE_DIR = Path(__file__).resolve().parent.parent
UCLM_DIR = _BASE_DIR / "BUS-UCLM Breast ultrasound lesion segmentation dataset" / "BUS-UCLM"
MODEL_PATH = Path(__file__).resolve().parent / "logs_multitask" / "best_multitask.pth"
NNUNET_CKPT = str(
    _BASE_DIR / "nnUNet_data" / "nnUNet_results"
    / "Dataset004_BUS-BRA_INV"
    / "nnUNetTrainer_patience15__nnUNetPlans__2d"
    / "fold_1" / "checkpoint_best.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLS_THRESHOLD = 0.50
MULTISCALE_FACTORS = [0.85, 1.0, 1.15]

ARCH_KWARGS = {
    "input_channels": 1, "num_classes": 2, "n_stages": 7,
    "features_per_stage": [32, 64, 128, 256, 512, 512, 512],
    "kernel_sizes": [[3, 3]] * 7,
    "strides": [[1, 1], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
    "n_conv_per_stage": [2, 2, 2, 2, 2, 2, 2],
    "n_conv_per_stage_decoder": [2, 2, 2, 2, 2, 2],
    "conv_bias": True,
    "norm_op_kwargs": {"eps": 1e-5, "affine": True},
    "nonlin_kwargs": {"inplace": True},
}


def zscore_norm(img):
    return (img - img.mean()) / max(img.std(), 1e-8)


def dice_score(pred, gt, smooth=1e-5):
    pred, gt = pred.astype(bool), gt.astype(bool)
    intersection = (pred & gt).sum()
    union = pred.sum() + gt.sum()
    if union == 0:
        return 1.0
    return float((2.0 * intersection + smooth) / (union + smooth))


@torch.no_grad()
def predict_one(model, img):
    h, w = img.shape
    x = torch.from_numpy(zscore_norm(img.astype(np.float32))).unsqueeze(0).unsqueeze(0).to(DEVICE)
    divisor = 64
    pad_h = (divisor - h % divisor) % divisor
    pad_w = (divisor - w % divisor) % divisor
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    seg_out, cls_out = model(x)
    if pad_h > 0 or pad_w > 0:
        seg_out = seg_out[:, :, :h, :w]
    seg_prob = torch.softmax(seg_out, dim=1)[0, 1].cpu().numpy()
    cls_prob = torch.softmax(cls_out, dim=1)[0, 1].item()
    return seg_prob, cls_prob


def _apply_tta(model, x, pad, orig_size):
    h_orig, w_orig = orig_size
    seg_sum = torch.zeros((x.shape[2], x.shape[3]), device=DEVICE)
    cls_sum = 0.0
    for hf in [False, True]:
        x_aug = torch.flip(x, dims=[3]) if hf else x.clone()
        seg_out, cls_out = model(x_aug)
        if hf:
            seg_out = torch.flip(seg_out, dims=[3])
        seg_sum += torch.softmax(seg_out, dim=1)[0, 1]
        cls_sum += torch.softmax(cls_out, dim=1)[0, 1].item()
    seg_avg = seg_sum / 2
    cls_avg = cls_sum / 2
    if pad[0] > 0 or pad[1] > 0:
        seg_avg = seg_avg[:h_orig, :w_orig]
    return seg_avg, cls_avg


@torch.no_grad()
def predict_ms(model, img, scales=None):
    if scales is None:
        scales = MULTISCALE_FACTORS
    h_orig, w_orig = img.shape
    seg_acc = np.zeros((h_orig, w_orig), dtype=np.float32)
    cls_acc = 0.0
    for scale in scales:
        if scale == 1.0:
            im = img
        else:
            nh, nw = max(1, int(h_orig * scale)), max(1, int(w_orig * scale))
            im = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(zscore_norm(im.astype(np.float32))).unsqueeze(0).unsqueeze(0).to(DEVICE)
        h_s, w_s = im.shape
        divisor = 64
        pad_h = (divisor - h_s % divisor) % divisor
        pad_w = (divisor - w_s % divisor) % divisor
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        sp, cp = _apply_tta(model, x, (pad_h, pad_w), (h_s, w_s))
        if scale != 1.0:
            sp = cv2.resize(sp.cpu().numpy(), (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
        else:
            sp = sp.cpu().numpy()
        seg_acc += sp
        cls_acc += cp
    n = len(scales)
    return seg_acc / n, cls_acc / n


def main():
    print("=" * 60)
    print("BUS-UCLM Evaluation (MS + TTA)")
    print("=" * 60)

    # ── 加载模型 ──
    print(f"\nLoading model: {MODEL_PATH}")
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    ckpt_dict = ckpt["model_state_dict"]
    is_v1 = "class_head.8.weight" not in ckpt_dict

    model = MultiTaskUNet.from_nnunet_checkpoint(NNUNET_CKPT, ARCH_KWARGS, num_classes_cls=2, device=str(DEVICE))
    if is_v1:
        import torch.nn as nn
        model.class_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(1),
            nn.Linear(512, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, 2),
        ).to(DEVICE)

    model_dict = model.state_dict()
    for k, v in ckpt_dict.items():
        if k in model_dict and model_dict[k].shape == v.shape:
            model_dict[k] = v
    model.load_state_dict(model_dict, strict=True)

    # SE 兼容
    if not any('se_blocks' in k for k in ckpt_dict):
        model.use_se = False

    model.to(DEVICE)
    model.eval()
    print(f"  Epoch {ckpt['epoch']}, val_dice={ckpt['val_dice']:.4f}, val_acc={ckpt['val_acc']:.4f}")

    # ── 收集样本 ──
    print("\nCollecting BUS-UCLM samples (benign + malignant only)...")
    import pandas as pd
    df = pd.read_csv(str(UCLM_DIR / "INFO.csv"), sep=';')
    samples = []
    for _, row in df.iterrows():
        label = str(row['Label']).strip()
        if label not in ('Benign', 'Malignant'):
            continue
        img_path = UCLM_DIR / "images" / row['Image']
        mask_path = UCLM_DIR / "masks" / row['Image']
        if img_path.exists() and mask_path.exists():
            samples.append({
                'img': str(img_path), 'mask': str(mask_path),
                'label': 1 if label == 'Malignant' else 0,
                'class': label,
            })

    n_ben = sum(1 for s in samples if s['label'] == 0)
    n_mal = sum(1 for s in samples if s['label'] == 1)
    print(f"  Total: {len(samples)} (benign={n_ben}, malignant={n_mal})")

    # ── 推理 ──
    print(f"\nRunning MS+TTA inference on {len(samples)} samples...")
    results = []
    for i, s in enumerate(samples):
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(samples)}")

        img = cv2.imread(s['img'], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # BUS-UCLM mask: RGB 彩色编码 → 绿色(Malignant) + 红色(Benign) → 合并为二值
        mask_rgb = cv2.imread(s['mask'])
        if mask_rgb is None:
            continue
        mask_r = mask_rgb[:, :, 2]  # R 通道: 良性 (红色标注)
        mask_g = mask_rgb[:, :, 1]  # G 通道: 恶性 (绿色标注)
        gt_mask_full = ((mask_r > 127) | (mask_g > 127)).astype(np.uint8)

        # 图像和掩码尺寸可能不一致 → 统一到图像尺寸
        if gt_mask_full.shape != img.shape:
            gt_mask = cv2.resize(gt_mask_full, (img.shape[1], img.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
        else:
            gt_mask = gt_mask_full

        seg_prob, cls_prob = predict_ms(model, img)
        seg_mask = (seg_prob > 0.5).astype(np.uint8)
        cls_pred = int(cls_prob > CLS_THRESHOLD)

        dsc = dice_score(seg_mask, gt_mask)
        results.append({
            'img': Path(s['img']).name, 'class': s['class'],
            'label': s['label'], 'dice': dsc,
            'cls_prob': cls_prob, 'cls_pred': cls_pred,
        })

    print(f"  Done. {len(results)} evaluated.")

    # ── 汇总 ──
    dice_all = [r['dice'] for r in results]
    dice_ben = [r['dice'] for r in results if r['label'] == 0]
    dice_mal = [r['dice'] for r in results if r['label'] == 1]
    labels = [r['label'] for r in results]
    probs = [r['cls_prob'] for r in results]
    preds = (np.array(probs) >= CLS_THRESHOLD).astype(int)

    auc = roc_auc_score(labels, probs)
    acc = accuracy_score(labels, preds)
    sens = recall_score(labels, preds)
    spec = recall_score(labels, preds, pos_label=0)
    prec = precision_score(labels, preds)
    f1 = f1_score(labels, preds)
    cm = confusion_matrix(labels, preds)

    print(f"\n{'='*60}")
    print("BUS-UCLM SEGMENTATION RESULTS")
    print(f"{'='*60}")
    print(f"  Average Dice:        {np.mean(dice_all):.4f} ± {np.std(dice_all):.4f}")
    print(f"  Benign Dice:          {np.mean(dice_ben):.4f} ± {np.std(dice_ben):.4f}")
    print(f"  Malignant Dice:       {np.mean(dice_mal):.4f} ± {np.std(dice_mal):.4f}")
    print(f"  Dice < 0.5:           {sum(1 for d in dice_all if d < 0.5)} / {len(dice_all)}")
    print(f"  Dice == 0:            {sum(1 for d in dice_all if d == 0)} / {len(dice_all)}")

    print(f"\n{'='*60}")
    print(f"BUS-UCLM CLASSIFICATION (thr={CLS_THRESHOLD:.2f})")
    print(f"{'='*60}")
    print(f"  AUC:                  {auc:.4f}")
    print(f"  Accuracy:             {acc:.4f}")
    print(f"  Sensitivity (恶性):    {sens:.4f}")
    print(f"  Specificity (良性):    {spec:.4f}")
    print(f"  Precision:            {prec:.4f}")
    print(f"  F1:                   {f1:.4f}")
    print(f"  Confusion: TN={cm[0][0]} FP={cm[0][1]} FN={cm[1][0]} TP={cm[1][1]}")

    # ── 保存 ──
    out = {
        "dataset": "BUS-UCLM",
        "n_samples": len(results),
        "benign": n_ben, "malignant": n_mal,
        "segmentation": {
            "dice_mean": float(np.mean(dice_all)),
            "dice_std": float(np.std(dice_all)),
            "dice_benign": float(np.mean(dice_ben)),
            "dice_malig": float(np.mean(dice_mal)),
            "dice_below_05": sum(1 for d in dice_all if d < 0.5),
        },
        "classification": {
            "auc": float(auc), "accuracy": float(acc),
            "sensitivity": float(sens), "specificity": float(spec),
            "precision": float(prec), "f1": float(f1),
            "tn": int(cm[0][0]), "fp": int(cm[0][1]),
            "fn": int(cm[1][0]), "tp": int(cm[1][1]),
        },
    }
    out_path = Path(__file__).resolve().parent / "logs_multitask" / "busi_evaluation_uclm.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
