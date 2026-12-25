"""
多任务模型评估脚本 — BUSI 测试集
"""

import json
import argparse
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    roc_auc_score, accuracy_score, recall_score,
    precision_score, f1_score, confusion_matrix,
)

from multitask_model import MultiTaskUNet

def zscore_norm(img: np.ndarray) -> np.ndarray:
    """nnUNet 原版 ZScore 归一化：每张图减均值除标准差"""
    return (img - img.mean()) / max(img.std(), 1e-8)


# ============================================================
# 配置
# ============================================================

# 自动适配 Windows/Linux，基于脚本所在目录推导数据路径
_BASE_DIR = Path(__file__).resolve().parent.parent   # D:\breast 或 /root/autodl-tmp/breast
BUSI_DIR = _BASE_DIR / "Dataset_BUSI_with_GT"

# ── v3: 默认评估 v2 (best_multitask.pth) ──
MODEL_DIR = Path(__file__).resolve().parent / "logs_multitask"
MODEL_PATH = MODEL_DIR / "best_multitask.pth"

NNUNET_CKPT = str(
    _BASE_DIR / "nnUNet_data" / "nnUNet_results"
    / "Dataset004_BUS-BRA_INV"
    / "nnUNetTrainer_patience15__nnUNetPlans__2d"
    / "fold_1" / "checkpoint_best.pth"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "logs_multitask"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# BUSBRA 验证集 — 用于确定最优分割阈值
BUSBRA_DIR = _BASE_DIR / "BUSBRA"
BUSBRA_CSV = BUSBRA_DIR / "5-fold-cv.csv"
BUSBRA_IMAGES = BUSBRA_DIR / "Images"
BUSBRA_MASKS = BUSBRA_DIR / "Masks"
VAL_SPLIT = 0.2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 分类阈值
CLS_THRESHOLD = 0.50

# TTA 变换
TTA_TRANSFORMS = [
    (False, 1.0),    # 原始
    (True,  1.0),    # 水平翻转
]

# 多尺度推理 — 默认开启
MULTISCALE_FACTORS = [0.85, 1.0, 1.15]
USE_MULTISCALE = True

# 形态学后处理
MORPH_MIN_AREA = 30
MORPH_FILL_HOLES = True

# BUSI 预处理（crop+scale，参数来自 BUSBRA 训练集统计）
PREPROCESS_TARGET_H = 383                       # BUSBRA 训练集中值高度
PREPROCESS_TARGET_W = 286                       # BUSBRA 训练集中值宽度
PREPROCESS_CROP_MARGIN = 3                      # crop 黑边时的 margin

ARCH_KWARGS = {
    "input_channels": 1,
    "num_classes": 2,
    "n_stages": 7,
    "features_per_stage": [32, 64, 128, 256, 512, 512, 512],
    "kernel_sizes": [[3, 3]] * 7,
    "strides": [[1, 1], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
    "n_conv_per_stage": [2, 2, 2, 2, 2, 2, 2],
    "n_conv_per_stage_decoder": [2, 2, 2, 2, 2, 2],
    "conv_bias": True,
    "norm_op_kwargs": {"eps": 1e-5, "affine": True},
    "nonlin_kwargs": {"inplace": True},
}

# ============================================================
# 加载模型
# ============================================================

def load_multitask_model(model_path: str = None) -> MultiTaskUNet:
    """加载训练好的多任务模型，自动适配 v1/v2 class_head 结构"""
    path = Path(model_path) if model_path else MODEL_PATH
    print(f"Loading model from: {path}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    ckpt_dict = ckpt["model_state_dict"]

    # 检测 class_head 版本: v1 无 class_head.8.* 键 (FC: 512→256→2)
    is_v1 = "class_head.8.weight" not in ckpt_dict

    # 先构造 nnUNet 原始模型，再包装（默认创建 v2 class_head）
    model = MultiTaskUNet.from_nnunet_checkpoint(
        NNUNET_CKPT, ARCH_KWARGS, num_classes_cls=2, device=str(DEVICE),
    )

    # 如果是 v1 checkpoint，替换 class_head 为 v1 结构
    if is_v1:
        import torch.nn as nn
        model.class_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        ).to(DEVICE)

    # 加载多任务训练权重
    model_dict = model.state_dict()
    loaded, skipped = 0, 0
    for k, v in ckpt_dict.items():
        if k in model_dict and model_dict[k].shape == v.shape:
            model_dict[k] = v
            loaded += 1
        else:
            skipped += 1
    model.load_state_dict(model_dict, strict=True)
    if skipped > 0:
        print(f"  [NOTE] {skipped} keys skipped. Loaded {loaded} keys.")
    elif is_v1:
        print(f"  V1 class_head detected -> replaced with v1 structure. Loaded {loaded} keys.")
    model.to(DEVICE)
    model.eval()

    print(f"  Loaded epoch {ckpt['epoch']}, "
          f"val_loss={ckpt['val_loss']:.4f}, "
          f"val_dice={ckpt['val_dice']:.4f}, "
          f"val_acc={ckpt['val_acc']:.4f}")
    return model


# ============================================================
# 基础推理函数（均返回统一格式 dict）
# ============================================================

@torch.no_grad()
def predict_one(model: MultiTaskUNet, img: np.ndarray) -> dict:
    """
    单张图像推理（无 TTA）。

    Returns:
        {"seg_prob": (H,W) float32, "seg_mask": (H,W) uint8,
         "cls_prob": float, "cls_pred": int}
    """
    h, w = img.shape

    x = torch.from_numpy(zscore_norm(img.astype(np.float32))).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # 填充到 64 的整数倍
    divisor = 64
    pad_h = (divisor - h % divisor) % divisor
    pad_w = (divisor - w % divisor) % divisor
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    seg_out, cls_out = model(x)

    if pad_h > 0 or pad_w > 0:
        seg_out = seg_out[:, :, :h, :w]

    seg_prob = torch.softmax(seg_out, dim=1)[0, 1].cpu().numpy()
    seg_mask = (seg_prob > 0.5).astype(np.uint8)
    cls_prob = torch.softmax(cls_out, dim=1)[0, 1].item()
    cls_pred = int(cls_prob > CLS_THRESHOLD)

    return {
        "seg_prob": seg_prob,
        "seg_mask": seg_mask,
        "cls_prob": cls_prob,
        "cls_pred": cls_pred,
    }


def _apply_tta(model: MultiTaskUNet, x: torch.Tensor, pad: tuple,
               orig_size: tuple) -> tuple:
    """TTA 推理：水平翻转取平均。"""
    h_orig, w_orig = orig_size

    seg_prob_sum = torch.zeros((x.shape[2], x.shape[3]), device=DEVICE)
    cls_prob_sum = 0.0

    for hf, _ in TTA_TRANSFORMS:
        x_aug = x.clone()
        if hf:
            x_aug = torch.flip(x_aug, dims=[3])

        seg_out, cls_out = model(x_aug)

        if hf:
            seg_out = torch.flip(seg_out, dims=[3])

        seg_prob_sum += torch.softmax(seg_out, dim=1)[0, 1]
        cls_prob_sum += torch.softmax(cls_out, dim=1)[0, 1].item()

    n = len(TTA_TRANSFORMS)
    seg_prob_avg = seg_prob_sum / n
    cls_prob_avg = cls_prob_sum / n

    if pad[0] > 0 or pad[1] > 0:
        seg_prob_avg = seg_prob_avg[:h_orig, :w_orig]

    return seg_prob_avg, cls_prob_avg


@torch.no_grad()
def predict_one_tta(model: MultiTaskUNet, img: np.ndarray) -> dict:
    """
    TTA 推理：水平翻转 ×2 取平均。

    Returns: 同 predict_one 格式
    """
    h_orig, w_orig = img.shape

    x = torch.from_numpy(zscore_norm(img.astype(np.float32))).unsqueeze(0).unsqueeze(0).to(DEVICE)

    divisor = 64
    pad_h = (divisor - h_orig % divisor) % divisor
    pad_w = (divisor - w_orig % divisor) % divisor
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    seg_prob_avg, cls_prob_avg = _apply_tta(
        model, x, pad=(pad_h, pad_w), orig_size=(h_orig, w_orig),
    )

    seg_prob = seg_prob_avg.cpu().numpy()
    seg_mask = (seg_prob > 0.5).astype(np.uint8)
    cls_pred = int(cls_prob_avg > CLS_THRESHOLD)

    return {
        "seg_prob": seg_prob,
        "seg_mask": seg_mask,
        "cls_prob": cls_prob_avg,
        "cls_pred": cls_pred,
    }


@torch.no_grad()
def predict_one_multiscale_tta(model: MultiTaskUNet, img: np.ndarray,
                               scales: list = None) -> dict:
    """
    多尺度 TTA 推理：在多个缩放尺度上分别做 TTA，跨尺度平均。

    Returns: 同 predict_one 格式
    """
    if scales is None:
        scales = MULTISCALE_FACTORS

    h_orig, w_orig = img.shape
    seg_prob_accum = np.zeros((h_orig, w_orig), dtype=np.float32)
    cls_prob_accum = 0.0

    for scale in scales:
        if scale == 1.0:
            img_scaled = img
        else:
            new_h = max(1, int(h_orig * scale))
            new_w = max(1, int(w_orig * scale))
            img_scaled = cv2.resize(img, (new_w, new_h),
                                   interpolation=cv2.INTER_LINEAR)

        x = torch.from_numpy(zscore_norm(img_scaled.astype(np.float32)))
        x = x.unsqueeze(0).unsqueeze(0).to(DEVICE)

        divisor = 64
        h_s, w_s = img_scaled.shape
        pad_h = (divisor - h_s % divisor) % divisor
        pad_w = (divisor - w_s % divisor) % divisor
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        seg_prob_tta, cls_prob_tta = _apply_tta(
            model, x, pad=(pad_h, pad_w), orig_size=(h_s, w_s),
        )

        if scale != 1.0:
            seg_prob_tta = cv2.resize(
                seg_prob_tta.cpu().numpy(), (w_orig, h_orig),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            seg_prob_tta = seg_prob_tta.cpu().numpy()

        seg_prob_accum += seg_prob_tta
        cls_prob_accum += cls_prob_tta

    n_scales = len(scales)
    seg_prob = seg_prob_accum / n_scales
    cls_prob = cls_prob_accum / n_scales
    seg_mask = (seg_prob > 0.5).astype(np.uint8)
    cls_pred = int(cls_prob > CLS_THRESHOLD)

    return {
        "seg_prob": seg_prob,
        "seg_mask": seg_mask,
        "cls_prob": cls_prob,
        "cls_pred": cls_pred,
    }


# ============================================================
# 预处理包装: crop→scale→推理→restore
# ============================================================

def crop_to_nonzero(img: np.ndarray, margin: int = 3):
    """去除超声图像的黑边区域"""
    mask = img > 0
    if not mask.any():
        return img, (0, img.shape[0], 0, img.shape[1], img.shape[0], img.shape[1])
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    ri, ci = np.where(rows)[0], np.where(cols)[0]
    top = max(0, ri[0] - margin)
    bottom = min(img.shape[0], ri[-1] + margin + 1)
    left = max(0, ci[0] - margin)
    right = min(img.shape[1], ci[-1] + margin + 1)
    return img[top:bottom, left:right], (top, bottom, left, right, img.shape[0], img.shape[1])


def scale_to_target(img: np.ndarray, target_h: int, target_w: int):
    """等比缩放到目标尺寸（不放大），居中填充"""
    h, w = img.shape
    scale = min(1.0, min(target_h / h, target_w / w))
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = np.zeros((target_h, target_w), dtype=np.uint8)
    yo, xo = (target_h - nh) // 2, (target_w - nw) // 2
    padded[yo:yo + nh, xo:xo + nw] = resized
    return padded, (h, w, yo, nh, xo, nw)


def restore_seg_prob(seg_prob: np.ndarray, crop_info: tuple, scale_info: tuple,
                     orig_h: int, orig_w: int) -> np.ndarray:
    """将缩放后的分割概率图还原到 BUSI 原始坐标"""
    top, bottom, left, right, oh, ow = crop_info
    _, _, yo, nh, xo, nw = scale_info

    extracted = seg_prob[yo:yo + nh, xo:xo + nw]
    ch = bottom - top
    cw = right - left
    restored_crop = cv2.resize(extracted, (cw, ch), interpolation=cv2.INTER_LINEAR)
    full = np.zeros((orig_h, orig_w), dtype=np.float32)
    end_h = min(top + ch, orig_h)
    end_w = min(left + cw, orig_w)
    actual_h = end_h - top
    actual_w = end_w - left
    full[top:end_h, left:end_w] = restored_crop[:actual_h, :actual_w]
    return full


def predict_with_preprocess(model: MultiTaskUNet, img: np.ndarray,
                            predict_fn) -> dict:
    """
    预处理包装: crop黑边 → 缩放到BUSBRA尺寸 → 推理 → 还原坐标。

    Args:
        model: 多任务模型
        img: (H, W) uint8 原始 BUSI 图像
        predict_fn: 基础推理函数 (predict_one / predict_one_tta / predict_one_multiscale_tta)

    Returns: 同 predict_fn 格式，seg_prob/seg_mask 已还原到原始坐标
    """
    orig_h, orig_w = img.shape

    # Step 1: crop 黑边
    img_cropped, crop_info = crop_to_nonzero(img, PREPROCESS_CROP_MARGIN)

    # Step 2: 缩放到目标尺寸
    img_scaled, scale_info = scale_to_target(
        img_cropped, PREPROCESS_TARGET_H, PREPROCESS_TARGET_W,
    )

    # Step 3: 推理（在缩放后的图上）
    pred = predict_fn(model, img_scaled)

    # Step 4: 还原分割到原始坐标
    seg_prob = pred["seg_prob"]
    restored = restore_seg_prob(
        seg_prob, crop_info, scale_info, orig_h, orig_w,
    )
    pred["seg_prob"] = restored
    pred["seg_mask"] = (restored > 0.5).astype(np.uint8)

    return pred


# ============================================================
# 形态学后处理
# ============================================================

def morphology_postprocess(mask: np.ndarray, min_area: int = 30,
                          fill_holes: bool = True) -> np.ndarray:
    """
    对二值 mask 做形态学后处理:
      1. 移除面积 < min_area 的孤立连通域
      2. 填充内部空洞
    """
    mask = mask.astype(np.uint8).copy()

    # ── 1. 移除小连通域 ──
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[labels == i] = 0

    # ── 2. 填充空洞 ──
    if fill_holes:
        inverted = 1 - mask
        num_labels_inv, labels_inv, stats_inv, _ = \
            cv2.connectedComponentsWithStats(inverted, connectivity=8)
        for i in range(1, num_labels_inv):
            x = stats_inv[i, cv2.CC_STAT_LEFT]
            y = stats_inv[i, cv2.CC_STAT_TOP]
            w = stats_inv[i, cv2.CC_STAT_WIDTH]
            h = stats_inv[i, cv2.CC_STAT_HEIGHT]
            on_border = (x <= 1 or y <= 1 or
                        x + w >= mask.shape[1] - 1 or
                        y + h >= mask.shape[0] - 1)
            if not on_border and stats_inv[i, cv2.CC_STAT_AREA] < (mask.size * 0.5):
                mask[labels_inv == i] = 1

    return mask


# ============================================================
# Dice 计算
# ============================================================

def dice_score(pred: np.ndarray, gt: np.ndarray, smooth: float = 1e-5) -> float:
    """计算单张图像的 Dice 系数"""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    intersection = (pred & gt).sum()
    union = pred.sum() + gt.sum()
    if union == 0:
        return 1.0
    return float((2.0 * intersection + smooth) / (union + smooth))


# ============================================================
# BUSBRA 验证集分割阈值自动扫描
# ============================================================

def find_seg_threshold_from_val(model):
    """
    在 BUSBRA 验证集上扫描分割阈值，返回最优值。
    （验证集与测试集完全独立，不涉及数据泄露）
    """
    import pandas as pd
    import random as _random

    print(f"\n{'─'*60}")
    print("Auto-scanning seg threshold on BUSBRA validation set...")
    print(f"{'─'*60}")

    # 加载 BUSBRA 数据（与训练时相同的划分逻辑）
    df = pd.read_csv(BUSBRA_CSV)
    cls_map = dict(zip(df["ID"], (df["Pathology"] == "malignant").astype(int)))

    samples = []
    for img_path in sorted(BUSBRA_IMAGES.glob("*.png")):
        case_id = img_path.stem
        mask_name = "mask_" + case_id[4:] + ".png"
        mask_path = BUSBRA_MASKS / mask_name
        if case_id not in cls_map or not mask_path.exists():
            continue
        samples.append((str(img_path), str(mask_path)))

    # 分层抽样 80/20（与训练一致，seed=42）
    _random.seed(42)
    benign_s = [s for s in samples if cls_map[Path(s[0]).stem] == 0]
    malig_s = [s for s in samples if cls_map[Path(s[0]).stem] == 1]
    _random.shuffle(benign_s)
    _random.shuffle(malig_s)

    n_val_b = int(len(benign_s) * VAL_SPLIT)
    n_val_m = int(len(malig_s) * VAL_SPLIT)
    val_samples = benign_s[:n_val_b] + malig_s[:n_val_m]

    print(f"  Val samples: {len(val_samples)} (benign={n_val_b}, malignant={n_val_m})")

    # 推理
    seg_probs, gt_masks = [], []
    for i, (img_path, mask_path) in enumerate(val_samples):
        if (i + 1) % 100 == 0:
            print(f"  ... {i + 1}/{len(val_samples)}")
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8)

        # 复用 predict_one（干净推理，不 TTA/MS）
        pred = predict_one(model, img)
        seg_probs.append(pred["seg_prob"])
        gt_masks.append(mask)

    # 扫描阈值
    best_thr, best_dice = 0.50, -1
    for thr in np.arange(0.10, 0.90, 0.02):
        dices = [dice_score((p > thr).astype(np.uint8), g)
                 for p, g in zip(seg_probs, gt_masks)]
        avg = np.mean(dices)
        if avg > best_dice:
            best_dice = avg
            best_thr = thr

    print(f"  Best seg threshold: {best_thr:.2f} (Val Dice: {best_dice:.4f})")
    print(f"  Default 0.50 Dice:  {np.mean([dice_score((p > 0.50).astype(np.uint8), g) for p, g in zip(seg_probs, gt_masks)]):.4f}")
    return best_thr


# ============================================================
# 主评估
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Multi-Task Model Evaluation (v3)")
    parser.add_argument("--tta", type=int, default=0, choices=[0, 1],
                        help="Use TTA (2x: original + H-flip)")
    parser.add_argument("--ms", type=int, default=1, choices=[0, 1],
                        help="Use Multi-Scale TTA inference (3 scales) [default: on]")
    parser.add_argument("--morph", type=int, default=0, choices=[0, 1],
                        help="Use Morphology post-processing")
    parser.add_argument("--segthr", type=int, default=0, choices=[0, 1],
                        help="Scan segmentation threshold (WARNING: on test set)")
    parser.add_argument("--prep", type=int, default=0, choices=[0, 1],
                        help="Use crop+scale preprocessing (params from BUSBRA train stats)")
    parser.add_argument("--scan-threshold", type=int, default=0, choices=[0, 1],
                        help="⚠️  Scan classification threshold on TEST SET. "
                             "Use ONLY for analysis, NOT for reporting final metrics. "
                             "Final metrics use fixed CLS_THRESHOLD=0.50.")
    parser.add_argument("--segthr-val", type=float, default=0.0,
                        help="Segmentation threshold (0=auto-scan on BUSBRA val set)")
    parser.add_argument("--model", type=str, default="v2",
                        choices=["v1", "v2", "dice", "acc", "loss"],
                        help="Model checkpoint: v1/v2=best_multitask[_v1].pth, "
                             "dice=best_multitask_dice.pth, acc=best_multitask_acc.pth, "
                             "loss=best_multitask.pth")
    cli_args = parser.parse_args()

    # ── 选择模型路径 ──
    model_map = {
        "v1":   MODEL_DIR / "best_multitask_v1.pth",
        "v2":   MODEL_DIR / "best_multitask.pth",
        "loss": MODEL_DIR / "best_multitask.pth",
        "dice": MODEL_DIR / "best_multitask_dice.pth",
        "acc":  MODEL_DIR / "best_multitask_acc.pth",
    }
    model_path = model_map.get(cli_args.model, MODEL_DIR / "best_multitask.pth")
    if not model_path.exists():
        print(f"[WARN] Model not found: {model_path}")
        print(f"       Falling back to: {MODEL_DIR / 'best_multitask.pth'}")
        model_path = MODEL_DIR / "best_multitask.pth"

    # ── v3: 统一推理路径 ──
    use_tta = bool(cli_args.tta)
    use_ms = bool(cli_args.ms)
    use_morph = bool(cli_args.morph)
    use_segthr = bool(cli_args.segthr)
    use_prep = bool(cli_args.prep)
    scan_cls_threshold = bool(cli_args.scan_threshold)

    print("=" * 60)
    print("Multi-Task Model Evaluation on BUSI Test Set (v3)")
    print(f"  Model: {cli_args.model} → {model_path.name}")

    # ── 1. 收集测试样本 ──
    print("\n[1/3] Collecting BUSI test samples...")
    test_samples = []
    for cls_name, cls_label in [("benign", 0), ("malignant", 1)]:
        cls_dir = BUSI_DIR / cls_name
        for img_path in sorted(cls_dir.glob("*.png")):
            if "_mask" in img_path.stem:
                continue
            mask_path = cls_dir / f"{img_path.stem}_mask.png"
            if not mask_path.exists():
                continue
            test_samples.append({
                "img_path": str(img_path),
                "mask_path": str(mask_path),
                "label": cls_label,
                "class_name": cls_name,
            })

    n_benign = sum(1 for s in test_samples if s["label"] == 0)
    n_malig = sum(1 for s in test_samples if s["label"] == 1)
    print(f"  Total: {len(test_samples)}  (benign={n_benign}, malignant={n_malig})")

    # ── 2. 加载模型 ──
    print(f"\n[2/3] Loading model...")
    model = load_multitask_model(str(model_path))

    # ── 自动扫描验证集分割阈值 ──
    seg_thr = cli_args.segthr_val
    if seg_thr == 0.0:
        seg_thr = find_seg_threshold_from_val(model)

    # ── 推理配置摘要 ──
    config_parts = []
    if use_ms:
        config_parts.append(f"MS({','.join(str(s) for s in MULTISCALE_FACTORS)})")
    elif use_tta:
        config_parts.append(f"TTA({len(TTA_TRANSFORMS)}x)")
    if use_prep:
        config_parts.append("Preprocess")
    if use_morph:
        config_parts.append("Morphology")
    if scan_cls_threshold:
        config_parts.append("⚠️ClsThrScan(TEST SET!)")
    config_parts.append(f"SegThr={seg_thr:.2f}(val)")
    print(f"  ClsThreshold: {CLS_THRESHOLD:.2f}  |  Config: {' + '.join(config_parts)}")
    print("=" * 60)

    # ── 3. 选择推理函数（A6: 可组合） ──
    print(f"\n[3/3] Running inference on {len(test_samples)} samples...")

    # 基础推理函数
    if use_ms:
        base_predict_fn = predict_one_multiscale_tta
    elif use_tta:
        base_predict_fn = predict_one_tta
    else:
        base_predict_fn = predict_one

    # 预处理包装
    if use_prep:
        def predict_fn(m, img):
            return predict_with_preprocess(m, img, base_predict_fn)
    else:
        def predict_fn(m, img):
            return base_predict_fn(m, img)

    # 分割阈值扫描
    seg_thresholds = np.arange(0.10, 0.90, 0.02) if use_segthr else [0.50]
    seg_thr_dices = {t: [] for t in seg_thresholds}

    results = []
    for i, sample in enumerate(test_samples):
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(test_samples)}")

        img = cv2.imread(sample["img_path"], cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE)
        if img is None or gt_mask is None:
            print(f"  [WARN] Failed to read: {sample['img_path']}")
            continue

        gt_mask = (gt_mask > 127).astype(np.uint8)

        # ── 统一推理入口 ──
        pred = predict_fn(model, img)

        # 形态学后处理
        if use_morph:
            pred["seg_mask"] = morphology_postprocess(
                pred["seg_mask"],
                min_area=MORPH_MIN_AREA,
                fill_holes=MORPH_FILL_HOLES,
            )

        # 使用验证集自动确定的分割阈值
        pred["seg_mask"] = (pred["seg_prob"] > seg_thr).astype(np.uint8)

        dsc = dice_score(pred["seg_mask"], gt_mask)

        # 分割阈值扫描
        if use_segthr:
            seg_prob = pred.get("seg_prob", None)
            if seg_prob is not None:
                for t in seg_thresholds:
                    mask_at_t = (seg_prob > t).astype(np.uint8)
                    seg_thr_dices[t].append(dice_score(mask_at_t, gt_mask))

        results.append({
            "img": Path(sample["img_path"]).name,
            "class": sample["class_name"],
            "label": sample["label"],
            "dice": dsc,
            "cls_prob": pred["cls_prob"],
            "cls_pred": pred["cls_pred"],
        })

    print(f"  Done. {len(results)} samples evaluated.")

    # ── 汇总指标 ──
    dice_all = [r["dice"] for r in results]
    dice_benign = [r["dice"] for r in results if r["label"] == 0]
    dice_malig = [r["dice"] for r in results if r["label"] == 1]

    labels = [r["label"] for r in results]
    probs = [r["cls_prob"] for r in results]
    # ── 最终指标使用固定阈值，不在测试集上优化 ──
    preds = (np.array(probs) >= CLS_THRESHOLD).astype(int)

    auc = roc_auc_score(labels, probs)
    acc = accuracy_score(labels, preds)
    sens = recall_score(labels, preds)          # 恶性召回率
    spec = recall_score(labels, preds, pos_label=0)  # 良性召回率
    prec = precision_score(labels, preds)
    f1 = f1_score(labels, preds)
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

    # ── 打印结果 ──
    print(f"\n{'='*60}")
    print("SEGMENTATION RESULTS")
    print(f"{'='*60}")
    print(f"  Average Dice:        {np.mean(dice_all):.4f} ± {np.std(dice_all):.4f}")
    print(f"  Benign Dice:          {np.mean(dice_benign):.4f} ± {np.std(dice_benign):.4f}")
    print(f"  Malignant Dice:       {np.mean(dice_malig):.4f} ± {np.std(dice_malig):.4f}")
    print(f"  Dice < 0.5:           {sum(1 for d in dice_all if d < 0.5)} / {len(dice_all)}")
    print(f"  Dice == 0:            {sum(1 for d in dice_all if d == 0)} / {len(dice_all)}")

    print(f"\n{'='*60}")
    print(f"CLASSIFICATION RESULTS  (threshold = {CLS_THRESHOLD:.2f} FIXED)")
    print(f"{'='*60}")
    print(f"  AUC:                  {auc:.4f}")
    print(f"  Accuracy:             {acc:.4f}")
    print(f"  Sensitivity (恶性):    {sens:.4f}")
    print(f"  Specificity (良性):    {spec:.4f}")
    print(f"  Precision:            {prec:.4f}")
    print(f"  F1 Score:             {f1:.4f}")
    print(f"  Confusion Matrix:")
    print(f"         Pred良性  Pred恶性")
    print(f"  真良性     {tn:3d}       {fp:3d}")
    print(f"  真恶性     {fn:3d}       {tp:3d}")

    # ── A1: 分类阈值扫描 — 仅在显式要求时运行 ──
    best_thr, best_youden = 0.5, -1
    best_metrics = None
    if scan_cls_threshold:
        print(f"\n{'='*60}")
        print("⚠️  CLASSIFICATION THRESHOLD SCAN (ON TEST SET — ANALYSIS ONLY)")
        print(f"{'='*60}")
        print(f"  {'Thr':<8} {'Sens':<8} {'Spec':<8} {'FN':<6} {'FP':<6} {'Youden':<8}")
        print(f"  {'-'*44}")

        for thr in np.arange(0.20, 0.80, 0.02):
            thr_preds = (np.array(probs) >= thr).astype(int)
            thr_sens = recall_score(labels, thr_preds)
            thr_spec = recall_score(labels, thr_preds, pos_label=0)
            thr_cm = confusion_matrix(labels, thr_preds)
            thr_fn = int(thr_cm[1][0])
            thr_fp = int(thr_cm[0][1])
            youden = thr_sens + thr_spec - 1
            tag = " <-- BEST" if youden > best_youden else ""
            print(f"  {thr:<8.2f} {thr_sens:<8.4f} {thr_spec:<8.4f} {thr_fn:<6} {thr_fp:<6} {youden:<8.4f}{tag}")
            if youden > best_youden:
                best_youden = youden
                best_thr = thr
                best_metrics = {
                    "thr": thr, "sens": thr_sens, "spec": thr_spec,
                    "fn": thr_fn, "fp": thr_fp, "youden": youden,
                }

        print(f"\n  Best threshold (Youden): {best_thr:.2f}")
        print(f"  ⚠️  WARNING: This threshold was optimized on the TEST SET.")
        print(f"  ⚠️  DO NOT report metrics at this threshold as final results.")
        print(f"  ⚠️  Final metrics above use fixed CLS_THRESHOLD={CLS_THRESHOLD:.2f}.")

    # ── 分割阈值扫描 ──
    best_seg_thr, best_seg_dice = 0.5, float(np.mean(dice_all))
    if use_segthr:
        print(f"\n{'='*60}")
        print("⚠️  SEGMENTATION THRESHOLD SCAN (ON TEST SET — ANALYSIS ONLY)")
        print(f"{'='*60}")
        print(f"  {'Thr':<8} {'Dice':<10} {'Benign':<10} {'Malig':<10}")
        print(f"  {'-'*36}")

        best_seg_thr, best_seg_dice = 0.5, -1
        for t in seg_thresholds:
            thr_dice = np.mean(seg_thr_dices[t])
            thr_dice_b = np.mean([d for j, d in enumerate(seg_thr_dices[t])
                                  if results[j]["label"] == 0])
            thr_dice_m = np.mean([d for j, d in enumerate(seg_thr_dices[t])
                                  if results[j]["label"] == 1])
            tag = " <-- BEST" if thr_dice > best_seg_dice else ""
            print(f"  {t:<8.2f} {thr_dice:<10.4f} {thr_dice_b:<10.4f} {thr_dice_m:<10.4f}{tag}")
            if thr_dice > best_seg_dice:
                best_seg_dice = thr_dice
                best_seg_thr = t

        print(f"\n  Best segmentation threshold: {best_seg_thr:.2f}  (Dice={best_seg_dice:.4f})")
        print(f"  ⚠️  WARNING: Optimized on test set, DO NOT report as final result.")

    # ── 保存结果 ──
    summary = {
        "model": str(model_path),
        "n_samples": len(results),
        "config": {
            "cls_threshold": CLS_THRESHOLD,
            "tta": use_tta,
            "multiscale": use_ms,
            "morphology": use_morph,
            "preprocess": use_prep,
        },
        "segmentation": {
            "dice_mean": float(np.mean(dice_all)),
            "dice_std": float(np.std(dice_all)),
            "dice_benign_mean": float(np.mean(dice_benign)),
            "dice_benign_std": float(np.std(dice_benign)),
            "dice_malig_mean": float(np.mean(dice_malig)),
            "dice_malig_std": float(np.std(dice_malig)),
            "dice_below_05": sum(1 for d in dice_all if d < 0.5),
            "dice_zero": sum(1 for d in dice_all if d == 0),
        },
        "classification": {
            "auc": float(auc),
            "accuracy": float(acc),
            "sensitivity": float(sens),
            "specificity": float(spec),
            "precision": float(prec),
            "f1": float(f1),
            "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp),
        },
        "threshold_scan": {
            "best_threshold": float(best_thr) if scan_cls_threshold else None,
            "best_youden": float(best_youden) if scan_cls_threshold else None,
            "note": "ON TEST SET — analysis only" if scan_cls_threshold else "disabled",
        },
        "seg_threshold_scan": {
            "best_threshold": float(best_seg_thr) if use_segthr else 0.5,
            "best_dice": float(best_seg_dice) if use_segthr else float(np.mean(dice_all)),
            "note": "ON TEST SET — analysis only" if use_segthr else "disabled",
            "thresholds": {f"{t:.2f}": float(np.mean(seg_thr_dices[t]))
                          for t in seg_thresholds} if use_segthr else {},
        },
        "per_sample": [
            {
                "img": r["img"],
                "class": r["class"],
                "label": r["label"],
                "dice": round(r["dice"], 6),
                "cls_prob": round(r["cls_prob"], 6),
                "cls_pred": r["cls_pred"],
            }
            for r in results
        ],
    }

    # 生成文件名
    suffix = ""
    suffix += "_tta" if use_tta else ""
    suffix += "_ms" if use_ms else ""
    suffix += "_morph" if use_morph else ""
    suffix += "_segthr" if use_segthr else ""
    suffix += "_prep" if use_prep else ""
    suffix += f"_thr{int(CLS_THRESHOLD*100):02d}"
    out_path = OUTPUT_DIR / f"busi_evaluation{suffix}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_path}")

    print(f"\n{'='*60}")
    print("Done.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
