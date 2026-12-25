"""
BUSI 官方测试集分割推理 — 输出黑底白图 mask
=============================================
加载 best_multitask.pth，对 BUSI 测试集全部 647 张图像做分割推理，
保存为黑底白图的 PNG mask 文件。

用法:
    python infer_seg_masks.py                     # 默认: MS+TTA, 分割阈值 0.44
    python infer_seg_masks.py --no-ms --no-tta    # 纯单张推理
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn.functional as F

from multitask_model import MultiTaskUNet


# ============================================================
# 配置
# ============================================================

_BASE_DIR = Path(__file__).resolve().parent.parent   # D:\breast
BUSI_DIR = _BASE_DIR / "Dataset_BUSI_with_GT"
MODEL_DIR = Path(__file__).resolve().parent / "logs_multitask"
MODEL_PATH = MODEL_DIR / "best_multitask.pth"

NNUNET_CKPT = str(
    _BASE_DIR / "nnUNet_data" / "nnUNet_results"
    / "Dataset004_BUS-BRA_INV"
    / "nnUNetTrainer_patience15__nnUNetPlans__2d"
    / "fold_1" / "checkpoint_best.pth"
)

# 输出目录: logs_multitask/seg_masks/
OUTPUT_DIR = MODEL_DIR / "seg_masks"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# 分割阈值 — BUSBRA 验证集最优值 0.44
SEG_THRESHOLD = 0.44

# TTA 变换
TTA_TRANSFORMS = [
    (False, 1.0),   # 原始
    (True,  1.0),   # 水平翻转
]

# 多尺度
MULTISCALE_FACTORS = [0.85, 1.0, 1.15]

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
# 归一化
# ============================================================

def zscore_norm(img: np.ndarray) -> np.ndarray:
    return (img - img.mean()) / max(img.std(), 1e-8)


# ============================================================
# 加载模型
# ============================================================

def load_model(model_path: str) -> MultiTaskUNet:
    print(f"Loading model: {model_path}")
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    ckpt_dict = ckpt["model_state_dict"]

    # 检测 class_head 版本
    is_v1 = "class_head.8.weight" not in ckpt_dict

    model = MultiTaskUNet.from_nnunet_checkpoint(
        NNUNET_CKPT, ARCH_KWARGS, num_classes_cls=2, device=str(DEVICE),
    )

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
        print("  V1 class_head detected → replaced with v1 structure")

    # 加载权重
    model_dict = model.state_dict()
    loaded, skipped = 0, 0
    for k, v in ckpt_dict.items():
        if k in model_dict and model_dict[k].shape == v.shape:
            model_dict[k] = v
            loaded += 1
        else:
            skipped += 1
    model.load_state_dict(model_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    print(f"  Epoch {ckpt['epoch']}, val_dice={ckpt['val_dice']:.4f}, val_acc={ckpt['val_acc']:.4f}")
    if skipped:
        print(f"  Skipped {skipped} keys, loaded {loaded}")
    return model


# ============================================================
# 推理函数
# ============================================================

@torch.no_grad()
def predict_one(model: MultiTaskUNet, img: np.ndarray) -> np.ndarray:
    """单张推理，返回 seg_prob (H,W) float32"""
    h, w = img.shape
    x = torch.from_numpy(zscore_norm(img.astype(np.float32))).unsqueeze(0).unsqueeze(0).to(DEVICE)

    divisor = 64
    pad_h = (divisor - h % divisor) % divisor
    pad_w = (divisor - w % divisor) % divisor
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    seg_out, _ = model(x)

    if pad_h > 0 or pad_w > 0:
        seg_out = seg_out[:, :, :h, :w]

    seg_prob = torch.softmax(seg_out, dim=1)[0, 1].cpu().numpy()
    return seg_prob


@torch.no_grad()
def predict_one_tta(model: MultiTaskUNet, img: np.ndarray) -> np.ndarray:
    """TTA 推理 (原始 + 水平翻转 ×2)"""
    h_orig, w_orig = img.shape
    x = torch.from_numpy(zscore_norm(img.astype(np.float32))).unsqueeze(0).unsqueeze(0).to(DEVICE)

    divisor = 64
    pad_h = (divisor - h_orig % divisor) % divisor
    pad_w = (divisor - w_orig % divisor) % divisor
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    seg_prob_sum = torch.zeros((x.shape[2], x.shape[3]), device=DEVICE)

    for hf, _ in TTA_TRANSFORMS:
        x_aug = x.clone()
        if hf:
            x_aug = torch.flip(x_aug, dims=[3])

        seg_out, _ = model(x_aug)

        if hf:
            seg_out = torch.flip(seg_out, dims=[3])

        seg_prob_sum += torch.softmax(seg_out, dim=1)[0, 1]

    seg_prob_avg = seg_prob_sum / len(TTA_TRANSFORMS)

    if pad_h > 0 or pad_w > 0:
        seg_prob_avg = seg_prob_avg[:h_orig, :w_orig]

    return seg_prob_avg.cpu().numpy()


@torch.no_grad()
def predict_one_multiscale_tta(model: MultiTaskUNet, img: np.ndarray) -> np.ndarray:
    """多尺度 TTA 推理"""
    h_orig, w_orig = img.shape
    seg_prob_accum = np.zeros((h_orig, w_orig), dtype=np.float32)

    for scale in MULTISCALE_FACTORS:
        if scale == 1.0:
            img_scaled = img
        else:
            new_h = max(1, int(h_orig * scale))
            new_w = max(1, int(w_orig * scale))
            img_scaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 在当前尺度上做 TTA
        seg_prob = predict_one_tta(model, img_scaled)

        if scale != 1.0:
            seg_prob = cv2.resize(seg_prob, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)

        seg_prob_accum += seg_prob

    return seg_prob_accum / len(MULTISCALE_FACTORS)


# ============================================================
# 保存 mask 为黑底白图
# ============================================================

def save_mask(mask: np.ndarray, out_path: str):
    """
    mask: (H, W) 二值 {0, 1}
    保存为: 黑底 (0) 白图 (255) 的 PNG
    """
    img = (mask * 255).astype(np.uint8)
    cv2.imwrite(out_path, img)


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="BUSI 测试集分割推理 → 黑底白图 mask")
    parser.add_argument("--no-ms", action="store_true", help="禁用多尺度推理")
    parser.add_argument("--no-tta", action="store_true", help="禁用 TTA 推理")
    parser.add_argument("--seg-thr", type=float, default=SEG_THRESHOLD,
                        help=f"分割阈值 (默认: {SEG_THRESHOLD})")
    args = parser.parse_args()

    use_ms = not args.no_ms
    use_tta = not args.no_tta
    seg_thr = args.seg_thr

    # ── 1. 收集 BUSI 测试样本 ──
    print("=" * 60)
    print("BUSI Test Set — Segmentation Inference")
    print("=" * 60)
    print(f"\nCollecting samples from: {BUSI_DIR}")

    test_samples = []
    for cls_name in ["benign", "malignant"]:
        cls_dir = BUSI_DIR / cls_name
        for img_path in sorted(cls_dir.glob("*.png")):
            if "_mask" in img_path.stem:
                continue
            mask_path = cls_dir / f"{img_path.stem}_mask.png"
            if not mask_path.exists():
                continue
            test_samples.append({
                "img_path": str(img_path),
                "class_name": cls_name,
                "filename": img_path.name,
            })

    n_benign = sum(1 for s in test_samples if s["class_name"] == "benign")
    n_malig = sum(1 for s in test_samples if s["class_name"] == "malignant")
    print(f"  Total: {len(test_samples)}  (benign={n_benign}, malignant={n_malig})")

    # ── 2. 加载模型 ──
    print(f"\nLoading model...")
    model = load_model(str(MODEL_PATH))

    # ── 3. 选择推理函数 ──
    if use_ms:
        predict_fn = predict_one_multiscale_tta
        mode_str = f"MS({','.join(str(s) for s in MULTISCALE_FACTORS)})+TTA(2x)"
    elif use_tta:
        predict_fn = predict_one_tta
        mode_str = "TTA(2x)"
    else:
        predict_fn = predict_one
        mode_str = "Single"

    print(f"  Inference mode: {mode_str}")
    print(f"  Seg threshold:  {seg_thr:.2f}")
    print(f"  Output dir:     {OUTPUT_DIR}")
    print("=" * 60)

    # ── 4. 逐张推理并保存 ──
    print(f"\nRunning inference on {len(test_samples)} samples...\n")

    dice_scores = []
    for i, sample in enumerate(test_samples):
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(test_samples)}")

        # 读取图像
        img = cv2.imread(sample["img_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  [WARN] Failed to read: {sample['img_path']}")
            continue

        # 读取 GT mask（用于计算 Dice）
        gt_mask = cv2.imread(
            sample["img_path"].replace(".png", "_mask.png"),
            cv2.IMREAD_GRAYSCALE,
        )
        gt_mask = (gt_mask > 127).astype(np.uint8) if gt_mask is not None else None

        # 推理
        seg_prob = predict_fn(model, img)
        seg_mask = (seg_prob > seg_thr).astype(np.uint8)

        # 保存 mask 为黑底白图
        cls_subdir = OUTPUT_DIR / sample["class_name"]
        cls_subdir.mkdir(parents=True, exist_ok=True)
        out_name = sample["filename"].replace(".png", "_pred.png")
        out_path = cls_subdir / out_name
        save_mask(seg_mask, str(out_path))

        # 也保存概率图（可选，用于调试）
        # prob_out = cls_subdir / sample["filename"].replace(".png", "_prob.png")
        # cv2.imwrite(str(prob_out), (seg_prob * 255).astype(np.uint8))

        # 计算 Dice
        if gt_mask is not None:
            pred_bool = seg_mask.astype(bool)
            gt_bool = gt_mask.astype(bool)
            intersection = (pred_bool & gt_bool).sum()
            union = pred_bool.sum() + gt_bool.sum()
            dsc = float(2.0 * intersection / union) if union > 0 else 1.0
            dice_scores.append(dsc)

    print(f"\n  Done. {len(test_samples)} masks saved to {OUTPUT_DIR}")

    # ── 5. 汇总 ──
    if dice_scores:
        dice_arr = np.array(dice_scores)
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        print(f"  Total masks:      {len(dice_scores)}")
        print(f"  Mean Dice:        {dice_arr.mean():.4f} ± {dice_arr.std():.4f}")
        print(f"  Dice < 0.5:       {(dice_arr < 0.5).sum()}")
        print(f"  Dice == 0:        {(dice_arr == 0).sum()}")
        print(f"  Min Dice:         {dice_arr.min():.4f}")
        print(f"  Max Dice:         {dice_arr.max():.4f}")

    print(f"\n  Output directory: {OUTPUT_DIR}")
    print(f"    benign/   → {n_benign} masks")
    print(f"    malignant/ → {n_malig} masks")
    print(f"\n{'='*60}")
    print("Done!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
