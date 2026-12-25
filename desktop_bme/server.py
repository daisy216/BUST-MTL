import sys
import json
import base64
import io
import argparse
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image

_BASE_DIR = Path(__file__).resolve().parent
_MODEL_DIR = _BASE_DIR / "model"
sys.path.insert(0, str(_MODEL_DIR))

from multitask_model import MultiTaskUNet

BUSI_DIR = _BASE_DIR / "Dataset_BUSI_with_GT"
MODEL_PATH = _MODEL_DIR / "best_multitask.pth"
NNUNET_CKPT = str(
    _MODEL_DIR / "nnunet"
    / "Dataset004_BUS-BRA_INV"
    / "nnUNetTrainer_patience15__nnUNetPlans__2d"
    / "fold_1" / "checkpoint_best.pth"
)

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

CLS_THRESHOLD = 0.50
SEG_THRESHOLD = 0.50



class MorphologyCalc:

    PIXEL_SPACING_CM = 0.008

    @staticmethod
    def calc(mask: np.ndarray) -> dict:
        mask_u8 = (mask > 0).astype(np.uint8)
        area_px = int(mask_u8.sum())
        if area_px == 0:
            return {
                "area_cm2": 0.0,
                "perimeter_cm": 0.0,
                "aspect_ratio": 0.0,
                "equivalent_diameter_cm": 0.0,
            }

        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {
                "area_cm2": 0.0,
                "perimeter_cm": 0.0,
                "aspect_ratio": 0.0,
                "equivalent_diameter_cm": 0.0,
            }

        largest = max(contours, key=cv2.contourArea)
        perimeter_px = cv2.arcLength(largest, closed=True)

        if len(largest) >= 5:
            ellipse = cv2.fitEllipse(largest)
            (cx, cy), (major, minor), angle = ellipse
            aspect_ratio = min(major, minor) / max(major, minor) if max(major, minor) > 0 else 1.0
        else:
            aspect_ratio = 1.0

        sp = MorphologyCalc.PIXEL_SPACING_CM
        area_cm2 = area_px * sp * sp
        perimeter_cm = perimeter_px * sp
        eq_diameter_cm = 2.0 * np.sqrt(area_cm2 / np.pi)

        return {
            "area_cm2": round(area_cm2, 4),
            "perimeter_cm": round(perimeter_cm, 4),
            "aspect_ratio": round(aspect_ratio, 4),
            "equivalent_diameter_cm": round(eq_diameter_cm, 4),
        }



def cls_prob_to_birads(prob: float) -> dict:
    if prob < 0.05:
        grade, label, color = "2", "良性", "#4e9f3d"
    elif prob < 0.20:
        grade, label, color = "3", "可能良性", "#8BC34A"
    elif prob < 0.50:
        grade, label, color = "4A", "低度可疑", "#f5c518"
    elif prob < 0.75:
        grade, label, color = "4B", "中度可疑", "#FF9800"
    elif prob < 0.95:
        grade, label, color = "4C", "高度可疑", "#e94560"
    else:
        grade, label, color = "5", "高度提示恶性", "#c0392b"
    return {"grade": grade, "label": label, "color": color}



class ModelService:

    def __init__(self, force_cpu: bool = False):
        self.device = torch.device("cuda" if (torch.cuda.is_available() and not force_cpu) else "cpu")
        self.model: Optional[MultiTaskUNet] = None
        self.loaded = False

    def load(self):
        print(f"[ModelService] Loading model on {self.device}...")
        print(f"[ModelService] Checkpoint: {MODEL_PATH}")

        ckpt = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)
        ckpt_dict = ckpt["model_state_dict"]

        is_v1 = "class_head.8.weight" not in ckpt_dict

        model = MultiTaskUNet.from_nnunet_checkpoint(
            NNUNET_CKPT, ARCH_KWARGS, num_classes_cls=2, device=str(self.device),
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
            ).to(self.device)

        model_dict = model.state_dict()
        loaded, skipped = 0, 0
        for k, v in ckpt_dict.items():
            if k in model_dict and model_dict[k].shape == v.shape:
                model_dict[k] = v
                loaded += 1
            else:
                skipped += 1
        model.load_state_dict(model_dict, strict=True)

        model.to(self.device)
        model.eval()
        self.model = model
        self.loaded = True

        params = sum(p.numel() for p in model.parameters())
        print(f"[ModelService] Loaded. epoch={ckpt['epoch']}, "
              f"val_dice={ckpt['val_dice']:.4f}, val_acc={ckpt['val_acc']:.4f}")
        if skipped:
            print(f"[ModelService] {skipped} keys skipped, {loaded} loaded.")
        print(f"[ModelService] Params: {params:,}  |  Device: {self.device}")

    @torch.no_grad()
    def predict(self, img: np.ndarray) -> dict:
        if not self.loaded:
            raise RuntimeError("Model not loaded")

        self.model.eval()
        h, w = img.shape

        img_f = img.astype(np.float32)
        img_f = (img_f - img_f.mean()) / max(img_f.std(), 1e-8)

        x = torch.from_numpy(img_f).unsqueeze(0).unsqueeze(0).to(self.device)

        divisor = 64
        pad_h = (divisor - h % divisor) % divisor
        pad_w = (divisor - w % divisor) % divisor
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        seg_out, cls_out = self.model(x)

        if pad_h > 0 or pad_w > 0:
            seg_out = seg_out[:, :, :h, :w]

        seg_prob = torch.softmax(seg_out, dim=1)[0, 1].cpu().numpy()
        seg_mask = (seg_prob > SEG_THRESHOLD).astype(np.uint8)
        cls_prob = torch.softmax(cls_out, dim=1)[0, 1].item()
        cls_pred = int(cls_prob > CLS_THRESHOLD)

        return {
            "seg_prob": seg_prob,
            "seg_mask": seg_mask,
            "cls_prob": cls_prob,
            "cls_pred": cls_pred,
        }



class ImageService:

    @staticmethod
    def list_busi_images() -> list:
        images = []
        if not BUSI_DIR.exists():
            return images
        for cls_name, cls_label in [("benign", 0), ("malignant", 1)]:
            cls_dir = BUSI_DIR / cls_name
            if not cls_dir.exists():
                continue
            for img_path in sorted(cls_dir.glob("*.png")):
                if "_mask" in img_path.stem:
                    continue
                mask_path = cls_dir / f"{img_path.stem}_mask.png"
                has_gt = mask_path.exists()
                images.append({
                    "name": img_path.name,
                    "class": cls_name,
                    "label": cls_label,
                    "has_gt": has_gt,
                })
        return images

    @staticmethod
    def load_image_gt(dataset: str, image_name: str) -> tuple:
        if dataset == "busi":
            for cls_name in ["benign", "malignant"]:
                cls_dir = BUSI_DIR / cls_name
                img_path = cls_dir / image_name
                if img_path.exists():
                    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    mask_path = cls_dir / f"{img_path.stem}_mask.png"
                    gt_mask = None
                    if mask_path.exists():
                        gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                        if gt is not None:
                            gt_mask = (gt > 127).astype(np.uint8)
                    label = 1 if cls_name == "malignant" else 0
                    return img, gt_mask, cls_name, label
            raise FileNotFoundError(f"Image not found: {image_name}")
        else:
            raise ValueError(f"Unknown dataset: {dataset}")

    @staticmethod
    def _gray_to_rgb(image: np.ndarray) -> np.ndarray:
        return np.stack([image, image, image], axis=-1).astype(np.uint8)

    @staticmethod
    def numpy_to_base64(img: np.ndarray) -> str:
        if img.dtype == np.float32:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        if len(img.shape) == 2:
            pil = Image.fromarray(img, mode="L")
        else:
            pil = Image.fromarray(img, mode="RGB")
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

    @staticmethod
    def _draw_contours_rgb(canvas: np.ndarray, mask: np.ndarray,
                           color_rgb: tuple, thickness: int = 2):
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return
        color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
        bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        cv2.drawContours(bgr, contours, -1, color_bgr, thickness)
        canvas[:] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def render_overlay(image: np.ndarray, seg_mask: np.ndarray,
                       gt_mask: np.ndarray = None) -> np.ndarray:
        rgb = ImageService._gray_to_rgb(image)
        ImageService._draw_contours_rgb(rgb, seg_mask, (255, 0, 0))
        if gt_mask is not None:
            ImageService._draw_contours_rgb(rgb, gt_mask, (76, 175, 80))
        return rgb

    @staticmethod
    def render_heatmap(image: np.ndarray, seg_prob: np.ndarray) -> np.ndarray:
        h, w = seg_prob.shape
        gray_rgb = ImageService._gray_to_rgb(image).astype(np.float32)

        t = cv2.GaussianBlur(seg_prob.astype(np.float32), (0, 0), sigmaX=15)
        t = np.clip(t, 0, 1)

        kt = np.array([0.0, 0.15, 0.35, 0.52, 0.70, 0.85, 1.0])
        kr = np.array([0, 0, 0, 200, 255, 220, 180])
        kg = np.array([0, 140, 255, 200, 80, 10, 0])
        kb = np.array([255, 255, 100, 0, 0, 0, 0])
        lv = np.linspace(0, 1, 256)
        lr = np.interp(lv, kt, kr); lg = np.interp(lv, kt, kg); lb = np.interp(lv, kt, kb)

        idx = (t * 255).astype(np.uint8)
        hm = np.zeros((h, w, 3), dtype=np.float32)
        hm[..., 0] = lr[idx]; hm[..., 1] = lg[idx]; hm[..., 2] = lb[idx]

        a = np.where(t < 0.02, 0.0, np.clip(t, 0.08, 0.35))
        a3 = np.stack([a]*3, axis=-1)
        return (gray_rgb * (1 - a3) + hm * a3).astype(np.uint8)

    @staticmethod
    def render_pred_contour_only(image: np.ndarray, seg_mask: np.ndarray) -> np.ndarray:
        rgb = ImageService._gray_to_rgb(image)
        ImageService._draw_contours_rgb(rgb, seg_mask, (33, 150, 243))
        return rgb

    @staticmethod
    def render_gt_contour_only(image: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
        rgb = ImageService._gray_to_rgb(image)
        ImageService._draw_contours_rgb(rgb, gt_mask, (76, 175, 80))
        return rgb

    @staticmethod
    def render_side_by_side(image: np.ndarray, seg_mask: np.ndarray) -> np.ndarray:
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        h, w = image.shape
        mid = w // 2
        overlay[:, mid:] = overlay[:, mid:] * 0.6
        seg_half = np.zeros_like(image)
        seg_half[:, mid:] = seg_mask[:, mid:]
        seg_contours, _ = cv2.findContours(
            seg_half.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(overlay, seg_contours, -1, (0, 0, 255), 2)
        seg_overlay = overlay.copy()
        seg_overlay[seg_half > 0] = (33, 150, 243)
        overlay = cv2.addWeighted(overlay, 0.6, seg_overlay, 0.4, 0)
        cv2.drawContours(overlay, seg_contours, -1, (0, 0, 255), 2)
        cv2.line(overlay, (mid, 0), (mid, h), (255, 255, 255), 1)
        return overlay

    @staticmethod
    def render_diff(image: np.ndarray, seg_mask: np.ndarray,
                    gt_mask: np.ndarray) -> np.ndarray:
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if gt_mask is not None:
            tp = (seg_mask > 0) & (gt_mask > 0)
            fp = (seg_mask > 0) & (gt_mask == 0)
            fn = (seg_mask == 0) & (gt_mask > 0)
            overlay[tp] = (76, 175, 80)
            overlay[fp] = (33, 33, 243)
            overlay[fn] = (243, 150, 33)

        return overlay



def dice_score(pred: np.ndarray, gt: np.ndarray, smooth: float = 1e-5) -> float:
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    intersection = (pred_b & gt_b).sum()
    union = pred_b.sum() + gt_b.sum()
    if union == 0:
        return 1.0
    return float((2.0 * intersection + smooth) / (union + smooth))


def calc_metrics(seg_mask: np.ndarray, gt_mask: np.ndarray) -> dict:
    dsc = dice_score(seg_mask, gt_mask)
    seg_b = seg_mask.astype(bool)
    gt_b = gt_mask.astype(bool)
    intersection = (seg_b & gt_b).sum()
    union = (seg_b | gt_b).sum()
    iou = intersection / max(union, 1)
    tp = int(intersection)
    fn = int(gt_b.sum() - tp)
    fp = int(seg_b.sum() - tp)
    tn = int((~seg_b & ~gt_b).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    return {
        "dice": round(dsc, 4),
        "iou": round(iou, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }



from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import asyncio
import time

app = FastAPI(title="乳腺肿瘤超声智能分割诊断系统")

model_service: Optional[ModelService] = None
image_service = ImageService()

STATIC_DIR = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=str(STATIC_DIR / "static")), name="static")


@app.get("/", description="返回主页面")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("[WS] Client connected")

    try:
        while True:
            msg = await ws.receive_text()
            try:
                data = json.loads(msg)
            except json.JSONDecodeError:
                await ws.send_json({"type": "error", "message": "Invalid JSON"})
                continue

            msg_type = data.get("type", "")
            response = await handle_message(msg_type, data)
            if response is not None:
                await ws.send_json(response)

    except WebSocketDisconnect:
        print("[WS] Client disconnected")
    except Exception as e:
        print(f"[WS] Error: {traceback.format_exc()}")
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


async def handle_message(msg_type: str, data: dict) -> Optional[dict]:

    if msg_type == "status":
        return {
            "type": "status",
            "gpu": torch.cuda.is_available(),
            "device": str(model_service.device) if model_service else "unknown",
            "model_loaded": model_service.loaded if model_service else False,
        }

    elif msg_type == "list_images":
        dataset = data.get("dataset", "busi")
        try:
            images = image_service.list_busi_images()
            n_benign = sum(1 for im in images if im["label"] == 0)
            n_malig = sum(1 for im in images if im["label"] == 1)
            return {
                "type": "image_list",
                "dataset": dataset,
                "images": images,
                "total": len(images),
                "benign_count": n_benign,
                "malignant_count": n_malig,
            }
        except Exception as e:
            return {"type": "error", "message": str(e)}

    elif msg_type == "predict":
        if not model_service or not model_service.loaded:
            return {"type": "error", "message": "Model not loaded yet"}

        dataset = data.get("dataset", "busi")
        image_name = data.get("image", "")

        try:
            t0 = time.time()

            img, gt_mask, cls_name, label = image_service.load_image_gt(dataset, image_name)
            if img is None:
                return {"type": "error", "message": f"Failed to load: {image_name}"}

            pred = model_service.predict(img)

            morph = MorphologyCalc.calc(pred["seg_mask"])

            birads = cls_prob_to_birads(pred["cls_prob"])

            diagnosis = "恶性 Malignant" if pred["cls_pred"] == 1 else "良性 Benign"

            overlay = image_service.render_overlay(img, pred["seg_mask"], gt_mask)

            heatmap = image_service.render_heatmap(img, pred["seg_prob"])

            side_by_side = image_service.render_side_by_side(img, pred["seg_mask"])

            diff_img = image_service.render_diff(img, pred["seg_mask"], gt_mask) if gt_mask is not None else overlay

            metrics = None
            if gt_mask is not None:
                metrics = calc_metrics(pred["seg_mask"], gt_mask)

            mask_prob_u8 = (np.clip(pred["seg_prob"], 0, 1) * 255).astype(np.uint8)

            elapsed_ms = (time.time() - t0) * 1000

            return {
                "type": "predict_result",
                "image": image_name,
                "class": cls_name,
                "label": label,
                "image_base64": image_service.numpy_to_base64(img),
                "seg_overlay_base64": image_service.numpy_to_base64(overlay),
                "seg_heatmap_base64": image_service.numpy_to_base64(heatmap),
                "seg_sidebyside_base64": image_service.numpy_to_base64(side_by_side),
                "seg_diff_base64": image_service.numpy_to_base64(diff_img),
                "seg_mask_base64": image_service.numpy_to_base64(mask_prob_u8),
                "seg_prob_base64": image_service.numpy_to_base64(pred["seg_prob"]),
                "cls_prob": round(pred["cls_prob"], 6),
                "cls_pred": pred["cls_pred"],
                "diagnosis": diagnosis,
                "birads": birads,
                "has_gt": gt_mask is not None,
                "metrics": metrics,
                "morphology": morph,
                "inference_time_ms": round(elapsed_ms, 1),
            }
        except Exception as e:
            traceback.print_exc()
            return {"type": "error", "message": str(e)}

    elif msg_type == "predict_file":
        if not model_service or not model_service.loaded:
            return {"type": "error", "message": "Model not loaded yet"}

        file_path = data.get("path", "")
        if not file_path or not Path(file_path).exists():
            return {"type": "error", "message": f"File not found: {file_path}"}

        try:
            t0 = time.time()
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return {"type": "error", "message": f"Failed to read: {file_path}"}

            pred = model_service.predict(img)
            morph = MorphologyCalc.calc(pred["seg_mask"])
            birads = cls_prob_to_birads(pred["cls_prob"])
            diagnosis = "恶性 Malignant" if pred["cls_pred"] == 1 else "良性 Benign"

            overlay = image_service.render_overlay(img, pred["seg_mask"])
            heatmap = image_service.render_heatmap(img, pred["seg_prob"])
            side_by_side = image_service.render_side_by_side(img, pred["seg_mask"])

            elapsed_ms = (time.time() - t0) * 1000

            return {
                "type": "predict_result",
                "image": Path(file_path).name,
                "class": "unknown",
                "label": -1,
                "image_base64": image_service.numpy_to_base64(img),
                "seg_overlay_base64": image_service.numpy_to_base64(overlay),
                "seg_heatmap_base64": image_service.numpy_to_base64(heatmap),
                "seg_sidebyside_base64": image_service.numpy_to_base64(side_by_side),
                "seg_diff_base64": image_service.numpy_to_base64(overlay),
                "seg_mask_base64": image_service.numpy_to_base64(
                    (np.clip(pred["seg_prob"], 0, 1) * 255).astype(np.uint8)),
                "seg_prob_base64": image_service.numpy_to_base64(pred["seg_prob"]),
                "cls_prob": round(pred["cls_prob"], 6),
                "cls_pred": pred["cls_pred"],
                "diagnosis": diagnosis,
                "birads": birads,
                "has_gt": False,
                "metrics": None,
                "morphology": morph,
                "inference_time_ms": round(elapsed_ms, 1),
            }
        except Exception as e:
            traceback.print_exc()
            return {"type": "error", "message": str(e)}

    elif msg_type == "predict_base64":
        if not model_service or not model_service.loaded:
            return {"type": "error", "message": "Model not loaded yet"}

        image_name = data.get("image_name", "unknown.png")
        image_b64 = data.get("image_base64", "")
        gt_b64 = data.get("gt_mask_base64", "")

        if not image_b64:
            return {"type": "error", "message": "No image data provided"}

        try:
            t0 = time.time()

            if "," in image_b64:
                image_b64 = image_b64.split(",", 1)[1]
            img_bytes = base64.b64decode(image_b64)
            img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(img_arr, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return {"type": "error", "message": "Failed to decode image"}

            gt_mask = None
            if gt_b64:
                if "," in gt_b64:
                    gt_b64 = gt_b64.split(",", 1)[1]
                gt_bytes = base64.b64decode(gt_b64)
                gt_arr = np.frombuffer(gt_bytes, dtype=np.uint8)
                gt_mask = cv2.imdecode(gt_arr, cv2.IMREAD_GRAYSCALE)
                if gt_mask is not None:
                    gt_mask = (gt_mask > 127).astype(np.uint8)

            pred = model_service.predict(img)
            morph = MorphologyCalc.calc(pred["seg_mask"])
            birads = cls_prob_to_birads(pred["cls_prob"])
            diagnosis = "恶性 Malignant" if pred["cls_pred"] == 1 else "良性 Benign"

            both = image_service.render_overlay(img, pred["seg_mask"], gt_mask)
            heatmap = image_service.render_heatmap(img, pred["seg_prob"])
            side_by_side = image_service.render_side_by_side(img, pred["seg_mask"])
            pred_only = image_service.render_pred_contour_only(img, pred["seg_mask"])

            gt_only = None
            if gt_mask is not None:
                gt_only = image_service.render_gt_contour_only(img, gt_mask)

            metrics = None
            if gt_mask is not None:
                metrics = calc_metrics(pred["seg_mask"], gt_mask)

            elapsed_ms = (time.time() - t0) * 1000

            return {
                "type": "predict_result",
                "image": image_name,
                "class": "unknown",
                "label": -1,
                "image_base64": image_service.numpy_to_base64(img),
                "seg_overlay_base64": image_service.numpy_to_base64(both),
                "seg_pred_only_base64": image_service.numpy_to_base64(pred_only),
                "seg_gt_only_base64": image_service.numpy_to_base64(gt_only) if gt_only is not None else None,
                "seg_heatmap_base64": image_service.numpy_to_base64(heatmap),
                "seg_sidebyside_base64": image_service.numpy_to_base64(side_by_side),
                "seg_mask_base64": image_service.numpy_to_base64(
                    (np.clip(pred["seg_prob"], 0, 1) * 255).astype(np.uint8)),
                "seg_prob_base64": image_service.numpy_to_base64(pred["seg_prob"]),
                "cls_prob": round(pred["cls_prob"], 6),
                "cls_pred": pred["cls_pred"],
                "diagnosis": diagnosis,
                "birads": birads,
                "has_gt": gt_mask is not None,
                "metrics": metrics,
                "morphology": morph,
                "inference_time_ms": round(elapsed_ms, 1),
            }
        except Exception as e:
            traceback.print_exc()
            return {"type": "error", "message": str(e)}

    else:
        return {"type": "error", "message": f"Unknown message type: {msg_type}"}



def main():
    parser = argparse.ArgumentParser(description="乳腺肿瘤超声智能分割诊断系统")
    parser.add_argument("--port", type=int, default=61253, help="服务端口 (默认: 61253)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="绑定地址")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = parser.parse_args()

    global model_service

    print("=" * 60)
    print("乳腺肿瘤超声智能分割诊断系统 — Backend Server")
    print("=" * 60)

    model_service = ModelService(force_cpu=args.cpu)
    try:
        model_service.load()
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        traceback.print_exc()
        print("[WARN] Server will start but model inference will be unavailable.")

    print(f"\nServer starting at http://{args.host}:{args.port}")
    print(f"Open browser and navigate to the address above.\n")

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
