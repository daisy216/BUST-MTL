"""
多任务 U-Net 模型
===============
共享 encoder + 分割头(decoder) + 分类头
基于 nnUNet 已训练的 PlainConvUNet 权重
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_network_architectures.architectures.unet import PlainConvUNet


class MultiTaskUNet(nn.Module):
    """
    多任务乳腺超声模型:
      - 共享 PlainConvUNet encoder
      - 分割头: UNetDecoder (nnUNet 原装 decoder)
      - 分类头: bottleneck → GAP → FC(256) → Dropout → FC(2)

    用法:
        model = MultiTaskUNet.from_nnunet_checkpoint(
            checkpoint_path,
            arch_kwargs,        # 从 plans.json 读取
        )
        seg_out, cls_out = model(image)   # seg: (B,2,H,W), cls: (B,2)
    """

    def __init__(self, nnunet_model: PlainConvUNet, num_classes_cls: int = 2,
                 deep_supervision: bool = False):
        """
        Args:
            nnunet_model: 已加载权重的 PlainConvUNet 实例
            num_classes_cls: 分类类别数 (默认2: 良性/恶性)
            deep_supervision: 是否启用深监督（decoder 返回 6 层输出）
        """
        super().__init__()

        # ── 共享 encoder ──
        self.encoder = nnunet_model.encoder

        # ── 分割头 (nnUNet decoder) ──
        self.decoder = nnunet_model.decoder
        self.deep_supervision = deep_supervision
        if deep_supervision:
            # nnUNet decoder 构建时已创建所有 seg_layers（为了权重兼容）
            # 只需开关即可让 forward 返回所有层的输出
            self.decoder.deep_supervision = True

        # ── 分类头 ──
        # 瓶颈特征通道数 = features_per_stage[-1] = 512
        bottleneck_channels = nnunet_model.encoder.stages[-1][-1].output_channels

        self.class_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),       # (B, 512, H, W) → (B, 512, 1, 1)
            nn.Flatten(1),                  # (B, 512, 1, 1) → (B, 512)
            nn.Linear(bottleneck_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes_cls), # (B, 2)
        )

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 1, H, W) 灰度超声图像

        Returns:
            普通模式: seg_out (B,2,H,W), cls_out (B,2)
            DS 模式:  seg_list [6×(B,2,Hk,Wk)], cls_out (B,2)
        """
        skips = self.encoder(x)
        bottleneck = skips[-1]

        if self.deep_supervision:
            # decoder 返回 6 个输出，从高分辨率到低分辨率
            seg_list = self.decoder(skips)       # list of (B,2,Hk,Wk), k=0..5
        else:
            seg_out = self.decoder(skips)         # (B, 2, H, W)

        cls_out = self.class_head(bottleneck)

        if self.deep_supervision:
            return seg_list, cls_out
        return seg_out, cls_out

    # ── 便捷构造方法 ──────────────────────────────────────

    @classmethod
    def from_nnunet_checkpoint(
        cls,
        checkpoint_path: str,
        arch_kwargs: dict,
        num_classes_cls: int = 2,
        device: str = "cpu",
        deep_supervision: bool = False,
    ) -> "MultiTaskUNet":
        """
        从 nnUNet checkpoint 加载权重并构造多任务模型.

        Args:
            checkpoint_path: nnUNet checkpoint_best.pth 路径
            arch_kwargs:     从 plans.json 读取的 architecture 参数
            num_classes_cls: 分类类别数
            device:          加载设备
            deep_supervision: 启用深监督（decoder 返回 6 层输出）

        Returns:
            MultiTaskUNet 实例（已加载 encoder+decoder 权重）
        """
        # 1. 构造 nnUNet 原始模型
        nnunet_model = PlainConvUNet(
            input_channels=arch_kwargs.get("input_channels", 1),
            num_classes=arch_kwargs.get("num_classes", 2),
            n_stages=arch_kwargs["n_stages"],
            features_per_stage=arch_kwargs["features_per_stage"],
            conv_op=torch.nn.Conv2d,
            kernel_sizes=arch_kwargs["kernel_sizes"],
            strides=arch_kwargs["strides"],
            n_conv_per_stage=arch_kwargs["n_conv_per_stage"],
            n_conv_per_stage_decoder=arch_kwargs["n_conv_per_stage_decoder"],
            conv_bias=arch_kwargs.get("conv_bias", True),
            norm_op=torch.nn.InstanceNorm2d,
            norm_op_kwargs=arch_kwargs.get("norm_op_kwargs", {"eps": 1e-5, "affine": True}),
            dropout_op=None,
            dropout_op_kwargs=None,
            nonlin=torch.nn.LeakyReLU,
            nonlin_kwargs=arch_kwargs.get("nonlin_kwargs", {"inplace": True}),
        )

        # 2. 加载权重
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = ckpt.get("network_weights", ckpt)
        nnunet_model.load_state_dict(state, strict=True)

        # 3. 包装为多任务模型
        model = cls(nnunet_model, num_classes_cls=num_classes_cls,
                    deep_supervision=deep_supervision)
        model.to(device)
        return model

    @classmethod
    def from_multitask_checkpoint(
        cls,
        checkpoint_path: str,
        arch_kwargs: dict,
        num_classes_cls: int = 2,
        device: str = "cpu",
        deep_supervision: bool = False,
    ) -> "MultiTaskUNet":
        """从多任务 checkpoint 直接构造模型（不需要 nnU-Net 初始化权重）。

        checkpoint 可为 ``{"model_state_dict": ...}`` 或纯 state_dict。
        该路径与 ``from_nnunet_checkpoint`` + 多任务 state_dict 加载在数学上等价，
        但只需发布一个 403 MB 的 ``best_multitask.pth``。
        """
        nnunet_model = PlainConvUNet(
            input_channels=arch_kwargs.get("input_channels", 1),
            num_classes=arch_kwargs.get("num_classes", 2),
            n_stages=arch_kwargs["n_stages"],
            features_per_stage=arch_kwargs["features_per_stage"],
            conv_op=torch.nn.Conv2d,
            kernel_sizes=arch_kwargs["kernel_sizes"],
            strides=arch_kwargs["strides"],
            n_conv_per_stage=arch_kwargs["n_conv_per_stage"],
            n_conv_per_stage_decoder=arch_kwargs["n_conv_per_stage_decoder"],
            conv_bias=arch_kwargs.get("conv_bias", True),
            norm_op=torch.nn.InstanceNorm2d,
            norm_op_kwargs=arch_kwargs.get("norm_op_kwargs", {"eps": 1e-5, "affine": True}),
            dropout_op=None,
            dropout_op_kwargs=None,
            nonlin=torch.nn.LeakyReLU,
            nonlin_kwargs=arch_kwargs.get("nonlin_kwargs", {"inplace": True}),
        )
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt.get("network_weights", ckpt))
        model = cls(nnunet_model, num_classes_cls=num_classes_cls,
                    deep_supervision=deep_supervision)
        model.load_state_dict(state, strict=True)
        model.to(device)
        return model

    # ── 推理辅助方法 ────────────────────────────────────

    def _pad_to_divisible(self, x: torch.Tensor, divisor: int = 64) -> tuple[torch.Tensor, tuple[int, int]]:
        """将 H, W 填充到 divisor 的整数倍，返回填充后的张量和原始尺寸"""
        _, _, h, w = x.shape
        pad_h = (divisor - h % divisor) % divisor
        pad_w = (divisor - w % divisor) % divisor
        if pad_h == 0 and pad_w == 0:
            return x, (h, w)
        # 右侧和下侧反射填充（超声图像常用，不会引入黑色边缘）
        padded = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return padded, (h, w)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> dict:
        """
        推理单张图像.

        Args:
            x: (1, 1, H, W) 单张灰度图像

        Returns:
            {
                "seg_prob":   (H, W)  病灶概率图 [0,1],
                "seg_mask":   (H, W)  二值 mask {0,1},
                "cls_prob":   float   恶性概率 [0,1],
                "cls_pred":   int     {0:良性, 1:恶性},
            }
        """
        self.eval()
        orig_hw = x.shape[2:]

        # 填充到 64 的整数倍（6 次下采样兼容）
        x_padded, (orig_h, orig_w) = self._pad_to_divisible(x)

        seg_out, cls_out = self.forward(x_padded)
        # DS 模式下取最高分辨率输出
        if isinstance(seg_out, list):
            seg_out = seg_out[0]

        # 裁剪回原始尺寸
        if x_padded.shape[2:] != orig_hw:
            seg_out = seg_out[:, :, :orig_h, :orig_w]

        # 分割后处理
        seg_prob = torch.softmax(seg_out, dim=1)[0, 1]     # 取病灶通道
        seg_mask = (seg_prob > 0.5).long()

        # 分类后处理
        cls_prob = torch.softmax(cls_out, dim=1)[0, 1].item()
        cls_pred = int(cls_prob > 0.5)

        return {
            "seg_prob": seg_prob,
            "seg_mask": seg_mask,
            "cls_prob": cls_prob,
            "cls_pred": cls_pred,
        }


# ── 测试 ──────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== MultiTaskUNet 测试 ===")

    # 模拟 arch_kwargs（从 plans.json 提取）
    arch_kwargs = {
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

    ckpt_path = (
        r"D:\breast\nnUNet_data\nnUNet_results"
        r"\Dataset004_BUS-BRA_INV"
        r"\nnUNetTrainer_patience15__nnUNetPlans__2d"
        r"\fold_1\checkpoint_best.pth"
    )

    try:
        model = MultiTaskUNet.from_nnunet_checkpoint(ckpt_path, arch_kwargs, device="cpu")
        print(f"模型创建成功")
        print(f"  Encoder: {type(model.encoder).__name__}")
        print(f"  Decoder: {type(model.decoder).__name__}")
        print(f"  ClassHead: {model.class_head}")

        # 测试前向传播
        x = torch.randn(2, 1, 320, 384)
        seg, cls = model(x)
        print(f"\n前向传播:")
        print(f"  Input:      {tuple(x.shape)}")
        print(f"  Seg output: {tuple(seg.shape)}")
        print(f"  Cls output: {tuple(cls.shape)}")

        # 测试推理
        x_single = torch.randn(1, 1, 286, 383)
        result = model.predict(x_single)
        print(f"\n推理单张:")
        print(f"  seg_prob:  {tuple(result['seg_prob'].shape)}")
        print(f"  seg_mask:  {tuple(result['seg_mask'].shape)}")
        print(f"  cls_prob:  {result['cls_prob']:.4f}")
        print(f"  cls_pred:  {result['cls_pred']}")

        # 统计参数量
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n参数: 总量={total:,}  可训练={trainable:,}")

    except FileNotFoundError as e:
        print(f"跳过: checkpoint 不存在 ({e})")
    except Exception as e:
        print(f"错误: {type(e).__name__}: {e}")
