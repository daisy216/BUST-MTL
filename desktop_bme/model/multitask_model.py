import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_network_architectures.architectures.unet import PlainConvUNet


class MultiTaskUNet(nn.Module):

    def __init__(self, nnunet_model: PlainConvUNet, num_classes_cls: int = 2,
                 deep_supervision: bool = False):
        super().__init__()

        self.encoder = nnunet_model.encoder

        self.decoder = nnunet_model.decoder
        self.deep_supervision = deep_supervision
        if deep_supervision:
            self.decoder.deep_supervision = True

        bottleneck_channels = nnunet_model.encoder.stages[-1][-1].output_channels

        self.class_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(bottleneck_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes_cls),
        )

    def forward(self, x: torch.Tensor):
        skips = self.encoder(x)
        bottleneck = skips[-1]

        if self.deep_supervision:
            seg_list = self.decoder(skips)
        else:
            seg_out = self.decoder(skips)

        cls_out = self.class_head(bottleneck)

        if self.deep_supervision:
            return seg_list, cls_out
        return seg_out, cls_out


    @classmethod
    def from_nnunet_checkpoint(
        cls,
        checkpoint_path: str,
        arch_kwargs: dict,
        num_classes_cls: int = 2,
        device: str = "cpu",
        deep_supervision: bool = False,
    ) -> "MultiTaskUNet":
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
        state = ckpt.get("network_weights", ckpt)
        nnunet_model.load_state_dict(state, strict=True)

        model = cls(nnunet_model, num_classes_cls=num_classes_cls,
                    deep_supervision=deep_supervision)
        model.to(device)
        return model


    def _pad_to_divisible(self, x: torch.Tensor, divisor: int = 64) -> tuple[torch.Tensor, tuple[int, int]]:
        _, _, h, w = x.shape
        pad_h = (divisor - h % divisor) % divisor
        pad_w = (divisor - w % divisor) % divisor
        if pad_h == 0 and pad_w == 0:
            return x, (h, w)
        padded = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return padded, (h, w)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> dict:
        self.eval()
        orig_hw = x.shape[2:]

        x_padded, (orig_h, orig_w) = self._pad_to_divisible(x)

        seg_out, cls_out = self.forward(x_padded)
        if isinstance(seg_out, list):
            seg_out = seg_out[0]

        if x_padded.shape[2:] != orig_hw:
            seg_out = seg_out[:, :, :orig_h, :orig_w]

        seg_prob = torch.softmax(seg_out, dim=1)[0, 1]
        seg_mask = (seg_prob > 0.5).long()

        cls_prob = torch.softmax(cls_out, dim=1)[0, 1].item()
        cls_pred = int(cls_prob > 0.5)

        return {
            "seg_prob": seg_prob,
            "seg_mask": seg_mask,
            "cls_prob": cls_prob,
            "cls_pred": cls_pred,
        }
