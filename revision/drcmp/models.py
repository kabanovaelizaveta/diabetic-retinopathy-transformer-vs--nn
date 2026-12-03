"""Three models with an IDENTICAL classification head and MC-Dropout layer.

  densenet121        DenseNet121 -> GAP -> head                (baseline, no attention)
  densenet121_acbam  DenseNet121 -> BN -> AdaptiveCBAM x2 -> GAP -> head
  swin_tiny          Swin-Tiny (patch 4, window 7) -> pooled -> head

head = Linear(F, 256) -> ReLU -> Dropout(p) -> Linear(256, 5)

The head Dropout is the ONLY stochastic layer used for MC-Dropout in every
model (answers Reviewer 2, point 4).  Swin's drop-path is used for training
regularisation only and is inactive at inference (model.eval()).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAMES = ("densenet121", "densenet121_acbam", "swin_tiny")


class AdaptiveCBAM(nn.Module):
    """CBAM (Woo et al., 2018) whose output is scaled by a variance-based factor.

    For a feature map X in R^{B x C x H x W}:
      s      = clip(1 + mean_c Var_{h,w}(X), 1, 2)            (per sample)
      M_c    = sigmoid(MLP(AvgPool(X)) + MLP(MaxPool(X)))    (channel attention)
      X'     = s * M_c * X
      M_s    = sigmoid(conv7x7([mean_c X'; max_c X']))         (spatial attention)
      X''    = s * M_s * X'

    Differences from the original Keras code (documented for the paper):
      * s is computed per sample instead of per batch, so a prediction no
        longer depends on the other images in the batch;
      * the MLP output is not passed through a sigmoid twice.
    """

    def __init__(self, channels: int, ratio: int = 8, kernel: int = 7):
        super().__init__()
        hidden = max(1, channels // ratio)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, channels))
        self.spatial = nn.Conv2d(2, 1, kernel, padding=kernel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        s = torch.clamp(1.0 + x.float().var(dim=(2, 3)).mean(dim=1), 1.0, 2.0)
        s = s.to(x.dtype).view(b, 1, 1, 1)
        ca = torch.sigmoid(self.mlp(x.mean(dim=(2, 3))) + self.mlp(x.amax(dim=(2, 3))))
        x = x * ca.view(b, c, 1, 1) * s
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True),
                                                   x.amax(1, keepdim=True)], dim=1)))
        return x * sa * s


def make_head(in_features: int, num_classes: int = 5, dropout: float = 0.3) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_features, 256), nn.ReLU(inplace=True),
                         nn.Dropout(dropout), nn.Linear(256, num_classes))


class DRModel(nn.Module):
    def __init__(self, name: str, num_classes: int = 5, dropout: float = 0.3,
                 pretrained: bool = True, drop_path: float = 0.1):
        super().__init__()
        import timm
        if name not in MODEL_NAMES:
            raise ValueError(f"unknown model {name}; choose from {MODEL_NAMES}")
        self.name = name
        if name.startswith("densenet121"):
            self.backbone = timm.create_model("densenet121", pretrained=pretrained, num_classes=0,
                                              global_pool="")
            feat = self.backbone.num_features  # 1024
        else:
            self.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=pretrained,
                                              num_classes=0, drop_path_rate=drop_path)
            feat = self.backbone.num_features  # 768
        if name == "densenet121_acbam":
            self.neck = nn.Sequential(nn.BatchNorm2d(feat), AdaptiveCBAM(feat), AdaptiveCBAM(feat))
        else:
            self.neck = nn.Identity()
        self.head = make_head(feat, num_classes, dropout)

    # -- parts ---------------------------------------------------------------
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic pooled features (B, F)."""
        if self.name.startswith("densenet121"):
            fmap = self.backbone.forward_features(x)          # (B, 1024, 7, 7)
            fmap = self.neck(fmap)
            return F.adaptive_avg_pool2d(fmap, 1).flatten(1)
        return self.backbone(x)                                 # (B, 768) pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def new_parameters(self):
        """Parameters trained from scratch (stage 1)."""
        return list(self.neck.parameters()) + list(self.head.parameters())

    def set_backbone_trainable(self, flag: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = flag

    # -- gradient-based explanation target ------------------------------------
    def cam_target_layer(self) -> nn.Module:
        """Last spatial layer used by Grad-CAM for BOTH families (after attention for ACBAM)."""
        if self.name == "densenet121_acbam":
            return self.neck[-1]
        if self.name == "densenet121":
            return self.backbone.features[-1]
        return self.backbone.layers[-1].blocks[-1].norm2


def enable_mc_dropout(model: DRModel) -> None:
    """Everything in eval mode except the head Dropout."""
    model.eval()
    for m in model.head.modules():
        if isinstance(m, nn.Dropout):
            m.train()
