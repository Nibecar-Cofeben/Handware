"""Etapa 1 de Handware v2: Mini-CNN de orientacion (0/90/180/270) e inclinacion fina (-45..+45 deg).

Entrada: tensor float32 (B, 3, 256, 256) RGB en [0.0, 1.0], letterbox manteniendo aspect ratio
         con relleno de mediana de bordes (nunca estirar la imagen).
Salida ONNX:
  - rot_probs: (B, 4) float32 softmax sobre rotaciones horarias necesarias {0, 90, 180, 270} deg.
  - rem_cw:    (B, 1) float32 angulo horario restante fino en (-45, +45) deg.
               Convencion exacta de engine.js: deskewDeg = -rem_cw.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConvBlock(nn.Module):
    """Bloque convolucional separable en profundidad con residual opcional."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.use_res = (in_ch == out_ch and stride == 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.dw(x)))
        h = self.bn2(self.pw(h))
        if self.use_res:
            h = h + x
        return self.act(h)


class HandwareOrientNet(nn.Module):
    def __init__(self, base: int = 24, dropout: float = 0.20):
        super().__init__()
        c1 = base           # 24
        c2 = base * 2       # 48
        c3 = base * 4       # 96
        c4 = base * 6       # 144
        c5 = base * 8       # 192

        # 256 -> 128
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            DSConvBlock(c1, c1),
        )
        # 128 -> 64
        self.enc2 = nn.Sequential(
            DSConvBlock(c1, c2, stride=2),
            DSConvBlock(c2, c2),
        )
        # 64 -> 32
        self.enc3 = nn.Sequential(
            DSConvBlock(c2, c3, stride=2),
            DSConvBlock(c3, c3),
            DSConvBlock(c3, c3),
        )
        # 32 -> 16
        self.enc4 = nn.Sequential(
            DSConvBlock(c3, c4, stride=2),
            DSConvBlock(c4, c4),
            DSConvBlock(c4, c4),
        )
        # 16 -> 8
        self.enc5 = nn.Sequential(
            DSConvBlock(c4, c5, stride=2),
            DSConvBlock(c5, c5),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.grid2 = nn.AdaptiveAvgPool2d((2, 2))

        feat_dim = c5 * (1 + 1 + 4)  # 1152 con base=24
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, c5),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.rot_head = nn.Linear(c5, 4)
        self.tilt_head = nn.Linear(c5, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.enc2(h)
        h = self.enc3(h)
        h = self.enc4(h)
        h = self.enc5(h)

        feat = torch.cat([
            self.gap(h).flatten(1),
            self.gmp(h).flatten(1),
            self.grid2(h).flatten(1),
        ], dim=1)
        z = self.proj(feat)
        rot_logits = self.rot_head(z)
        rem_cw = 45.0 * torch.tanh(self.tilt_head(z))
        return rot_logits, rem_cw


class HandwareOrientOnnxWrapper(nn.Module):
    """Wrapper ONNX que emite (rot_probs, rem_cw)."""

    def __init__(self, core: HandwareOrientNet):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rot_logits, rem_cw = self.core(x)
        return F.softmax(rot_logits, dim=1), rem_cw
