"""Etapa 3 de Handware v2: Divisor dedicado de letras y espacios (letter_splitter.onnx).

Corre EXCLUSIVAMENTE sobre recortes/tiras normalizadas de texto aprobados por Etapa 2
(altura de letra normalizada ~48 px). Toda su capacidad se dedica a separar letras pegadas,
mantener unidos trazos partidos (E/H/T/Ñ/I) y detectar espacios reales entre palabras.

Entrada: tensor float32 (B, 3, H, W) RGB en [0.0, 1.0], con H y W multiplos de 16.
Salida ONNX (heatmaps): tensor float32 (B, 3, H/2, W/2) en [0.0, 1.0] tras sigmoid:
  - Canal 0 (char_region):   cuerpo de cada caracter (0 en renglones/subrayados/bordes).
  - Canal 1 (char_center):   pico central compacto y angosto en X (separa letras pegadas).
  - Canal 2 (word_affinity): puente horizontal entre letras de la MISMA palabra (0 en espacios).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, 1, bias=True)
        self.fc2 = nn.Conv2d(mid, ch, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3), keepdim=True)
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(s))))
        return x * s


class DSConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1, use_se: bool = False):
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=dilation,
            dilation=dilation, groups=in_ch, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch, reduction=4) if use_se else nn.Identity()
        self.act = nn.SiLU(inplace=True)
        self.use_res = (in_ch == out_ch and stride == 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.dw(x)))
        h = self.se(self.bn2(self.pw(h)))
        if self.use_res:
            h = h + x
        return self.act(h)


class LiteASPP(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        mid = ch // 4
        self.b1 = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.b2 = DSConvBlock(ch, mid, dilation=2)
        self.b3 = DSConvBlock(ch, mid, dilation=4)
        self.b4 = DSConvBlock(ch, mid, dilation=6)
        self.gp = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.SiLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 5, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gp(x.mean(dim=(2, 3), keepdim=True))
        g = F.interpolate(g, size=x.shape[-2:], mode="nearest")
        return self.fuse(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x), g], dim=1))


class UpFuse(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, use_se: bool = False):
        super().__init__()
        self.c1 = DSConvBlock(in_ch + skip_ch, out_ch, use_se=use_se)
        self.c2 = DSConvBlock(out_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.c2(self.c1(torch.cat([x, skip], dim=1)))


class HandwareSplitterNet(nn.Module):
    def __init__(self, base: int = 36):
        super().__init__()
        c1 = base          # 36
        c2 = base * 2      # 72
        c3 = base * 4      # 144
        c4 = base * 6      # 216

        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            DSConvBlock(c1, c1),
        )
        self.enc2 = nn.Sequential(
            DSConvBlock(c1, c2, stride=2),
            DSConvBlock(c2, c2),
        )
        self.enc3 = nn.Sequential(
            DSConvBlock(c2, c3, stride=2),
            DSConvBlock(c3, c3, use_se=True),
            DSConvBlock(c3, c3, use_se=True),
        )
        self.enc4 = nn.Sequential(
            DSConvBlock(c3, c4, stride=2),
            DSConvBlock(c4, c4, use_se=True),
            LiteASPP(c4),
        )

        self.up3 = UpFuse(c4, c3, c3, use_se=True)
        self.up2 = UpFuse(c3, c2, c2)
        self.up1 = UpFuse(c2, c1, c1)

        self.head = nn.Sequential(
            DSConvBlock(c1, c1),
            nn.Conv2d(c1, 3, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.stem(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        d3 = self.up3(s4, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        return self.head(d1)


class HandwareSplitterOnnxWrapper(nn.Module):
    def __init__(self, core: HandwareSplitterNet):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.core(x))
