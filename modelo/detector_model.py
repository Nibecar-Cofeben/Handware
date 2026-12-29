"""Modelo 1 de Handware: Detector neuronal multi-escala de letras y espacios (estilo CRAFT compacto).

Entrada: tensor float32 (B, 3, H, W) RGB en [0.0, 1.0], con H y W múltiplos de 16.
Salida:  tensor float32 (B, 3, H/2, W/2) en [0.0, 1.0] (tras sigmoid):
  - Canal 0 (region):   mapa de calor de cada carácter (cualquier tamaño/inclinación/polaridad; 0 en dibujos/stickers/renglones).
  - Canal 1 (center):   pico compacto del centro de cada carácter (separa letras pegadas).
  - Canal 2 (affinity): puente entre letras consecutivas de la MISMA palabra (0 en espacios reales).

Arquitectura: Depthwise-Separable U-Net + cuello multi-escala dilatado (ASPP-lite).
~320k parámetros (~1.3 MB ONNX), rápido en WASM single-thread (<200 ms a 768px).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConvBlock(nn.Module):
    """Bloque convolucional separable en profundidad (rápido en CPU/WASM)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=dilation,
            dilation=dilation, groups=in_ch, bias=False,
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


class LiteASPP(nn.Module):
    """Contexto multi-escala en el bottleneck (ve desde letras de 10px hasta títulos gigantes de 240px y dibujos grandes)."""

    def __init__(self, ch: int):
        super().__init__()
        mid = ch // 3
        self.b1 = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.b2 = DSConvBlock(ch, mid, stride=1, dilation=2)
        self.b3 = DSConvBlock(ch, mid, stride=1, dilation=4)
        self.b4 = DSConvBlock(ch, mid, stride=1, dilation=6)
        self.gpool = nn.Sequential(
            nn.Conv2d(ch, mid, 1, bias=False),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 5, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gp = self.gpool(x.mean(dim=(2, 3), keepdim=True))
        gp = F.interpolate(gp, size=x.shape[-2:], mode="nearest")
        return self.fuse(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x), gp], dim=1))


class UpFuse(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = DSConvBlock(in_ch + skip_ch, out_ch)
        self.conv2 = DSConvBlock(out_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class HandwareDetectorNet(nn.Module):
    def __init__(self, base: int = 24):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 6  # 24, 48, 96, 144

        # 1/1 -> 1/2
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            DSConvBlock(c1, c1),
        )
        # 1/2 -> 1/4
        self.enc2 = nn.Sequential(
            DSConvBlock(c1, c2, stride=2),
            DSConvBlock(c2, c2),
        )
        # 1/4 -> 1/8
        self.enc3 = nn.Sequential(
            DSConvBlock(c2, c3, stride=2),
            DSConvBlock(c3, c3),
            DSConvBlock(c3, c3),
        )
        # 1/8 -> 1/16
        self.enc4 = nn.Sequential(
            DSConvBlock(c3, c4, stride=2),
            DSConvBlock(c4, c4),
            LiteASPP(c4),
        )

        # Decoder 1/16 -> 1/8 -> 1/4 -> 1/2
        self.up3 = UpFuse(c4, c3, c3)
        self.up2 = UpFuse(c3, c2, c2)
        self.up1 = UpFuse(c2, c1, c1)

        # Cabeza de 3 mapas: [region, center, affinity]
        self.head = nn.Sequential(
            DSConvBlock(c1, c1),
            nn.Conv2d(c1, 3, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.stem(x)   # 1/2
        s2 = self.enc2(s1)  # 1/4
        s3 = self.enc3(s2)  # 1/8
        s4 = self.enc4(s3)  # 1/16

        d3 = self.up3(s4, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        return self.head(d1)  # logits en entrenamiento; sigmoid en inferencia/ONNX


class HandwareDetectorOnnxWrapper(nn.Module):
    """Envuelve la red aplicando sigmoid en la salida para exportación ONNX directa."""

    def __init__(self, core: HandwareDetectorNet):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.core(x))
