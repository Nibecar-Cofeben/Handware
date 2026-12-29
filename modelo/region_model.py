"""Etapa 2 de Handware v2: Selector dedicado de regiones de texto (region_selector.onnx).

Entrada: tensor float32 (B, 3, H, W) RGB en [0.0, 1.0], con H y W multiplos de 32.
Salida ONNX (maps): tensor float32 (B, 3, H/2, W/2) en [0.0, 1.0] tras sigmoid:
  - Canal 0 (text_region):    probabilidad de renglon/bloque real de texto (manuscrito o titulo impreso).
                              Estrictamente 0 en sabanas, mesas, dedos, espirales, dibujos, stickers,
                              marcos de cajas, llaves matematicas, grillas y cuerpos impresos en minuscula.
  - Canal 1 (line_kernel):    nucleo encogido del renglon/bloque (separa renglones pegados y columnas).
  - Canal 2 (polarity_light): 1.0 si el texto es claro sobre fondo oscuro/color, 0.0 si oscuro sobre claro.

Arquitectura: U-Net Depthwise-Separable + Squeeze-and-Excitation (SE) + bottleneck 1/32 con LiteASPP.
Base=36 -> ~3.1-3.5 MB FP32 ONNX (campo receptivo de pagina entera para descartar fondos/dibujos).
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


class WideLiteASPP(nn.Module):
    """Contexto global multi-escala en el bottleneck 1/32."""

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


class HandwareRegionNet(nn.Module):
    def __init__(self, base: int = 36):
        super().__init__()
        c1 = base          # 36
        c2 = base * 2      # 72
        c3 = base * 4      # 144
        c4 = base * 6      # 216
        c5 = base * 7      # 252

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
            DSConvBlock(c3, c3, use_se=True),
            DSConvBlock(c3, c3, use_se=True),
        )
        # 1/8 -> 1/16
        self.enc4 = nn.Sequential(
            DSConvBlock(c3, c4, stride=2),
            DSConvBlock(c4, c4, use_se=True),
            DSConvBlock(c4, c4, use_se=True),
        )
        # 1/16 -> 1/32
        self.enc5 = nn.Sequential(
            DSConvBlock(c4, c5, stride=2),
            DSConvBlock(c5, c5, use_se=True),
            WideLiteASPP(c5),
        )

        self.up4 = UpFuse(c5, c4, c4, use_se=True)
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
        s5 = self.enc5(s4)

        d4 = self.up4(s5, s4)
        d3 = self.up3(d4, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        return self.head(d1)


class HandwareRegionOnnxWrapper(nn.Module):
    def __init__(self, core: HandwareRegionNet):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.core(x))
