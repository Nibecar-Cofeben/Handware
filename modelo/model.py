"""Arquitectura CNN v4 de embeddings vectoriales y losses métricas para Handware.

Entrada: tensor float32 (B, 1, 64, 64) en rango [0.0, 1.0].
Salida:  embedding L2-normalizado (B, emb_dim) con norma = 1.0 (por defecto emb_dim=128).

Diseño v4 (combina lo mejor de v2 y v3, <= 4.5 MB ONNX, más rápida que v2 en WASM):
- CoordConv interno (x, y, r) en entrada sin cambiar contrato (B, 1, 64, 64): conciencia espacial exacta
  para distinguir barras/arcos por altura y lado (E/F/T/L, C/L, O/D, P/B/R, U/V/J, 6/9).
- Downsampling 100% con MaxPool2d(2) (preserva trazos finos de lápiz de 1px sobre fondo negro y aporta
  invariancia local a pequeños desplazamientos de escritura disgráfica).
- Bloques residuales con atención de canal Squeeze-and-Excitation (SE).
- Cabeza espacial 2x2 AvgPool + 2x2 MaxPool (geometría de 4 cuadrantes robusta a shifts, sin memorizar
  celdas finas 4x4) -> proyección L2-normalizada de 128 dimensiones.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(mid, ch, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3), keepdim=True)
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(s))))
        return x * s


class SEResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch, reduction=4)

        if in_ch == out_ch:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + self.shortcut(x))


class HandwareEmbeddingNet(nn.Module):
    def __init__(
        self,
        emb_dim: int = 128,
        dropout: float = 0.30,
        channels: tuple[int, int, int, int] = (32, 64, 112, 144),
        blocks: tuple[int, int, int, int] = (1, 1, 2, 1),
        spatial_ch: int = 0,  # mantenido por compatibilidad de firma
        input_size: int = 64,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.channels = tuple(channels)
        self.blocks = tuple(blocks)
        self.spatial_ch = spatial_ch
        self.input_size = int(input_size)

        ys = torch.linspace(-1.0, 1.0, self.input_size).view(1, 1, self.input_size, 1).expand(1, 1, self.input_size, self.input_size)
        xs = torch.linspace(-1.0, 1.0, self.input_size).view(1, 1, 1, self.input_size).expand(1, 1, self.input_size, self.input_size)
        rs = torch.sqrt(xs * xs + ys * ys)
        self.register_buffer("coords", torch.cat([xs, ys, rs], dim=1))

        c0, c1, c2, c3 = channels
        # Stem: 64x64 -> 32x32 preservando trazos de 1px con MaxPool2d
        stem_layers = [
            nn.Conv2d(4, c0, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
        ]
        for _ in range(blocks[0]):
            stem_layers.append(SEResBlock(c0, c0))
        self.stem = nn.Sequential(*stem_layers)

        self.stage2 = self._make_stage(c0, c1, blocks[1])  # 32 -> 16
        self.stage3 = self._make_stage(c1, c2, blocks[2])  # 16 -> 8
        self.stage4 = self._make_stage(c2, c3, blocks[3])  # 8 -> 4

        self.drop2d = nn.Dropout2d(p=0.06)
        self.avg2 = nn.AdaptiveAvgPool2d((2, 2))
        self.max2 = nn.AdaptiveMaxPool2d((2, 2))

        feat_dim = c3 * 2 * 2 * 2  # 2x2 avg + 2x2 max = 8 * c3
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
        )

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, num_blocks: int) -> nn.Sequential:
        layers = [SEResBlock(in_ch, out_ch)]
        for _ in range(num_blocks - 1):
            layers.append(SEResBlock(out_ch, out_ch))
        layers.append(nn.MaxPool2d(2))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = torch.cat([x, self.coords.expand(b, -1, -1, -1)], dim=1)
        h = self.stem(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.drop2d(h)
        h = self.stage4(h)
        feat = torch.cat([self.avg2(h).flatten(1), self.max2(h).flatten(1)], dim=1)
        emb = self.head(feat)
        return F.normalize(emb, p=2, dim=1)


class SubCenterCosFaceLoss(nn.Module):
    """CosFace con sub-centros por clase para respetar variantes (2 formas de J, serif vs manuscrita,
    múltiples subtipos de _NOISE_)."""

    def __init__(
        self,
        emb_dim: int = 128,
        num_classes: int = 38,
        sub_centers: int = 5,
        scale: float = 15.0,
        margin: float = 0.20,
        label_smoothing: float = 0.07,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.sub_centers = sub_centers
        self.scale = scale
        self.margin = margin
        self.label_smoothing = label_smoothing

        self.weight = nn.Parameter(torch.empty(num_classes * sub_centers, emb_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cos_all = F.linear(emb, w_norm).view(-1, self.num_classes, self.sub_centers)
        cos_cls = cos_all.max(dim=2).values

        one_hot = torch.zeros_like(cos_cls)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = self.scale * (cos_cls - one_hot * self.margin)
        return F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)


class LocalPositiveTripletLoss(nn.Module):
    """Triplet loss coseno con negativo más difícil y positivo semi-local.

    Excluye _NOISE_ como ancla positiva (evita colapsar rayas/manchas/espirales en un punto),
    pero MANTIENE _NOISE_ como negativo duro para todas las clases de caracteres.
    """

    def __init__(self, margin: float = 0.26, noise_idx: int = -1):
        super().__init__()
        self.margin = margin
        self.noise_idx = noise_idx

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        sim = emb @ emb.t()
        dist = torch.clamp(1.0 - sim, min=0.0, max=2.0)

        n = emb.size(0)
        labels_col = labels.view(-1, 1)
        same_mask = labels_col.eq(labels_col.t())
        eye = torch.eye(n, dtype=torch.bool, device=emb.device)
        pos_mask = same_mask & ~eye
        neg_mask = ~same_mask

        dist_neg = dist.masked_fill(~neg_mask, float("inf"))
        hardest_neg, _ = dist_neg.min(dim=1)

        dist_pos = dist.masked_fill(~pos_mask, float("inf"))
        k_pos = min(2, max(1, n - 1))
        topk_pos, _ = torch.topk(dist_pos, k=k_pos, dim=1, largest=False)
        valid_pos = torch.isfinite(topk_pos)
        pos_count = valid_pos.sum(dim=1)
        safe_pos = torch.where(valid_pos, topk_pos, torch.zeros_like(topk_pos))
        local_pos = safe_pos.sum(dim=1) / torch.clamp(pos_count, min=1).float()

        valid_anchor = (pos_count > 0) & torch.isfinite(hardest_neg)
        if self.noise_idx >= 0:
            valid_anchor = valid_anchor & (labels != self.noise_idx)
        if not valid_anchor.any():
            return emb.sum() * 0.0

        losses = F.relu(local_pos[valid_anchor] - hardest_neg[valid_anchor] + self.margin)
        return losses.mean()
