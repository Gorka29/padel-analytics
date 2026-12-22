"""Modelos de mapa de calor de pelota de B-03 (T-140). `torch` se importa de forma perezosa (extra `gpu`).

Escritos desde cero, sin copiar código de terceros:
- `wasb`: una HRNet pequeña (4 ramas a 1, 1/2, 1/4 y 1/8 de resolución con fusión entre ramas) con la configuración de
  `wasb.yaml` de WASB (MIT) como referencia de tamaño (≈ 1,5 M de parámetros). Nunca se toca `models/unet2d*` (GPL-3.0).
- `tracknetv2`: UNet de bloques VGG (64-128-256-512, como el paper de TrackNetV2) con 9 o 12 canales de entrada.

Los dos devuelven **logits** `(B, 3, H, W)` (un mapa por fotograma de la ventana; sólo el central se usa en inferencia).
`wbce` es la pérdida de TrackNetV2 (BCE ponderada por la propia predicción) calculada desde logits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from padel.detection.ball_heatmap import SIGMA_ORIGINAL_PX

WASB_CHANNELS = (16, 32, 64, 128)
WASB_PARAMS_REF = 1_500_000


def _torch():
    import torch  # perezoso: sólo en el PC con GPU

    return torch


def build_wasb(in_channels: int = 9, out_channels: int = 3):
    """HRNet pequeña: stem de 2 convoluciones, 3 etapas de fusión (2, 3 y 4 ramas) y una convolución 1×1 final."""
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional

    def conv_bn(i: int, o: int, k: int = 3, s: int = 1):
        return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o))

    class Basic(nn.Module):
        def __init__(self, c: int):
            super().__init__()
            self.a, self.b = conv_bn(c, c), conv_bn(c, c)

        def forward(self, x):
            return F.relu(x + self.b(F.relu(self.a(x))))

    class Fuse(nn.Module):
        """Fusión de HRNet: cada salida suma todas las entradas llevadas a su resolución y canales."""

        def __init__(self, cin: tuple[int, ...], cout: tuple[int, ...]):
            super().__init__()
            self.n_out = len(cout)
            self.ops = nn.ModuleList()
            for j in range(len(cout)):
                row = nn.ModuleList()
                for i in range(len(cin)):
                    if i == j:
                        row.append(nn.Identity())
                    elif i > j:  # más baja resolución → subir: 1×1 y ampliar
                        row.append(conv_bn(cin[i], cout[j], 1))
                    else:  # más alta → bajar con convoluciones de paso 2
                        steps = []
                        for k in range(j - i):
                            last = k == j - i - 1
                            steps.append(conv_bn(cin[i], cout[j] if last else cin[i], 3, 2))
                            if not last:
                                steps.append(nn.ReLU(inplace=True))
                        row.append(nn.Sequential(*steps))
                self.ops.append(row)

        def forward(self, xs):
            outs = []
            for j in range(self.n_out):
                acc = None
                for i, x in enumerate(xs):
                    y = self.ops[j][i](x)
                    if i > j:
                        y = F.interpolate(y, size=xs[j].shape[-2:], mode="bilinear", align_corners=False)
                    acc = y if acc is None else acc + y
                outs.append(F.relu(acc))
            return outs

    class Stage(nn.Module):
        def __init__(self, cin: tuple[int, ...], cout: tuple[int, ...], blocks: int = 2):
            super().__init__()
            self.branches = nn.ModuleList([nn.Sequential(*[Basic(c) for _ in range(blocks)]) for c in cin])
            self.fuse = Fuse(cin, cout)

        def forward(self, xs):
            return self.fuse([b(x) for b, x in zip(self.branches, xs, strict=True)])

    class WASB(nn.Module):
        def __init__(self):
            super().__init__()
            c = WASB_CHANNELS
            self.stem = nn.Sequential(conv_bn(in_channels, 64), nn.ReLU(inplace=True), conv_bn(64, 64), nn.ReLU(inplace=True))
            self.to_c0 = nn.Sequential(conv_bn(64, c[0], 1), nn.ReLU(inplace=True))
            self.down1 = nn.Sequential(conv_bn(64, c[1], 3, 2), nn.ReLU(inplace=True))
            self.s2 = Stage(c[:2], c[:3])  # 2 ramas → 3
            self.s3 = Stage(c[:3], c, blocks=3)  # → 4 ramas (3 bloques: ajusta el total a ≈ 1,4 M)
            self.s4 = Stage(c, c[:1])  # → sólo la de más resolución
            self.head = nn.Conv2d(c[0], out_channels, 1)
            self.in_channels, self.out_channels = in_channels, out_channels

        def forward(self, x):
            h, w = x.shape[-2:]
            y = self.stem(x)
            xs = [self.to_c0(y), self.down1(y)]
            xs = self.s2(xs)
            xs = self.s3(xs)
            xs = self.s4(xs)
            out = self.head(xs[0])
            return out if out.shape[-2:] == (h, w) else F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)

    return WASB()


def build_tracknetv2(in_channels: int = 9, out_channels: int = 3):
    """UNet de bloques VGG de TrackNetV2: codificador 64-128-256-512, decodificador simétrico con concatenaciones."""
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional

    def block(i: int, o: int, n: int):
        layers: list[Any] = []
        for k in range(n):
            layers += [nn.Conv2d(i if k == 0 else o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    class UNetVGG(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.e3 = block(in_channels, 64, 2), block(64, 128, 2), block(128, 256, 3)
            self.bott = block(256, 512, 3)
            self.d3, self.d2, self.d1 = block(512 + 256, 256, 3), block(256 + 128, 128, 2), block(128 + 64, 64, 2)
            self.head = nn.Conv2d(64, out_channels, 1)
            self.in_channels, self.out_channels = in_channels, out_channels

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(F.max_pool2d(e1, 2))
            e3 = self.e3(F.max_pool2d(e2, 2))
            b = self.bott(F.max_pool2d(e3, 2))

            def up(t, ref):
                return F.interpolate(t, size=ref.shape[-2:], mode="nearest")

            d3 = self.d3(torch.cat([up(b, e3), e3], 1))
            d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
            d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
            return self.head(d1)

    return UNetVGG()


def build_model(kind: str, in_channels: int = 9, out_channels: int = 3):
    """`kind`: `wasb` o `tracknetv2` (con fondo mediano: `in_channels = 12`)."""
    if kind == "wasb":
        return build_wasb(in_channels, out_channels)
    if kind == "tracknetv2":
        return build_tracknetv2(in_channels, out_channels)
    raise ValueError(f"modelo de mapa de calor desconocido: {kind!r}")


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def wbce(logits, target):
    """BCE ponderada de TrackNetV2: `−[(1−ŷ)²·y·log ŷ + ŷ²·(1−y)·log(1−ŷ)]`, media sobre píxeles, desde logits.

    Se calcula en FP32 con `logsigmoid` (estable con AMP): `log ŷ = logsigmoid(x)`, `log(1−ŷ) = logsigmoid(−x)`.
    """
    torch = _torch()
    x = logits.float()
    y = target.float()
    p = torch.sigmoid(x)
    loss = -((1 - p) ** 2 * y * torch.nn.functional.logsigmoid(x) + p**2 * (1 - y) * torch.nn.functional.logsigmoid(-x))
    return loss.mean()


# --- especificación de los candidatos de B-03 ----------------------------------------------------------------------
@dataclass(frozen=True)
class Spec:
    """Un candidato de la tabla del diseño: tipo, resolución de entrada `(alto, ancho)` y fondo mediano opcional."""

    name: str
    kind: str  # wasb | tracknetv2 | yolo
    height: int
    width: int
    bg: bool = False

    @property
    def in_channels(self) -> int:
        return 3 if self.kind == "yolo" else (12 if self.bg else 9)

    @property
    def temporal(self) -> bool:
        return self.kind != "yolo"

    @property
    def dirname(self) -> str:
        return self.name.replace("@", "-")

    @property
    def sigma(self) -> float:
        """σ de la diana en píxeles de entrada: 7,5 px de 1080p × escala (2 px a 288×512, 4 px a 576×1024)."""
        return SIGMA_ORIGINAL_PX * min(self.width / 1920.0, self.height / 1080.0)


SPECS: dict[str, Spec] = {
    s.name: s
    for s in (
        Spec("wasb@288x512", "wasb", 288, 512),
        Spec("tracknetv2@288x512", "tracknetv2", 288, 512),
        Spec("yolo11s@1280", "yolo", 736, 1280),  # letterbox 1280×720 → 1280×736 (múltiplo de 32)
        Spec("tracknetv2bg@288x512", "tracknetv2", 288, 512, bg=True),
        Spec("wasb@576x1024", "wasb", 576, 1024),
    )
}


def get_spec(name: str) -> Spec:
    try:
        return SPECS[name]
    except KeyError:
        raise ValueError(f"modelo desconocido {name!r} (candidatos: {', '.join(SPECS)})") from None


def small_box_init(net, decay: float = 0.7) -> None:
    """Sesgo de la rama de cajas de YOLO para que las cajas iniciales midan ≈ 1 paso (8 px a P3) por lado.

    Sin preentrenar (C3) y con una pelota de ≈ 7 px, las cajas iniciales de Ultralytics (≈ 7,5 pasos por lado) tienen un
    CIoU ≤ 0 con la caja real: el asignador no encuentra ningún positivo (`box_loss = dfl_loss = 0`, medido) y la red nunca
    arranca. Con el sesgo `−decay·k` en el bin `k` de la DFL, la distancia esperada es ≈ 1 bin. Es una inicialización, no
    toca la pérdida ni sus hiperparámetros."""
    import torch

    head = net.model[-1]
    for branch in head.cv2:
        conv = branch[-1]
        with torch.no_grad():
            conv.bias.view(4, head.reg_max)[:] = -decay * torch.arange(head.reg_max, dtype=conv.bias.dtype)


def build_net(spec: Spec):
    """Red sin pesos preentrenados. YOLO: `DetectionModel` desde `yolo11s.yaml` con 1 clase (C3: no se carga ningún `.pt`)."""
    if spec.kind == "yolo":
        from ultralytics.cfg import get_cfg  # perezoso: extra `gpu`, AGPL (ADR-006)
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import DEFAULT_CFG

        net = DetectionModel("yolo11s.yaml", ch=3, nc=1, verbose=False)
        net.args = get_cfg(DEFAULT_CFG)  # hiperparámetros de pérdida por defecto de Ultralytics
        net.names = {0: "ball"}
        small_box_init(net)
        return net
    return build_model(spec.kind, spec.in_channels)
