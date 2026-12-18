"""Procedural Gaussian-splat artwork for the GUI hero panel.

A fixed cloud of soft, coloured blobs is revealed coarse-to-fine as the
pipeline advances, the same way a 3DGS model densifies during training.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image

INK = (21, 18, 28)
SPLAT_COLORS = [
    (139, 224, 208),  # seafoam
    (245, 158, 123),  # peach
    (196, 155, 255),  # lavender
    (242, 203, 128),  # amber
    (122, 170, 255),  # cornflower
]


@dataclass(frozen=True)
class _Blob:
    x: float  # in units of panel height, relative to centre
    y: float
    sigma: float  # in units of panel height
    color: tuple[int, int, int]
    alpha: float


class SplatField:
    def __init__(self, count: int = 900, seed: int = 11) -> None:
        rng = random.Random(seed)
        blobs: list[_Blob] = []
        for i in range(count):
            if i < count * 0.82:
                # Dense subject: a squashed orbital cloud around the centre.
                r = abs(rng.gauss(0.0, 1.0)) ** 0.9 * 0.24
                a = rng.uniform(0.0, 2.0 * math.pi)
                x = r * math.cos(a) * 1.35
                y = r * math.sin(a) * 0.75 + 0.03
                sigma = rng.uniform(0.006, 0.034) * (1.3 - r * 2.0)
            else:
                # Sparse floaters drifting across the wide panel.
                x = rng.uniform(-1.6, 1.6)
                y = rng.uniform(-0.42, 0.42)
                sigma = rng.uniform(0.004, 0.018)
            base = SPLAT_COLORS[rng.randrange(len(SPLAT_COLORS))]
            jitter = rng.uniform(0.82, 1.08)
            color = tuple(min(255, int(c * jitter)) for c in base)
            sigma = max(0.004, sigma)
            # Large splats stay translucent so the fine detail reads through them.
            alpha = rng.uniform(0.3, 0.8) * min(1.0, 0.012 / sigma + 0.25)
            blobs.append(_Blob(x, y, sigma, color, alpha))
        # Coarse-to-fine: big soft splats appear first, fine detail last.
        blobs.sort(key=lambda b: -(b.sigma * rng.uniform(0.6, 1.4)))
        self.blobs = blobs
        self._kernels: dict[int, np.ndarray] = {}

    def _kernel(self, radius: int) -> np.ndarray:
        k = self._kernels.get(radius)
        if k is None:
            ax = np.arange(-3 * radius, 3 * radius + 1, dtype=np.float32)
            xx, yy = np.meshgrid(ax, ax)
            k = np.exp(-(xx**2 + yy**2) / (2.0 * radius * radius)).astype(np.float32)
            self._kernels[radius] = k
        return k

    def render(self, width: int, height: int, progress: float, dim: float = 1.0) -> Image.Image:
        width, height = max(8, width), max(8, height)
        img = np.empty((height, width, 3), dtype=np.float32)
        # Background: ink with a faint lift towards the centre.
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        d = np.sqrt(((xx - width / 2) / (width * 0.6)) ** 2 + ((yy - height / 2) / (height * 0.9)) ** 2)
        lift = np.clip(1.0 - d, 0.0, 1.0)[..., None] * np.array([12, 9, 18], dtype=np.float32)
        img[:] = np.array(INK, dtype=np.float32) + lift

        p = max(0.0, min(1.0, progress))
        visible = int(len(self.blobs) * (0.15 + 0.85 * p))
        cx, cy = width / 2.0, height / 2.0
        for b in self.blobs[:visible]:
            r = max(1, int(b.sigma * height))
            k = self._kernel(r)
            px, py = int(cx + b.x * height), int(cy + b.y * height)
            half = k.shape[0] // 2
            x0, y0 = px - half, py - half
            x1, y1 = x0 + k.shape[1], y0 + k.shape[0]
            sx0, sy0 = max(0, -x0), max(0, -y0)
            sx1 = k.shape[1] - max(0, x1 - width)
            sy1 = k.shape[0] - max(0, y1 - height)
            if sx0 >= sx1 or sy0 >= sy1:
                continue
            a = (k[sy0:sy1, sx0:sx1] * (b.alpha * dim))[..., None]
            region = img[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1]
            region *= 1.0 - a
            region += a * np.array(b.color, dtype=np.float32)
        return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
