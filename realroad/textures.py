"""Road textures made from noise, seamless (they repeat along the road without a visible join)."""
from __future__ import annotations

import numpy as np
from PIL import Image


def _noise(size: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    """Seamless noise with features about `scale` pixels across, roughly -1..1."""
    f = np.fft.fftfreq(size)
    fx, fy = np.meshgrid(f, f)
    k = np.hypot(fx, fy)
    spectrum = np.exp(-(k * scale) ** 2) * (rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size)))
    n = np.fft.ifft2(spectrum).real
    return n / (np.abs(n).max() or 1.0)


def asphalt(size: int = 1024, seed: int = 1) -> Image.Image:
    """Worn grey country-road asphalt: fine stones, light and dark speckles, faint patches."""
    rng = np.random.default_rng(seed)
    base = 108.0
    v = (base + 14 * _noise(size, 90, rng) + 7 * _noise(size, 12, rng) + 9 * _noise(size, 2.5, rng)
         + 10 * rng.standard_normal((size, size)))
    stones = rng.random((size, size))
    v = np.where(stones > 0.985, v + 45, v)  # light chippings
    v = np.where(stones < 0.02, v - 35, v)  # dark gaps
    rgb = np.stack([v, v * 0.995, v * 0.98], axis=-1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def edge_blocks(size: int = 512, seed: int = 2, blocks: int = 2) -> Image.Image:
    """Concrete grass blocks (grasbetontegels) as laid along Dutch country roads: `blocks` x `blocks` slabs per
    texture, each with a grid of holes holding grass and soil."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size * blocks  # in slabs
    fx, fy = x % 1, y % 1
    seam = (np.minimum(fx, 1 - fx) < 0.02) | (np.minimum(fy, 1 - fy) < 0.02)
    hx, hy = (fx * 3) % 1, (fy * 3) % 1  # 3 x 3 holes per slab
    hole = (np.abs(hx - 0.5) < 0.3) & (np.abs(hy - 0.5) < 0.3) & ~seam
    concrete = 150 + 12 * _noise(size, 30, rng) + 10 * rng.standard_normal((size, size))
    concrete = np.where(seam, concrete - 55, concrete)
    grass_amt = np.clip(0.5 + 0.8 * _noise(size, 20, rng), 0, 1)
    soil = np.stack([85 + 10 * _noise(size, 4, rng)] * 3, -1) * np.array([1.0, 0.85, 0.65])
    grass = np.stack([60 + 25 * _noise(size, 3, rng)] * 3, -1) * np.array([0.8, 1.35, 0.55])
    fill = soil * (1 - grass_amt[..., None]) + grass * grass_amt[..., None]
    rgb = np.where(hole[..., None], fill, np.stack([concrete, concrete * 0.99, concrete * 0.96], -1))
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def pavers(size: int = 512, seed: int = 3, per_m: int = 5) -> Image.Image:
    """Light concrete paving bricks (20 x 10 cm, half-brick bond) as on Dutch speed plateaus; the texture spans 1 m."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size  # metres (texture = 1 m)
    row = np.floor(y * per_m * 2).astype(int)  # 10 cm rows along the road
    bx = x * per_m + 0.5 * (row % 2)  # 20 cm bricks across, every other row shifted half a brick
    col = np.floor(bx).astype(int)
    joint = (np.minimum(bx % 1, 1 - bx % 1) < 0.04) | (np.minimum((y * per_m * 2) % 1, 1 - (y * per_m * 2) % 1) < 0.08)
    shade = rng.normal(0, 7, (per_m * 2 + 1, per_m + 2))[row % (per_m * 2), col % per_m]
    v = 158 + shade + 6 * _noise(size, 6, rng) + 6 * rng.standard_normal((size, size))
    v = np.where(joint, v - 50, v)
    rgb = np.stack([v * 1.02, v, v * 0.95], axis=-1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
