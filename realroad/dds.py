"""DXT1 .dds with a full mipmap chain (sharp up close, no shimmer far away), via Pillow's DDS encoder."""
from __future__ import annotations

import io
import struct

from PIL import Image

HEADER = 128  # "DDS " + 124-byte header
DDSD_MIPMAPCOUNT = 0x20000
DDSCAPS_COMPLEX, DDSCAPS_MIPMAP = 0x8, 0x400000


def _dxt1(im: Image.Image) -> bytes:
    b = io.BytesIO()
    im.convert("RGB").save(b, "DDS", pixel_format="DXT1")
    return b.getvalue()


def dxt1_mipmapped(im: Image.Image) -> bytes:
    """Square power-of-two images expected (others work, the smallest levels are then rounded)."""
    first = _dxt1(im)
    data = bytearray(first)
    levels = 1
    w, h = im.size
    while w > 1 or h > 1:
        w, h = max(1, w // 2), max(1, h // 2)
        data += _dxt1(im.resize((w, h), Image.Resampling.LANCZOS))[HEADER:]
        levels += 1
    flags, = struct.unpack_from("<I", data, 8)
    struct.pack_into("<I", data, 8, flags | DDSD_MIPMAPCOUNT)
    struct.pack_into("<I", data, 28, levels)
    caps, = struct.unpack_from("<I", data, 108)
    struct.pack_into("<I", data, 108, caps | DDSCAPS_COMPLEX | DDSCAPS_MIPMAP)
    return bytes(data)
