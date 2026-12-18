"""Open Dutch government map data from PDOK (service.pdok.nl), cached on disk.

NWB: the national road network (every public road, as centre lines with junction ids).
AHN: heights of the bare ground (dtm), 0.5 m grid; water and buildings have no value.
Luchtfoto: aerial photos, 8 cm.
All in Dutch map coordinates (RD New, EPSG:28992, metres: x east, y north).
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer

log = logging.getLogger(__name__)
logging.getLogger("tifffile").setLevel(logging.ERROR)  # AHN's nodata tag makes it complain harmlessly

NWB = "https://service.pdok.nl/rws/nwbwegen/wfs/v1_0"
AHN = "https://service.pdok.nl/rws/ahn/wcs/v1_0"
PHOTO = "https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0"
PHOTO_LAYER = "Actueel_orthoHR"
CACHE = Path.home() / ".cache" / "realroad"
AGENT = "real-road-ac (Assetto Corsa track builder)"

_to_rd = Transformer.from_crs(4326, 28992, always_xy=True)
_to_wgs = Transformer.from_crs(28992, 4326, always_xy=True)

Bbox = tuple[float, float, float, float]  # xmin, ymin, xmax, ymax


def rd(lat: float, lon: float) -> tuple[float, float]:
    return _to_rd.transform(lon, lat)


def wgs(x: float, y: float) -> tuple[float, float]:
    lon, lat = _to_wgs.transform(x, y)
    return lat, lon


def _get(url: str, params: dict, suffix: str) -> bytes:
    return _fetch(url + "?" + urllib.parse.urlencode(params, safe=",():"), suffix)


def _fetch(full: str, suffix: str) -> bytes:
    path = CACHE / (hashlib.sha1(full.encode()).hexdigest()[:20] + suffix)
    if path.exists():
        return path.read_bytes()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(full, headers={"User-Agent": AGENT}), timeout=120) as r:
                data = r.read()
            break
        except Exception as e:  # noqa: BLE001 - network hiccups: retry with backoff
            if attempt == 3:
                raise
            log.warning("download failed (%s), retrying", e)
            time.sleep(2 ** attempt * 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


@dataclass
class Road:
    id: int
    beg: int  # junction ids
    end: int
    coords: list[tuple[float, float]]
    name: str
    place: str
    kind: str  # bstCode: RB = ordinary road, FP = cycle path, VP = footpath, ...


def nwb_roads(bbox: Bbox) -> list[Road]:
    out, start, page = [], 0, 1000
    while True:
        data = json.loads(_get(NWB, {
            "SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "TYPENAMES": "nwbwegen:wegvakken",
            "BBOX": "%.0f,%.0f,%.0f,%.0f,EPSG:28992" % bbox, "OUTPUTFORMAT": "application/json",
            "COUNT": page, "STARTINDEX": start}, ".json"))
        feats = data["features"]
        for f in feats:
            p, g = f["properties"], f["geometry"]
            lines = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
            coords = [tuple(c[:2]) for line in lines for c in line]
            coords = [c for i, c in enumerate(coords) if i == 0 or c != coords[i - 1]]
            out.append(Road(int(p["wvkId"]), int(p["jteIdBeg"]), int(p["jteIdEnd"]), coords,
                            p.get("sttNaam") or "", p.get("wpsnaam") or "", p.get("bstCode") or ""))
        if len(feats) < page:
            return out
        start += page


def ahn_dtm(bbox: Bbox, res: float = 1.0, chunk: float = 1000.0):
    """Ground heights on a grid of `res` metres covering bbox (snapped outwards to whole metres).
    Returns (heights[row, col] with NaN where AHN has none, x of the west edge, y of the north edge).
    Row 0 is the north edge; cell (r, c) covers x0 + c*res .. +res, y_top - r*res .. -res."""
    x0, y0 = math.floor(bbox[0]), math.floor(bbox[1])
    x1, y1 = math.ceil(bbox[2]), math.ceil(bbox[3])
    ncol, nrow = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    grid = np.full((nrow, ncol), np.nan, dtype=np.float32)
    import tifffile  # needs imagecodecs for AHN's compression
    cx = x0
    while cx < x1:
        cy = y0
        ex = min(cx + chunk, x1)
        while cy < y1:
            ey = min(cy + chunk, y1)
            raw = _get_ahn(cx, cy, ex, ey, res)
            a = tifffile.imread(io.BytesIO(raw)).astype(np.float32)
            a[(a > 1e30) | (a < -1e30)] = np.nan
            r0, c0 = int(round((y1 - ey) / res)), int(round((cx - x0) / res))
            h, w = min(a.shape[0], nrow - r0), min(a.shape[1], ncol - c0)
            grid[r0:r0 + h, c0:c0 + w] = a[:h, :w]
            cy = ey
        cx = ex
    return grid, float(x0), float(y1)


def _get_ahn(x0: float, y0: float, x1: float, y1: float, res: float) -> bytes:
    # WCS 2.0 wants SUBSET twice, so the query is built by hand
    return _fetch(f"{AHN}?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID=dtm_05m&FORMAT=image/tiff"
                  f"&SUBSET=x({x0:.0f},{x1:.0f})&SUBSET=y({y0:.0f},{y1:.0f})&SCALEFACTOR={0.5 / res:g}", ".tif")


def photo(bbox: Bbox, px: int) -> Image.Image:
    """Aerial photo of a square bbox, px by px (north up)."""
    raw = _get(PHOTO, {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": PHOTO_LAYER, "STYLES": "",
                       "CRS": "EPSG:28992", "BBOX": "%.2f,%.2f,%.2f,%.2f" % bbox, "WIDTH": px, "HEIGHT": px,
                       "FORMAT": "image/jpeg"}, ".jpg")
    return Image.open(io.BytesIO(raw)).convert("RGB")
