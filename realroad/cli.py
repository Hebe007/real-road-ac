"""python -m realroad "<google maps directions link>" --name my_road"""
from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from . import gmaps, pdok
from .build import Heights, Settings, background, corridor, fill_gaps, tile_bbox
from .profile import Dip, make_profile

BUMP_LENGTH = 0.8  # metres: a short, sharp ridge
from .route import shortest, smooth_centerline
from .track import write

log = logging.getLogger("realroad")


def _span(text: str) -> tuple[float, float]:
    a, b = (float(v) for v in text.split("-"))
    return min(a, b), max(a, b)


def _bump(text: str) -> Dip:
    at, _, height = text.partition(":")
    return Dip(float(at), -float(height or 3.5) / 100, "both", BUMP_LENGTH)


def _latlon(text: str) -> tuple[float, float]:
    a, b = (float(v) for v in text.split(","))
    return a, b


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="realroad", description="Build an Assetto Corsa track of a real Dutch road.")
    ap.add_argument("link", nargs="?", help="Google Maps directions link (start and end of the road)")
    ap.add_argument("--from", dest="start", type=_latlon, help="start as lat,lon (instead of a link)")
    ap.add_argument("--to", dest="end", type=_latlon, help="end as lat,lon")
    ap.add_argument("--via", type=_latlon, action="append", default=[], help="a point to pass, lat,lon (repeatable)")
    ap.add_argument("--name", default="real_road", help="track folder name (letters, digits, _)")
    ap.add_argument("--title", help="name shown in the game")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--width", type=float, default=Settings.road_width, help="asphalt width in metres")
    ap.add_argument("--edge", type=float, default=Settings.edge, help="bumpy edge strip each side, metres (0 = none)")
    ap.add_argument("--corridor", type=float, default=Settings.corridor, help="drivable metres either side")
    ap.add_argument("--texture", type=int, default=2048, help="photo pixels per 256 m tile (1024 or 2048)")
    ap.add_argument("--reverse", action="store_true", help="drive it the other way")
    ap.add_argument("--dips", default="", help="dips in the road (tree roots), metres from the start: 2998,3074,...")
    ap.add_argument("--dip-depth", type=float, default=4.0, help="dip depth, cm")
    ap.add_argument("--dip-side", choices=("left", "right", "both"), default="left",
                    help="which wheels feel the dips most (driving direction)")
    ap.add_argument("--pave", action="append", default=[],
                    help="a brick-paved stretch (a brick bridge), metres from the start: FROM-TO (repeatable)")
    ap.add_argument("--bump", action="append", default=[],
                    help="a short sharp bump across the road (a bridge joint): AT or AT:HEIGHT_CM, metres from the start")
    ap.add_argument("--no-plateaus", action="store_true", help="don't build the speed plateaus found in the survey")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not re.fullmatch(r"[a-z0-9_]+", args.name):
        ap.error("--name: lowercase letters, digits and _ only")
    t0 = time.time()

    if args.link:
        stops = gmaps.route_points(gmaps.resolve(args.link))
    elif args.start and args.end:
        stops = [args.start, args.end]
    else:
        ap.error("give a Google Maps link, or --from and --to")
    if args.via:
        stops = [stops[0], *args.via, stops[-1]]
    rd_stops = [pdok.rd(*p) for p in stops]
    log.info("stops: %s", ", ".join(f"{a:.5f},{b:.5f}" for a, b in stops))

    xs, ys = [p[0] for p in rd_stops], [p[1] for p in rd_stops]
    roads = pdok.nwb_roads((min(xs) - 1500, min(ys) - 1500, max(xs) + 1500, max(ys) + 1500))
    line, used = shortest(roads, rd_stops)
    if args.reverse:
        line = line[::-1]
        used = used[::-1]
    names = [f"{r.name} ({r.place})" for r in used if r.name]
    names = [n for i, n in enumerate(names) if i == 0 or n != names[i - 1]]
    log.info("route: %s", " > ".join(names))

    s = Settings(road_width=args.width, edge=args.edge, corridor=args.corridor)
    c = smooth_centerline(line, 1.0, 4.0)
    length = float(np.hypot(*np.diff(c, axis=0).T).sum())
    log.info("length: %.2f km", length / 1000)

    pad = s.corridor + 20
    lo, hi = c.min(axis=0) - pad, c.max(axis=0) + pad
    log.info("downloading heights...")
    h, x0, ytop = pdok.ahn_dtm((lo[0], lo[1], hi[0], hi[1]), res=1.0)
    gaps = float(np.isnan(h).mean())
    ground = Heights(fill_gaps(h), x0, ytop, 1.0)
    log.info("  %.0f%% of the ground had no height (water, buildings), filled in", gaps * 100)
    profile = make_profile(c, ground, survey=Heights(h, x0, ytop, 1.0), plateaus=not args.no_plateaus,
                           dips=[Dip(float(v), args.dip_depth / 100, args.dip_side)
                                 for v in args.dips.split(",") if v.strip()] + [_bump(b) for b in args.bump],
                           paved=[_span(p) for p in args.pave])
    for up, down, ph in profile.plateaus:
        log.info("speed plateau at %.0f-%.0f m, %.0f cm high", up, down, ph * 100)
    origin = (float(np.round((c[:, 0].min() + c[:, 0].max()) / 2)), float(np.round((c[:, 1].min() + c[:, 1].max()) / 2)))
    b = corridor(c, profile, ground, origin, s)

    log.info("downloading photos (%d tiles)...", len(b.looks))
    photos = {k: pdok.photo(tile_bbox(k, s.tile), args.texture) for k in b.looks}

    log.info("background landscape...")
    side = float(max(hi - lo)) + 1200
    mid = (lo + hi) / 2
    bg_box = (mid[0] - side / 2, mid[1] - side / 2, mid[0] + side / 2, mid[1] + side / 2)
    bh, bx0, bytop = pdok.ahn_dtm(bg_box, res=8.0, chunk=4000.0)
    bg_ground = Heights(fill_gaps(bh), bx0, bytop, 8.0)
    tree = cKDTree(c)

    bg_cell = 20.0

    def hole(x, y):  # background cells that lie wholly inside the drivable corridor
        d, _ = tree.query(np.column_stack([x.ravel(), y.ravel()]), distance_upper_bound=s.corridor)
        return (d < s.corridor - bg_cell * 0.75).reshape(x.shape)

    bg = background(bg_ground, bg_box, bg_cell, origin, hole=hole, floor=ground)
    bg_photo = pdok.photo(bg_box, 2048)

    preview = _preview(bg_photo, bg_box, c)
    title = args.title or (" - ".join(dict.fromkeys(r.place for r in used if r.place)) or args.name)
    desc = "Real road: " + " > ".join(names) + ". Open data via PDOK: heights AHN, road map NWB, aerial photos Beeldmateriaal Nederland (CC BY 4.0)."
    folder = write(args.out, args.name, b, photos, s.tile, bg, bg_photo, s.road_width + 2 * s.edge, title, desc, preview, length)
    preview.convert("RGB").save(args.out / f"{args.name}_route.jpg", quality=88)
    zip_path = shutil.make_archive(str(args.out / args.name), "zip", args.out, args.name)
    kn5 = folder / f"{args.name}.kn5"
    log.info("done in %.0f s: %s (%.0f MB), %s", time.time() - t0, folder, kn5.stat().st_size / 1e6, zip_path)
    return 0


def _preview(photo: Image.Image, box, c: np.ndarray, size: int = 1024) -> Image.Image:
    """The route in red over the aerial photo, cropped to the route."""
    x0, y0, x1, y1 = box
    sx, sy = photo.width / (x1 - x0), photo.height / (y1 - y0)
    px = [((x - x0) * sx, (y1 - y) * sy) for x, y in c[::3]]
    im = photo.copy()
    ImageDraw.Draw(im).line(px, fill=(230, 30, 30), width=max(3, photo.width // 400), joint="curve")
    arr = np.asarray(px)
    lo, hi = arr.min(axis=0) - 60, arr.max(axis=0) + 60
    w = max(hi - lo)
    m = (lo + hi) / 2
    crop = im.crop((int(m[0] - w / 2), int(m[1] - w / 2), int(m[0] + w / 2), int(m[1] + w / 2)))
    return crop.resize((size, size), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    sys.exit(main())
