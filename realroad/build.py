"""Ground, road and walls along a centre line, in Assetto Corsa space (X east, Y up, Z south, metres).

Physics and looks are separate meshes:
- physics (invisible): 1ROAD (the road strip), 1GRASS (the ground of the corridor), 1WALL (around the corridor);
- looks: the same ground and road with the aerial photo on them, drawn from both sides (so they show whichever way
  round AC culls), plus a coarse background landscape out to the horizon.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree

from .kn5 import Mesh
from .route import resample


@dataclass
class Settings:
    road_width: float = 5.0  # metres, the tarmac
    corridor: float = 30.0  # metres either side of the road centre that you can drive on
    cell: float = 2.0  # ground grid
    tile: float = 256.0  # metres of ground per photo texture
    camber: float = 0.04  # road centre this much higher than its edges
    sink: float = 0.04  # ground under the road this much lower than the road (so the road is drawn on top)
    wall_height: float = 3.0


@dataclass
class Heights:
    """A height grid in RD metres: cell (r, c) covers x0 + c*res.., y_top - r*res.. (row 0 north)."""
    h: np.ndarray
    x0: float
    y_top: float
    res: float

    def at(self, x, y):
        """Bilinear height at RD points (arrays); clamped at the grid's edge."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        fc = (x - self.x0) / self.res - 0.5
        fr = (self.y_top - y) / self.res - 0.5
        nr, nc = self.h.shape
        fc, fr = np.clip(fc, 0, nc - 1.0001), np.clip(fr, 0, nr - 1.0001)
        c0, r0 = np.floor(fc).astype(int), np.floor(fr).astype(int)
        tc, tr = fc - c0, fr - r0
        h = self.h
        return ((h[r0, c0] * (1 - tc) + h[r0, c0 + 1] * tc) * (1 - tr)
                + (h[r0 + 1, c0] * (1 - tc) + h[r0 + 1, c0 + 1] * tc) * tr)


def fill_gaps(h: np.ndarray) -> np.ndarray:
    """Fill NaN (water, buildings, bridges in AHN's bare-ground heights) smoothly from the ground around them:
    normalised convolution at growing scales, each scale only filling what the finer ones couldn't."""
    out = h.astype(np.float64).copy()
    known = np.isfinite(out)
    if known.all():
        return out
    if not known.any():
        return np.zeros_like(out)
    base = np.where(known, out, 0.0)
    w = known.astype(np.float64)
    todo = ~known
    sigma = 1.0
    while todo.any():
        num, den = gaussian_filter(base, sigma, mode="nearest"), gaussian_filter(w, sigma, mode="nearest")
        ok = todo & (den > 1e-3)
        out[ok] = num[ok] / den[ok]
        todo &= ~ok
        sigma *= 2
        if sigma > max(h.shape) * 4:
            out[todo] = float(np.mean(out[known]))
            break
    return out


@dataclass
class Built:
    physics: dict[str, Mesh] = field(default_factory=dict)  # "ROAD", "GRASS", "WALL"
    looks: dict[tuple[int, int], tuple[Mesh, Mesh]] = field(default_factory=dict)  # tile -> (ground, road)
    centre: np.ndarray | None = None  # centre line, AC x/z, 1 m apart
    road_y: np.ndarray | None = None  # road height along it


def road_heights(c: np.ndarray, ground: Heights, smooth_m: float = 6.0, step: float = 1.0,
                 survey: Heights | None = None) -> np.ndarray:
    """Height of the road along centre line c (points `step` m apart): the ground under it, averaged across and
    smoothed along so small bumps in the survey don't become bumps in the road. survey: the heights before gaps
    were filled; where the road crosses a gap (a bridge over water) it runs straight from one end to the other."""
    t = np.gradient(c, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    src = survey or ground
    samples = np.array([src.at(c[:, 0] + n[:, 0] * o, c[:, 1] + n[:, 1] * o) for o in (-1.0, 0.0, 1.0)])
    known = np.isfinite(samples)
    h = np.where(known, samples, 0).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
    ok = known.any(axis=0)
    if not ok.any():
        h = ground.at(c[:, 0], c[:, 1])
    elif not ok.all():
        i = np.arange(len(h))
        h[~ok] = np.interp(i[~ok], i[ok], h[ok])
    return gaussian_filter1d(h, smooth_m / step, mode="nearest")


def corridor(c: np.ndarray, hr: np.ndarray, ground: Heights, origin: tuple[float, float], s: Settings) -> Built:
    """c: centre line (RD, 1 m apart), hr: road heights along it."""
    ox, oy = origin
    dense = resample([tuple(p) for p in c], 0.5)
    dense_h = np.interp(np.linspace(0, len(c) - 1, len(dense)), np.arange(len(c)), hr)
    tree = cKDTree(dense)
    hw = s.road_width / 2

    # ground lattice (vertices on multiples of the cell size, so cells never straddle a photo tile)
    lo = np.floor((c.min(axis=0) - s.corridor - s.cell) / s.cell) * s.cell
    hi = np.ceil((c.max(axis=0) + s.corridor + s.cell) / s.cell) * s.cell
    xs = np.arange(lo[0], hi[0] + s.cell / 2, s.cell)
    ys = np.arange(lo[1], hi[1] + s.cell / 2, s.cell)
    ncx, ncy = len(xs) - 1, len(ys) - 1
    # cells whose centre is inside the corridor
    cx, cy = np.meshgrid(xs[:-1] + s.cell / 2, ys[:-1] + s.cell / 2)
    cd, _ = tree.query(np.column_stack([cx.ravel(), cy.ravel()]), distance_upper_bound=s.corridor + 1)
    inside = (cd <= s.corridor).reshape(ncy, ncx)
    # heights of every lattice vertex: the road level under and beside the road, blending into the survey
    gx, gy = np.meshgrid(xs, ys)
    px, py = gx.ravel(), gy.ravel()
    vd, vi = tree.query(np.column_stack([px, py]), distance_upper_bound=hw + 5)
    vi = np.minimum(vi, len(dense) - 1)
    g = ground.at(px, py)
    under = dense_h[vi] - s.sink
    t = np.clip((vd - (hw + 0.3)) / 3.7, 0, 1)
    t = t * t * (3 - 2 * t)
    H = (under * (1 - t) + g * t).reshape(gx.shape)
    dzx = np.gradient(H, s.cell, axis=1)  # dh/dx (east)
    dzy = np.gradient(H, s.cell, axis=0)  # dh/dy (north: ys grow northwards)

    out = Built()
    # physics ground: one mesh over every inside cell
    out.physics["GRASS"] = _grid_mesh(np.argwhere(inside), xs, ys, H, dzx, dzy, ox, oy)
    # looks: per photo tile, ground + road, both sides
    tiles: dict[tuple[int, int], list] = {}
    cells = np.argwhere(inside)
    tx = np.floor((xs[cells[:, 1]] + s.cell / 2) / s.tile).astype(int)
    ty = np.floor((ys[cells[:, 0]] + s.cell / 2) / s.tile).astype(int)
    for key in set(zip(tx.tolist(), ty.tolist())):
        sel = cells[(tx == key[0]) & (ty == key[1])]
        m = _grid_mesh(sel, xs, ys, H, dzx, dzy, ox, oy, uv_tile=(key, s.tile), origin_rd=(ox, oy))
        tiles[key] = [m, Mesh()]

    # road strip: three rows across (edge, crown, edge), a slice every 2 m
    step = 2.0
    k = max(1, int(round(step)))
    idx = np.arange(0, len(c), k)
    if idx[-1] != len(c) - 1:
        idx = np.append(idx, len(c) - 1)
    rc, rh = c[idx], hr[idx]
    tg = np.gradient(rc, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    nrm = np.column_stack([-tg[:, 1], tg[:, 0]])  # to the left
    rows = [(hw, 0.0), (0.0, s.camber), (-hw, 0.0)]
    pts = np.stack([np.column_stack([rc + nrm * off, rh + up]) for off, up in rows], axis=1)  # (n, 3, xyh)
    road = Mesh()
    for i in range(len(rc)):
        for j in range(3):
            x, y, h = pts[i, j]
            road.vertices.append((x - ox, h, -(y - oy)))
    for i in range(len(rc) - 1):
        for j in range(2):
            a, b, cc, d = i * 3 + j, i * 3 + j + 1, (i + 1) * 3 + j, (i + 1) * 3 + j + 1
            road.indices += _up(road.vertices, a, b, cc) + _up(road.vertices, b, d, cc)
    road.normals = vertex_normals(road)
    out.physics["ROAD"] = road
    # looks: each road quad goes to the tile under its middle
    for i in range(len(rc) - 1):
        mid = (pts[i, 1, :2] + pts[i + 1, 1, :2]) / 2
        key = (int(math.floor(mid[0] / s.tile)), int(math.floor(mid[1] / s.tile)))
        m = tiles.setdefault(key, [Mesh(), Mesh()])[1]
        base = len(m.vertices)
        for ii in (i, i + 1):
            for j in range(3):
                x, y, h = pts[ii, j]
                m.vertices.append((x - ox, h, -(y - oy)))
                m.normals.append(road.normals[ii * 3 + j])
                m.uvs.append(_uv(x, y, key, s.tile))
        for j in range(2):
            a, b, cc, d = base + j, base + j + 1, base + 3 + j, base + 3 + j + 1
            m.indices += _up(m.vertices, a, b, cc) + _up(m.vertices, b, d, cc)
    for key, (gm, rm) in tiles.items():
        out.looks[key] = (both_sides(gm), both_sides(rm))

    out.physics["WALL"] = _walls(inside, xs, ys, H, ox, oy, s.wall_height)
    out.centre = np.column_stack([c[:, 0] - ox, -(c[:, 1] - oy)])
    out.road_y = hr
    return out


TEX_MARGIN = 8.0  # metres of photo beyond each tile's edge, so road quads poking over the edge still find photo


def tile_bbox(key: tuple[int, int], tile: float) -> tuple[float, float, float, float]:
    return (key[0] * tile - TEX_MARGIN, key[1] * tile - TEX_MARGIN,
            (key[0] + 1) * tile + TEX_MARGIN, (key[1] + 1) * tile + TEX_MARGIN)


def _uv(x: float, y: float, key: tuple[int, int], tile: float) -> tuple[float, float]:
    x0, y0, x1, y1 = tile_bbox(key, tile)
    return ((x - x0) / (x1 - x0), (y1 - y) / (y1 - y0))


def _grid_mesh(cells, xs, ys, H, dzx, dzy, ox, oy, uv_tile=None, origin_rd=None) -> Mesh:
    m = Mesh()
    index: dict[tuple[int, int], int] = {}

    def vid(r, c):
        k = (r, c)
        if k not in index:
            index[k] = len(m.vertices)
            x, y = xs[c], ys[r]
            m.vertices.append((x - ox, float(H[r, c]), -(y - oy)))
            # surface normal in AC space: (-dh/dx, 1, dh/dy) since AC Z = -north
            nx, nz = -float(dzx[r, c]), float(dzy[r, c])
            ln = math.sqrt(nx * nx + 1 + nz * nz)
            m.normals.append((nx / ln, 1 / ln, nz / ln))
            if uv_tile:
                m.uvs.append(_uv(x, y, uv_tile[0], uv_tile[1]))
        return index[k]

    for r, c in cells:
        a, b, d, e = vid(r, c), vid(r, c + 1), vid(r + 1, c), vid(r + 1, c + 1)
        m.indices += _up(m.vertices, a, b, d) + _up(m.vertices, b, e, d)
    return m


def _cross_y(v, a, b, c) -> float:
    (ax, _, az), (bx, _, bz), (cx, _, cz) = v[a], v[b], v[c]
    return (bz - az) * (cx - ax) - (bx - ax) * (cz - az)


def _up(v, a, b, c) -> list[int]:
    """Triangle a, b, c wound so that (b - a) x (c - a) points up."""
    return [a, b, c] if _cross_y(v, a, b, c) >= 0 else [a, c, b]


def face_normal(v, a, b, c):
    a, b, c = np.asarray(v[a]), np.asarray(v[b]), np.asarray(v[c])
    n = np.cross(b - a, c - a)
    return n / (np.linalg.norm(n) or 1.0)


def vertex_normals(m: Mesh) -> list[tuple[float, float, float]]:
    v = np.asarray(m.vertices, float)
    tri = np.asarray(m.indices).reshape(-1, 3)
    fn = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    acc = np.zeros_like(v)
    for k in range(3):
        np.add.at(acc, tri[:, k], fn)
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    return [tuple(map(float, n)) for n in acc]


def both_sides(m: Mesh) -> Mesh:
    """Every triangle again the other way round (same vertices and normals): visible from whichever side AC culls."""
    rev = [i for t in range(0, len(m.indices), 3) for i in (m.indices[t], m.indices[t + 2], m.indices[t + 1])]
    return Mesh(m.vertices, m.indices + rev, m.normals, m.uvs)


def _walls(inside, xs, ys, H, ox, oy, height) -> Mesh:
    """A wall along every edge between a corridor cell and the outside, facing into the corridor."""
    m = Mesh()
    ny, nx = inside.shape
    pad = np.pad(inside, 1)

    def quad(p, q, into):
        """Wall from lattice vertex p to q (row, col), normal towards `into` (AC x, z direction)."""
        (r1, c1), (r2, c2) = p, q
        x1, y1, x2, y2 = xs[c1] - ox, -(ys[r1] - oy), xs[c2] - ox, -(ys[r2] - oy)
        h1, h2 = float(H[r1, c1]), float(H[r2, c2])
        base = len(m.vertices)
        m.vertices += [(x1, h1 - 1.0, y1), (x2, h2 - 1.0, y2), (x2, h2 + height, y2), (x1, h1 + height, y1)]
        n = (into[0], 0.0, into[1])
        m.normals += [n] * 4
        for tri in ((0, 1, 2), (0, 2, 3)):
            a, b, c = (base + k for k in tri)
            fnorm = face_normal(m.vertices, a, b, c)
            m.indices += [a, b, c] if fnorm[0] * into[0] + fnorm[2] * into[1] >= 0 else [a, c, b]

    for r, c in np.argwhere(inside):
        pr, pc = r + 1, c + 1
        if not pad[pr, pc - 1]:  # west neighbour outside: wall on the cell's west edge, facing east
            quad((r, c), (r + 1, c), (1.0, 0.0))
        if not pad[pr, pc + 1]:
            quad((r, c + 1), (r + 1, c + 1), (-1.0, 0.0))
        if not pad[pr - 1, pc]:  # south neighbour (ys grow north): facing north = AC -Z
            quad((r, c), (r, c + 1), (0.0, -1.0))
        if not pad[pr + 1, pc]:
            quad((r + 1, c), (r + 1, c + 1), (0.0, 1.0))
    return m


def background(ground: Heights, bbox, cell: float, origin, drop: float = 0.5, hole=None) -> Mesh:
    """Coarse landscape for the view, `drop` m under the real ground so it never pokes through the corridor.
    hole(x, y) -> bool array: cells to leave out (inside the corridor)."""
    ox, oy = origin
    x0, y0, x1, y1 = bbox
    xs = np.arange(x0, x1 + cell / 2, cell)
    ys = np.arange(y0, y1 + cell / 2, cell)
    gx, gy = np.meshgrid(xs, ys)
    H = ground.at(gx, gy) - drop
    dzx = np.gradient(H, cell, axis=1)
    dzy = np.gradient(H, cell, axis=0)
    cx, cy = np.meshgrid(xs[:-1] + cell / 2, ys[:-1] + cell / 2)
    keep = np.ones(cx.shape, bool) if hole is None else ~hole(cx, cy)
    m = Mesh()
    nr, nc = H.shape
    vid = np.full(H.shape, -1)
    used = np.zeros(H.shape, bool)
    used[:-1, :-1] |= keep
    used[1:, :-1] |= keep
    used[:-1, 1:] |= keep
    used[1:, 1:] |= keep
    rr, cc = np.nonzero(used)
    vid[rr, cc] = np.arange(len(rr))
    nx, nz = -dzx[rr, cc], dzy[rr, cc]
    ln = np.sqrt(nx * nx + 1 + nz * nz)
    m.vertices = list(zip((xs[cc] - ox).tolist(), H[rr, cc].tolist(), (-(ys[rr] - oy)).tolist()))
    m.normals = list(zip((nx / ln).tolist(), (1 / ln).tolist(), (nz / ln).tolist()))
    m.uvs = list(zip(((xs[cc] - x0) / (x1 - x0)).tolist(), ((y1 - ys[rr]) / (y1 - y0)).tolist()))
    kr, kc = np.nonzero(keep)
    a, b, d, e = vid[kr, kc], vid[kr, kc + 1], vid[kr + 1, kc], vid[kr + 1, kc + 1]
    # cells: a=(x,y) b=(x+1,y) d=(x,y+1) e=(x+1,y+1); in AC (Z = -y) a->b->d turns which way: test once
    tri = np.column_stack([a, b, d, b, e, d]).reshape(-1, 3)
    if len(tri) and _cross_y(m.vertices, *tri[0]) < 0:
        tri = tri[:, [0, 2, 1]]
    m.indices = tri.ravel().tolist()
    return both_sides(m)
