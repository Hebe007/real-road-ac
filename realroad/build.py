"""Ground, road and walls along a centre line, in Assetto Corsa space (X east, Y up, Z south, metres).

Physics and looks are separate meshes:
- physics (invisible), in pieces of 250 m along the road: 1ROAD (asphalt), 1KERB (the bumpy edge strips),
  1GRASS (the ground of the corridor), 1WALL (around the corridor);
- looks, drawn from both sides (so they show whichever way round AC culls): asphalt and edge strips with tiled
  textures, the ground with the aerial photo, plus a coarse background landscape out to the horizon.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter, minimum_filter1d
from scipy.spatial import cKDTree

from .kn5 import Mesh
from .route import resample


@dataclass
class Settings:
    road_width: float = 4.5  # metres, the asphalt
    edge: float = 0.5  # bumpy strip (concrete grass blocks) on each side of the asphalt
    corridor: float = 30.0  # metres either side of the road centre that you can drive on
    cell: float = 2.0  # ground grid
    tile: float = 256.0  # metres of ground per photo texture
    camber: float = 0.04  # road centre this much higher than its edges
    sink: float = 0.08  # ground under the asphalt this much lower (under the edge strips 0.05)
    segment: float = 250.0  # metres of road per physics piece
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


ASPHALT_TEX = 3.0  # metres of road per repeat of the asphalt texture
EDGE_TEX = 1.0  # ... of the edge-block texture
PAVER_TEX = 1.0  # ... of the plateau paving
EDGE_DROP = (0.015, 0.03)  # edge strip below the asphalt: inner side, outer side
PAVE_RAMP = 1.5  # plateau ramps are this long (paving starts at the foot of the ramp)


@dataclass
class Built:
    physics: dict[str, Mesh] = field(default_factory=dict)  # "ROAD_3", "BRICK_3", "KERB_3", "GRASS_3", "WALL_3"
    looks: dict[tuple[int, int], Mesh] = field(default_factory=dict)  # photo tile -> ground
    asphalt: dict[int, Mesh] = field(default_factory=dict)  # piece -> asphalt (looks)
    edges: dict[int, Mesh] = field(default_factory=dict)  # piece -> edge strips (looks)
    pavers: dict[int, Mesh] = field(default_factory=dict)  # piece -> paving: plateaus, brick bridges (looks)
    centre: np.ndarray | None = None  # centre line, AC x/z, 1 m apart
    road_y: np.ndarray | None = None  # road height along it


def corridor(c: np.ndarray, profile, ground: Heights, origin: tuple[float, float], s: Settings) -> Built:
    """c: centre line (RD, 1 m apart), profile: the road's heights along it (profile.RoadProfile)."""
    ox, oy = origin
    hw = s.road_width / 2
    lines = (hw, hw / 2, 0.0, -hw / 2, -hw)  # lines along the asphalt, left to right
    hr = profile.height(profile.s, 0.0, hw)
    # the ground under the road follows the road's lowest line nearby, so it never pokes up through plateau ramps
    # or bumps
    low = np.min([profile.height(profile.s, o, hw) for o in lines], axis=0)
    low = minimum_filter1d(low, 5, mode="nearest")
    dense = resample([tuple(p) for p in c], 0.5)
    dense_h = np.interp(np.linspace(0, len(c) - 1, len(dense)), np.arange(len(c)), low)
    tree = cKDTree(dense)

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
    # heights of every lattice vertex: just under the road beneath and beside it, blending into the survey
    gx, gy = np.meshgrid(xs, ys)
    px, py = gx.ravel(), gy.ravel()
    vd, vi = tree.query(np.column_stack([px, py]), distance_upper_bound=hw + s.edge + 6)
    vi = np.minimum(vi, len(dense) - 1)
    g = ground.at(px, py)
    drop = np.interp(vd, [hw - 0.3, hw], [s.sink, 0.05])
    under = dense_h[vi] - drop
    t = np.clip((vd - (hw + s.edge + 0.3)) / 4.0, 0, 1)
    t = t * t * (3 - 2 * t)
    H = (under * (1 - t) + g * t).reshape(gx.shape)
    dzx = np.gradient(H, s.cell, axis=1)  # dh/dx (east)
    dzy = np.gradient(H, s.cell, axis=0)  # dh/dy (north: ys grow northwards)

    def piece(points_rd: np.ndarray) -> np.ndarray:
        """Which 250 m piece of road each point is beside."""
        _, i = tree.query(points_rd)
        return (i * 0.5 // s.segment).astype(int)

    def piece_ac(m: Mesh) -> list[int]:
        """Piece of each triangle of an AC-space mesh, by its middle."""
        v = np.asarray(m.vertices)
        mid = v[np.asarray(m.indices).reshape(-1, 3)].mean(axis=1)
        return piece(np.column_stack([mid[:, 0] + ox, -mid[:, 2] + oy])).tolist()

    out = Built()
    cells = np.argwhere(inside)
    grass = _grid_mesh(cells, xs, ys, H, dzx, dzy, ox, oy)
    for k, m in split_by(grass, piece_ac(grass)).items():
        out.physics[f"GRASS_{k}"] = m
    # ground looks: per photo tile, both sides
    tx = np.floor((xs[cells[:, 1]] + s.cell / 2) / s.tile).astype(int)
    ty = np.floor((ys[cells[:, 0]] + s.cell / 2) / s.tile).astype(int)
    for key in set(zip(tx.tolist(), ty.tolist())):
        sel = cells[(tx == key[0]) & (ty == key[1])]
        out.looks[key] = both_sides(_grid_mesh(sel, xs, ys, H, dzx, dzy, ox, oy, uv_tile=(key, s.tile)))

    # road: a slice across every 2 m (every 0.5 m on plateaus and bumpy stretches): edge strip, asphalt (five
    # lines: edge, between, crown, between, edge), edge strip
    length = float(profile.s[-1])
    fine = np.arange(0, length, 0.5)
    marks = [m for a, b in profile.paved_spans() for m in (a, b)] + list(profile.extra_slices())
    sl = np.unique(np.round(np.concatenate([np.arange(0, length, 2.0), fine[profile.in_detail(fine)], marks,
                                            [length]]), 3))
    sl = sl[(sl >= 0) & (sl <= length)]
    rc = np.column_stack([np.interp(sl, profile.s, c[:, 0]), np.interp(sl, profile.s, c[:, 1])])
    ahead = np.column_stack([np.interp(sl + 0.5, profile.s, c[:, 0]), np.interp(sl + 0.5, profile.s, c[:, 1])])
    behind = np.column_stack([np.interp(sl - 0.5, profile.s, c[:, 0]), np.interp(sl - 0.5, profile.s, c[:, 1])])
    tg = ahead - behind
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    nrm = np.column_stack([-tg[:, 1], tg[:, 0]])  # to the left
    e_in, e_out = EDGE_DROP
    # (offset from the centre, which asphalt line's height it follows, extra height)
    rows = [(hw + s.edge, hw, -e_out), (hw, hw, -e_in)]
    rows += [(o, o, s.camber * (1 - (o / hw) ** 2)) for o in lines]
    rows += [(-hw, -hw, -e_in), (-hw - s.edge, -hw, -e_out)]
    pts = np.stack([np.column_stack([rc + nrm * off, profile.height(sl, follow, hw) + up])
                    for off, follow, up in rows], axis=1)  # (n, 9, xyh)
    offs = [off for off, _, _ in rows]
    road_cols, left_cols, right_cols = [2, 3, 4, 5, 6], [0, 1], [7, 8]

    def strip(i0: int, i1: int, cols: list[int], u_of, tex: float) -> Mesh:
        m = Mesh()
        for i in range(i0, i1 + 1):
            for j in cols:
                x, y, h = pts[i, j]
                m.vertices.append((float(x - ox), float(h), float(-(y - oy))))
                m.uvs.append((u_of(offs[j]) / tex, float(sl[i]) / tex))
        w = len(cols)
        for i in range(i1 - i0):
            for j in range(w - 1):
                a, b, cc, d = i * w + j, i * w + j + 1, (i + 1) * w + j, (i + 1) * w + j + 1
                m.indices += _up(m.vertices, a, b, cc) + _up(m.vertices, b, d, cc)
        m.normals = vertex_normals(m)
        return m

    spans = profile.paved_spans()

    def paved(x: float) -> bool:
        return any(a <= x <= b for a, b in spans)

    nseg = int(np.ceil(length / s.segment)) or 1
    for k in range(nseg):
        i0 = int(np.searchsorted(sl, k * s.segment))
        i1 = min(int(np.searchsorted(sl, (k + 1) * s.segment)), len(sl) - 1)
        if i1 <= i0:
            continue
        kerb = merge(strip(i0, i1, left_cols, lambda o: o - hw, EDGE_TEX),
                     strip(i0, i1, right_cols, lambda o: -o - hw, EDGE_TEX))
        out.physics[f"KERB_{k}"] = kerb
        out.edges[k] = both_sides(kerb)
        # asphalt and paving (plateaus, brick bridges): their own surfaces and looks
        asphalt, pave = [], []
        r0 = i0
        for i in range(i0, i1):
            here = paved((sl[i] + sl[i + 1]) / 2)
            last = i + 1 == i1
            if last or paved((sl[i + 1] + sl[i + 2]) / 2) != here:
                (pave if here else asphalt).append(strip(r0, i + 1, road_cols, lambda o: hw - o,
                                                         PAVER_TEX if here else ASPHALT_TEX))
                r0 = i + 1
        if asphalt:
            out.physics[f"ROAD_{k}"] = merge(*asphalt)
            out.asphalt[k] = both_sides(out.physics[f"ROAD_{k}"])
        if pave:
            out.physics[f"BRICK_{k}"] = merge(*pave)
            out.pavers[k] = both_sides(out.physics[f"BRICK_{k}"])

    walls = _walls(inside, xs, ys, H, ox, oy, s.wall_height)
    for k, m in split_by(walls, piece_ac(walls)).items():
        out.physics[f"WALL_{k}"] = m
    out.centre = np.column_stack([c[:, 0] - ox, -(c[:, 1] - oy)])
    out.road_y = hr
    return out


def merge(*meshes: Mesh) -> Mesh:
    out = Mesh()
    for m in meshes:
        base = len(out.vertices)
        out.vertices += m.vertices
        out.normals += m.normals
        out.uvs += m.uvs
        out.indices += [i + base for i in m.indices]
    return out


def split_by(m: Mesh, keys: list) -> dict:
    """The triangles of m grouped by a key per triangle, each group its own mesh."""
    groups: dict = {}
    for t, k in enumerate(keys):
        groups.setdefault(k, []).append(t)
    out = {}
    for k, tris in groups.items():
        sub, remap = Mesh(), {}
        for t in tris:
            for i in m.indices[3 * t:3 * t + 3]:
                if i not in remap:
                    remap[i] = len(sub.vertices)
                    sub.vertices.append(m.vertices[i])
                    if m.normals:
                        sub.normals.append(m.normals[i])
                    if m.uvs:
                        sub.uvs.append(m.uvs[i])
                sub.indices.append(remap[i])
        out[k] = sub
    return out


TEX_MARGIN = 8.0  # metres of photo beyond each tile's edge, so road quads poking over the edge still find photo


def tile_bbox(key: tuple[int, int], tile: float) -> tuple[float, float, float, float]:
    return (key[0] * tile - TEX_MARGIN, key[1] * tile - TEX_MARGIN,
            (key[0] + 1) * tile + TEX_MARGIN, (key[1] + 1) * tile + TEX_MARGIN)


def _uv(x: float, y: float, key: tuple[int, int], tile: float) -> tuple[float, float]:
    x0, y0, x1, y1 = tile_bbox(key, tile)
    return ((x - x0) / (x1 - x0), (y1 - y) / (y1 - y0))


def _grid_mesh(cells, xs, ys, H, dzx, dzy, ox, oy, uv_tile=None) -> Mesh:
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


def background(ground: Heights, bbox, cell: float, origin, drop: float = 0.5, hole=None,
               floor: Heights | None = None) -> Mesh:
    """Coarse landscape for the view, `drop` m under the ground so it never pokes through the corridor.
    hole(x, y) -> bool array: cells to leave out (inside the corridor). floor: the detailed ground; where it
    reaches, the landscape stays under its lowest point within one cell (ditches included)."""
    ox, oy = origin
    x0, y0, x1, y1 = bbox
    xs = np.arange(x0, x1 + cell / 2, cell)
    ys = np.arange(y0, y1 + cell / 2, cell)
    gx, gy = np.meshgrid(xs, ys)
    H = ground.at(gx, gy)
    if floor is not None:
        r = int(np.ceil(cell / floor.res))
        low = Heights(minimum_filter(floor.h, size=2 * r + 1, mode="nearest"), floor.x0, floor.y_top, floor.res)
        x1f = floor.x0 + floor.h.shape[1] * floor.res
        y0f = floor.y_top - floor.h.shape[0] * floor.res
        on = (gx >= floor.x0) & (gx <= x1f) & (gy >= y0f) & (gy <= floor.y_top)
        H = np.where(on, np.minimum(H, low.at(gx, gy)), H)
    H = H - drop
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
