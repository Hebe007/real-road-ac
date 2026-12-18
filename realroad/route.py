"""The shortest drive along the road network between stops, and the smoothed centre line of it."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .pdok import Road

P = tuple[float, float]
NOT_FOR_CARS = {"FP", "VP", "BU", "VV", "OVB", "CADO", "TN", "BST"}  # cycle, foot, bus, ferry, ...


@dataclass
class _Edge:
    a: object
    b: object
    coords: list[P]
    road: Road


def _length(c: list[P]) -> float:
    return sum(math.dist(c[i], c[i + 1]) for i in range(len(c) - 1))


def _project(p: P, c: list[P]) -> tuple[float, int, P]:
    """(distance, segment index, closest point) of p on polyline c."""
    best = (math.inf, 0, c[0])
    for i in range(len(c) - 1):
        (ax, ay), (bx, by) = c[i], c[i + 1]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
        q = (ax + t * dx, ay + t * dy)
        d = math.dist(p, q)
        if d < best[0]:
            best = (d, i, q)
    return best


def shortest(roads: list[Road], stops: list[P]) -> tuple[list[P], list[Road]]:
    """Polyline through every stop in order, along roads cars may use, and the roads it takes (in order)."""
    edges = [_Edge(r.beg, r.end, r.coords, r) for r in roads if r.kind not in NOT_FOR_CARS and len(r.coords) >= 2]
    if not edges:
        raise ValueError("no roads found around the route")
    line: list[P] = []
    used: list[Road] = []
    for k in range(len(stops) - 1):
        part, rs = _leg(edges, stops[k], stops[k + 1])
        line += part if not line else part[1:]
        used += [r for r in rs if not used or used[-1] is not r]
    return line, used


def _leg(edges: list[_Edge], s: P, t: P) -> tuple[list[P], list[Road]]:
    def split_at(p: P, tag: str) -> list[_Edge]:
        e = min(edges, key=lambda e: _project(p, e.coords)[0])
        d, i, q = _project(p, e.coords)
        if d > 300:
            raise ValueError(f"no road within 300 m of the {tag}")
        return [_Edge(e.a, tag, e.coords[:i + 1] + [q], e.road), _Edge(tag, e.b, [q] + e.coords[i + 1:], e.road)]

    extra = split_at(s, "START") + split_at(t, "END")
    s_edge = extra[0].road
    if s_edge is extra[2].road:  # both stops on the same road piece: drive along it directly
        c = extra[2].road.coords
        _, i, q = _project(s, c)
        _, j, r = _project(t, c)
        if (i, math.dist(c[i], q)) <= (j, math.dist(c[j], r)):
            return [q] + c[i + 1:j + 1] + [r], [s_edge]
        return ([r] + c[j + 1:i + 1] + [q])[::-1], [s_edge]
    adj: dict[object, list[tuple[object, list[P], Road]]] = {}
    split_roads = (extra[0].road, extra[2].road)
    for e in [e for e in edges if not any(e.road is r for r in split_roads)] + extra:
        adj.setdefault(e.a, []).append((e.b, e.coords, e.road))
        adj.setdefault(e.b, []).append((e.a, e.coords[::-1], e.road))
    dist, prev, heap = {"START": 0.0}, {}, [(0.0, 0, "START")]
    n = 1
    while heap:
        d, _, u = heapq.heappop(heap)
        if u == "END":
            break
        if d > dist.get(u, math.inf):
            continue
        for v, c, r in adj.get(u, []):
            nd = d + _length(c)
            if nd < dist.get(v, math.inf):
                dist[v], prev[v] = nd, (u, c, r)
                heapq.heappush(heap, (nd, n, v))
                n += 1
    if "END" not in prev:
        raise ValueError("the start and end are not connected by roads cars may use")
    pieces, rs, v = [], [], "END"
    while v != "START":
        u, c, r = prev[v]
        pieces.append(c)
        rs.append(r)
        v = u
    line: list[P] = []
    for c in reversed(pieces):
        line += c if not line else c[1:]
    return line, list(reversed(rs))


def resample(line: list[P], step: float) -> np.ndarray:
    """Points every `step` metres along the line (ends kept), as an (n, 2) array."""
    a = np.asarray(line, dtype=float)
    seg = np.hypot(*np.diff(a, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-6])
    a = a[keep]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
    n = max(2, int(round(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, a[:, 0]), np.interp(t, s, a[:, 1])])


def smooth_centerline(line: list[P], step: float = 1.0, radius: float = 4.0) -> np.ndarray:
    """Resampled every `step` m with sharp corners rounded (Gaussian, sigma `radius` m); ends stay put."""
    a = resample(line, step)
    if len(a) < 5:
        return a
    sig = radius / step
    pad = int(4 * sig) + 1
    # mirror the line through its ends (point reflection) so smoothing doesn't pull the ends inwards
    head = 2 * a[0] - a[1:pad + 1][::-1]
    tail = 2 * a[-1] - a[-pad - 1:-1][::-1]
    ext = np.vstack([head, a, tail])
    sm = gaussian_filter1d(ext, sig, axis=0, mode="nearest")[pad:pad + len(a)]
    return resample([tuple(p) for p in sm], step)
