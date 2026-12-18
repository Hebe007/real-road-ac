"""The road's height along its length: the smoothed survey, plus speed plateaus found in it, plus dips.

Plateaus (raised junctions, verkeersplateaus) are short steps up and down of 5-15 cm. The survey shows them, but
the smoothing that keeps survey noise out of the road would flatten them, so they are found first and built
sharp. Dips from tree roots are smaller than the survey can tell apart from its noise; they are placed by hand.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .build import PAVE_RAMP as RAMP, Heights

STEP = 3  # metres a plateau ramp is measured over
MIN_STEP = 0.05  # rise beyond the road's own slope that counts as a ramp
PLATEAU_LEN = (6, 40)  # metres between the up and down ramp
NEAR_GAP = 15  # metres: no plateaus this close to a gap in the survey (bridges)


DIP_LENGTH = 2.5  # metres along the road


@dataclass
class Dip:
    at: float  # metres from the start
    depth: float = 0.04  # metres
    side: str = "left"  # left / right of the driving direction, or both
    length: float = DIP_LENGTH

    def weight(self, lateral, half_width: float):
        """How much of the depth at `lateral` m left of the centre: full under that side's wheels, fading out
        towards the middle of the road (a quarter at the centre line, nothing in the other lane)."""
        if self.side == "both":
            return np.ones_like(np.asarray(lateral, float))
        x = np.asarray(lateral, float) * (1 if self.side == "left" else -1)
        t = np.clip((x + 0.5) / (half_width / 2 + 0.5), 0, 1)
        return t * t * (3 - 2 * t)


@dataclass
class RoadProfile:
    s: np.ndarray  # arc length of the centre line points (m)
    base: np.ndarray  # smoothed road height there
    plateaus: list[tuple[float, float, float]] = field(default_factory=list)  # (up ramp middle, down ramp middle, height)
    dips: list[Dip] = field(default_factory=list)  # a negative depth makes a bump
    paved: list[tuple[float, float]] = field(default_factory=list)  # brick stretches (from, to), besides plateaus

    def paved_spans(self) -> list[tuple[float, float]]:
        """Brick-paved stretches: the hand-given ones and every plateau from the foot of one ramp to the other."""
        return sorted(list(self.paved) + [(up - RAMP / 2, down + RAMP / 2) for up, down, _ in self.plateaus])

    def extra_slices(self) -> np.ndarray:
        """Slice positions short dips and bumps need (at least 8 slices over their length)."""
        out = [np.arange(d.at - d.length / 2 - 0.5, d.at + d.length / 2 + 0.5, min(0.5, d.length / 8))
               for d in self.dips]
        return np.concatenate(out) if out else np.zeros(0)

    def height(self, s, lateral: float = 0.0, half_width: float = 2.25) -> np.ndarray:
        """Road surface height at arc length(s) s, `lateral` m left of the centre (camber not included)."""
        s = np.asarray(s, float)
        h = np.interp(s, self.s, self.base)
        for up, down, ph in self.plateaus:
            rise = np.clip((s - (up - RAMP / 2)) / RAMP, 0, 1)
            fall = np.clip(((down + RAMP / 2) - s) / RAMP, 0, 1)
            h = h + ph * np.minimum(rise, fall)
        for d in self.dips:
            u = np.clip((s - d.at) / (d.length / 2), -1, 1)
            h = h - d.depth * d.weight(lateral, half_width) * 0.5 * (1 + np.cos(np.pi * u))
        return h

    def in_detail(self, s) -> np.ndarray:
        """Where the road needs fine slices (plateaus and dips, with a margin)."""
        s = np.asarray(s, float)
        out = np.zeros(s.shape, bool)
        for up, down, _ in self.plateaus:
            out |= (s >= up - RAMP - 4) & (s <= down + RAMP + 4)
        for d in self.dips:
            out |= np.abs(s - d.at) <= d.length / 2 + 2
        return out


def survey_line(c: np.ndarray, ground: Heights, survey: Heights | None) -> tuple[np.ndarray, np.ndarray]:
    """Road height under centre line c (1 m apart), averaged over 2 m across, unsmoothed; gaps in the survey
    (bridges) bridged in a straight line. Also returns where the survey had a gap."""
    t = np.gradient(c, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    src = survey or ground
    samples = np.array([src.at(c[:, 0] + n[:, 0] * o, c[:, 1] + n[:, 1] * o) for o in (-1.0, 0.0, 1.0)])
    known = np.isfinite(samples)
    h = np.where(known, samples, 0).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
    ok = known.any(axis=0)
    if not ok.any():
        return ground.at(c[:, 0], c[:, 1]), ~ok
    if not ok.all():
        i = np.arange(len(h))
        h[~ok] = np.interp(i[~ok], i[ok], h[ok])
    return h, ~ok


def find_plateaus(h: np.ndarray, gap: np.ndarray) -> list[tuple[int, int]]:
    """(up, down) index pairs of plateau ramps in a 1 m height line: a rise of MIN_STEP over STEP m beyond the
    road's own slope, then a fall like it 6-40 m later, away from survey gaps."""
    fine = gaussian_filter1d(h, 0.7, mode="nearest")
    slope = np.gradient(gaussian_filter1d(fine, 10, mode="nearest"))
    step = np.zeros_like(fine)
    step[:-STEP] = fine[STEP:] - fine[:-STEP] - STEP * slope[:-STEP]
    near_gap = np.convolve(gap.astype(float), np.ones(2 * NEAR_GAP + 1), mode="same") > 0

    def peaks(sign):
        v = sign * step
        return [i for i in range(len(v)) if v[i] >= MIN_STEP and not near_gap[i]
                and v[i] == v[max(0, i - 3):i + 4].max()]

    ups, downs = peaks(1), peaks(-1)
    out = []
    for u in ups:
        later = [d for d in downs if PLATEAU_LEN[0] <= d - u <= PLATEAU_LEN[1]]
        if later and (not out or u > out[-1][1]):
            out.append((u, later[0]))
    return out


def make_profile(c: np.ndarray, ground: Heights, survey: Heights | None = None, smooth_m: float = 6.0,
                 dips: list[Dip] | None = None, plateaus: bool = True,
                 paved: list[tuple[float, float]] | None = None) -> RoadProfile:
    """c: centre line, 1 m apart."""
    h, gap = survey_line(c, ground, survey)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    found = find_plateaus(h, gap) if plateaus else []
    flat = h.copy()
    i = np.arange(len(h))
    pl = []
    for u, d in found:
        a, b = max(0, u - 2), min(len(h) - 1, d + STEP + 2)
        flat[a:b + 1] = np.interp(i[a:b + 1], [a, b], [h[a], h[b]])
    base = gaussian_filter1d(flat, smooth_m, mode="nearest")
    slope = np.gradient(base)
    R = STEP + 1

    def ramp(i: int, sign: int) -> float:
        """Biggest rise (sign 1) or fall (-1) over R m around index i, beyond the road's own slope."""
        js = range(max(0, i - 1), min(len(h) - R, i + 2))
        return max(sign * (h[j + R] - h[j] - R * slope[j]) for j in js)

    for u, d in found:
        top = (ramp(u, 1) + ramp(d, -1)) / 2
        if top > 0.03:
            pl.append((float(s[u] + STEP / 2), float(s[d] + STEP / 2), float(top)))
    return RoadProfile(s, base, pl, list(dips or []), list(paved or []))
