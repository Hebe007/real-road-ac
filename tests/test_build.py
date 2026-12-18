import math

import numpy as np

from realroad.build import Heights, Settings, background, corridor, fill_gaps, merge
from realroad.profile import make_profile
from realroad.kn5 import Mesh


def flat(level=0.0, slope_x=0.0):
    xs = np.arange(-200, 400, 1.0) + 0.5
    h = np.tile(level + slope_x * xs, (500, 1))
    return Heights(h.astype(np.float32), -200.0, 300.0, 1.0)


def line_l():  # 150 m east, then 100 m north
    a = [(x, 0.0) for x in np.arange(0, 150, 1.0)] + [(150.0, y) for y in np.arange(0, 101, 1.0)]
    from realroad.route import smooth_centerline
    return smooth_centerline(a, 1.0, 4.0)


def build(ground=None, s=None, profile=None):
    c = line_l()
    ground = ground or flat()
    profile = profile or make_profile(c, ground)
    return c, corridor(c, profile, ground, (75.0, 50.0), s or Settings()), profile


def phys(b, key):
    """All physics pieces of one surface as one mesh."""
    return merge(*[m for k, m in b.physics.items() if k.split("_")[0] == key])


def tri_normals(m: Mesh):
    v = np.asarray(m.vertices)
    t = np.asarray(m.indices).reshape(-1, 3)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True), v[t].mean(axis=1)


def test_fill_gaps_is_smooth_and_keeps_known_values():
    h = np.full((50, 50), 1.0)
    h[:, 25:] = 3.0
    h[10:40, 20:30] = np.nan
    f = fill_gaps(h)
    assert np.isfinite(f).all()
    assert f[0, 0] == 1.0 and f[0, 49] == 3.0
    assert 1.0 < f[25, 25] < 3.0


def test_ground_and_road_face_up_and_road_is_on_top():
    c, b, hr = build()
    for key in ("GRASS", "ROAD", "KERB"):
        n, _ = tri_normals(phys(b, key))
        assert (n[:, 1] > 0.9).all(), key
    # stored normals up too
    assert min(n[1] for n in phys(b, "ROAD").normals) > 0.9
    road_y = np.asarray(phys(b, "ROAD").vertices)[:, 1]
    ground_y = np.asarray(phys(b, "GRASS").vertices)[:, 1]
    assert road_y.min() > ground_y.min()  # ground under the road sinks below it


def test_road_width_and_heights_follow_slope():
    s = Settings(road_width=6.0)
    c, b, hr = build(flat(0.0, 0.01), s)
    v = np.asarray(b.physics["ROAD_0"].vertices)
    left, right = v[0::5], v[4::5]
    w = np.hypot(left[:, 0] - right[:, 0], left[:, 2] - right[:, 2])
    assert np.allclose(w, 6.0, atol=0.05)
    v = np.asarray(phys(b, "ROAD").vertices)
    assert abs(v[:, 1].max() - (0.01 * 150 + s.camber)) < 0.1  # east end higher


def test_walls_surround_the_corridor_facing_in():
    s = Settings()
    c, b, _ = build(s=s)
    n, centres = tri_normals(phys(b, "WALL"))
    assert len(n) > 100
    assert np.allclose(n[:, 1], 0, atol=1e-6)  # upright
    # every wall faces towards the centre line
    cl = b.centre
    for nn, p in zip(n[::7], centres[::7]):
        d = np.hypot(cl[:, 0] - p[0], cl[:, 1] - p[2])
        k = int(np.argmin(d))
        to_road = np.array([cl[k, 0] - p[0], cl[k, 1] - p[2]])
        assert d[k] > s.corridor - 3
        assert nn[0] * to_road[0] + nn[2] * to_road[1] > 0


def test_looks_are_double_sided_with_photo_uvs():
    _, b, _ = build()
    assert b.looks and b.asphalt and b.edges
    for m in [*b.looks.values(), *b.asphalt.values(), *b.edges.values()]:
        n, _ = tri_normals(m)
        assert (n[:, 1] > 0).sum() == (n[:, 1] < 0).sum()
    for m in b.looks.values():
        uv = np.asarray(m.uvs)
        assert uv.min() > -0.01 and uv.max() < 1.01


def test_background_leaves_a_hole_and_sits_lower():
    g = flat(2.0)
    m = background(g, (-100, -100, 300, 300), 20.0, (75.0, 50.0), drop=0.5,
                   hole=lambda x, y: (abs(x - 100) < 50) & (abs(y - 100) < 50))
    v = np.asarray(m.vertices)
    assert np.allclose(v[:, 1], 1.5)
    n, centres = tri_normals(m)
    inside = (abs(centres[:, 0] + 75 - 100) < 40) & (abs(-centres[:, 2] + 50 - 100) < 40)
    assert not inside.any()
    assert math.isclose((n[:, 1] > 0).mean(), 0.5)


def test_bridge_gap_is_a_straight_line():
    from realroad.route import resample
    c = resample([(0.0, 0.0), (200.0, 0.0)], 1.0)
    h = np.full((100, 300), 1.0, dtype=np.float32)
    h[:, 140:160] = np.nan  # x 90..110 unknown, ground all around at 1 m
    survey = Heights(h, -50.0, 50.0, 1.0)
    ground = Heights(fill_gaps(h) - np.isnan(h) * 2.0, -50.0, 50.0, 1.0)  # filled 2 m lower: must not be used
    p = make_profile(c, ground, survey=survey)
    assert np.allclose(p.height(p.s), 1.0, atol=1e-3)


def test_edge_strips_sit_just_below_the_asphalt_either_side():
    s = Settings(road_width=4.0, edge=0.5)
    c, b, hr = build(s=s)
    k = np.asarray(phys(b, "KERB").vertices)
    r = np.asarray(phys(b, "ROAD").vertices)
    assert k[:, 1].max() < r[:, 1].max()
    # on the straight (first 100 m, AC z = -(0 - 50) = 50): the strips are 2.0..2.5 m from the centre
    straight = (k[:, 0] + 75 > 10) & (k[:, 0] + 75 < 100)
    off = np.abs(-k[straight, 2] + 50)
    assert off.min() > 1.95 and off.max() < 2.55
    assert (off < 2.25).any() and (off > 2.25).any()


def test_ground_stays_below_road_and_edges():
    c, b, hr = build()
    g = phys(b, "GRASS")
    gv = np.asarray(g.vertices)
    for key in ("ROAD", "KERB"):
        v = np.asarray(phys(b, key).vertices)
        # the ground vertex nearest each road vertex (2 m grid: within 1.5 m) is lower
        from scipy.spatial import cKDTree
        d, i = cKDTree(gv[:, [0, 2]]).query(v[:, [0, 2]])
        assert (gv[i, 1] < v[:, 1] - 0.01).all(), key


def test_physics_comes_in_pieces_along_the_road():
    s = Settings(segment=100.0)
    _, b, _ = build(s=s)
    pieces = {k.split("_")[1] for k in b.physics}
    assert len(pieces) >= 3
    for k, m in b.physics.items():
        v = np.asarray(m.vertices)
        span = np.hypot(np.ptp(v[:, 0]), np.ptp(v[:, 2]))
        assert span < 100 + 2 * s.corridor + 10, k


def test_background_stays_under_the_detailed_ground():
    xs = np.arange(-100, 300, 1.0) + 0.5
    h = np.tile(np.where(np.abs(xs - 50) < 2, -1.0, 2.0), (400, 1)).astype(np.float32)  # a 1 m deep ditch
    fine = Heights(h, -100.0, 300.0, 1.0)
    coarse = Heights(np.full((50, 50), 2.0, np.float32), -100.0, 300.0, 8.0)  # misses the ditch
    m = background(coarse, (-100, -100, 300, 300), 20.0, (0.0, 0.0), drop=0.3, floor=fine)
    v = np.asarray(m.vertices)
    near = np.abs(v[:, 0] - 50) <= 20
    assert (v[near, 1] <= -1.3 + 1e-6).all()
