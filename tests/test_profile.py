import numpy as np

from realroad.build import Heights, Settings, corridor, merge
from realroad.profile import Dip, make_profile
from realroad.route import resample


def straight(n=300):
    return resample([(0.0, 0.0), (float(n), 0.0)], 1.0)


def ground_with(fn):
    xs = np.arange(-50, 400, 0.5) + 0.25
    h = np.tile(fn(xs), (200, 1)).astype(np.float32)
    return Heights(h, -50.0, 50.0, 0.5)


def test_a_surveyed_plateau_is_built_sharp():
    # flat road at 0.2 m with a 10 cm plateau from x = 150 to 165, 1.5 m ramps
    g = ground_with(lambda x: 0.2 + 0.1 * np.clip(np.minimum(x - 149, 166 - x) / 1.5, 0, 1))
    c = straight()
    p = make_profile(c, g)
    assert len(p.plateaus) == 1
    up, down, ph = p.plateaus[0]
    assert abs(up - 150) < 2 and abs(down - 165) < 2 and 0.07 < ph < 0.12
    h = p.height(np.array([140.0, 157.0, 175.0]))
    assert abs(h[0] - 0.2) < 0.01 and abs(h[1] - 0.3) < 0.03 and abs(h[2] - 0.2) < 0.01


def test_gentle_slopes_and_bridges_are_not_plateaus():
    g = ground_with(lambda x: 0.02 * x)  # a steady 2 % climb
    assert make_profile(straight(), g).plateaus == []


def test_dips_hit_the_left_wheels_and_leave_the_rest_alone():
    c = straight()
    g = ground_with(lambda x: 0.0 * x)
    p = make_profile(c, g, dips=[Dip(100.0, 0.04, "left"), Dip(200.0, 0.03, "left")])
    assert abs(p.height(100.0, 1.9) + 0.04) < 1e-3  # left wheel track: full depth
    assert abs(p.height(200.0, 1.9) + 0.03) < 1e-3
    assert abs(p.height(100.0, 0.0)) < 0.015  # centre: a little
    assert abs(p.height(100.0, -1.9)) < 1e-6  # right wheels: nothing
    assert abs(p.height(101.3, 1.9)) < 1e-6  # 2.5 m long
    s = np.arange(0, 300, 0.25)
    assert np.abs(p.height(s, 1.9)[(np.abs(s - 100) > 1.3) & (np.abs(s - 200) > 1.3)]).max() < 1e-6


def test_road_follows_plateau_and_ground_stays_under():
    g = ground_with(lambda x: 0.2 + 0.1 * np.clip(np.minimum(x - 149, 166 - x) / 1.5, 0, 1))
    c = straight()
    p = make_profile(c, g, dips=[Dip(220.0, 0.05, "left")])
    b = corridor(c, p, g, (150.0, 0.0), Settings())
    road = merge(*[m for k, m in b.physics.items() if k.startswith(("ROAD", "BRICK"))])
    v = np.asarray(road.vertices)
    top = v[(np.abs(v[:, 0] - 7) < 3)]  # around x = 157 (AC x = x - 150)
    assert top[:, 1].min() > 0.27
    assert b.pavers and any(k.startswith("BRICK") for k in b.physics)  # the plateau is paved
    grass = merge(*[m for k, m in b.physics.items() if k.startswith("GRASS")])
    gv = np.asarray(grass.vertices)
    from scipy.spatial import cKDTree
    _, i = cKDTree(v[:, [0, 2]]).query(gv[:, [0, 2]])
    near = np.hypot(*(gv[:, [0, 2]] - v[i][:, [0, 2]]).T) < 0.8
    assert (gv[near, 1] < v[i][near, 1] - 0.02).all()


def test_a_paved_stretch_is_brick_and_the_rest_asphalt():
    c = straight()
    g = ground_with(lambda x: 0.0 * x)
    p = make_profile(c, g, paved=[(120.0, 141.0)])
    b = corridor(c, p, g, (150.0, 0.0), Settings())
    brick = merge(*[m for k, m in b.physics.items() if k.startswith("BRICK")])
    road = merge(*[m for k, m in b.physics.items() if k.startswith("ROAD")])
    bx = np.asarray(brick.vertices)[:, 0] + 150
    rx = np.asarray(road.vertices)[:, 0] + 150
    assert abs(bx.min() - 120) < 0.01 and abs(bx.max() - 141) < 0.01
    assert not ((rx > 120.5) & (rx < 140.5)).any()
    assert rx.min() < 1 and rx.max() > 299


def test_a_bump_is_short_sharp_and_across_the_whole_road():
    c = straight()
    g = ground_with(lambda x: 0.0 * x)
    p = make_profile(c, g, dips=[Dip(141.0, -0.035, "both", 0.8)])
    for lat in (2.0, 0.0, -2.0):
        assert abs(p.height(141.0, lat) - 0.035) < 1e-4
        assert abs(p.height(141.45, lat)) < 1e-6
    b = corridor(c, p, g, (150.0, 0.0), Settings())
    road = merge(*[m for k, m in b.physics.items() if k.startswith("ROAD")])
    v = np.asarray(road.vertices)
    near = np.abs(v[:, 0] + 150 - 141) < 0.4
    assert near.sum() >= 5 * 5 and v[near, 1].max() > 0.03  # finely sliced, and the ridge is in the mesh
