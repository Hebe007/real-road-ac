import math

import numpy as np

from realroad.pdok import Road
from realroad.route import shortest, smooth_centerline


def road(i, a, b, coords, kind="RB"):
    return Road(i, a, b, coords, f"road{i}", "", kind)


# a square block: 1 -(0,0)..(100,0)- 2 -(100,0)..(100,100)- 3, and the long way 1 -(0,0)..(0,100)- 4 -..(100,100)- 3
ROADS = [road(1, 1, 2, [(0, 0), (100, 0)]), road(2, 2, 3, [(100, 0), (100, 100)]),
         road(3, 1, 4, [(0, 0), (0, 300)]), road(4, 4, 3, [(0, 300), (100, 300), (100, 100)])]


def test_takes_the_shorter_way_and_starts_on_the_road():
    line, used = shortest(ROADS, [(-5, 20), (105, 80)])  # start beside road 3, end beside road 2
    assert line[0] == (0, 20) and line[-1] == (100, 80)
    assert [r.id for r in used] == [3, 1, 2]
    assert line[1] == (0, 0)


def test_cycle_paths_are_ignored():
    shortcut = road(9, 1, 3, [(0, 0), (100, 100)], kind="FP")
    _, used = shortest(ROADS + [shortcut], [(0, 1), (100, 99)])
    assert 9 not in [r.id for r in used]


def test_both_stops_on_one_road_piece():
    line, used = shortest(ROADS, [(80, 2), (20, -2)])
    assert line == [(80, 0), (20, 0)] and [r.id for r in used] == [1]


def test_smoothing_rounds_corners_but_keeps_ends():
    c = smooth_centerline([(0, 0), (50, 0), (50, 50)], step=1.0, radius=4.0)
    assert np.allclose(c[0], (0, 0)) and np.allclose(c[-1], (50, 50))
    corner = min(c, key=lambda p: math.dist(p, (50, 0)))
    assert math.dist(corner, (50, 0)) > 1.0  # cut the corner
    steps = np.hypot(*np.diff(c, axis=0).T)
    assert np.allclose(steps, steps.mean(), atol=0.05)
