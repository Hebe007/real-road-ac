import pytest

from realroad.gmaps import route_points

LINK = ("https://www.google.com/maps/dir/Buorren+81-79/53.241309,5.8825243/data=!4m10!4m9!1m5!1m4!1s0x47c8fe6a95b85e2f"
        ":0x3c12be78ac1131b5!8m2!3d53.2259795!4d5.821357!1m1!4e1!3e0?utm_source=x")


def test_named_start_and_typed_end():
    assert route_points(LINK) == [(53.2259795, 5.821357), (53.241309, 5.8825243)]


def test_typed_both():
    assert route_points("https://www.google.com/maps/dir/52.1,5.2/52.3,5.4/@52.2,5.3,12z") == [(52.1, 5.2), (52.3, 5.4)]


def test_not_directions():
    with pytest.raises(ValueError):
        route_points("https://www.google.com/maps/place/Lekkum/@53.2,5.8,14z")
