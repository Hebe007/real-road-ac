"""Start and end of a Google Maps directions link (short maps.app.goo.gl links are followed first)."""
from __future__ import annotations

import re
import urllib.parse
import urllib.request

LatLon = tuple[float, float]
_PLAIN = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")
_PLACE = re.compile(r"!3d(-?\d+(?:\.\d+)?)!4d(-?\d+(?:\.\d+)?)")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def resolve(url: str) -> str:
    """The long google.com/maps URL behind a short link (one redirect at a time, at most 5)."""
    opener = urllib.request.build_opener(_NoRedirect)
    for _ in range(5):
        if "/maps/" in urllib.parse.urlparse(url).path:
            return url
        try:
            opener.open(urllib.request.Request(url, method="HEAD"), timeout=30)
            return url
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                url = urllib.parse.urljoin(url, e.headers["Location"])
            else:
                raise
    return url


def route_points(url: str) -> list[LatLon]:
    """Every stop of a /maps/dir/ link in order: typed coordinates as they are, named places from the
    coordinates Google stores for them in the data part (in the same order)."""
    path = urllib.parse.urlparse(url).path
    if "/dir/" not in path:
        raise ValueError("not a Google Maps directions link (it should contain /maps/dir/)")
    parts = [urllib.parse.unquote_plus(p) for p in path.split("/dir/", 1)[1].split("/")]
    data = next((p for p in parts if p.startswith("data=")), "")
    stops = [p for p in parts if p and not p.startswith(("data=", "@"))]
    places = iter((float(a), float(b)) for a, b in _PLACE.findall(data))
    out = []
    for s in stops:
        m = _PLAIN.match(s)
        if m:
            out.append((float(m.group(1)), float(m.group(2))))
        else:
            try:
                out.append(next(places))
            except StopIteration:
                raise ValueError(f"no coordinates for '{s}' in the link; use --from/--to") from None
    if len(out) < 2:
        raise ValueError("the link needs a start and an end")
    return out
