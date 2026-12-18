# real-road-ac

Builds an Assetto Corsa track of a real Dutch road from a Google Maps directions link (see README.md).
Side project of the Los Setto user (repo Hebe007/gta-ac-merge); its `kn5` writer started as a copy of
`tools/surfacegen/surfacegen/kn5.py` there.

## Working with the user
Not a programmer; Windows PC with AC + Content Manager + CSP; tests in game and reports back. Plain words, short
concrete steps. They wanted "just a drivable road", little time spent: keep changes small. Changes go to `main`.

## How it works
`gmaps` (link -> stops) -> `pdok` (NWB roads, AHN heights, aerial photos; cached in ~/.cache/realroad) ->
`route` (shortest car route, smoothed centre line) -> `build` (physics: 1ROAD strip, 1GRASS corridor, 1WALL
around it, all invisible; looks: photo-textured ground/road per 256 m tile, drawn from both sides, plus a coarse
background) -> `track` (kn5 with DXT1 textures, surfaces.ini, ui). AC space: X east, Y up, Z south.
Bridges: AHN has no heights there; the road runs straight across the gap.

## Network
Needs service.pdok.nl and maps.app.goo.gl (the cloud environment "real-road-ac" allows them).
OpenStreetMap's overpass-api.de was unreachable from the cloud, hence NWB.

## Open (waiting for the user's in-game test)
First build: Lekkum > Canterlanswei > Gytsjerk, 5.3 km. Unverified in AC: track loads and shows, photos
the right way round, surfaces drive right, start/finish gates work, walls hold.

## Build and test
    python -m pytest -q
    python -m realroad "<link>" --name <name>
