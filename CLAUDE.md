# real-road-ac

Builds an Assetto Corsa track of a real Dutch road from a Google Maps directions link (see README.md).
Side project of the Los Setto user (repo Hebe007/gta-ac-merge); its `kn5` writer started as a copy of
`tools/surfacegen/surfacegen/kn5.py` there.

## Working with the user
Not a programmer; Windows PC with AC + Content Manager + CSP; tests in game and reports back. Plain words, short
concrete steps. They wanted "just a drivable road", little time spent: keep changes small. Changes go to `main`.

## How it works
`gmaps` (link -> stops) -> `pdok` (NWB roads, AHN heights, aerial photos; cached in ~/.cache/realroad) ->
`route` (shortest car route, smoothed centre line) -> `build` (physics, invisible, in 250 m pieces: 1ROAD asphalt,
1KERB edge strips of concrete grass blocks (bumpy), 1GRASS corridor 5-8 cm under the road, 1WALL around it;
looks, drawn from both sides: asphalt/edge with generated tiled textures (`textures`), ground with the aerial photo
per 256 m tile, a coarse background kept under the detailed ground) -> `track` (kn5 with DXT1 textures,
surfaces.ini, ui). AC space: X east, Y up, Z south.
Bridges: AHN has no heights there; the road runs straight across the gap.

## Network
Needs service.pdok.nl and maps.app.goo.gl (the cloud environment "real-road-ac" allows them).
OpenStreetMap's overpass-api.de was unreachable from the cloud, hence NWB.

## Open (waiting for the user's in-game test)
Lekkum > Canterlanswei > Gytsjerk, 5.3 km. Round 1 (18 Dec): loads; blurry ground, road not distinguishable,
no bumpy edge strips, after the bridge + junction (~2.2 km) a "big bump", then very bumpy, fell through the floor.
File checks found no hole or step; suspects fixed in round 2: one huge grass physics piece split at a seam right
there (now 250 m pieces), CSP perlin noise on grass with grass only 4 cm under the road (noise off, 8 cm),
background poking above ground in ditches (now kept under). Round 2 adds asphalt + edge strips, sharper photos.
Asked: is there a real speed bump/plateau at that junction that's missing (road heights are smoothed over 6 m)?

## Build and test
    python -m pytest -q
    python -m realroad "<link>" --name <name>
