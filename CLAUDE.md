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
Road heights (`profile`): survey under the road smoothed over 6 m; speed plateaus found in the survey (step of
5+ cm up, then down 6-40 m later, away from bridges) and built sharp (1.5 m ramps, paved top); tree-root dips
placed by hand (`--dips`); brick stretches (`--pave`, surface BRICK) and sharp bumps (`--bump`) too. Bridges: AHN has no heights there; the road runs straight across the gap.

## Network
Needs service.pdok.nl and maps.app.goo.gl (the cloud environment "real-road-ac" allows them).
OpenStreetMap's overpass-api.de was unreachable from the cloud, hence NWB.

## Open (waiting for the user's in-game test)
Lekkum > Canterlanswei > Gytsjerk, 5.3 km. Build command for this track:
    python -m realroad "https://maps.app.goo.gl/VNBc28QkgJkBCVFAA" --name lekkum_gytsjerk \
        --dips 2998,3074,3153,3306 --pave 2120-2141 --bump 2141
Round 1 (18 Dec): loads; blurry ground, road not distinguishable, no bumpy edge strips, "fell through the floor"
around the junction after the bridge. File checks found no hole or step; round 2 fixed the suspects (one huge grass
physics piece with its seam right there -> 250 m pieces; CSP perlin noise on grass 4 cm under the road -> off, 8 cm;
background poking up in ditches -> kept under) and added asphalt, edge strips, sharper photos.
Round 3 (18 Dec, the user's real-life notes): the junction to Wyns (Eggedyk, ~2.81 km) has a speed plateau -> found
in AHN, 12 cm, 2804-2820 m; after it, until the 2nd bridge, 3-4 noticeable dips from tree roots, mostly left
side -> 4 dips of 4 cm, left wheels, at the survey's deepest left-lane dips (positions a guess; ask the user).
Round 4 (18 Dec): the 1st bridge (2120-2141 m, from the railings in the photo) is brick -> BRICK surface + paving
look (plateau tops too); a sharp bump at its end -> 3.5 cm, 0.8 m ridge across the road at 2141.
Waiting: rounds 2-4 in game (falling through gone? plateau, dips, brick bridge + bump, looks, walls, start/finish).

## Build and test
    python -m pytest -q
    python -m realroad "<link>" --name <name>
