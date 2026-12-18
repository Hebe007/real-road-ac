# real-road-ac

Turns a real Dutch road into an Assetto Corsa track: give it a Google Maps directions link, get a track folder.

It finds the route on the national road map (NWB), lays the road on the real ground heights (AHN, 0.5 m survey)
and covers the land with aerial photos. You drive a 4.5 m asphalt road with bumpy concrete grass blocks along both
edges and 30 m of real ground either side, closed in by invisible walls, with the landscape around it to the
horizon. Start at one end, finish at the other.

Netherlands only: all data is Dutch open data from PDOK.

## Use

    pip install numpy scipy pillow pyproj tifffile imagecodecs
    python -m realroad "https://maps.app.goo.gl/..." --name my_road

The track lands in `out/my_road/` (and `out/my_road.zip`). Copy the `my_road` folder into
`assettocorsa\content\tracks\` and pick it in Content Manager.

Speed plateaus in the survey are found and built automatically. Dips from tree roots can be added by hand:
`--dips 2998,3074` (metres from the start), `--dip-depth 4` (cm), `--dip-side left`. Brick-paved stretches
(a brick bridge): `--pave 2120-2141`. A sharp bump across the road (a bridge joint): `--bump 2141` or `--bump 2141:3.5`
(height in cm).

Options: `--width 4.5` (asphalt width, m), `--edge 0.5` (edge strips, m; 0 = none), `--corridor 30` (drivable m
either side), `--texture 1024` (softer photos, smaller file), `--reverse` (the other way), `--via lat,lon` (force the route past a point),
`--from lat,lon --to lat,lon` (instead of a link), `--title "..."` (name in the game).

## Tests

    python -m pytest -q

## Data

Open data via PDOK: AHN heights (CC0), NWB road network (CC0), aerial photos by Beeldmateriaal Nederland
(CC BY 4.0).
