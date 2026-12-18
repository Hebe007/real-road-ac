"""Write the Assetto Corsa track folder: <name>/<name>.kn5, data/surfaces.ini, ui/ui_track.json + pictures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .build import Built
from .dds import dxt1_mipmapped
from .kn5 import Material, Mesh, Node, dummy, write_kn5
from .textures import asphalt, edge_blocks, pavers

# Road from Los Setto's tuned values; edge strips (concrete grass blocks) bumpy with a little less grip; grass
# drivable (rally-like) so a trip onto the verge isn't the end of the run.
SURFACES = """[SURFACE_0]
KEY=ROAD
FRICTION=0.99
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0
IS_VALID_TRACK=1
BLACK_FLAG_TIME=0
SIN_HEIGHT=0
SIN_LENGTH=0
IS_PITLANE=0
VIBRATION_GAIN=0
VIBRATION_LENGTH=0

[SURFACE_1]
KEY=KERB
FRICTION=0.9
DAMPING=0
WAV=kerb.wav
WAV_PITCH=1.1
FF_EFFECT=1
DIRT_ADDITIVE=0
IS_VALID_TRACK=1
BLACK_FLAG_TIME=0
SIN_HEIGHT=0.012
SIN_LENGTH=0.17
IS_PITLANE=0
VIBRATION_GAIN=0.8
VIBRATION_LENGTH=0.17
_EXT_SURFACE_TYPE=KERB

[SURFACE_2]
KEY=BRICK
FRICTION=0.95
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0
IS_VALID_TRACK=1
BLACK_FLAG_TIME=0
SIN_HEIGHT=0.003
SIN_LENGTH=0.1
IS_PITLANE=0
VIBRATION_GAIN=0.3
VIBRATION_LENGTH=0.1

[SURFACE_3]
KEY=GRASS
FRICTION=0.66
DAMPING=0.04
WAV=grass.wav
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0.3
IS_VALID_TRACK=0
BLACK_FLAG_TIME=0
SIN_HEIGHT=0.01
SIN_LENGTH=0.6
IS_PITLANE=0
VIBRATION_GAIN=0.15
VIBRATION_LENGTH=0.5
_EXT_SURFACE_TYPE=GRASS
"""

START_AT = 10.0  # metres along the road where the car stands
GATE_AT = 15.0  # start gate this far in, finish gate this far before the end


def gates(b: Built, road_width: float) -> dict[str, list[float]]:
    c, y = b.centre, b.road_y
    n = len(c)

    def frame(i: int):
        i = int(np.clip(i, 1, n - 2))
        f = c[i + 1] - c[i - 1]
        return (float(c[i, 0]), float(y[i]), float(c[i, 1])), (float(f[0]), float(f[1]))

    def gate(i: int, prefix: str) -> dict[str, list[float]]:
        (x, h, z), (fx, fz) = frame(i)
        ln = float(np.hypot(fx, fz)) or 1.0
        lx, lz = fz / ln, -fx / ln  # left of the driving direction (AC: X east, Z south; north = -Z, left = west)
        w = road_width / 2 + 1.0
        return {f"{prefix}_L": dummy((x + lx * w, h + 0.5, z + lz * w), (fx, fz)),
                f"{prefix}_R": dummy((x - lx * w, h + 0.5, z - lz * w), (fx, fz))}

    (x, h, z), fwd = frame(int(START_AT))
    start = dummy((x, h + 0.3, z), fwd)
    out = {"AC_START_0": start, "AC_PIT_0": start, "AC_HOTLAP_START_0": start}
    out |= gate(int(GATE_AT), "AC_AB_START")
    out |= gate(n - 1 - int(GATE_AT), "AC_AB_FINISH")
    return out


def write(out: Path, name: str, b: Built, photos: dict[tuple[int, int], Image.Image], tile: float,
          bg: Mesh | None, bg_photo: Image.Image | None, road_width: float, title: str, description: str,
          preview: Image.Image, length_m: float) -> Path:
    folder = Path(out) / name
    (folder / "data").mkdir(parents=True, exist_ok=True)
    (folder / "ui").mkdir(parents=True, exist_ok=True)

    textures: dict[str, bytes] = {"asphalt.dds": dxt1_mipmapped(asphalt()),
                                  "edge_blocks.dds": dxt1_mipmapped(edge_blocks()),
                                  "pavers.dds": dxt1_mipmapped(pavers())}
    materials: list[Material] = [Material("physics"), Material("asphalt", "asphalt.dds", 0.45, 0.45),
                                 Material("edge_blocks", "edge_blocks.dds", 0.45, 0.45),
                                 Material("pavers", "pavers.dds", 0.45, 0.45)]
    nodes: list[Node] = [Node(f"1{key}", mesh, 0, visible=False) for key, mesh in b.physics.items() if mesh.indices]
    nodes += [Node(f"asphalt_{k}", m, 1) for k, m in sorted(b.asphalt.items()) if m.indices]
    nodes += [Node(f"edge_{k}", m, 2) for k, m in sorted(b.edges.items()) if m.indices]
    nodes += [Node(f"pavers_{k}", m, 3) for k, m in sorted(b.pavers.items()) if m.indices]
    for key in sorted(b.looks):
        ground = b.looks[key]
        tex = f"photo_{key[0]}_{key[1]}.dds"
        textures[tex] = dxt1_mipmapped(photos[key])
        materials.append(Material(f"photo_{key[0]}_{key[1]}", tex))
        if ground.indices:
            nodes.append(Node(f"ground_{key[0]}_{key[1]}", ground, len(materials) - 1))
    if bg is not None and bg.indices and bg_photo is not None:
        textures["background.dds"] = dxt1_mipmapped(bg_photo)
        materials.append(Material("background", "background.dds"))
        nodes.append(Node("background", bg, len(materials) - 1))
    write_kn5(folder / f"{name}.kn5", nodes, gates(b, road_width), materials, textures)

    (folder / "data" / "surfaces.ini").write_text(SURFACES)
    (folder / "ui" / "ui_track.json").write_text(json.dumps({
        "name": title, "description": description, "tags": ["real road", "point to point", "netherlands"],
        "geotags": [], "country": "Netherlands", "city": "", "length": f"{length_m / 1000:.1f} km",
        "width": f"{road_width:g} m", "pitboxes": "1", "run": "A to B"}, indent=2, ensure_ascii=False))
    preview.save(folder / "ui" / "preview.png")
    outline(b.centre).save(folder / "ui" / "outline.png")
    return folder


def outline(centre: np.ndarray, size: int = 512) -> Image.Image:
    """The route as a white line on transparent (Content Manager's track outline)."""
    lo, hi = centre.min(axis=0), centre.max(axis=0)
    scale = (size - 40) / max(float((hi - lo).max()), 1.0)
    pts = [(20 + (p[0] - lo[0]) * scale, 20 + (p[1] - lo[1]) * scale) for p in centre[::4]]  # AC Z = south = down
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(im).line(pts, fill=(255, 255, 255, 255), width=6, joint="curve")
    return im

