"""kn5 (Assetto Corsa model, version 5) writer with textures and materials, plus a reader for tests.

Grown from Los Setto's physics-only writer. Format reference: Content Manager's open-source AcTools.Kn5File
(Kn5Writer.cs): "sc6969", int32 version, textures, materials, then the node tree depth-first. Strings are int32
length + UTF-8, bools are one byte, matrices are 16 floats row-major with the translation in row 4.
"""
from __future__ import annotations

import math
import struct
import sys
from array import array
from dataclasses import dataclass, field
from pathlib import Path

KN5_VERSION = 5
MAX_VERTS = 65535
NODE_BASE, NODE_MESH = 1, 2
IDENTITY = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]

V3 = tuple[float, float, float]


@dataclass
class Mesh:
    vertices: list[V3] = field(default_factory=list)  # AC space: X east, Y up, Z south
    indices: list[int] = field(default_factory=list)
    normals: list[V3] = field(default_factory=list)  # per vertex; empty = straight up
    uvs: list[tuple[float, float]] = field(default_factory=list)  # per vertex; empty = 0,0


@dataclass
class Material:
    name: str
    texture: str | None = None  # name of an entry in the textures dict (txDiffuse)
    ambient: float = 0.5
    diffuse: float = 0.4


@dataclass
class Node:
    """A mesh node. Physics comes from the name: 1ROAD..., 1GRASS..., 1WALL... (a digit, then the surface key)."""
    name: str
    mesh: Mesh
    material: int = 0
    visible: bool = True


def write_kn5(path: Path, nodes: list[Node], dummies: dict[str, list[float]],
              materials: list[Material] | None = None, textures: dict[str, bytes] | None = None) -> None:
    materials = materials or [Material("physics")]
    textures = textures or {}
    out = bytearray(b"sc6969")
    out += struct.pack("<i", KN5_VERSION)
    out += struct.pack("<i", len(textures))
    for name, data in textures.items():
        out += struct.pack("<i", 1) + _s(name) + struct.pack("<i", len(data)) + data
    out += struct.pack("<i", len(materials))
    for m in materials:
        out += _material(m)
    chunks = [(node.name if i == 0 else f"{node.name}_{i}", c, node)
              for node in nodes for i, c in enumerate(split(node.mesh))]
    out += _base_node(Path(path).stem, IDENTITY, len(chunks) + len(dummies))
    for name, mesh, node in chunks:
        out += _mesh_node(name, mesh, node.material, node.visible)
    for name, m in dummies.items():
        out += _base_node(name, m, 0)
    Path(path).write_bytes(bytes(out))


def split(mesh: Mesh) -> list[Mesh]:
    """Cut a mesh into pieces of at most 65535 vertices (kn5 indices are 16 bit)."""
    chunks = [Mesh()]
    remap: dict[int, int] = {}
    for t in range(0, len(mesh.indices), 3):
        tri = mesh.indices[t:t + 3]
        new = [i for i in dict.fromkeys(tri) if i not in remap]
        if len(chunks[-1].vertices) + len(new) > MAX_VERTS:
            chunks.append(Mesh())
            remap = {}
        cur = chunks[-1]
        for i in tri:
            if i not in remap:
                remap[i] = len(cur.vertices)
                cur.vertices.append(mesh.vertices[i])
                if mesh.normals:
                    cur.normals.append(mesh.normals[i])
                if mesh.uvs:
                    cur.uvs.append(mesh.uvs[i])
            cur.indices.append(remap[i])
    return [c for c in chunks if c.indices]


def _s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<i", len(b)) + b


def _material(m: Material) -> bytes:
    b = _s(m.name) + _s("ksPerPixel")
    b += struct.pack("<B?i", 0, False, 0)  # blend opaque, not alpha-tested, depth normal
    props = {"ksAmbient": m.ambient, "ksDiffuse": m.diffuse, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
             "ksEmissive": 0.0, "ksAlphaRef": 0.0}
    b += struct.pack("<i", len(props))
    for k, v in props.items():
        b += _s(k) + struct.pack("<f2f3f4f", v, *([0.0] * 9))
    if m.texture:
        b += struct.pack("<i", 1) + _s("txDiffuse") + struct.pack("<i", 0) + _s(m.texture)
    else:
        b += struct.pack("<i", 0)
    return b


def _base_node(name: str, matrix: list[float], children: int) -> bytes:
    return struct.pack("<i", NODE_BASE) + _s(name) + struct.pack("<i?", children, True) + struct.pack("<16f", *matrix)


def _mesh_node(name: str, m: Mesh, material: int, visible: bool) -> bytes:
    b = bytearray(struct.pack("<i", NODE_MESH) + _s(name) + struct.pack("<i?", 0, True))
    b += struct.pack("<???", False, visible, False)  # cast shadows, visible, transparent
    b += struct.pack("<i", len(m.vertices))
    flat = array("f")
    normals = m.normals or [(0.0, 1.0, 0.0)] * len(m.vertices)
    uvs = m.uvs or [(0.0, 0.0)] * len(m.vertices)
    for v, n, uv in zip(m.vertices, normals, uvs):  # position, normal, uv, tangent
        flat.extend((v[0], v[1], v[2], n[0], n[1], n[2], uv[0], uv[1], 1.0, 0.0, 0.0))
    if sys.byteorder != "little":
        flat.byteswap()
    b += flat.tobytes()
    idx = array("H", m.indices)
    if sys.byteorder != "little":
        idx.byteswap()
    b += struct.pack("<i", len(m.indices)) + idx.tobytes()
    b += struct.pack("<II", material, 0)  # material id, layer
    b += struct.pack("<ff", 0.0, 0.0)  # lod in/out
    lo = [min(v[i] for v in m.vertices) for i in range(3)]
    hi = [max(v[i] for v in m.vertices) for i in range(3)]
    centre = [(lo[i] + hi[i]) / 2 for i in range(3)]
    radius = math.dist(centre, hi)  # half the bounding-box diagonal contains every vertex
    b += struct.pack("<3ff", *centre, radius)
    b += struct.pack("<?", visible)  # renderable
    return bytes(b)


def dummy(pos: V3, forward: tuple[float, float]) -> list[float]:
    """Dummy transform at an AC position whose +Z axis (row 3) points along `forward` (AC x, z; flat)."""
    fx, fz = forward
    n = math.hypot(fx, fz) or 1.0
    fx, fz = fx / n, fz / n
    # rows: X axis (right), Y axis (up), Z axis (forward), translation; right = up x forward
    return [fz, 0, -fx, 0, 0, 1, 0, 0, fx, 0, fz, 0, pos[0], pos[1], pos[2], 1]


# ---- reader (tests only) ----

@dataclass
class ReadMesh:
    vertices: list = field(default_factory=list)
    normals: list = field(default_factory=list)
    uvs: list = field(default_factory=list)
    indices: list = field(default_factory=list)
    material: int = 0
    visible: bool = True


class _R:
    def __init__(self, data: bytes):
        self.d, self.p = data, 0

    def take(self, fmt: str):
        vals = struct.unpack_from("<" + fmt, self.d, self.p)
        self.p += struct.calcsize("<" + fmt)
        return vals

    def s(self) -> str:
        (n,) = self.take("i")
        v = self.d[self.p:self.p + n].decode("utf-8")
        self.p += n
        return v


def read_kn5(path: Path):
    """Returns (textures {name: bytes}, materials [(name, {slot: texture})], meshes {name: ReadMesh}, dummies)."""
    r = _R(Path(path).read_bytes())
    assert r.d[:6] == b"sc6969"
    r.p = 6
    (version,) = r.take("i")
    if version > 5:
        r.take("i")
    textures, materials = {}, []
    (ntex,) = r.take("i")
    for _ in range(ntex):
        r.take("i")
        name = r.s()
        (n,) = r.take("i")
        textures[name] = r.d[r.p:r.p + n]
        r.p += n
    (nmat,) = r.take("i")
    for _ in range(nmat):
        name = r.s()
        r.s()
        r.take("B?i")
        (np_,) = r.take("i")
        for _ in range(np_):
            r.s()
            r.take("f2f3f4f")
        (nt,) = r.take("i")
        maps = {}
        for _ in range(nt):
            slot = r.s()
            r.take("i")
            maps[slot] = r.s()
        materials.append((name, maps))
    meshes, dummies = {}, {}

    def node(is_root: bool):
        (cls,) = r.take("i")
        name = r.s()
        children, _active = r.take("i?")
        if cls == NODE_BASE:
            m = list(r.take("16f"))
            if not is_root:
                dummies[name] = m
        else:
            rm = ReadMesh()
            _shadows, rm.visible, _transparent = r.take("???")
            (nv,) = r.take("i")
            vals = r.take(f"{nv * 11}f")
            rm.vertices = [tuple(vals[i:i + 3]) for i in range(0, len(vals), 11)]
            rm.normals = [tuple(vals[i + 3:i + 6]) for i in range(0, len(vals), 11)]
            rm.uvs = [tuple(vals[i + 6:i + 8]) for i in range(0, len(vals), 11)]
            (ni,) = r.take("i")
            rm.indices = list(r.take(f"{ni}H"))
            rm.material, _layer = r.take("II")
            r.take("ff3ff")
            r.take("?")
            meshes[name] = rm
        for _ in range(children):
            node(False)

    node(True)
    assert r.p == len(r.d), "trailing bytes"
    return textures, materials, meshes, dummies
