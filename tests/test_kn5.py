import struct

import numpy as np
from PIL import Image

from realroad.dds import dxt1_mipmapped
from realroad.kn5 import Material, Mesh, Node, dummy, read_kn5, write_kn5


def test_roundtrip_with_textures_materials_and_uvs(tmp_path):
    m = Mesh([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [0, 2, 1], [(0, 1, 0)] * 3, [(0, 0), (1, 0), (0, 1)])
    big = Mesh([(float(i), 0.0, 0.0) for i in range(70000)], [i % 70000 for i in range(0, 210000)])
    tex = {"a.dds": b"DDS xyz"}
    nodes = [Node("1ROAD", m, 0, visible=False), Node("ground_0_0", m, 1), Node("1GRASS", big, 0, visible=False)]
    p = tmp_path / "t.kn5"
    write_kn5(p, nodes, {"AC_START_0": dummy((1, 2, 3), (0, 1))}, [Material("physics"), Material("photo", "a.dds")], tex)
    textures, materials, meshes, dummies = read_kn5(p)
    assert textures == tex
    assert materials == [("physics", {}), ("photo", {"txDiffuse": "a.dds"})]
    assert meshes["ground_0_0"].material == 1 and meshes["ground_0_0"].visible
    assert not meshes["1ROAD"].visible
    g = meshes["ground_0_0"]
    assert dict(zip(g.vertices, g.uvs)) == {(0, 0, 0): (0, 0), (1, 0, 0): (1, 0), (0, 0, 1): (0, 1)}
    assert {"1GRASS", "1GRASS_1"} <= set(meshes)  # split under 65535 vertices
    assert dummies["AC_START_0"][12:15] == [1, 2, 3]


def test_dummy_forward_is_z_row():
    m = dummy((0, 0, 0), (1, 0))  # facing east
    assert m[8:11] == [1, 0, 0]  # Z axis = forward
    assert np.allclose(np.cross(m[4:7], m[8:11]), m[0:3])  # X = Y x Z


def test_dds_has_all_mip_levels():
    data = dxt1_mipmapped(Image.new("RGB", (256, 256), (10, 120, 30)))
    assert data[:4] == b"DDS "
    assert struct.unpack_from("<I", data, 28)[0] == 9  # 256 .. 1
    # DXT1: 8 bytes per 4x4 block, at least one block per level
    expected = sum(max(1, (256 >> i) // 4) ** 2 * 8 for i in range(9))
    assert len(data) == 128 + expected
