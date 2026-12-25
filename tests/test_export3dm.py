"""3dm 내보내기: 레이어(이름·색·부모)와 층 높이가 맞는지."""
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import rhino3dm as r3
from shapely.geometry import Polygon

from conftest import SRC

sys.path.insert(0, str(SRC))
from joinery.export3dm import _layer, export_slabs, extrude  # noqa: E402


def test_레이어_부모와_번호(tmp_path):
    model = r3.File3dm()
    root = _layer(model, "뿌리", (40, 40, 40, 255))
    first = _layer(model, "가지1", (40, 40, 40, 255), root)
    second = _layer(model, "가지2", (61, 120, 217, 255), root)
    leaf = _layer(model, "잎", (200, 200, 200, 255), first)
    assert [ly.Index for ly in (root, first, second, leaf)] == [0, 1, 2, 3]

    path = str(tmp_path / "레이어.3dm")
    assert model.Write(path, 7)
    layers = r3.File3dm.Read(path).Layers
    paths = [layers[i].FullPath for i in range(len(layers))]
    assert paths == ["뿌리", "뿌리::가지1", "뿌리::가지2", "뿌리::가지1::잎"]
    assert tuple(layers[2].Color) == (61, 120, 217, 255)


GIYEOK = [(0, 0), (90, 0), (90, 20), (30, 20), (30, 50), (0, 50)]


def _z(geo):
    return tuple(sorted((geo.PathStart.Z, geo.PathEnd.Z)))


@pytest.mark.parametrize("pts", [GIYEOK, GIYEOK[::-1]], ids=["반시계", "시계"])
def test_층_높이는_선_방향과_무관(pts):
    ex = extrude(Polygon(pts), 100, 130, (5, 0, 7))
    assert ex.IsSolid
    assert _z(ex) == pytest.approx((107, 137))


def test_저장한_층이_이름의_높이에_있다(tmp_path):
    ccw, cw = Polygon(GIYEOK), Polygon(GIYEOK[::-1])
    joint = SimpleNamespace(grid=np.zeros((10, 5, 9)), cell_mm=10.0)
    path = str(tmp_path / "층.3dm")
    export_slabs([("시험", joint, [(0, 30, ccw, cw), (30, 90, cw, ccw)])], path)
    solids = [o for o in r3.File3dm.Read(path).Objects if isinstance(o.Geometry, r3.Extrusion)]
    assert len(solids) == 4
    for o in solids:
        z0, z1 = map(float, re.search(r"_z(\d+)-(\d+)$", o.Attributes.Name).groups())
        assert _z(o.Geometry) == pytest.approx((z0, z1))
