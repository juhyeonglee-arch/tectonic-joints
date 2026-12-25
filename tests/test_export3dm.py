"""3dm 레이어: rhino3dm 판이 바뀌어도 이름·색·부모가 맞게 이어지는지."""
import sys

import rhino3dm as r3

from conftest import SRC

sys.path.insert(0, str(SRC))
from joinery.export3dm import _layer  # noqa: E402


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
