"""기울어진 부재의 결 방향·얇은 살 검사가 실제 부재 축을 따라 재는지."""
import json
import math
import sys

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Polygon, box

from conftest import EXAMPLES, SRC

sys.path.insert(0, str(SRC))
from joinery import check, generator as G  # noqa: E402
from joinery.grid import B  # noqa: E402

DEGS = [0, 30, 45, 60, 135]


@pytest.mark.parametrize("deg", DEGS)
def test_결_길이는_부재를_돌려도_같다(deg):
    """주먹장 꼴 + 구멍: 목 밖으로 벌어진 귀퉁이는 결이 짧고, 목 안은 몸통까지 이어진다."""
    dove = Polygon([(0, -20), (40, -30), (40, 30), (0, 20)]).union(box(-100, -30, 0, 30)).difference(box(-60, -5, -50, 5))
    pts = np.array([[20, 0], [39, 28], [-55, 0], [-80, 0], [60, 0]], float)
    want = [40 + 50, 40 - 32, 0, 40, 0]                     # 28 높이의 빗변은 x = 32
    a = math.radians(deg)
    turned = np.array([affinity.rotate(affinity.translate(box(0, 0, 0, 0).centroid, *p), deg, origin=(0, 0)).coords[0] for p in pts])
    got = check.chords(affinity.rotate(dove, deg, origin=(0, 0)), turned, (math.cos(a), math.sin(a)))
    assert got == pytest.approx(want, abs=1e-6)


@pytest.mark.parametrize("angle", [90, 75, 60, 45])
def test_곧은_장부에는_짧은_결이_없다(angle):
    """장부는 결이 몸통까지 이어진다. 예전에는 빗각이면 x·y 축으로 재서 10% 안팎이 짧다고 나왔다."""
    sp = G.Spec(wA=150, hA=180, wB=120, hB=150, angle=angle)
    r = G.evaluate(G.build(sp, G.TRADITIONAL["장부맞춤"]))
    assert r["short_grain"][1] == 0


def test_벌어진_주먹장의_짧은_결은_빗각에서도_잡는다():
    gen = [(1, "dove", dict(neck=0.2, head=1.0, depth=0.6))]
    for angle in (90, 60, 45):
        r = G.evaluate(G.build(G.Spec(wA=150, hA=180, wB=120, hB=150, angle=angle), gen))
        assert r["short_grain"][1] > 0.05, angle


def test_직교에서는_예전_검사와_거의_같다():
    sp = G.Spec(wA=150, hA=180, wB=120, hB=150, angle=90)
    for c in json.loads((EXAMPLES / "m2_후보목록.json").read_text(encoding="utf-8")):
        if c["조건"] != "직교_90도":
            continue
        j = G.build(sp, [tuple(b) for b in c["유전자"]])
        r = G.evaluate(j)
        old = check.thin_and_grain(j.grid, B, "y", 5, 8, 4)
        assert (r["thin"][1], r["short_grain"][1]) == pytest.approx(old, abs=0.01)
