"""M2 두 부재 후보가 실제로 끼워지는지 (격자가 아니라 다각형으로)."""
import json
import math
import sys

import pytest
from shapely.geometry import Polygon, box
from shapely import affinity

from conftest import EXAMPLES, SRC

sys.path.insert(0, str(SRC))
from joinery import bite, generator as G  # noqa: E402

SPECS = {"직교_90도": G.Spec(wA=150, hA=180, wB=120, hB=150, angle=90),
         "빗각_60도": G.Spec(wA=150, hA=180, wB=120, hB=150, angle=60),
         "빗각_45도_가는부재": G.Spec(wA=180, hA=210, wB=90, hB=120, angle=45)}
CAND = json.loads((EXAMPLES / "m2_후보목록.json").read_text(encoding="utf-8"))
# 예전 '직교 90° 후보 1': 아래층 장부가 위층 주먹장 목보다 1.98mm 옆으로 나와 위에서 끼울 수 없었다
CLASH = [(2.0, "dove", dict(neck=0.40, head=0.62, depth=0.80)),
         (2.0, "tenon", dict(w=0.23, off=0.205, depth=0.39)), (4.0, "none", {})]


@pytest.mark.parametrize("c", CAND, ids=[f"{c['조건']}_{c['후보']}" for c in CAND])
def test_저장된_후보는_모두_끼워진다(c):
    gen = [tuple(b) for b in c["유전자"]]
    r = G.evaluate(G.build(SPECS[c["조건"]], gen))
    assert len(r["escape"]) == 1
    assert r["escape"] == c["빠지는방향"]


def test_몇_mm_부딪힘을_잡는다():
    assert G.escapes(G.build(SPECS["직교_90도"], CLASH)) == {}
    fixed = [CLASH[0], (2.0, "tenon", dict(w=0.23, off=0.16, depth=0.39)), CLASH[2]]
    assert list(G.escapes(G.build(SPECS["직교_90도"], fixed))) == ["위로"]


@pytest.mark.parametrize("deg", [0, 30, 60, 135])
def test_비스듬히_밀_때의_걸림(deg):
    turn = lambda g: affinity.rotate(g, deg, origin=(0, 0))
    hook = box(10, 0, 60, 10).union(box(0, 0, 10, 12.5))
    node = {"slabs": [(0, 10, {1: turn(box(12, 10, 20, 30)), 2: turn(hook), 3: Polygon()})], "size": (60, 60, 10)}
    d = (math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0)
    assert bite.bite(node, 2, [1], d) == pytest.approx(2.5, abs=1e-6)
    assert bite.bite(node, 2, [1], (-d[0], -d[1], 0)) == 0


def test_탐색이_고른_후보는_끼워진다():
    picks = G.pick_diverse(G.search(SPECS["직교_90도"], pop=20, gens=4), 3)
    assert picks and all(r["escape"] for _, _, r in picks)
