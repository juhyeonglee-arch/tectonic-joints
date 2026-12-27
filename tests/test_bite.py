"""걸림 깊이: 얇은 걸림을 정확히 재는지, 보강해도 조립과 겉모습이 그대로인지."""
import json
import sys

import pytest
from shapely.geometry import Polygon, box

from conftest import EXAMPLES, SRC

sys.path.insert(0, str(SRC))
from joinery import assembly as AS, bite as B, node3 as N  # noqa: E402

SPEC = N.Spec3()
CAND = json.loads((EXAMPLES / "node3_후보목록.json").read_text(encoding="utf-8"))
HIDE = CAND["hide"][0]["유전자"]


def _hook(depth):
    """장선 X(2)의 갈고리가 다리(1)에 depth만큼 걸린 한 층짜리 노드."""
    x = box(10, 0, 60, 10).union(box(0, 0, 10, 10 + depth))
    leg = box(12, 10, 20, 30)
    return {"slabs": [(0, 10, {1: leg, 2: x, 3: Polygon()})], "size": (60, 30, 10)}


@pytest.mark.parametrize("depth", [0.3, 1.65, 7.0])
def test_걸림_깊이를_잰다(depth):
    node = _hook(depth)
    assert B.bite(node, 2, [1], "+x") == pytest.approx(depth)
    assert B.bite(node, 2, [1], "−x") == 0


def test_공차보다_얕으면_빠지는_것으로_본다():
    assert "+x" not in B.disassemble(_hook(0.3), slack=0.2)["full_free"][2]
    assert "+x" in B.disassemble(_hook(0.3), slack=0.4)["full_free"][2]


def test_위아래_걸림():
    node = {"slabs": [(0, 10, {1: Polygon(), 2: box(0, 0, 20, 20), 3: Polygon()}),
                      (10, 20, {1: box(17, 0, 40, 20), 2: Polygon(), 3: Polygon()})], "size": (40, 20, 20)}
    assert B.bite(node, 2, [1], "위로") == pytest.approx(3)
    assert B.bite(node, 2, [1], "아래로") == 0


def test_숨김_후보_보강():
    before = N.build(SPEC, HIDE)
    assert B.pull_bites(before)[2] == pytest.approx(1.65, abs=0.01)
    gen, notes = B.deepen(SPEC, HIDE, 6.0, N.build)
    after = N.build(SPEC, gen)
    assert len(notes) == 1 and B.pull_bites(after)[2] >= 6
    a, b = B.disassemble(before), B.disassemble(after)
    assert a["order"] == b["order"] and a["full_free"] == b["full_free"]
    assert N.evaluate(before, "hide")["vis"] == N.evaluate(after, "hide")["vis"]


def test_충분하면_그대로():
    gen = CAND["reveal"][0]["유전자"]
    assert B.deepen(SPEC, gen, 6.0, N.build) == (gen, [])
    assert B.deepen(SPEC, HIDE, 0, N.build) == (HIDE, [])


def test_격자_검사와_같은_결과():
    node = N.build(SPEC, HIDE)
    assert B.disassemble(node) == AS.disassemble(N.voxelize(node), base=1)


# 5mm 격자로는 조립되는 것처럼 보이지만 장선 X가 장선 Y에 3.45mm 부딪히는 꼴 (예전 '드러냄 후보 2')
CLASH = {"over": 0, "flush": 0, "bands": [
    {"frac": 0.9857470613206808, "x": ["lap", {"depth": 1.0}],
     "y": ["tenon", {"w": 0.37078965053768964, "off": -0.3059559336253227, "depth": 0.5695951082913173}], "pri": "y"},
    {"frac": 1.566568102842293,
     "x": ["dove", {"neck": 0.31791637479454077, "head": 0.7380321751155263, "depth": 0.5125495146634969}],
     "y": ["lap", {"depth": 1.0}], "pri": "x"}]}


def test_격자가_놓친_부딪힘을_잡는다():
    node = N.build(SPEC, CLASH)
    assert AS.disassemble(N.voxelize(node), base=1)["ok"]
    fine = dict(node, spec=N.Spec3(cell=1.0))
    assert not AS.disassemble(N.voxelize(fine), base=1)["ok"]
    assert not N.evaluate(node)["assembly"]["ok"]


@pytest.mark.parametrize("target", ["reveal", "hide"])
def test_저장된_후보는_모두_조립된다(target):
    for c in CAND[target]:
        assert N.evaluate(N.build(SPEC, c["유전자"]), target)["assembly"]["ok"], c["제목"]


def test_탐색이_고른_후보는_1mm_격자로도_조립된다():
    picks = N.pick(N.search(SPEC, "reveal", pop=24, gens=5), 3)
    assert picks
    for gen, r in picks:
        assert r["assembly"]["ok"]
        fine = dict(N.build(SPEC, gen), spec=N.Spec3(cell=1.0))
        assert AS.disassemble(N.voxelize(fine), base=1)["ok"], N.describe(gen)
