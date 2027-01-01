"""하중 버팀 검사(rock.py): 손으로 답을 아는 꼴과, 저장된 결구 후보들."""
import json
import sys

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import box
from shapely.ops import unary_union

from conftest import EXAMPLES, SRC

sys.path.insert(0, str(SRC))
from joinery import bite, generator as G, geom, node3 as N, novel as NV, rock, tectonic as T  # noqa: E402
from joinery.grid import A, B  # noqa: E402

X = (1, 0, 0)


def bad(slabs, at, axis=X, base=1, part=2):
    return {n for n, ok in rock.report(slabs, {part: (at, axis)}, base)[part].items() if not ok}


def tenon(deg=0):
    """네모 구멍에 꽂은 장부: 뽑히기만 한다."""
    hole = box(-30, -10, 0, 10)
    wall = box(-50, -50, 0, 50).difference(hole)
    sl = [(0, 30, {1: box(-50, -50, 0, 50)}), (30, 60, {1: wall, 2: box(-30, -10, 100, 10)}),
          (60, 90, {1: box(-50, -50, 0, 50)})]
    return [(a, b, {p: affinity.rotate(g, deg, origin=(0, 0)) for p, g in d.items()}) for a, b, d in sl]


@pytest.mark.parametrize("deg", [0, 30, 45, 90])
def test_장부는_어느_각도에서도_당김에만_풀린다(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    assert bad(tenon(deg), (100 * c, 100 * s, 45), (c, s, 0)) == {"당김"}


def test_위가_열린_걸침은_끝을_누르면_젖혀진다():
    """곧게 밀어 보는 검사는 '아래로'가 막힌 것만 본다. 끝을 누르면 받침 모서리를 축으로 돈다."""
    sl = [(0, 30, {1: box(-50, -50, 0, 50)}),
          (30, 60, {1: box(-50, -50, 0, 50).difference(box(-50, -10, 0, 10)), 2: box(-50, -10, 100, 10)})]
    node = {"slabs": sl, "size": (150, 100, 60)}
    assert bite.bite(node, 2, [1], "아래로") > 1
    assert {"누름", "들림", "당김"} <= bad(sl, (100, 0, 45))
    assert "누름" not in bad(sl, (-25, 0, 45))               # 받침 위를 누르면 버틴다


def test_옆_부재를_데리고_함께_빠지는_것을_잡는다():
    """2는 3에 막혀 혼자 못 나가지만 3이 고정되어 있지 않으면 둘이 같이 나간다."""
    sl = [(0, 30, {1: box(-50, -50, 100, 50)}),
          (30, 60, {1: unary_union([box(-50, 10, 100, 50), box(-50, -50, 100, -10)]), 2: box(0, -10, 40, 10), 3: box(40, -10, 80, 10)})]
    assert bite.bite({"slabs": sl, "size": (150, 100, 60)}, 2, [1, 3], "+x") > 1
    assert "당김" in bad(sl, (40, 0, 45))
    assert "당김" not in bad(sl, (40, 0, 45), base=[1, 3])


def test_저장된_두_부재_후보는_빠지는_방향에만_풀린다():
    sp = {"직교_90도": G.Spec(150, 180, 120, 150, 90), "빗각_60도": G.Spec(150, 180, 120, 150, 60),
          "빗각_45도_가는부재": G.Spec(180, 210, 90, 120, 45)}
    for c in json.loads((EXAMPLES / "m2_후보목록.json").read_text(encoding="utf-8")):
        s = sp[c["조건"]]
        j = G.build(s, [tuple(b) for b in c["유전자"]])
        b = np.array(j.meta["bout"])
        tip = np.array([j.meta["xc"] * s.cell, s.wA, s.hA - s.hB / 2]) + b * s.wB * 1.6
        sl = [(z0, z1, {A: a, B: q}) for z0, z1, a, q in geom.slabs(j)]
        want = {"위로": {"들림"}, "B축 바깥으로": {"당김"}}[c["빠지는방향"][0]]
        assert bad(sl, tip, b) == want, (c["조건"], c["후보"])


def test_세_부재_후보는_빠지는_방향에만_풀린다():
    sp = N.Spec3(leg=120, aw=60, ah=120, ext=150, below=120)
    for v in json.loads((EXAMPLES / "node3_후보목록.json").read_text(encoding="utf-8")).values():
        for c in v:
            node = N.build(sp, c["유전자"])
            free = bite.disassemble(node, bite.FIT_MM)["full_free"]
            got = rock.node_report(node, N.NAMES)
            for p, pull in bite.PULL.items():
                want = {"들림"} if "위로" in free[p] else {"당김"} if pull in free[p] else set()
                assert set(got[N.NAMES[p]]) == want, (c["제목"], p)


@pytest.mark.parametrize("make", [NV.chained_hook, NV.fork_saddle, NV.waist_collar, T.clover_knot, T.split_clamp])
def test_열쇠를_꽂으면_모든_하중을_버틴다(make):
    assert not any(rock.node_report(make(), T.NAMES).values())


def test_쪼갠_기둥은_넓은_끝이_없으면_뒤판과_함께_빠진다():
    node = T.split_clamp(head=0)
    assert "당김" in rock.node_report(node, T.NAMES)["장선 X"]
    both = {"size": node["size"], "slabs": [
        (z0, z1, {1: d[1], 3: d[3], 5: d[5], 2: unary_union([d[2], d[6]])}) for z0, z1, d in node["slabs"]]}
    assert bite.bite(both, 2, [1, 3, 5], "+x") == 0           # 실제로 끝까지 밀려 나간다
    fixed = T.split_clamp()
    both = {"size": fixed["size"], "slabs": [
        (z0, z1, {1: d[1], 3: d[3], 5: d[5], 2: unary_union([d[2], d[6]])}) for z0, z1, d in fixed["slabs"]]}
    assert bite.bite(both, 2, [1, 3, 5], "+x") >= 6
