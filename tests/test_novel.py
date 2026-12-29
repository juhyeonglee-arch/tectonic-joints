"""새 결구 후보: 경로 잠김 검사, 후보별 조립·잠김, 판 두께 맞춤 뒤 유지, 그림·3dm·DXF."""
import json
import sys

import numpy as np
import pytest
import rhino3dm

from conftest import EXAMPLES, SRC, run

sys.path.insert(0, str(SRC))
from joinery import novel as NV, pathlock as PL, tectonic as T  # noqa: E402


def test_경로검사_ㄱ자_걸쇠():
    """들어서 옆으로 빼야 하는 걸쇠: 곧은 검사는 못 빼고, 경로 검사는 위→옆 두 동작으로 뺀다."""
    g = np.zeros((12, 6, 10), np.uint8)
    g[:, :, :] = 1
    g[3:12, 1:5, 3:7] = 0          # 통로 (높이 4칸)
    g[3:5, 1:5, 1:3] = 0           # 걸쇠 홈
    g[3:12, 1:5, 3:5] = 2          # 장부 (통로 아래 절반)
    g[3:5, 1:5, 1:3] = 2           # 걸쇠
    fixed, mover = g == 1, g == 2
    from joinery.assembly import free_along
    assert not any(free_along(mover, fixed, v) for v in PL.DIR6)
    p = PL.escape_path(mover, fixed)
    assert p is not None and p[0] == ("위로", 2) and p[-1][0] == "+x"
    g[3:12, 1:5, 5:7] = 1          # 통로 위를 막으면 못 뺀다
    assert PL.escape_path(g == 2, g == 1) is None


@pytest.mark.parametrize("name", list(NV.CANDIDATES))
def test_직접설계_후보(name):
    node = NV.CANDIDATES[name]()
    r = NV.evaluate(node)
    assert r["overlap_mm3"] < 1.0
    assert all(v == 1 for v in r["components"].values())
    a = r["assembly"]
    assert a["ok"]
    assert len(a["keys"]) == 1 and a["keys"][0] in (4, 5)          # 열쇠·빗장 하나만 빠진다
    for p in (2, 3):
        assert a["full_path"][p] is None                            # 장선은 꺾어도 못 뺀다
        assert node["pull_axes"][p] not in r["straight"][p]         # 축 당김에 걸린다


def _all_nodes():
    q = json.loads((EXAMPLES / "새결구_후보목록.json").read_text(encoding="utf-8"))["생성기"]["치수"]
    return {**{k: f for k, f in NV.CANDIDATES.items()}, "열쇠 없는 걸쇠": lambda: NV.hook_family(q), **T.CANDIDATES}


@pytest.mark.parametrize("name", list(_all_nodes()))
def test_촘촘한_격자로도_같은_순서와_길(name):
    """검사 칸보다 작은 치수(빗장 구멍 7.5mm, 둥근 기둥)가 숨어 있어도 조립·잠김 판정이 같아야 한다."""
    node = _all_nodes()[name]()
    c = node["spec"].cell
    a, b = (PL.disassemble(NV.voxelize(node, k), base=1, cell=k) for k in (c, c / 2))
    mm = lambda r: [(p, [(d, n * r["cell"]) for d, n in w]) for p, w in r["order"]]
    assert b["ok"] and mm(a) == mm(b) and a["keys"] == b["keys"]


def test_연쇄걸쇠는_곧은검사로는_조립불가():
    r = NV.evaluate(NV.chained_hook())
    assert not r["old_assembly_ok"] and r["assembly"]["ok"]
    steps = PL.assembly_steps(r["assembly"], NV.NAMES)
    assert any("꺾어 끼움" in s for s in steps)


def test_생성기_후보_열쇠없음():
    q = json.loads((EXAMPLES / "새결구_후보목록.json").read_text(encoding="utf-8"))["생성기"]["치수"]
    node = NV.hook_family(q)
    r = NV.evaluate(node)
    a = r["assembly"]
    assert a["ok"] and a["keys"] == [3] and 4 not in node["parts"]
    assert len(a["full_path"][3]) == 2 and a["full_path"][3][0][0] == "위로"   # 들고 → 뺀다
    assert a["full_path"][2] is None


@pytest.mark.parametrize("name", list(NV.CANDIDATES))
def test_판3mm_격자에서도_잠김유지(name):
    """판 두께(3mm) 격자로 다시 쪼개 검사해도 열쇠·잠김이 같다."""
    node = NV.CANDIDATES[name]()
    g6 = NV.voxelize(node)
    g3 = NV.voxelize(node, cell=3.0)
    a6 = PL.disassemble(g6, base=1, cell=6.0)
    a3 = PL.disassemble(g3, base=1, cell=3.0)
    assert a3["ok"] and a3["keys"] == a6["keys"]
    assert [p for p, _ in a3["order"]] == [p for p, _ in a6["order"]]


def test_run_novel(out):
    d = out / "새결구"
    run("run_novel.py", d, env={"NOVEL_CACHE": str(EXAMPLES / "새결구_후보목록.json")})
    pngs = sorted(d.glob("새결구_*.png"))
    assert len(pngs) == 5 and all(p.stat().st_size > 50_000 for p in pngs)
    f = rhino3dm.File3dm.Read(str(d / "새결구.3dm"))
    solids = [o.Geometry for o in f.Objects if isinstance(o.Geometry, rhino3dm.Extrusion)]
    assert len(solids) > 100 and all(s.IsValid and s.IsSolid for s in solids)
    assert sum(s.ProfileCount > 1 for s in solids) == 14            # 고리·걸쇠 홈처럼 구멍 있는 층 (조립 7 + 분해 7)
    s = json.loads((d / "후보목록.json").read_text(encoding="utf-8"))
    assert len(s["후보"]) == 6
    for tag, v in s["레이저"].items():
        assert v["1대1"]["작업대 수"] <= 15 and v["1대2_시험"]["작업대 수"] <= 3
    import ezdxf
    for dxf in (d / "레이저").rglob("*.dxf"):
        doc = ezdxf.readfile(dxf)
        assert {e.dxf.layer for e in doc.modelspace()} <= {"ENGRAVE", "CUT_INNER", "CUT_OUTER"}
        for e in doc.modelspace().query("LWPOLYLINE"):
            pts = np.array([p[:2] for p in e.get_points()])
            assert pts.min() >= -0.01 and pts[:, 0].max() <= 600.01 and pts[:, 1].max() <= 400.01
