"""레퍼런스 미학으로 다시 짠 결구(텍토닉 후보): 겹침 없음, 열쇠 하나, 장선 잠김, 관통·내밀기, 시트·3dm·DXF."""
import json
import sys

import numpy as np
import pytest
import rhino3dm

from conftest import SRC, run

sys.path.insert(0, str(SRC))
from joinery import novel as NV, tectonic as T  # noqa: E402


@pytest.mark.parametrize("name", list(T.CANDIDATES))
def test_텍토닉_후보_잠김(name):
    node = T.CANDIDATES[name]()
    r = NV.evaluate(node)
    assert r["overlap_mm3"] < 1.0
    a = r["assembly"]
    assert a["ok"] and len(a["keys"]) == 1 and a["keys"][0] in (4, 5)
    beams = [p for p in node["parts"] if p in (2, 3, 6)]
    for p in beams:
        assert a["full_path"][p] is None                       # 장선은 꺾어도 못 뺀다
        assert node["pull_axes"][p] not in r["straight"][p]    # 축 당김에 걸린다
    assert r["score_lock"] >= 55 and r["score_strength"] >= 28


@pytest.mark.parametrize("name", list(T.CANDIDATES))
def test_장선X는_다리를_지나_내민다(name):
    """P1: 장선 X 가 다리 −x 면 바깥까지 이어진다 (다리 앞에서 끊기지 않음)."""
    node = T.CANDIDATES[name]()
    xmin = min(d[2].bounds[0] for _, _, d in node["slabs"] if 2 in d and not d[2].is_empty)
    lxmin = min(d[1].bounds[0] for _, _, d in node["slabs"] if 1 in d and not d[1].is_empty)
    assert xmin < lxmin - 10


def test_run_tectonic(out):
    d = out / "텍토닉"
    run("run_tectonic.py", d)
    pngs = sorted(d.glob("텍토닉_*.png"))
    assert len(pngs) == 4 and all(p.stat().st_size > 50_000 for p in pngs)
    f = rhino3dm.File3dm.Read(str(d / "텍토닉.3dm"))
    assert f is not None and len(f.Objects) > 50
    s = json.loads((d / "후보목록.json").read_text(encoding="utf-8"))
    assert len(s["후보"]) == 2 and len(s["원칙"]) == 5
    for v in s["레이저"].values():
        assert v["1대1"]["작업대 수"] <= 15 and v["1대2_시험"]["작업대 수"] <= 3
    import ezdxf
    for dxf in (d / "레이저").rglob("*.dxf"):
        doc = ezdxf.readfile(dxf)
        assert {e.dxf.layer for e in doc.modelspace()} <= {"ENGRAVE", "CUT_INNER", "CUT_OUTER"}
        for e in doc.modelspace().query("LWPOLYLINE"):
            pts = np.array([p[:2] for p in e.get_points()])
            assert pts.min() >= -0.01 and pts[:, 0].max() <= 600.01 and pts[:, 1].max() <= 400.01
