"""상세화기: 개략 모델 → LOD 350. 실행·그림·3dm·규칙 기록·기하 검사."""
import csv
import json
import sys

import numpy as np
import pytest
import rhino3dm

from conftest import EXAMPLES, SRC, run

sys.path.insert(0, str(SRC))
from detailing.engine import detail  # noqa: E402
from detailing.model import ev, load, load_3dm, load_kb, write_3dm  # noqa: E402

EX = EXAMPLES / "개략모델_예제.json"
CASES = [(s, e) for s in ("강구조", "CLT") for e in ("드러냄", "숨김")]


@pytest.fixture(scope="module")
def model():
    return load(EX)


@pytest.fixture(scope="module")
def dets(model):
    return {(s, e): detail(model, load_kb(s), e) for s, e in CASES}


def test_run_outputs(out):
    d = out / "상세화"
    run("run_detail.py", d, EX, env={"DT_SIZE": "1100"})
    assert (d / "개략모델.3dm").exists()
    assert (d / "체계_표현_비교.png").stat().st_size > 80_000
    for s, e in CASES:
        v = d / f"{s}_{e}"
        for n in ["분해_액소노메트릭.png", "조립_액소노메트릭.png", "확대_기둥보접합.png",
                  "확대_슬래브외피.png", "LOD_단계.png"]:
            assert (v / n).stat().st_size > 60_000, (v, n)
        f = rhino3dm.File3dm.Read(str(v / "상세.3dm"))
        assert f is not None and len(f.Objects) > 1000
        names = {f.Layers[i].Name for i in range(len(f.Layers))}
        assert {"상세_조립", "상세_분해", "개략"} <= names
        rows = list(csv.DictReader(open(v / "부품목록.csv", encoding="utf-8-sig")))
        assert len(rows) >= 15 and all(r["규칙"] for r in rows)
        tr = json.loads((v / "규칙기록.json").read_text(encoding="utf-8"))
        assert {t["단계"] for t in tr} == {"LOD 100", "LOD 200", "LOD 300", "LOD 350"}


def test_rhino_roundtrip(model, tmp_path, dets):
    """라이노 선 그리기 입력: 개략 모델을 3dm으로 쓰고 다시 읽어도 결과가 같다."""
    p = tmp_path / "개략.3dm"
    write_3dm(model, p)
    m2 = load_3dm(p)
    assert (len(m2.columns), len(m2.beams), len(m2.slabs), len(m2.walls)) == (4, 8, 2, 1)
    d2 = detail(m2, load_kb("CLT"), "숨김")
    d1 = dets[("CLT", "숨김")]
    assert [p.kind for p in d1.parts] == [p.kind for p in d2.parts]
    assert sum(len(p.solids) for p in d1.parts) == sum(len(p.solids) for p in d2.parts)


def test_sizing_rules(dets):
    s = dets[("강구조", "드러냄")]
    assert s.beam["B1-1"]["spec"] == "H-300×150×6.5×9"        # 6000/20 = 300
    assert s.beam["B1-2"]["spec"] == "H-250×125×6×9"          # 4800/20 = 240
    assert s.col["C1"]["spec"] == "□-200×200×9"
    t = dets[("CLT", "드러냄")]
    assert t.slab["S1"]["t"] == 160                             # 4800/30
    assert t.beam["B1-1"]["h"] % 40 == 0 and t.beam["B1-1"]["h"] >= 6000 / 17


def test_beams_clear_columns(dets):
    """보가 기둥 속으로 들어가지 않는다 (보 끝은 기둥 면 + 접합 틈)."""
    for det in dets.values():
        cols = [p for p in det.parts if p.kind == "기둥"]
        for b in (p for p in det.parts if p.kind == "보"):
            blo, bhi = b.bbox()
            for c in cols:
                clo, chi = c.bbox()
                ov = np.minimum(bhi, chi) - np.maximum(blo, clo)
                assert np.any(ov <= 1e-6), (det.sys, b.elem, c.elem)


def test_layer_buildup(dets):
    for (s, _), det in dets.items():
        kb = load_kb(s)
        want = sum(max(float(L["두께"]), 2.0) for L in kb["슬래브"]["층구성"])
        top = max(p.bbox()[1][2] for p in det.parts if p.elem == "S1" and p.cat in ("마감",) and p.lod == 300)
        assert abs(top - (3600 + want)) < 1.0, (s, top)


def test_expression_changes_joint(dets):
    """표현 목표만 바꾸면 기둥-보 접합 부품이 바뀌고, 개수는 보 끝마다 하나."""
    for s in ("강구조", "CLT"):
        a = {p.kind for p in dets[(s, "드러냄")].parts if "–" in p.elem}
        b = {p.kind for p in dets[(s, "숨김")].parts if "–" in p.elem}
        assert a != b
        kb = load_kb(s)["접합"]["기둥-보"]
        for e in ("드러냄", "숨김"):
            name = kb[e]["부품"]
            n = sum(1 for p in dets[(s, e)].parts if p.kind in (name, name + " 등판"))
            assert n == 16, (s, e, n)     # 보 8개 × 양 끝


def test_every_part_traced(dets):
    for det in dets.values():
        rules = {t["규칙"] for t in det.trace} | {"입력", "층구성"}
        for p in det.parts:
            assert p.rule in rules or p.rule.split("-")[0] in ("S", "T"), (p.kind, p.rule)
            assert p.solids


def test_expression_guard():
    assert ev("max(L / 20, 150)", L=6000) == 300
    for bad in ("__import__('os')", "L.real", "open('x')", "Q + 1"):
        with pytest.raises(ValueError):
            ev(bad, L=1)
