"""내보내기: 라이노 .3dm (조립 / 분해 레이어), 부품목록.csv, 규칙기록.md·json."""
import csv
import json
from collections import OrderedDict

import numpy as np
import rhino3dm as r3

from .render import CAT


def _col(cat):
    r, g, b = CAT.get(cat, (0.8, 0.8, 0.8))
    return (int(r * 255), int(g * 255), int(b * 255), 255)


def _layer(f, name, color, parent=None, visible=True):
    ly = r3.Layer()
    ly.Name, ly.Color = name, color
    ly.Visible = visible
    if parent is not None:
        ly.ParentLayerId = parent.Id
    return f.Layers[f.Layers.Add(ly)]


def _mesh(solid, off):
    m = r3.Mesh()
    for poly, _n, _ in solid.faces():
        p = poly + off
        i0 = len(m.Vertices)
        for q in p:
            m.Vertices.Add(float(q[0]), float(q[1]), float(q[2]))
        for t in range(1, len(p) - 1):
            m.Faces.AddFace(i0, i0 + t, i0 + t + 1)
    m.Normals.ComputeNormals()
    m.Compact()
    return m


def _extrusion(solid, off):
    """닫힌 각기둥은 라이노 Extrusion 으로 (고치기 쉬움). 방향이 안 맞으면 None."""
    base = solid.base + off
    pts = [r3.Point3d(*map(float, p)) for p in base] + [r3.Point3d(*map(float, base[0]))]
    crv = r3.PolylineCurve(pts)
    h = float(np.linalg.norm(solid.vec))
    lo, hi = (solid.points() + off).min(0), (solid.points() + off).max(0)
    for s in (h, -h):
        ex = r3.Extrusion.Create(crv, s, True)
        if ex is None:
            continue
        bb = ex.GetBoundingBox()
        if np.allclose([bb.Min.X, bb.Min.Y, bb.Min.Z], lo, atol=0.5) and \
                np.allclose([bb.Max.X, bb.Max.Y, bb.Max.Z], hi, atol=0.5):
            return ex
    return None


def write_3dm(parts, path, explode=1.0):
    """레이어: 조립::범주::부품, 분해::범주::부품(꺼 둠), 개략::LOD 100/200."""
    f = r3.File3dm()
    f.Settings.ModelUnitSystem = r3.UnitSystem.Millimeters
    roots = {"조립": _layer(f, "상세_조립", (30, 30, 30, 255)),
             "분해": _layer(f, "상세_분해", (61, 120, 217, 255), visible=False),
             "개략": _layer(f, "개략", (150, 150, 150, 255), visible=False)}
    cache = {}
    n = 0
    for p in parts:
        if p.cat == "개략":
            modes = [("개략", np.zeros(3), f"LOD {p.lod}")]
        else:
            modes = [("조립", np.zeros(3), p.cat), ("분해", p.explode * explode, p.cat)]
        for root, off, sub in modes:
            k1 = (root, sub)
            if k1 not in cache:
                cache[k1] = _layer(f, sub, _col(p.cat), roots[root])
            k2 = (root, sub, p.kind)
            if root != "개략" and k2 not in cache:
                cache[k2] = _layer(f, p.kind, _col(p.cat), cache[k1])
            ly = cache[k2] if root != "개략" else cache[k1]
            at = r3.ObjectAttributes()
            at.LayerIndex = ly.Index
            at.Name = f"{p.kind} · {p.elem}"
            at.SetUserString("규칙", p.rule)
            at.SetUserString("규격", p.spec)
            for s in p.solids:
                ex = None if s.smooth or len(s.base) > 8 else _extrusion(s, off)
                if ex is not None:
                    f.Objects.AddExtrusion(ex, at)
                else:
                    f.Objects.AddMesh(_mesh(s, off), at)
                n += 1
    f.Write(str(path), 7)
    return n


def bom(parts):
    rows = OrderedDict()
    for p in parts:
        if p.cat == "개략":
            continue
        k = (p.cat, p.kind, p.spec, p.unit, p.rule)
        rows[k] = rows.get(k, 0) + p.qty
    return [{"범주": c, "부품": k, "규격": s, "수량": round(q, 2), "단위": u, "규칙": r}
            for (c, k, s, u, r), q in rows.items()]


def write_bom(parts, path):
    rows = bom(parts)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:     # 엑셀에서 한글이 깨지지 않게
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def write_trace(det, path_md, path_json):
    with open(path_json, "w", encoding="utf-8") as fh:
        json.dump(det.trace, fh, ensure_ascii=False, indent=1, default=str)
    lines = [f"# 규칙 기록 — {det.sys} · {det.expr}", "",
             "개략 모델의 각 요소에 어떤 지식(규칙)이 적용되어 무엇이 나왔는지. 지식 파일: "
             f"`src/detailing/kb/{det.sys}.json`", ""]
    stage = None
    for t in det.trace:
        if t["단계"] != stage:
            stage = t["단계"]
            lines += ["", f"## {stage}", "", "| 규칙 | 대상 | 내용 | 값 |", "|---|---|---|---|"]
        extra = ", ".join(f"{k}={v}" for k, v in t.items() if k not in ("단계", "규칙", "대상", "내용"))
        lines.append(f"| {t['규칙']} | {t['대상']} | {t['내용']} | {extra} |")
    with open(path_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
