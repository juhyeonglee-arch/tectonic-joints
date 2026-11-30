"""개략 모델(LOD 100): 기둥·보는 선, 슬래브는 닫힌 윤곽, 외피는 평면 위 선 + 높이.

입력은 JSON 또는 라이노 .3dm (레이어 이름 '기둥' '보' '슬래브' '외피').
"""
import ast
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KB_DIR = Path(__file__).parent / "kb"
LAYERS = ("기둥", "보", "슬래브", "외피")


@dataclass
class Coarse:
    name: str = "개략 모델"
    columns: list = field(default_factory=list)    # {id, a(3), b(3)}
    beams: list = field(default_factory=list)      # {id, a(3), b(3)}
    slabs: list = field(default_factory=list)      # {id, outline(n×2), z}
    walls: list = field(default_factory=list)      # {id, a(2), b(2), z0, z1}

    def centroid(self):
        pts = [c["a"][:2] for c in self.columns] + [p for s in self.slabs for p in s["outline"]]
        return np.mean(np.asarray(pts, float), 0)


def _v(x):
    return np.asarray(x, float)


def load_json(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    m = Coarse(d.get("이름", Path(path).stem))
    for c in d.get("기둥", []):
        m.columns.append({"id": c["id"], "a": _v(c["아래"]), "b": _v(c["위"])})
    for b in d.get("보", []):
        m.beams.append({"id": b["id"], "a": _v(b["시작"]), "b": _v(b["끝"])})
    for s in d.get("슬래브", []):
        m.slabs.append({"id": s["id"], "outline": _v(s["윤곽"]), "z": float(s["높이"])})
    for w in d.get("외피", []):
        m.walls.append({"id": w["id"], "a": _v(w["시작"]), "b": _v(w["끝"]),
                        "z0": float(w["아래"]), "z1": float(w["위"])})
    return m


def load(path):
    p = Path(path)
    return load_3dm(p) if p.suffix.lower() == ".3dm" else load_json(p)


# ---------- 라이노 ----------
def _curve_points(geo):
    import rhino3dm as r3
    if isinstance(geo, r3.LineCurve):
        return [geo.PointAtStart, geo.PointAtEnd]
    if isinstance(geo, r3.PolylineCurve):
        return [geo.Point(i) for i in range(geo.PointCount)]
    if isinstance(geo, r3.NurbsCurve):
        return [geo.Points[i].Location if hasattr(geo.Points[i], "Location") else geo.Points[i]
                for i in range(len(geo.Points))]
    if hasattr(geo, "PointAtStart"):
        return [geo.PointAtStart, geo.PointAtEnd]
    return None


def load_3dm(path):
    """레이어 '기둥'·'보' 의 선, '슬래브' 의 닫힌 폴리선, '외피' 의 세로 사각형(닫힌 폴리선)."""
    import rhino3dm as r3
    f = r3.File3dm.Read(str(path))
    if f is None:
        raise ValueError(f"3dm을 열 수 없음: {path}")
    lname = {}
    for i in range(len(f.Layers)):
        ly = f.Layers[i]
        lname[ly.Index] = ly.FullPath.split("::")[-1]
    m = Coarse(Path(path).stem)
    count = {k: 0 for k in LAYERS}
    for obj in f.Objects:
        ln = lname.get(obj.Attributes.LayerIndex, "")
        if ln not in LAYERS:
            continue
        pts = _curve_points(obj.Geometry)
        if not pts:
            continue
        P = np.array([[p.X, p.Y, p.Z] for p in pts], float)
        count[ln] += 1
        oid = obj.Attributes.Name or f"{ln[0]}{count[ln]}"
        if ln == "기둥":
            a, b = (P[0], P[-1]) if P[0][2] <= P[-1][2] else (P[-1], P[0])
            m.columns.append({"id": oid, "a": a, "b": b})
        elif ln == "보":
            m.beams.append({"id": oid, "a": P[0], "b": P[-1]})
        elif ln == "슬래브":
            if np.allclose(P[0], P[-1]):
                P = P[:-1]
            m.slabs.append({"id": oid, "outline": P[:, :2], "z": float(P[:, 2].mean())})
        elif ln == "외피":
            if np.allclose(P[0], P[-1]):
                P = P[:-1]
            xy = P[:, :2]
            # 평면에서 가장 먼 두 점이 외피 선의 양 끝
            dd = np.linalg.norm(xy[:, None] - xy[None], axis=2)
            i, j = np.unravel_index(np.argmax(dd), dd.shape)
            m.walls.append({"id": oid, "a": xy[i], "b": xy[j],
                            "z0": float(P[:, 2].min()), "z1": float(P[:, 2].max())})
    return m


def write_3dm(m, path):
    """개략 모델을 라이노에서 고칠 수 있게 레이어별 선으로 쓴다."""
    import rhino3dm as r3
    f = r3.File3dm()
    f.Settings.ModelUnitSystem = r3.UnitSystem.Millimeters
    idx = {}
    for n, col in zip(LAYERS, [(40, 40, 40, 255), (61, 120, 217, 255), (140, 140, 140, 255), (120, 170, 235, 255)]):
        ly = r3.Layer()
        ly.Name, ly.Color = n, col
        idx[n] = f.Layers.Add(ly)

    def add(ln, oid, pts):
        at = r3.ObjectAttributes()
        at.LayerIndex, at.Name = idx[ln], oid
        pl = r3.Polyline([r3.Point3d(*map(float, p)) for p in pts])
        f.Objects.AddPolyline(pl, at) if len(pts) > 2 else f.Objects.AddLine(
            r3.Point3d(*map(float, pts[0])), r3.Point3d(*map(float, pts[1])), at)

    for c in m.columns:
        add("기둥", c["id"], [c["a"], c["b"]])
    for b in m.beams:
        add("보", b["id"], [b["a"], b["b"]])
    for s in m.slabs:
        P = [[x, y, s["z"]] for x, y in s["outline"]]
        add("슬래브", s["id"], P + [P[0]])
    for w in m.walls:
        (ax, ay), (bx, by) = w["a"], w["b"]
        P = [[ax, ay, w["z0"]], [bx, by, w["z0"]], [bx, by, w["z1"]], [ax, ay, w["z1"]]]
        add("외피", w["id"], P + [P[0]])
    f.Write(str(path), 7)


# ---------- 지식 ----------
def load_kb(system):
    kb = json.loads((KB_DIR / f"{system}.json").read_text(encoding="utf-8"))
    kb["단면표"] = json.loads((KB_DIR / "단면표.json").read_text(encoding="utf-8"))
    return kb


def systems():
    return sorted(p.stem for p in KB_DIR.glob("*.json") if p.stem != "단면표")


_OK = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load, ast.Call,
       ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow, ast.USub, ast.Mod)
_FN = {"max": max, "min": min, "ceil": math.ceil, "floor": math.floor, "round": round}


def ev(expr, **names):
    """지식 파일의 식('L / 20' 따위)을 안전하게 계산. 사칙연산과 max·min·ceil·floor 만."""
    if isinstance(expr, (int, float)):
        return float(expr)
    tree = ast.parse(str(expr), mode="eval")
    for n in ast.walk(tree):
        if not isinstance(n, _OK):
            raise ValueError(f"식에 쓸 수 없는 것: {ast.dump(n)[:40]}")
        if isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name) and n.func.id in _FN):
            raise ValueError("식에는 max·min·ceil·floor·round 만")
        if isinstance(n, ast.Name) and n.id not in _FN and n.id not in names:
            raise ValueError(f"식의 이름 '{n.id}' 를 모름 (쓸 수 있는 것: {', '.join(names)})")
    return float(eval(compile(tree, "<지식>", "eval"), {"__builtins__": {}}, {**_FN, **names}))
