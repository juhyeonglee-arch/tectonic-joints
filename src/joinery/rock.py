"""하중 버팀 검사: 맞닿은 면만으로(마찰·접착 없이) 부재의 회전과 '함께 빠짐'까지 막히는가.

assembly·bite·pathlock 은 부재를 곧게 미는 경우만 본다. 실제 결구는 보 끝을 누르거나
비틀 때 돌면서 빠지기도 하고, 옆 부재를 데리고 함께 빠지기도 한다. 여기서는 두 부재가 맞닿은 면마다 '파고들 수 없다'는 조건을
세우고, 아주 조금 움직이는 모든 방법(이동 3 + 회전 3)을 한꺼번에 따진다.

어떤 힘으로 밀었을 때 그 힘이 일을 하는 움직임이 하나라도 있으면 못 버틴다. 없으면 맞닿은
면의 미는 힘만으로 평형이 된다(가상일·Farkas). 부재의 강도와 맞춤 틈은 따지지 않는다.
하중마다 선형계획 한 번으로 풀리고, 면 조건은 꼭짓점에서만 확인하면 면 전체에서 성립한다.
"""
import numpy as np
import shapely
from scipy.optimize import linprog
from shapely.geometry import LineString

from . import geom

TOUCH_MM = 0.05        # 이 안쪽 틈은 맞닿은 것으로 본다
MIN_MM = 0.5           # 이보다 짧은 맞닿음(모서리 스침)은 세지 않는다


def contacts(slabs, part, others, touch=TOUCH_MM):
    """맞닿은 면의 꼭짓점과, part 가 파고들 수 없는 쪽(바깥) 법선. → (점 N×3, 법선 N×3) mm."""
    slabs = sorted(slabs, key=lambda s: s[0])
    P, N = [], []
    for i, (z0, z1, a) in enumerate(slabs):
        if part not in a or a[part].is_empty:
            continue
        fixed = [a[q] for q in others if q in a and not a[q].is_empty]
        near = shapely.unary_union(fixed).buffer(touch) if fixed else None
        for poly in geom._polys(a[part]):
            if near is None:
                break
            poly = shapely.geometry.polygon.orient(poly, 1.0)
            for ring in (poly.exterior, *poly.interiors):
                c = np.asarray(ring.coords)[:, :2]
                for p, q in zip(c[:-1], c[1:]):        # 안쪽이 왼쪽 → 바깥은 오른쪽
                    e = q - p
                    if np.hypot(*e) < 1e-6:
                        continue
                    n = np.array([e[1], -e[0], 0.0]) / np.hypot(*e)
                    hit = near.intersection(LineString([p, q]))
                    for s in getattr(hit, "geoms", [hit]):
                        if s.length < MIN_MM:
                            continue
                        for x, y in (s.coords[0], s.coords[-1]):
                            P += [(x, y, z0), (x, y, z1)]
                            N += [n, n]
        for y0, y1, b in slabs:                        # 위·아래로 맞닿은 층
            for gap, z, nz in ((y0 - z1, z1, 1.0), (z0 - y1, z0, -1.0)):
                if abs(gap) > touch:
                    continue
                for q in others:
                    for r in geom._polys(a[part].intersection(b[q])) if q in b else []:
                        if r.area < MIN_MM ** 2:
                            continue
                        for x, y in np.asarray(r.convex_hull.exterior.coords)[:-1, :2]:
                            P.append((x, y, z))
                            N.append((0, 0, nz))
    return np.array(P, float).reshape(-1, 3), np.array(N, float).reshape(-1, 3)


def system(slabs, parts, base, touch=TOUCH_MM):
    """부재 여럿의 맞닿음을 한꺼번에: base(부재 하나 또는 여럿)만 고정하고 나머지는 모두 움직일 수 있다.

    → (M, 움직이는 부재 목록). M @ [부재마다 이동 3 + 회전 3] ≤ 0 이 '서로 파고들지 않는다'.
    회전은 원점 기준이고 길이는 m.
    """
    base = [base] if np.isscalar(base) else list(base)
    movers = [p for p in parts if p not in base]
    rows = [np.zeros((0, 6 * len(movers)))]
    for i, a in enumerate(movers):
        for b in [None] + movers[i + 1:]:                  # None = 고정된 부재 전부
            P, N = contacts(slabs, a, base if b is None else [b], touch)
            J = np.hstack([N, np.cross(P / 1000.0, N)])     # a 의 점이 b 쪽으로 가는 빠르기
            M = np.zeros((len(J), 6 * len(movers)))
            M[:, 6 * i:6 * i + 6] = J
            if b is not None:
                k = movers.index(b)
                M[:, 6 * k:6 * k + 6] = -J
            rows.append(M)
    return np.unique(np.round(np.vstack(rows), 9), axis=0), movers


def motion(sys_, part, at, force=(0, 0, 0), moment=(0, 0, 0)):
    """part 의 점 at(mm)에 힘·모멘트를 줄 때, 그 힘이 가장 큰 일을 하는 작은 움직임.

    → (일률, {부재: (이동, 회전)}). 일률이 0이면 맞닿은 면만으로 버틴다.
    """
    M, movers = sys_
    f, m = np.asarray(force, float), np.asarray(moment, float)
    w = np.zeros(6 * len(movers))
    k = movers.index(part)
    w[6 * k:6 * k + 6] = np.concatenate([f, m + np.cross(np.asarray(at, float) / 1000.0, f)])
    res = linprog(-w, A_ub=M if len(M) else None, b_ub=np.zeros(len(M)) if len(M) else None,
                  bounds=[(-1, 1)] * len(w), method="highs")
    t = res.x.reshape(-1, 6)
    return float(w @ res.x), {p: (t[i, :3], t[i, 3:]) for i, p in enumerate(movers)}


def loads(axis):
    """부재 축(바깥쪽)을 기준으로 끝에 주는 힘들. {이름: dict(force 또는 moment)}"""
    b = np.asarray(axis, float) / np.linalg.norm(axis)
    up = np.array([0, 0, 1.0])
    side = np.cross(up, b)
    return {"누름": dict(force=-up), "들림": dict(force=up), "옆(+)": dict(force=side), "옆(−)": dict(force=-side),
            "당김": dict(force=b), "밀림": dict(force=-b), "비틀림(+)": dict(moment=b), "비틀림(−)": dict(moment=-b)}


def node_arms(node, pull=None):
    """장선마다 바깥 끝 단면의 한가운데와 축. 노드의 pull_axes(없으면 X=+x, Y=+y)를 따른다."""
    from .assembly import AXIS_DIRS
    out = {}
    for p, name in (pull or node.get("pull_axes") or {2: "+x", 3: "+y"}).items():
        ax = np.array(AXIS_DIRS[name], float)
        i = int(np.flatnonzero(ax)[0])
        sl = [(z0, z1, a[p].bounds) for z0, z1, a in node["slabs"] if p in a and not a[p].is_empty]
        end = max(b[i + 2] for _, _, b in sl)
        tip = [t for t in sl if t[2][i + 2] > end - 1e-6]
        at = np.zeros(3)
        at[i] = end
        at[1 - i] = np.mean([(b[1 - i] + b[3 - i]) / 2 for _, _, b in tip])
        at[2] = (min(t[0] for t in tip) + max(t[1] for t in tip)) / 2
        out[p] = (at, ax)
    return out


def node_report(node, names, keys=(4, 5)):
    """노드의 장선마다 못 버티는 하중. 열쇠·빗장은 제자리에 꽂혀 있다고 본다. {부재 이름: [하중 이름]}"""
    have = {p for _, _, a in node["slabs"] for p, g in a.items() if not g.is_empty}
    r = report(node["slabs"], node_arms(node), [1] + [k for k in keys if k in have])
    return {names[p]: [n for n, ok in v.items() if not ok] for p, v in r.items()}


def text(loose):
    """node_report 결과를 한 줄로."""
    bad = [f"{p} {'·'.join(v)}" for p, v in loose.items() if v]
    return "끝을 밀고 당기고 비틀어 보기: " + ("풀리는 곳 " + ", ".join(bad) if bad else "모두 버팀") + " (마찰 없이)"


def report(slabs, arms, base=1, touch=TOUCH_MM, tol=1e-6):
    """arms = {부재: (끝점 mm, 바깥쪽 축)} → {부재: {하중 이름: 버티는가}}"""
    parts = sorted({p for _, _, a in slabs for p, g in a.items() if not g.is_empty})
    s = system(slabs, parts, base, touch)
    return {p: {name: motion(s, p, at, **w)[0] <= tol for name, w in loads(ax).items()}
            for p, (at, ax) in arms.items()}
