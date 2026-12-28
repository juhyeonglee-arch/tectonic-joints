"""걸림 깊이: 부재를 당길 때 상대 부재에 실제로 몇 mm 걸리는가.

격자(voxel) 검사는 칸보다 얇은 걸림을 놓치거나 있는 것으로 본다. 여기서는 층마다
다각형을 그대로 밀어 보고 막히는 폭을 mm로 잰다. 그 폭이 맞춤 공차보다 작으면
실물에서는 안 걸리는 것으로 본다.
"""
import copy

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import assembly as AS, check, geom

EPS = 1e-3
FIT_MM = 0.2          # 맞춤 공차(mm): 이보다 얕은 부딪힘은 실물에서 지나간다
PULL = {2: "+x", 3: "+y"}          # 장선이 자기 축으로 뽑히는 방향


def swept(g, d, dist):
    """다각형 g를 d 방향으로 dist만큼 밀 때 지나가는 자리를, 변마다의 평행사변형 조각들로.

    조각을 합치지 않는다. 거의 겹치는 빗변이 많아 합집합 계산이 실패할 수 있다.
    """
    v = np.array([d[0], d[1]], float) * dist
    quads = [np.empty((0, 4, 2))]
    for poly in geom._polys(g):
        for ring in (poly.exterior, *poly.interiors):
            c = np.asarray(ring.coords)
            p, q = c[:-1], c[1:]
            quads.append(np.stack([p, q, q + v, p + v], axis=1))
    out = shapely.polygons(np.concatenate(quads))
    return out[shapely.area(out) > 1e-9]


def _longest(spans):
    """겹치거나 맞닿은 구간을 이었을 때 가장 긴 길이."""
    best, start, end = 0.0, None, None
    for a, b in sorted(spans):
        if end is None or a > end + EPS:
            start, end = a, b
        end = max(end, b)
        best = max(best, end - start)
    return best


def bite(node, part, others, direction):
    """part를 direction으로 밀 때 others에 걸리는 폭(mm). 0이면 안 걸림.

    direction: AXIS_DIRS 이름 또는 벡터. 벡터는 평면 안(아무 각도)이거나 곧은 위·아래.
    """
    d = AS.AXIS_DIRS[direction] if isinstance(direction, str) else direction
    slabs = sorted(node["slabs"], key=lambda s: s[0])
    best = 0.0
    if d[2]:                                       # 위·아래: 겹치는 자리의 가장 넓은 폭
        for i, (_, _, a) in enumerate(slabs):
            m = a.get(part, Polygon())
            if m.is_empty:
                continue
            for _, _, b in (slabs[i + 1:] if d[2] > 0 else slabs[:i]):
                for q in others:
                    for r in geom._polys(m.intersection(b.get(q, Polygon()))):
                        box = r.minimum_rotated_rectangle
                        if r.area > EPS and box.geom_type == "Polygon":
                            c = np.asarray(box.exterior.coords)
                            best = max(best, min(np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))))
        return float(best)
    dist = 2 * max(node["size"][:2])
    side = np.array([-d[1], d[0]], float)          # 미는 방향에 직각인 축
    side /= np.linalg.norm(side)
    for _, _, a in slabs:
        m = a.get(part, Polygon())
        if m.is_empty:
            continue
        path = swept(m, d, dist)
        for q in others:
            hit = shapely.intersection(path, a.get(q, Polygon()))
            hit = hit[shapely.area(hit) > EPS]
            if not len(hit):
                continue
            xy, k = shapely.get_coordinates(hit, return_index=True)
            t = xy @ side
            lo, hi = np.full(len(hit), np.inf), np.full(len(hit), -np.inf)
            np.minimum.at(lo, k, t)
            np.maximum.at(hi, k, t)
            best = max(best, _longest(zip(lo, hi)))
    return float(best)


def disassemble(node, slack=0.0, base=1):
    """assembly.disassemble 과 같은 결과를 다각형으로. slack(mm) 이하의 걸림은 없는 것으로 본다."""
    parts = sorted({p for _, _, a in node["slabs"] for p, g in a.items() if not g.is_empty})

    def free(part, remaining):
        rest = [q for q in remaining if q != part]
        return [n for n in AS.AXIS_DIRS if bite(node, part, rest, n) <= slack + EPS]

    return AS.disassemble(None, parts, base=base, free=free)


def pull_bites(node):
    """장선마다 자기 축으로 당길 때의 걸림 깊이 {부재: mm}."""
    return {p: bite(node, p, [q for q in (1, 2, 3) if q != p], d) for p, d in PULL.items()}


def deepen(spec, genome, need, build):
    """걸리기는 하지만 need(mm)보다 얕은 장선을, 속에 있는 요소 하나를 가장 조금 늘려 보강한다.

    조립 순서와 빠지는 방향, 겉에서 보이는 경계, 부재가 한 덩어리인 것은 그대로여야 한다.
    반환 (유전자, 바꾼 내용 목록). 방법이 없으면 유전자를 그대로 둔다.
    """
    from .node3 import NAMES, visible_boundary, voxelize
    notes = []
    for p in PULL:
        node = build(spec, genome)
        b0 = pull_bites(node)
        if not EPS < b0[p] < need:
            continue
        base = disassemble(node)
        seen0 = visible_boundary(voxelize(node), spec)[0]
        best = None
        for k, band in enumerate(genome["bands"]):
            for side in ("x", "y"):
                if "depth" not in band[side][1]:
                    continue
                for add in np.arange(0.5, 30.01, 0.5):
                    depth = band[side][1]["depth"] + add / spec.leg
                    if depth > 1.0 or (best and add >= best[0]):
                        break
                    g2 = copy.deepcopy(genome)
                    g2["bands"][k][side][1]["depth"] = depth
                    n2 = build(spec, g2)
                    b2 = pull_bites(n2)
                    if b2[p] < need or any(b2[q] < b0[q] - EPS for q in PULL):
                        continue
                    r2 = disassemble(n2)
                    vox = voxelize(n2)
                    if (r2["full_free"] == base["full_free"] and r2["order"] == base["order"]
                            and visible_boundary(vox, spec)[0] == seen0
                            and all(check.components(vox == q) == 1 for q in (1, 2, 3))):
                        best = (add, g2, k, side, b2[p])
                        break
        if best:
            add, genome, k, side, after = best
            owner = NAMES[2 if side == "x" else 3]
            notes.append({"부재": NAMES[p], "걸림 전": round(b0[p], 2), "걸림 후": round(after, 2),
                          "바꾼 곳": f"위에서 {k + 1}번째 층 {owner} 속 길이 +{add:g}mm"})
    return genome, notes
