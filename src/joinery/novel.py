"""새 결구 후보 (직접 설계): 다리 + 장선 X + 장선 Y (+ 열쇠·빗장 같은 제4부재).

전통 결구를 다시 만드는 것이 아니라, 레이저 적층(판마다 평면 모양이 자유롭다)과
'꺾어서 끼우는' 조립 경로를 써서 새 맞물림을 만든다.

좌표는 node3 와 같다: 다리 x,y ∈ [0, L], 장선 X 는 +x 로, 장선 Y 는 +y 로 뻗는다.
z = 0 이 다리 아랫단, 장선은 z ∈ [zb, zb + H].

부재 모양은 '세로 기둥(prism) 더하기·빼기'로 적는다: (z0, z1, 평면 다각형).
이 목록을 높이 경계마다 잘라 node3 와 같은 slabs 꼴 [(z0, z1, {부재: 다각형})] 로 만든다.
그래서 node3 · laser · 그림 · 3dm 코드를 그대로 쓴다.
"""
import numpy as np
import shapely
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union

from . import check, geom
from . import pathlock as PL

NAMES = {1: "다리", 2: "장선 X", 3: "장선 Y", 4: "열쇠", 5: "빗장", 6: "장선 Y 뒤판"}
CODE = {1: "L", 2: "X", 3: "Y", 4: "K", 5: "B", 6: "W"}


class Spec:
    def __init__(self, leg=120, aw=60, ah=120, ext=150, below=72, cell=6.0):
        self.leg, self.aw, self.ah, self.ext, self.below, self.cell = leg, aw, ah, ext, below, cell

    def label(self):
        return f"다리 {self.leg}×{self.leg} · 장선 {self.aw}×{self.ah}"


def R(x0, y0, x1, y1):
    return sbox(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


class Part:
    def __init__(self):
        self.add, self.sub = [], []

    def plus(self, z0, z1, poly):
        self.add.append((z0, z1, poly))
        return self

    def minus(self, z0, z1, poly):
        self.sub.append((z0, z1, poly))
        return self

    def at(self, z0, z1):
        """z 구간 [z0,z1] 전체를 덮는 기둥만 모아 평면을 만든다."""
        a = [p for q0, q1, p in self.add if q0 <= z0 and z1 <= q1]
        s = [p for q0, q1, p in self.sub if q0 <= z0 and z1 <= q1]
        g = unary_union(a) if a else Polygon()
        if s and not g.is_empty:
            g = g.difference(unary_union(s))
        return g.buffer(0).simplify(1e-6)                 # 한 직선 위의 군더더기 꼭짓점(그림에 헛선)을 없앤다


def to_slabs(parts, spec, name, size, extra=None):
    zs = sorted({z for pt in parts.values() for z0, z1, _ in pt.add + pt.sub for z in (z0, z1)})
    slabs = []
    for z0, z1 in zip(zs[:-1], zs[1:]):
        if z1 - z0 < 1e-6:
            continue
        d = {p: pt.at(z0, z1) for p, pt in parts.items()}
        if all(g.is_empty for g in d.values()):
            continue
        slabs.append((z0, z1, d))
    node = {"slabs": slabs, "size": size, "spec": spec, "name": name, "parts": sorted(parts),
            "genome": {"name": name}}
    node.update(extra or {})
    return node


def overlaps(node):
    """같은 층에서 두 부재가 겹치는 면적 합(mm²) — 0 이어야 한다."""
    tot = 0.0
    for z0, z1, d in node["slabs"]:
        ps = [p for p in d if not d[p].is_empty]
        for i, a in enumerate(ps):
            for b in ps[i + 1:]:
                tot += d[a].intersection(d[b]).area * (z1 - z0)
    return tot


def voxelize(node, cell=None):
    c = cell or node["spec"].cell
    gx, gy, gz = node["size"]
    ox, oy = node.get("origin", (0.0, 0.0))
    nx, ny, nz = int(round(gx / c)), int(round(gy / c)), int(round(gz / c))
    X, Y = np.meshgrid(ox + (np.arange(nx) + 0.5) * c, oy + (np.arange(ny) + 0.5) * c, indexing="ij")
    g = np.zeros((nx, ny, nz), np.uint8)
    for z0, z1, parts in node["slabs"]:
        k0, k1 = int(round(z0 / c)), int(round(z1 / c))
        for lab, poly in parts.items():
            if poly.is_empty:
                continue
            m = shapely.contains_xy(poly, X, Y)
            g[m, k0:k1] = lab
    return g


# ====================================================================== 후보 1
HOOK_DEFAULT = {"low": "x", "key": "strip",
                "wX": 36, "oX": 6, "hX": 48, "dX": 24, "tipX": 24, "hookX": 24, "zX": 0,
                "wY": 36, "oY": 0, "hY": 48, "dY": 24, "tipY": 24, "hookY": 24}


def hook_family(p=None, spec=None, name="연쇄 걸쇠 모서리"):
    """걸쇠 꼴 문법 (생성기용). p 는 mm 단위 치수 사전 — HOOK_DEFAULT 참고.

    아래 장선(low)의 장부는 끝에 아래로 굽은 걸쇠(높이 dX, 길이 hookX)가 있고,
    다리 속에서 dX 만큼 들린 채 밀려 들어간 뒤 떨어져 걸린다 (ㄱ자 경로).
    위 장선의 장부는 아래 장부 바로 위에 얹혀 아래 장선이 들리지 못하게 한다.
    key="strip": 위 장부 위 빈 틈(높이 dY)을 윗면까지 열쇠 띠로 메운다.
    key="none" : 열쇠 없음. 위 장선도 ㄱ자 경로로 걸고, 다리 뚜껑이 위를 덮는다 (위 장선이 마지막 열쇠).
    """
    q = dict(HOOK_DEFAULT)
    q.update(p or {})
    sp = spec or Spec()
    L, H, zb, w = sp.leg, sp.ah, sp.below, sp.aw
    gx = gy = L + sp.ext
    top = zb + H
    yX = (L / 2 + q["oX"] - q["wX"] / 2, L / 2 + q["oX"] + q["wX"] / 2)
    xY = (L / 2 + q["oY"] - q["wY"] / 2, L / 2 + q["oY"] + q["wY"] / 2)
    zX = (zb + q["zX"], zb + q["zX"] + q["hX"])
    zY = (zX[1], zX[1] + q["hY"])
    dX, dY = q["dX"], q["dY"]
    hookX = (q["tipX"], q["tipX"] + q["hookX"])
    hookY = (q["tipY"], q["tipY"] + q["hookY"])
    if q["key"] == "strip":
        assert abs(zY[1] + dY - top) < 1e-6, "열쇠 띠는 윗면까지 닿아야 함"
    leg, X, Y, K = Part(), Part(), Part(), Part()
    leg.plus(0, top, R(0, 0, L, L))
    # 아래 장선이 지나가는 빈 자리: 들린 장부가 축 방향으로 빠지는 길 + 걸쇠 홈
    leg.minus(zX[0], zX[1] + dX, R(hookX[0], yX[0], L, yX[1]))
    leg.minus(zX[0] - dX, zX[0], R(hookX[0], yX[0], hookX[1], yX[1]))
    # 위 장선이 지나가는 빈 자리
    leg.minus(zY[0], zY[1] + dY, R(xY[0], hookY[0], xY[1], L))
    leg.minus(zY[0] - dY, zY[0], R(xY[0], hookY[0], xY[1], hookY[1]))
    X.plus(zb, top, R(L, (L - w) / 2, gx, (L + w) / 2))
    X.plus(zX[0], zX[1], R(hookX[0], yX[0], L, yX[1]))
    X.plus(zX[0] - dX, zX[0], R(hookX[0], yX[0], hookX[1], yX[1]))
    Y.plus(zb, top, R((L - w) / 2, L, (L + w) / 2, gy))
    Y.plus(zY[0], zY[1], R(xY[0], hookY[0], xY[1], L))
    Y.plus(zY[0] - dY, zY[0], R(xY[0], hookY[0], xY[1], hookY[1]))
    parts = {1: leg, 2: X, 3: Y}
    if q["key"] == "strip":
        K.plus(zY[1], top, R(xY[0], hookY[0], xY[1], L))
        parts[4] = K
    node = to_slabs(parts, sp, name, (gx, gy, top), {
        "target": "hide", "params": q,
        "idea": "장선마다 ㄱ자 경로(들어서 밀고 → 떨어뜨림)로 걸쇠를 건다. 뒤에 넣는 부재가 앞 부재의 '들림'을 막아 "
                "잠김이 사슬처럼 이어지고, 마지막 열쇠 띠 하나가 전체를 잠근다.",
        "axes": ["1 드러냄↔숨김: 숨김 (겉은 맞댐, 윗면에 열쇠 띠만)", "3 잠금 장치의 사물화: 열쇠 띠를 다른 재료로",
                 "6 다부재 노드: 잠김이 X→Y→열쇠로 이어짐"],
        "pull_axes": {2: "+x", 3: "+y"}})
    if q["low"] == "y":
        node = swap_xy(node)
    return node


def swap_xy(node):
    """x↔y 대칭 (대각선 거울): 장선 X 와 Y 가 서로 바뀐다."""
    from shapely import affinity
    lab = {2: 3, 3: 2}
    sl = []
    for z0, z1, d in node["slabs"]:
        nd = {}
        for p, g in d.items():
            nd[lab.get(p, p)] = g if g.is_empty else affinity.affine_transform(g, [0, 1, 1, 0, 0, 0])
        sl.append((z0, z1, nd))
    out = dict(node)
    out["slabs"] = sl
    return out


def chained_hook(spec=None):
    """연쇄 걸쇠 모서리 (숨김) — 직접 설계한 기본 치수."""
    return hook_family(None, spec)


# ====================================================================== 후보 2
def fork_saddle(spec=None, over=24, proj=60):
    """갈래 기둥 안장 + 빗장 (드러냄).

    다리 머리를 두 갈래(잎)로 갈라 틈을 낸다. 장선 X 는 틈을 관통해 바깥으로 proj 만큼
    내밀고, 다리 안에서만 폭을 줄여 양쪽 면에 어깨가 걸린다(±x 로 못 빠짐).
    장선 Y 는 +y 잎을 따낸 자리에 얹히고, 틈 속으로 넓어지는 혀(주먹장)를 들이민다.
    마지막에 두 잎 사이 홈에 T자 단면 빗장을 −x 쪽에서 밀어 넣어 Y와 X를 위에서 누른다.
    """
    sp = spec or Spec()
    L, H, zb, w = sp.leg, sp.ah, sp.below, sp.aw
    gx = gy = L + sp.ext
    top = zb + H
    slot = (42, 78)
    lap = zb + 60
    leg, X, Y, B = Part(), Part(), Part(), Part()
    leg.plus(0, top + over, R(0, 0, L, L))
    leg.minus(zb, top + over, R(0, slot[0], L, slot[1]))              # 갈래 틈
    leg.minus(lap, top + over, R(30, slot[1], 90, L))                 # +y 잎 따냄 (Y 자리)
    leg.minus(top, top + 12, R(0, slot[0] - 12, L, slot[1] + 12))     # 빗장 아래 날개 홈
    # 장선 X: 바깥은 폭 w, 다리 안은 틈 폭
    X.plus(zb, top, R(-proj, (L - w) / 2, 0, (L + w) / 2))
    X.plus(zb, top, R(L, (L - w) / 2, gx, (L + w) / 2))
    X.plus(zb, top, R(0, slot[0], L, slot[1]))
    X.minus(lap, top, R(18, slot[0], L - 18, slot[1]))                # Y 혀 자리
    # 장선 Y: 몸통 + 잎 위 턱 + 틈 속 넓은 혀
    Y.plus(zb, top, R((L - w) / 2, L, (L + w) / 2, gy))
    Y.plus(lap, top, R(30, slot[1], 90, L))
    Y.plus(lap, top, R(18, slot[0], L - 18, slot[1]))
    # 빗장: T자 단면, −x 끝에 머리
    B.plus(top, top + 12, R(0, slot[0] - 12, L + 12, slot[1] + 12))
    B.plus(top + 12, top + over, R(0, slot[0], L + 12, slot[1]))
    B.plus(top, top + over, R(-18, slot[0] - 18, 0, slot[1] + 18))     # 머리 (홈보다 넓다)
    parts = {1: leg, 2: X, 3: Y, 5: B}
    return to_slabs(parts, sp, "갈래 기둥 안장 + 빗장", (gx + proj, gy, top + over), {
        "origin": (-proj, 0.0), "target": "reveal",
        "idea": "다리를 갈라 장선 X 를 관통·내밀고, 어깨로 축 방향을 잠근다. 장선 Y 는 넓어지는 혀로 걸고, "
                "두 잎 사이의 T자 빗장이 둘을 위에서 누른다. 모든 잠금이 겉에서 읽힌다.",
        "axes": ["1 드러냄: 관통한 X 끝, 갈래 틈, 빗장 머리", "3 잠금 장치의 사물화: 빗장 머리를 손잡이처럼",
                 "4 부재 다발과 틈: 갈라진 다리", "5 관통과 내밀기: X 가 60mm 내밂", "2 재료 대비: 빗장을 다른 재료로"],
        "pull_axes": {2: "+x", 3: "+y"}})


# ====================================================================== 후보 3
def waist_collar(spec=None, core=72, crown=24):
    """허리 고리 + 왕관 열쇠 (재료 띠).

    다리를 노드 높이에서 가늘게(허리) 깎고, 두 장선 끝을 고리(가운데 구멍 뚫린 판)로 만들어
    위에서 차례로 허리에 꿴다. 고리는 다리 바깥면과 같은 면이라 겉에서는 다리에
    색 띠 두 줄이 감긴 것처럼 보인다. 고리는 사방으로 잠기고 위로만 빠지므로,
    다리 머리에 꽂는 왕관(열쇠)이 둘을 누른다.
    """
    sp = spec or Spec()
    L, H, zb, w = sp.leg, sp.ah, sp.below, sp.aw
    gx = gy = L + sp.ext
    top = zb + H
    c0, c1 = (L - core) / 2, (L + core) / 2
    mid = zb + H / 2
    plug = (42, 78)
    leg, X, Y, K = Part(), Part(), Part(), Part()
    leg.plus(0, zb, R(0, 0, L, L))
    leg.plus(zb, top, R(c0, c0, c1, c1))
    leg.minus(top - 24, top, R(plug[0], plug[0], plug[1], plug[1]))     # 왕관 꽂이 구멍
    ring = R(0, 0, L, L).difference(R(c0, c0, c1, c1))
    X.plus(zb, mid, ring)
    X.plus(zb, top, R(L, (L - w) / 2, gx, (L + w) / 2))
    Y.plus(mid, top, ring)
    Y.plus(zb, top, R((L - w) / 2, L, (L + w) / 2, gy))
    K.plus(top, top + crown, R(0, 0, L, L))
    K.plus(top - 24, top, R(plug[0], plug[0], plug[1], plug[1]))
    parts = {1: leg, 2: X, 3: Y, 4: K}
    return to_slabs(parts, sp, "허리 고리 + 왕관 열쇠", (gx, gy, top + crown), {
        "target": "reveal",
        "idea": "장선 끝을 고리로 만들어 가늘게 깎은 다리 허리에 꿴다. 고리가 다리를 둘러싸서 당김·옆 밀림을 "
                "모두 막고, 위로만 빠지는 것을 왕관 열쇠가 막는다. 겉면은 재료 띠 두 줄로 읽힌다.",
        "axes": ["2 재료 대비: 부재가 층(띠)으로 드러남", "1 드러냄: 고리 경계가 다리 둘레를 돈다",
                 "3 잠금 장치의 사물화: 왕관(다리 머리)", "7 힘의 흐름: 고리가 받침면 전체로 하중을 받음"],
        "pull_axes": {2: "+x", 3: "+y"}})


CANDIDATES = {"연쇄 걸쇠 모서리": chained_hook, "갈래 기둥 안장 + 빗장": fork_saddle,
              "허리 고리 + 왕관 열쇠": waist_collar}


# ====================================================================== 평가
STRAIGHT = {"위로": (0, 0, 1), "아래로": (0, 0, -1), "+x": (1, 0, 0), "−x": (-1, 0, 0),
            "+y": (0, 1, 0), "−y": (0, -1, 0)}


def straight_free(g, p, parts):
    from . import assembly as AS
    return AS.removable(g, p, parts, STRAIGHT)


def beam_strength(g, p, axis, nL, c, load_n=None):
    """장선 p 의 뿌리(다리 면 바로 안쪽) 단면: 휨 단면계수 비율, 전단 면적, 받침 면적."""
    load_n = load_n or check.LOAD_N
    m = g == p
    if axis == 0:
        sl_in, sl_out = m[nL - 1:nL], m[nL + 1:nL + 2]
    else:
        sl_in = np.swapaxes(m[:, nL - 1:nL], 0, 1)
        sl_out = np.swapaxes(m[:, nL + 1:nL + 2], 0, 1)
    both = np.concatenate([sl_in, sl_out], 0)
    w_ratio = _w(sl_in[0], c) / max(1e-9, _w(sl_out[0], c))
    root = float(sl_in.sum()) * c * c / 100.0
    bear = 0.0
    for q in np.unique(g):
        if q and q != p:
            bear += check.bearing_cm2(g, p, int(q), c)
    rb, rv = check.strength_ratios(bear, root, load_n)
    del both
    return {"bend_root": float(w_ratio), "root_cm2": root, "bearing_cm2": bear,
            "bearing_ratio": rb, "root_ratio": rv}


def _w(sec, c):
    """2D 단면(가로, 높이) 의 수직 휨 단면계수 (mm³)."""
    cnt = sec.sum(axis=0).astype(float)
    a = cnt.sum()
    if a == 0:
        return 0.0
    zs = (np.arange(len(cnt)) + 0.5) * c
    zc = (cnt * zs).sum() / a
    idx = np.flatnonzero(cnt)
    i = c * c * ((cnt * (zs - zc) ** 2).sum() + a * c * c / 12)     # 칸 면적 c² × 거리²
    ymax = max(zs[idx[-1]] + c / 2 - zc, zc - (zs[idx[0]] - c / 2))
    return i / ymax


def leg_strength(g, sp, c, ox=0):
    """다리: 노드 높이에서 가장 약한 단면의 면적 비율과 휨 단면계수 비율(두 방향 중 약한 쪽)."""
    nL = int(round(sp.leg / c))
    m = g[ox:ox + nL, :nL, :] == 1
    zb, zt = int(round(sp.below / c)), int(round((sp.below + sp.ah) / c))
    full_a = nL * nL
    full_w = _w(np.ones((nL, nL), bool), c)
    area, bend = 1.0, 1.0
    for k in range(zb, zt):
        s = m[:, :, k]
        area = min(area, s.sum() / full_a)
        bend = min(bend, _w(s, c) / full_w, _w(s.T, c) / full_w)
    return float(area), float(bend)


def evaluate(node):
    """잠김(경로 허용)과 강도(PR #2 의 대리 지표)를 따로 매긴다."""
    sp = node["spec"]
    c = sp.cell
    g = voxelize(node)
    parts = sorted(int(p) for p in np.unique(g) if p)
    res = PL.disassemble(g, base=1, cell=c)
    straight = {p: straight_free(g, p, parts) for p in parts if p != 1}
    # 곧게만 빼는 기존 검사(assembly.disassemble)로는 어떻게 나오는가
    from . import assembly as AS
    old = AS.disassemble(g, base=1)
    comps = {p: check.components(g == p) for p in parts}
    # ---------------------------------------------------------- 잠김 점수 (60)
    s = 0.0
    if res["ok"]:
        s += 30
        if len(res["keys"]) == 1:
            s += 10
            kp = res["full_path"][res["keys"][0]]
            if kp and len(kp) == 1 and kp[0][0] == "위로":
                s += 5                                       # 열쇠는 위로만 = 중력이 잠근다
    else:
        s -= 30
    beams = [p for p in (2, 3) if p in parts]
    for p in beams:
        if res["full_path"][p] is None:
            s += 4                                           # 다 조립된 상태에서 꼼짝 못 함
        pull = node["pull_axes"][p]
        if pull not in straight[p]:
            s += 2                                           # 축 방향 당김에 걸림
        if "아래로" in straight[p]:
            s -= 20
    s += 3 if all(v == 1 for v in comps.values()) else -40
    s_lock = s
    # ---------------------------------------------------------- 강도 점수 (40) — PR #2 node3 와 같은 틀
    mc = max(1, int(round(20.0 / c)))
    mg = max(1, int(round(35.0 / c)))
    zc = max(1, int(round(20.0 / c)))
    thin = short = 0.0
    for p, ax in ((1, "z"), (2, "x"), (3, "y")):
        t, sg = check.thin_and_grain(g, p, ax, mc, mg, zc)
        thin += t
        short += sg
    nL = int(round(sp.leg / c))
    ox, oy = (int(round(-v / c)) for v in node.get("origin", (0.0, 0.0)))
    gl = g[ox:, oy:]                                  # 다리 모서리를 원점에 두고 잘라 본다
    leg_area, leg_bend = leg_strength(gl, sp, c, 0)
    bx = beam_strength(g[ox:], 2, 0, nL, c)
    by = beam_strength(g[:, oy:], 3, 1, nL, c)
    r_bear = min(bx["bearing_ratio"], by["bearing_ratio"])
    r_root = min(bx["root_ratio"], by["root_ratio"])
    st = (6 * (1 - min(1, thin * 3)) + 6 * (1 - min(1, short * 3))
          + 10 * min(1.0, leg_area / 0.35)
          + 6 * min(1.0, leg_bend / 0.35)
          + 6 * min(1.0, r_bear) + 6 * min(1.0, r_root))
    return {"score": round(s_lock + st, 1), "score_lock": round(s_lock, 1), "score_strength": round(st, 1),
            "assembly": res, "old_assembly_ok": old["ok"], "straight": straight, "components": comps,
            "thin": thin, "short_grain": short, "leg_area": leg_area, "leg_bend": leg_bend,
            "beam_x": bx, "beam_y": by, "bearing_ratio": r_bear, "root_ratio": r_root,
            "overlap_mm3": overlaps(node), "grid": g}


def report_lines(node, r):
    c = node["spec"].cell
    a = r["assembly"]
    out = PL.assembly_steps(a, NAMES)
    out.append("열쇠 부재(다 조립된 상태에서 빠지는 것): " + (", ".join(
        f"{NAMES[k]} ({PL.path_text(a['full_path'][k], c)})" for k in a["keys"]) or "없음"))
    if not r["old_assembly_ok"] and a["ok"]:
        out.append("※ 곧게만 빼는 기존 검사로는 '조립 불가' — 꺾어 끼우는 경로가 있어야 조립된다")
    return out


# ====================================================================== 그림용
def quads(node, colors, explode=None):
    out = []
    for p in node["parts"]:
        sl = [(z0, z1, d[p], d[p]) for z0, z1, d in node["slabs"] if not d[p].is_empty]
        off = explode.get(p, (0, 0, 0)) if explode else (0, 0, 0)
        out += geom.slab_quads(sl, p if p == 1 else 2, colors[p], off)
    return out


def path_offset(path, cell, scale_last=1.0):
    """분해 길 → 마지막 위치 (mm). 마지막 구간은 scale_last mm 만큼."""
    v = np.zeros(3)
    for i, (d, n) in enumerate(path):
        u = np.array(PL.DIRV[d], float)
        v += u * (n * cell if i < len(path) - 1 else scale_last)
    return v


# ====================================================================== 표현 점수
def expression(node, g=None):
    """node3 와 같은 '보이는 경계' (윗면 + 다리 네 옆면에서 보이는 부재 경계 길이 ÷ 다리 한 변)."""
    from . import node3 as N3
    sp = node["spec"]
    g = voxelize(node) if g is None else g
    ox, oy = (int(round(-v / sp.cell)) for v in node.get("origin", (0.0, 0.0)))
    vb, _ = N3.visible_boundary(g[ox:, oy:], sp)
    expo = sum(vb.values()) / sp.leg
    if node.get("target", "reveal") == "reveal":
        e = 6 * float(np.clip(expo - 9, 0, 7))
    else:
        e = 6 * float(np.clip(16 - expo, 0, 7))
    return round(expo, 2), round(e, 1)


# ====================================================================== 생성기: 걸쇠 꼴 탐색
HOOK_SPACE = {"low": ["x", "y"], "key": ["strip", "none"],
              "wX": [30, 36, 42, 48], "wY": [30, 36, 42, 48],
              "oX": [-12, -6, 0, 6, 12], "oY": [-12, -6, 0, 6, 12],
              "hX": [36, 42, 48, 54, 60], "hY": [36, 42, 48, 54, 60],
              "dX": [12, 18, 24, 30], "dY": [12, 18, 24, 30],
              "tipX": [12, 18, 24, 30, 36], "tipY": [12, 18, 24, 30, 36],
              "hookX": [18, 24, 30], "hookY": [18, 24, 30], "lid": [18, 24, 30]}


def _fix(q, sp):
    """열쇠 꼴에 맞춰 X 장부 높이(zX)를 정한다. 못 맞추면 None."""
    H = sp.ah
    lid = 0 if q["key"] == "strip" else q["lid"]
    q["zX"] = H - lid - q["hX"] - q["hY"] - q["dY"]
    if q["zX"] - q["dX"] < -sp.below + 18:
        return None
    return q


def hook_fitness(q, sp):
    try:
        node = hook_family(q, sp, name="생성 걸쇠")
    except AssertionError:
        return None
    if overlaps(node) > 1.0:
        return None
    r = evaluate(node)
    if any(v != 1 for v in r["components"].values()) or not r["assembly"]["ok"]:
        return None
    expo, e = expression(node, r["grid"])
    r.pop("grid")
    r["exposure"], r["expression"] = expo, e
    return r["score"] + e, r


def search_hooks(sp=None, pop=30, gens=20, seed=7, log=None):
    """걸쇠 꼴 치수·순서·열쇠 유무를 진화 탐색. 반환 [(점수, 결과, 치수)] 높은 순."""
    import random
    import copy
    sp = sp or Spec()
    rng = random.Random(seed)
    cache = {}

    def rand():
        while True:
            q = {k: rng.choice(v) for k, v in HOOK_SPACE.items()}
            q = _fix(q, sp)
            if q:
                return q

    def fit(q):
        k = repr(sorted(q.items()))
        if k not in cache:
            f = hook_fitness(q, sp)
            cache[k] = (f[0], f[1], q) if f else (-1e9, None, q)
        return cache[k][0]

    def mutate(q):
        q = copy.deepcopy(q)
        for _ in range(rng.choice([1, 1, 2, 3])):
            k = rng.choice(list(HOOK_SPACE))
            q[k] = rng.choice(HOOK_SPACE[k])
        return _fix(q, sp)

    d = dict(HOOK_DEFAULT)
    d["lid"] = 24
    popl = [d] + [rand() for _ in range(pop - 1)]
    for gi in range(gens):
        sc = sorted(popl, key=fit, reverse=True)
        if log:
            log(gi, fit(sc[0]))
        nxt = [copy.deepcopy(e) for e in sc[: pop // 5]]
        while len(nxt) < pop:
            a = max(rng.sample(sc[: pop // 2], 3), key=fit)
            c = mutate(a)
            if c:
                nxt.append(c)
        popl = nxt
    return sorted([v for v in cache.values() if v[1] is not None], key=lambda t: -t[0])


def pick_hooks(results, n=2):
    """열쇠 유무별로 가장 좋은 것 (직접 설계 기본값과 다른 것)."""
    out, seen = [], set()
    for s, r, q in results:
        k = q["key"]
        if k in seen:
            continue
        base = dict(HOOK_DEFAULT)
        if all(q.get(a) == base[a] for a in base):
            continue
        seen.add(k)
        out.append((q, r))
        if len(out) >= n:
            break
    return out
