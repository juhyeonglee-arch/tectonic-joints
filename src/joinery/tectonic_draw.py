"""텍토닉 액소노메트릭 그림: 흰 면 + 굵은 검은 윤곽선 + 분해 경로 점선 + 번호.

레퍼런스 상세 액소(파사드 분해도, CLT 분해도)처럼 '어떻게 짜였는지'가 선으로 읽히게 그린다.
색은 무채색, 잠금 장치(열쇠·쐐기)만 파랑.
"""
import math
import os

import numpy as np
from shapely.geometry.polygon import orient
import mapbox_earcut as earcut
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from . import geom, pathlock as PL  # noqa: E402
from .raster import render  # noqa: E402

_FONT = os.path.join(os.path.dirname(__file__), "fonts", "PretendardVariable.ttf")
font_manager.fontManager.addfont(_FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=_FONT).get_name()

INK, BLUE, GREY = "#111111", "#1f4fb4", "#6b6b6b"
FILL = {1: np.array([0.93, 0.925, 0.91]), 2: np.array([0.985, 0.985, 0.985]), 3: np.array([0.965, 0.965, 0.965]),
        4: np.array([0.20, 0.42, 0.88]), 5: np.array([0.20, 0.42, 0.88]), 6: np.array([0.965, 0.965, 0.965])}
SHADE = (0.80, 0.20)
CIRCLED = "①②③④⑤⑥⑦⑧"


def quads(node, present, offs=None, cut=None):
    """slab → 렌더 면. 짧은 변이 이어진 곡면은 한 묶음(key)으로 묶어 결 선이 생기지 않게 한다."""
    out = []
    for p in present:
        col = FILL[p]
        off = np.asarray((offs or {}).get(p, (0, 0, 0)), float)
        for z0, z1, d in node["slabs"]:
            g = d.get(p)
            if g is None or g.is_empty:
                continue
            if cut is not None:
                g = g.intersection(cut)
            for poly in geom._polys(g):
                poly = orient(poly, 1.0)
                rings = [poly.exterior] + list(poly.interiors)
                for ri, ring in enumerate(rings):
                    pts = np.asarray(ring.coords)[:-1]
                    for i in range(len(pts)):
                        a, b = pts[i], pts[(i + 1) % len(pts)]
                        e = b - a
                        Ln = math.hypot(*e)
                        if Ln < 1e-6:
                            continue
                        n = np.array([e[1] / Ln, -e[0] / Ln, 0.0])
                        cs = np.array([[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], [a[0], a[1], z1]]) + off
                        if Ln < 12:
                            cc = _center(pts[i - 1], a, b)
                            key = (p, "curve", tuple(np.round(cc / 5.0) * 5.0))
                        else:
                            key = (p, "side", round(float(np.degrees(np.arctan2(n[1], n[0]))), 1), round(float(n[:2] @ a), 1))
                        out.append((cs, n, col, key))
                verts = np.concatenate([np.asarray(r.coords)[:-1] for r in rings])
                ends = np.cumsum([len(r.coords) - 1 for r in rings]).astype(np.uint32)
                tri = earcut.triangulate_float64(verts, ends).reshape(-1, 3)
                for z, sgn in ((z1, 1), (z0, -1)):
                    nn = np.array([0, 0, sgn], float)
                    for t in tri:
                        p3 = [[*verts[k], z] for k in (t if sgn > 0 else t[::-1])]
                        p3.append(p3[-1])
                        out.append((np.array(p3) + off, nn, col, (p, "cap", sgn, round(z, 1))))
    return out


def _center(p0, p1, p2):
    """세 점을 지나는 원의 중심 (곡면 묶음 표시용)."""
    ax_, ay = p0
    bx, by = p1
    cx, cy = p2
    d = 2 * (ax_ * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return np.array([1e6, 1e6])
    ux = ((ax_ ** 2 + ay ** 2) * (by - cy) + (bx ** 2 + by ** 2) * (cy - ay) + (cx ** 2 + cy ** 2) * (ay - by)) / d
    uy = ((ax_ ** 2 + ay ** 2) * (cx - bx) + (bx ** 2 + by ** 2) * (ax_ - cx) + (cx ** 2 + cy ** 2) * (bx - ax_)) / d
    return np.array([ux, uy])


def draw(node, present, offs=None, az=-128, el=30, size=900, cut=None, xf=False):
    q = quads(node, present, offs, cut)
    return render(q, azim=az, elev=el, size=size, shade=SHADE, thick=2, ssaa=2, xf=xf, line=(0.07, 0.07, 0.07))


def explode_offsets(node, res, gap):
    """분해 위치: 나중에 끼우는 부재일수록 더 멀리 (겹치지 않게)."""
    c = res["cell"]
    offs = {}
    movers = [(p, pth) for p, pth in res["order"] if pth]      # 분해 순서 = 먼저 빼는 것이 먼저
    n_m = len(movers)
    for k, (p, pth) in enumerate(movers):
        far = gap * (n_m - k)
        v = np.zeros(3)
        for j, (d, n) in enumerate(pth):
            u = np.array(PL.DIRV[d], float)
            v += u * (far if j == len(pth) - 1 else n * c)
        offs[p] = v
    return offs


def anchor(node, p):
    """부재의 대표점 (분해 점선과 번호를 붙일 곳): 노드 쪽 끝의 윗면 가운데."""
    L = node["spec"].leg
    pts = []
    for z0, z1, d in node["slabs"]:
        g = d.get(p)
        if g is None or g.is_empty:
            continue
        gi = g.intersection(geom.sbox(-5, -5, L + 5, L + 5)) if hasattr(geom, "sbox") else g
        if gi.is_empty:
            gi = g
        c = gi.centroid
        pts.append((c.x, c.y, z1))
    pts = np.array(pts)
    return pts[np.argmax(pts[:, 2])]


def exploded_axo(ax, node, res, names, az=-128, el=28, size=1000, gap=None):
    gap = gap or node["spec"].ah * 1.35
    offs = explode_offsets(node, res, gap)
    im, f = draw(node, node["parts"], offs, az=az, el=el, size=size, xf=True)
    ax.imshow(im)
    order = list(reversed(res["order"]))                 # 조립 순서
    num = {p: i for i, (p, _) in enumerate(order, 1)}
    for p, pth in res["order"]:
        if not pth:
            continue
        a0 = anchor(node, p)
        # 꺾인 경로를 그대로 점선으로
        pts = [a0]
        v = np.zeros(3)
        for j, (d, n) in enumerate(pth[:-1]):
            v = v + np.array(PL.DIRV[d], float) * n * res["cell"]
            pts.append(a0 + v)
        pts.append(a0 + offs[p])
        s = f(np.array(pts))
        ax.plot(s[:, 0], s[:, 1], ls=(0, (2.5, 2.5)), lw=1.1, color=BLUE if p in res["keys"] else INK)
        ax.plot(*s[0], "o", ms=3, color=INK)
    for p in node["parts"]:
        a = anchor(node, p) + np.asarray(offs.get(p, (0, 0, 0)))
        s = f(a[None])[0]
        right = s[0] > im.shape[1] * 0.55
        ax.annotate(CIRCLED[num[p] - 1] + " " + names[p], s,
                    xytext=(s[0] + (-1 if right else 1) * size * 0.10, s[1] - size * 0.03),
                    ha="right" if right else "left", va="center", zorder=5,
                    fontsize=12, color=BLUE if p in res["keys"] else INK,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"),
                    arrowprops=dict(arrowstyle="-", lw=0.7, color=GREY))
    ax.set_axis_off()
