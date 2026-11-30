"""층구성 짓기: 지식 파일의 층 목록(판·막·타일·받침·널·띠장·스터드)을 실제 조각으로.

국소 좌표 (u, v) 사각형 영역에서, w 방향으로 층을 쌓는다. 구멍(기둥 자리)은 따낸다.
"""
import numpy as np

from .geom import Part, Solid, cyl, obox

MIN_T = 2.0      # 막(0.2 mm)도 그림에서 보이도록 그릴 때의 최소 두께


def rect_minus(r, holes):
    """사각형 r=(u0,v0,u1,v1) 에서 구멍들을 뺀 사각형 목록 (격자로 나눈 뒤 줄마다 합침)."""
    u0, v0, u1, v1 = r
    hs = [(max(a, u0), max(b, v0), min(c, u1), min(d, v1)) for a, b, c, d in holes]
    hs = [h for h in hs if h[2] > h[0] + 1e-6 and h[3] > h[1] + 1e-6]
    if not hs:
        return [r]
    us = sorted({u0, u1, *[h[0] for h in hs], *[h[2] for h in hs]})
    vs = sorted({v0, v1, *[h[1] for h in hs], *[h[3] for h in hs]})
    out = []
    for j in range(len(vs) - 1):
        run = None
        for i in range(len(us) - 1):
            cu, cv = (us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2
            inside = any(h[0] < cu < h[2] and h[1] < cv < h[3] for h in hs)
            if not inside:
                run = [us[i], us[i + 1]] if run is None else [run[0], us[i + 1]]
            elif run is not None:
                out.append((run[0], vs[j], run[1], vs[j + 1]))
                run = None
        if run is not None:
            out.append((run[0], vs[j], run[1], vs[j + 1]))
    return out


def _inter(a, b):
    r = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return r if r[2] > r[0] + 1e-6 and r[3] > r[1] + 1e-6 else None


class Frame:
    def __init__(self, o, u, v, w):
        self.o, self.u, self.v, self.w = (np.asarray(a, float) for a in (o, u, v, w))

    def p(self, a, b, c):
        return self.o + self.u * a + self.v * b + self.w * c

    def box(self, r, c0, t):
        a0, b0, a1, b1 = r
        return obox(self.p(a0, b0, c0), self.u, self.v, self.w, a1 - a0, b1 - b0, t)


def build(layers, fr, region, holes, c0, elem, rule, explode_fn, lod=300):
    """layers: 쌓는 순서대로. 반환: (부품 목록, 끝 높이 c)."""
    parts = []
    c = c0
    U0, V0, U1, V1 = region

    def pieces(r):
        r = _inter(r, region)
        return rect_minus(r, holes) if r else []

    for i, L in enumerate(layers):
        t_real = float(L["두께"])
        t = max(t_real, MIN_T)
        typ, name, cat = L["종류"], L["이름"], L.get("범주", "마감")
        ex = explode_fn(i)
        spec = f"{t_real:g} mm"
        area = (U1 - U0) * (V1 - V0) / 1e6
        if typ in ("판", "막"):
            sol = [fr.box(r, c, t) for r in pieces(region)]
            parts.append(Part(name, cat, elem, rule, lod, sol, spec, ex, qty=round(area, 2), unit="m²"))
        elif typ == "타일":
            s, j = float(L["크기"]), float(L.get("줄눈", 2))
            sol = []
            for a in np.arange(U0, U1, s):
                for b in np.arange(V0, V1, s):
                    for r in pieces((a + j / 2, b + j / 2, a + s - j / 2, b + s - j / 2)):
                        sol.append(fr.box(r, c, t))
            parts.append(Part(name, cat, elem, rule, lod, sol, f"{s:g}×{s:g}×{t_real:g}", ex,
                              qty=len(sol), unit="장"))
        elif typ == "받침":
            s = float(L["간격"])
            heads, posts = [], []
            for a in np.arange(U0 + s / 2, U1, s):
                for b in np.arange(V0 + s / 2, V1, s):
                    if any(h[0] - 40 < a < h[2] + 40 and h[1] - 40 < b < h[3] + 40 for h in holes):
                        continue
                    posts.append(cyl(fr.p(a, b, c), fr.p(a, b, c + t - 6), 16, n=10))
                    heads.append(fr.box((a - 40, b - 40, a + 40, b + 40), c + t - 6, 6))
                    heads.append(fr.box((a - 50, b - 50, a + 50, b + 50), c, 4))
            parts.append(Part(name, cat, elem, rule, lod, posts + heads, f"높이 {t_real:g}", ex,
                              qty=len(posts), unit="개"))
        elif typ == "널":
            w, j = float(L["폭"]), float(L.get("줄눈", 2))
            sol = []
            if L.get("방향") == "세로":       # 긴 방향이 v
                for a in np.arange(U0, U1, w + j):
                    sol += [fr.box(r, c, t) for r in pieces((a, V0, min(a + w, U1), V1))]
            else:
                for b in np.arange(V0, V1, w + j):
                    sol += [fr.box(r, c, t) for r in pieces((U0, b, U1, min(b + w, V1)))]
            parts.append(Part(name, cat, elem, rule, lod, sol, f"폭 {w:g} × {t_real:g}", ex,
                              qty=round(area, 2), unit="m²"))
        elif typ == "띠장":
            s, w = float(L["간격"]), float(L["폭"])
            sol = []
            for b in np.arange(V0 + 50, V1 - w / 2, s):
                sol += [fr.box(r, c, t) for r in pieces((U0, b, U1, b + w))]
            parts.append(Part(name, cat, elem, rule, lod, sol, f"{w:g}×{t_real:g} @{s:g}", ex,
                              qty=len(sol), unit="개"))
        elif typ == "스터드":
            s, w = float(L["간격"]), float(L["폭"])
            studs, fill = [], []
            xs = list(np.arange(U0, U1 - w, s)) + [U1 - w]
            studs += [fr.box((U0, V0, U1, V0 + w), c, t), fr.box((U0, V1 - w, U1, V1), c, t)]
            for k, a in enumerate(xs):
                studs.append(fr.box((a, V0 + w, a + w, V1 - w), c, t))
                if k + 1 < len(xs) and xs[k + 1] - (a + w) > 5:
                    fill.append(fr.box((a + w, V0 + w, xs[k + 1], V1 - w), c + 5, t - 10))
            parts.append(Part(name.split("+")[0].strip(), cat, elem, rule, lod, studs,
                              f"{w:g}×{t_real:g} @{s:g}", ex, qty=len(studs), unit="개"))
            parts.append(Part("충전 단열", "단열", elem, rule, lod, fill, f"{t_real - 10:g} mm",
                              ex + fr.w * 0, qty=round(area, 2), unit="m²"))
        else:
            raise ValueError(f"모르는 층 종류: {typ}")
        c += t
    return parts, c
