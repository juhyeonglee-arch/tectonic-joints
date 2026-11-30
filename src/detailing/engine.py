"""상세화 파이프라인: LOD 100 → 200(치수) → 300(단면·층구성) → 350(접합·철물).

각 단계는 지식 파일의 규칙을 적용하고, 무엇을 왜 했는지 규칙 기록(trace)에 남긴다.
분해도 방향(explode)은 '조립 방향' 지식으로 부품마다 함께 정한다.
"""
import math

import numpy as np

from . import layers as LY
from .geom import EX, EY, EZ, Part, box, cbox, cyl, hexagon, obox
from .model import ev

TOL = 30.0


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Detailer:
    def __init__(self, coarse, kb, expr="드러냄"):
        assert expr in ("드러냄", "숨김"), expr
        self.m, self.kb, self.expr = coarse, kb, expr
        self.sys = kb["이름"]
        self.parts, self.trace = [], []
        self.col, self.beam, self.slab, self.wall = {}, {}, {}, {}

    # ---------- 기록 ----------
    def log(self, lod, rule, target, text, **kv):
        self.trace.append({"단계": f"LOD {lod}", "규칙": rule, "대상": target, "내용": text,
                           **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in kv.items()}})

    def add(self, *ps):
        for p in ps:
            if p.solids:
                self.parts.append(p)

    # ---------- 전체 ----------
    def run(self):
        self.lod100()
        self.lod200()
        self.lod300()
        self.lod350()
        return self

    # ---------- LOD 100: 읽기 + 위상(무엇이 무엇과 만나는가) ----------
    def lod100(self):
        m = self.m
        self.levels = sorted({round(s["z"], 1) for s in m.slabs})
        for c in m.columns:
            self.col[c["id"]] = {"xy": c["a"][:2], "z0": c["a"][2], "z1": c["b"][2], "beams": []}
            self.add(Part("개략 기둥", "개략", c["id"], "입력", 100,
                          [box([*(c["a"][:2] - 40), c["a"][2]], [*(c["a"][:2] + 40), c["b"][2]])]))
        for b in m.beams:
            a, e = b["a"], b["b"]
            ends = []
            for p, q in ((a, e), (e, a)):
                hit = [cid for cid, c in self.col.items()
                       if np.linalg.norm(c["xy"] - p[:2]) < TOL and c["z0"] - TOL <= p[2] <= c["z1"] + TOL]
                if hit:
                    ends.append((hit[0], _unit(np.r_[q[:2] - p[:2], 0])))
                    self.col[hit[0]]["beams"].append(b["id"])
                    self.log(100, "위상", f"{hit[0]}–{b['id']}", "보 끝이 기둥 축에 닿음 → 기둥-보 접합")
            self.beam[b["id"]] = {"a": a, "b": e, "z": a[2], "L": float(np.linalg.norm(e[:2] - a[:2])),
                                  "d": _unit(np.r_[e[:2] - a[:2], 0]), "ends": ends}
            self.add(Part("개략 보", "개략", b["id"], "입력", 100,
                          [cbox((a + e) / 2, (self.beam[b["id"]]["d"], np.cross(EZ, self.beam[b["id"]]["d"]), EZ),
                                (self.beam[b["id"]]["L"], 80, 80))]))
        for s in m.slabs:
            o = s["outline"]
            x0, y0 = o.min(0)
            x1, y1 = o.max(0)
            span_dir = EY if (y1 - y0) <= (x1 - x0) else EX
            L = min(x1 - x0, y1 - y0)
            sup = [bid for bid, b in self.beam.items() if abs(b["z"] - s["z"]) < TOL]
            self.slab[s["id"]] = {"z": s["z"], "grid": (x0, y0, x1, y1), "L": L, "span": span_dir, "beams": sup}
            self.log(100, "위상", s["id"], f"슬래브를 받치는 보 {len(sup)}개, 짧은 스팬 {L:.0f} → 한 방향 슬래브",
                     L=L)
            self.add(Part("개략 슬래브", "개략", s["id"], "입력", 100, [box([x0, y0, s["z"] - 20], [x1, y1, s["z"]])]))
        ctr = m.centroid()
        for w in m.walls:
            d = _unit(np.r_[w["b"] - w["a"], 0])
            n = np.cross(d, EZ)
            mid = (w["a"] + w["b"]) / 2
            if n[:2] @ (mid - ctr) < 0:
                n = -n
            lv = [z for z in self.levels if w["z0"] + TOL < z <= w["z1"] + TOL]
            self.wall[w["id"]] = {**w, "d": d, "n": n, "levels": lv}
            self.log(100, "위상", w["id"], f"외피가 슬래브 {len(lv)}개의 가장자리를 지남 → 슬래브-외피 접합")
            L = np.linalg.norm(w["b"] - w["a"])
            self.add(Part("개략 외피", "개략", w["id"], "입력", 100,
                          [obox(np.r_[w["a"], w["z0"]], d, EZ, n, L, w["z1"] - w["z0"], 20)]))

    # ---------- LOD 200: 규칙으로 치수 정하기 ----------
    def lod200(self):
        kb, T = self.kb, self.kb["단면표"]
        rb = kb["보"]
        for bid, b in self.beam.items():
            need = ev(rb["식"], L=b["L"])
            if rb["단면"] == "H형강":
                sec = next((s for s in T["H형강"] if s["h"] >= need), T["H형강"][-1])
                b.update(h=sec["h"], bw=sec["b"], tw=sec["tw"], tf=sec["tf"], spec=sec["이름"])
            else:
                lam = T["집성재_라미나"]
                h = math.ceil(need / lam) * lam
                wneed = ev(rb["폭식"], h=h)
                bw = next((x for x in T["집성재_보폭"] if x >= wneed), T["집성재_보폭"][-1])
                b.update(h=h, bw=bw, spec=f"집성재 {bw}×{h}")
            self.log(200, rb["id"], bid, rb["설명"], L=b["L"], 식=rb["식"], 필요=need, 선택=b["spec"])
        rc = kb["기둥"]
        for cid, c in self.col.items():
            zs = sorted({c["z0"], *[z for z in self.levels if c["z0"] < z <= c["z1"] + TOL]})
            H = max(np.diff(zs)) if len(zs) > 1 else c["z1"] - c["z0"]
            bb = max([self.beam[b]["bw"] for b in c["beams"]] or [0])
            need = ev(rc["식"], H=H, b_beam=bb)
            if rc["단면"] == "각형강관":
                sec = next((s for s in T["각형강관"] if s["b"] >= need), T["각형강관"][-1])
                c.update(b=sec["b"], t=sec["t"], spec=sec["이름"])
            else:
                bsz = next((x for x in T["집성재_기둥"] if x >= need), T["집성재_기둥"][-1])
                c.update(b=bsz, spec=f"집성재 {bsz}×{bsz}")
            self.log(200, rc["id"], cid, rc["설명"], 층고=H, 보폭=bb, 식=rc["식"], 필요=need, 선택=c["spec"])
        rs = kb["슬래브"]["구조"]
        c_half = max(c["b"] for c in self.col.values()) / 2
        e = ev(kb["슬래브"]["가장자리"]["식"], c_half=c_half)
        self.edge = e
        self.log(200, kb["슬래브"]["가장자리"]["id"], "슬래브", kb["슬래브"]["가장자리"]["설명"], 내밀기=e)
        for sid, s in self.slab.items():
            need = ev(rs["식"], L=s["L"])
            lst = T["CLT"] if rs["종류"] == "CLT" else T["데크슬래브"]
            s["t"] = float(next((x for x in lst if x >= need), lst[-1]))
            s["build"] = sum(max(float(L["두께"]), LY.MIN_T) for L in kb["슬래브"]["층구성"])
            x0, y0, x1, y1 = s["grid"]
            s["ext"] = (x0 - e, y0 - e, x1 + e, y1 + e)
            self.log(200, rs["id"], sid, rs["설명"], L=s["L"], 식=rs["식"], 필요=need, 선택=s["t"],
                     위층구성=s["build"])
        for wid, w in self.wall.items():
            wk = kb["외피"]
            if wk["종류"] == "커튼월":
                w["t"] = wk["멀리언"]["깊이"]
            else:
                w["t"] = sum(max(float(L["두께"]), LY.MIN_T) for L in wk["층구성"])
            w["gap"] = wk["슬래브이격"]
            w["top"] = w["z1"] + wk["파라펫"]
            self.log(200, wk["id"], wid, wk["설명"], 두께=w["t"], 슬래브이격=w["gap"], 파라펫=wk["파라펫"])
        # LOD 200 덩어리 (그림용)
        for cid, c in self.col.items():
            h = c["b"] / 2
            self.add(Part("기둥 (치수)", "개략", cid, rc["id"], 200,
                          [box([*(c["xy"] - h), c["z0"]], [*(c["xy"] + h), self.col_top(cid)])]))
        for bid, b in self.beam.items():
            top = b["z"] - self.slab_at(b["z"])["t"]
            p0, p1 = self.beam_span(bid, 0)
            l = np.cross(EZ, b["d"])
            self.add(Part("보 (치수)", "개략", bid, rb["id"], 200,
                          [obox(np.r_[p0[:2], top - b["h"]] - l * b["bw"] / 2, b["d"], l, EZ,
                                np.linalg.norm(p1 - p0), b["bw"], b["h"])]))
        for sid, s in self.slab.items():
            x0, y0, x1, y1 = s["ext"]
            self.add(Part("슬래브 (치수)", "개략", sid, rs["id"], 200,
                          [box([x0, y0, s["z"] - s["t"]], [x1, y1, s["z"] + s["build"]])]))
        for wid, w in self.wall.items():
            fr, U = self.wall_frame(wid)
            self.add(Part("외피 (치수)", "개략", wid, kb["외피"]["id"], 200,
                          [fr.box((0, w["z0"], U, w["top"]), 0, w["t"])]))

    # ---------- 도움 ----------
    def slab_at(self, z):
        return min(self.slab.values(), key=lambda s: abs(s["z"] - z))

    def col_top(self, cid):
        c = self.col[cid]
        top_lv = max([z for z in self.levels if z <= c["z1"] + TOL] or [c["z1"]])
        cap = self.kb["접합"]["기둥-머리"]["판두께"]
        return top_lv - self.slab_at(top_lv)["t"] - cap

    def end_gap(self):
        j = self.kb["접합"]["기둥-보"][self.expr]
        if self.sys == "강구조":
            return j["판두께"] if self.expr == "드러냄" else 15.0
        return j["판두께"] + 6.0

    def beam_span(self, bid, gap=None):
        b = self.beam[bid]
        gap = self.end_gap() if gap is None else gap
        p0, p1 = b["a"].copy(), b["b"].copy()
        for cid, d in b["ends"]:
            c = self.col[cid]
            face = np.r_[c["xy"], 0] + d * (c["b"] / 2 + gap)
            if np.linalg.norm(c["xy"] - b["a"][:2]) < TOL:
                p0 = np.r_[face[:2], b["z"]]
            else:
                p1 = np.r_[face[:2], b["z"]]
        return p0, p1

    def wall_frame(self, wid):
        w = self.wall[wid]
        e = self.edge
        o = np.r_[w["a"], 0] - w["d"] * e + w["n"] * (e + w["gap"])
        U = np.linalg.norm(w["b"] - w["a"]) + 2 * e
        return LY.Frame(o, w["d"], EZ, w["n"]), U

    # ---------- LOD 300: 단면·층구성 ----------
    def lod300(self):
        kb = self.kb
        steel = self.sys == "강구조"
        lift_beam = np.zeros(3) if steel else EZ * 350        # 목구조: 보를 위에서 내려 끼움
        self.lift_slab = 550.0 if steel else 800.0
        for cid, c in self.col.items():
            x, y = c["xy"]
            b = c["b"]
            z0 = c["z0"] + self.base_rise()
            z1 = self.col_top(cid)
            c["zb"], c["zt"] = z0, z1
            if steel:
                t = c["t"]
                sol = [box([x - b / 2, y - b / 2, z0], [x + b / 2, y - b / 2 + t, z1]),
                       box([x - b / 2, y + b / 2 - t, z0], [x + b / 2, y + b / 2, z1]),
                       box([x - b / 2, y - b / 2 + t, z0], [x - b / 2 + t, y + b / 2 - t, z1]),
                       box([x + b / 2 - t, y - b / 2 + t, z0], [x + b / 2, y + b / 2 - t, z1])]
            else:
                sol = [box([x - b / 2, y - b / 2, z0], [x + b / 2, y + b / 2, z1])]
            self.add(Part("기둥", "구조", cid, kb["기둥"]["id"], 300, sol, c["spec"], qty=1))
        for bid, b in self.beam.items():
            top = b["z"] - self.slab_at(b["z"])["t"]
            p0, p1 = self.beam_span(bid)
            d, l = b["d"], np.cross(EZ, b["d"])
            L = np.linalg.norm(p1 - p0)
            o = np.r_[p0[:2], 0]
            if steel:
                h, bw, tw, tf = b["h"], b["bw"], b["tw"], b["tf"]
                sol = [obox(o + EZ * (top - tf) - l * bw / 2, d, l, EZ, L, bw, tf),
                       obox(o + EZ * (top - h) - l * bw / 2, d, l, EZ, L, bw, tf),
                       obox(o + EZ * (top - h + tf) - l * tw / 2, d, l, EZ, L, tw, h - 2 * tf)]
            else:
                sol = [obox(o + EZ * (top - b["h"]) - l * b["bw"] / 2, d, l, EZ, L, b["bw"], b["h"])]
            b["top"], b["p0"], b["p1"] = top, p0, p1
            self.add(Part("보", "구조", bid, kb["보"]["id"], 300, sol, b["spec"], lift_beam,
                          qty=round(L / 1000, 2), unit="m"))
        for sid, s in self.slab.items():
            self.build_slab(sid)
        for wid in self.wall:
            if kb["외피"]["종류"] == "커튼월":
                self.build_curtainwall(wid)
            else:
                self.build_panel_wall(wid)

    def base_rise(self):
        j = self.kb["접합"]["기둥-기초"]
        if self.sys == "강구조":
            return j["그라우트"] + j["판두께"]
        return j["판두께"] + j["띄움"]

    def holes(self, z):
        hs = []
        for c in self.col.values():
            if c["z0"] < z < c["z1"] + TOL:
                h = c["b"] / 2 + 10
                hs.append((c["xy"][0] - h, c["xy"][1] - h, c["xy"][0] + h, c["xy"][1] + h))
        return hs

    def build_slab(self, sid):
        kb, s = self.kb, self.slab[sid]
        rs = kb["슬래브"]["구조"]
        x0, y0, x1, y1 = s["ext"]
        z, t = s["z"], s["t"]
        fr = LY.Frame([0, 0, 0], EX, EY, EZ)
        hs = self.holes(z - 1)
        up = EZ * self.lift_slab
        if rs["종류"] == "데크":
            rib = rs["골높이"]
            top = LY.rect_minus((x0, y0, x1, y1), hs)
            sol = [fr.box(r, z - (t - rib), t - rib) for r in top]
            ribs = []
            along_y = s["span"][1] > 0.5
            a0, a1 = (x0, x1) if along_y else (y0, y1)
            for a in np.arange(a0 + rs["골간격"] / 2, a1, rs["골간격"]):
                r = (a - rs["골폭"] / 2, y0, a + rs["골폭"] / 2, y1) if along_y else \
                    (x0, a - rs["골폭"] / 2, x1, a + rs["골폭"] / 2)
                ribs += [fr.box(q, z - t, rib) for q in LY.rect_minus(r, hs)]
            self.add(Part("콘크리트 토핑", "구조", sid, rs["id"], 300, sol, f"{t - rib:g} mm", up,
                          qty=round((x1 - x0) * (y1 - y0) / 1e6, 2), unit="m²"),
                     Part("데크플레이트 (골)", "판재", sid, rs["id"], 300, ribs, f"골 {rib:g} @{rs['골간격']}",
                          up - EZ * 120, qty=round((x1 - x0) * (y1 - y0) / 1e6, 2), unit="m²"))
            self.log(300, rs["id"], sid, "데크 골 방향 = 스팬 방향", 골높이=rib, 토핑=t - rib)
        else:
            # CLT 패널 나누기: 스팬 방향에 수직으로 폭 ≤ 패널폭
            along_y = s["span"][1] > 0.5
            a0, a1 = (x0, x1) if along_y else (y0, y1)
            n = math.ceil((a1 - a0) / rs["패널폭"])
            cuts = np.linspace(a0, a1, n + 1)
            sp = kb["접합"]["슬래브-슬래브"]
            sw, st = sp["폭"], sp["두께"]
            body, splines, screws = [], [], []
            for k in range(n):
                lo, hi = cuts[k] + (1 if k else 0), cuts[k + 1] - (1 if k < n - 1 else 0)
                # 이음 쪽 가장자리는 스플라인 두께만큼 턱을 판다
                rl = lo + (sw / 2 if k else 0)
                rh = hi - (sw / 2 if k < n - 1 else 0)
                main = (rl, y0, rh, y1) if along_y else (x0, rl, x1, rh)
                body += [fr.box(r, z - t, t) for r in LY.rect_minus(main, hs)]
                for e0, e1 in ((lo, rl), (rh, hi)):
                    if e1 - e0 > 1:
                        r = (e0, y0, e1, y1) if along_y else (x0, e0, x1, e1)
                        body += [fr.box(q, z - t, t - st) for q in LY.rect_minus(r, hs)]
            for c in cuts[1:-1]:
                r = (c - sw / 2 + 1, y0, c + sw / 2 - 1, y1) if along_y else (x0, c - sw / 2 + 1, x1, c + sw / 2 - 1)
                splines += [fr.box(q, z - st, st) for q in LY.rect_minus(r, hs)]
                b0, b1 = (y0, y1) if along_y else (x0, x1)
                for q in np.arange(b0 + 100, b1 - 50, sp["피스간격"]):
                    for side in (-1, 1):
                        a = c + side * sw / 4
                        p = np.array([a, q, z]) if along_y else np.array([q, a, z])
                        screws.append(cyl(p + EZ * 2, p - EZ * 90, 3, n=6))
            self.add(Part("CLT 슬래브", "구조", sid, rs["id"], 300, body, f"CLT {t:g} · 패널 {n}장", up,
                          qty=n, unit="장"))
            self.log(300, rs["id"], sid, f"CLT를 폭 ≤ {rs['패널폭']} 패널 {n}장으로 나눔", 패널수=n)
            if splines:
                self.add(Part(sp["부품"], "판재", sid, sp["id"], 350, splines, f"합판 {sw}×{st}", up + EZ * 160,
                              qty=len(splines), unit="줄"),
                         Part("스플라인 피스", "철물", sid, sp["id"], 350, screws, "Ø6×90", up + EZ * 320,
                              qty=len(screws), unit="개"))
                self.log(350, sp["id"], sid, sp["설명"], 이음수=n - 1, 피스=len(screws))
        # 위 층구성: 지식은 위→아래 순서, 쌓기는 아래→위
        lay = list(reversed(kb["슬래브"]["층구성"]))
        gap = 230.0
        ps, _ = LY.build(lay, fr, (x0, y0, x1, y1), hs, z, sid, kb["슬래브"]["구조"]["id"],
                         lambda i: up + EZ * gap * (i + 1))
        self.add(*ps)
        self.log(300, "층구성", sid, " / ".join(f"{L['이름']} {L['두께']}" for L in kb["슬래브"]["층구성"]),
                 합계=s["build"])

    def build_panel_wall(self, wid):
        kb, w = self.kb, self.wall[wid]
        wk = kb["외피"]
        fr, U = self.wall_frame(wid)
        zs = [w["z0"], *w["levels"][:-1], w["top"]] if w["levels"] and w["levels"][-1] >= w["z1"] - TOL \
            else [w["z0"], *w["levels"], w["top"]]
        j = wk["패널줄눈"]
        out = w["n"]
        for k in range(len(zs) - 1):
            v0 = zs[k] + (j / 2 if k else 0)
            v1 = zs[k + 1] - (j / 2 if k < len(zs) - 2 else 0)
            ps, _ = LY.build(wk["층구성"], fr, (0, v0, U, v1), [], 0, f"{wid}-{k + 1}층", wk["id"],
                             lambda i: out * (500 + 260 * i))
            self.add(*ps)
        self.log(300, wk["id"], wid, f"층마다 패널 {len(zs) - 1}장, 줄눈 {j}", 층구성=" / ".join(
            f"{L['이름']} {L['두께']}" for L in wk["층구성"]))

    def mullion_us(self, U):
        s = self.kb["외피"]["멀리언"]["간격"]
        n = max(1, math.ceil(U / s))
        return list(np.linspace(0, U, n + 1))

    def build_curtainwall(self, wid):
        kb, w = self.kb, self.wall[wid]
        wk = kb["외피"]
        fr, U = self.wall_frame(wid)
        mw, md = wk["멀리언"]["폭"], wk["멀리언"]["깊이"]
        tw, td = wk["트랜섬"]["폭"], wk["트랜섬"]["깊이"]
        gt = wk["유리"]["두께"]
        out = w["n"]
        us = self.mullion_us(U)
        uc = [min(max(u, mw / 2), U - mw / 2) for u in us]
        z0, z1 = w["z0"], w["top"]
        mull = [fr.box((u - mw / 2, z0, u + mw / 2, z1), 0, md) for u in uc]
        lv = [z0 + tw / 2, *[z + 300 for z in w["levels"] if z < w["z1"] - TOL]]
        mids = []
        bounds = [z0, *[z for z in w["levels"]], z1]
        for a, b in zip(bounds[:-1], bounds[1:]):
            mids.append((a + b) / 2 + 300)
        hz = sorted(set([*lv, *mids, z1 - tw / 2]))
        tran, glass = [], []
        for a, b in zip(uc[:-1], uc[1:]):
            for z in hz:
                tran.append(fr.box((a + mw / 2, z - tw / 2, b - mw / 2, z + tw / 2), (md - td) / 2, td))
            for za, zb in zip(hz[:-1], hz[1:]):
                glass.append(fr.box((a + mw / 2 + 2, za + tw / 2 + 2, b - mw / 2 - 2, zb - tw / 2 - 2), md - 50, gt))
        self.add(Part("멀리언", "구조", wid, wk["id"], 300, mull, f"□ {mw}×{md}", out * 700, qty=len(mull)),
                 Part("트랜섬", "구조", wid, wk["id"], 300, tran, f"□ {tw}×{td}", out * 700, qty=len(tran)),
                 Part("복층 유리", "유리", wid, wk["id"], 300, glass, f"{gt} mm", out * 1050, qty=len(glass), unit="장"))
        sc = wk["스크린"]
        c0 = md + sc["이격"]
        rods = []
        f = sc["틀"]
        for u in np.arange(f, U - f, sc["세로간격"]):
            rods.append(fr.box((u, z0 + f, u + sc["봉"], z1 - f), c0 + f / 2, sc["봉"]))
        for z in np.arange(z0 + f, z1 - f, sc["가로간격"]):
            rods.append(fr.box((f, z, U - f, z + sc["봉"]), c0 + f / 2 - sc["봉"], sc["봉"]))
        frame = [fr.box((0, z0, f, z1), c0, f), fr.box((U - f, z0, U, z1), c0, f),
                 fr.box((f, z0, U - f, z0 + f), c0, f), fr.box((f, z1 - f, U - f, z1), c0, f)]
        for z in w["levels"]:
            if z < w["z1"] - TOL:
                frame.append(fr.box((f, z + 300 - f / 2, U - f, z + 300 + f / 2), c0, f))
        self.add(Part("메시 스크린", "스크린", wid, wk["id"], 300, rods + frame,
                      f"봉 Ø{sc['봉']} {sc['세로간격']}×{sc['가로간격']}", out * 1700,
                      qty=round(U * (z1 - z0) / 1e6, 2), unit="m²"))
        w["us"], w["fr"], w["U"] = uc, fr, U
        self.log(300, wk["id"], wid, f"멀리언 {len(uc)}개 @{wk['멀리언']['간격']}, 트랜섬 높이 {len(hz)}줄, 스크린 이격 {sc['이격']}",
                 유리=len(glass))

    # ---------- LOD 350: 접합부 ----------
    def lod350(self):
        j = self.kb["접합"]
        for bid, b in self.beam.items():
            for cid, d in b["ends"]:
                self.joint_col_beam(cid, bid, d)
        for cid in self.col:
            self.joint_base(cid)
            self.joint_cap(cid)
        for bid, b in self.beam.items():
            self.joint_beam_slab(bid)
        for wid in self.wall:
            self.joint_slab_wall(wid)
        self.log(350, "표현", "전체", f"표현 목표 = {self.expr} → 기둥-보 접합에 '{j['기둥-보'][self.expr]['부품']}'")

    def _bolt(self, p, axis, d, length, nut=True):
        """머리(육각) + 몸통 + 너트. p = 머리 아래면 중심, axis = 박는 방향."""
        a = _unit(axis)
        hd = 0.65 * d
        s = [hexagon(p - a * hd, p, 1.6 * d), cyl(p, p + a * length, d / 2, n=8)]
        if nut:
            s.append(hexagon(p + a * (length - 0.9 * d), p + a * (length - 0.1 * d), 1.6 * d))
        return s

    def joint_col_beam(self, cid, bid, d):
        c, b = self.col[cid], self.beam[bid]
        J = self.kb["접합"]["기둥-보"][self.expr]
        l = np.cross(EZ, d)
        face = np.r_[c["xy"], 0] + d * c["b"] / 2           # 기둥 면 (z 는 따로)
        top, h, bw = b["top"], b["h"], b["bw"]
        tp = J["판두께"]
        tag = f"{cid}–{bid}"
        if self.sys == "강구조" and self.expr == "드러냄":
            ext = J["내밀기"]
            pw, ph = bw + 40, h + ext
            plate = obox(face + EZ * (top - ph) - l * pw / 2, d, l, EZ, tp, pw, ph)
            g = max(60.0, bw - 50)
            zs = np.arange(top - J["가장자리"], top - ph + J["가장자리"] - 1, -J["볼트간격"])
            bolts = []
            for z in zs:
                for s in (-1, 1):
                    p = face + d * tp + l * s * g / 2 + EZ * z
                    bolts += self._bolt(p, -d, J["볼트"], tp + c["t"] + 25)
            self.add(Part(J["부품"], "철물", tag, J["id"], 350, [plate], f"PL-{tp}×{pw:.0f}×{ph:.0f}", d * 40),
                     Part("원웨이 볼트", "철물", tag, J["id"], 350, bolts, f"M{J['볼트']}", d * 260,
                          qty=2 * len(zs)))
            self.log(350, J["id"], tag, J["설명"], 볼트=2 * len(zs), 판=f"{tp}×{pw:.0f}×{ph:.0f}")
        elif self.sys == "강구조":
            ph = h - 2 * b["tf"] - 30
            pl = 2 * J["가장자리"] + 15
            o = face + EZ * (top - b["tf"] - 15 - ph) + l * b["tw"] / 2
            plate = obox(o, d, l, EZ, pl, tp, ph)
            zs = np.arange(top - b["tf"] - 15 - J["가장자리"], top - b["tf"] - 15 - ph + J["가장자리"] - 1, -J["볼트간격"])
            bolts = []
            for z in zs:
                p = face + d * (15 + J["가장자리"]) - l * (b["tw"] / 2) + EZ * z
                bolts += self._bolt(p, l, J["볼트"], b["tw"] + tp + 25)
            self.add(Part(J["부품"], "철물", tag, J["id"], 350, [plate], f"PL-{tp}×{pl:.0f}×{ph:.0f}"),
                     Part("고장력 볼트", "철물", tag, J["id"], 350, bolts, f"M{J['볼트']}", -l * 260, qty=len(zs)))
            self.log(350, J["id"], tag, J["설명"], 볼트=len(zs))
        elif self.expr == "드러냄":
            back_h = h * 0.85
            bp = obox(face + EZ * (top - h - tp) - l * (bw / 2 + tp + 40), d, l, EZ, tp, bw + 2 * tp + 80, back_h + tp)
            seat = obox(face + d * tp + EZ * (top - h - tp) - l * (bw / 2 + tp), d, l, EZ, J["덧판길이"], bw + 2 * tp, tp)
            sides = [obox(face + d * tp + EZ * (top - h) + l * s0, d, l, EZ, J["덧판길이"], tp, back_h)
                     for s0 in (-(bw / 2 + tp), bw / 2)]
            screws = []
            for zz in (top - h + 40, top - h + back_h - 40):
                for s in (-1, 1):
                    p = face + d * tp + l * s * (bw / 2 + tp + 22) + EZ * zz
                    screws += self._bolt(p, -d, 10, 100, nut=False)
            bolts = []
            nrow = max(2, int((back_h - 2 * J["가장자리"]) // J["볼트간격"]) + 1)
            for i in range(nrow):
                z = top - h + J["가장자리"] + i * (back_h - 2 * J["가장자리"]) / max(1, nrow - 1)
                for xx in (tp + 70, tp + J["덧판길이"] - 60):
                    p = face + d * xx - l * (bw / 2 + tp) + EZ * z
                    bolts += self._bolt(p, l, J["볼트"], bw + 2 * tp + 20)
            lift = EZ * 350
            self.add(Part(J["부품"] + " 등판", "철물", tag, J["id"], 350, [bp, seat], f"PL-{tp}", np.zeros(3)),
                     Part(J["부품"] + " 덧판", "철물", tag, J["id"], 350, sides, f"PL-{tp}×{J['덧판길이']}", lift),
                     Part("래그 스크루", "철물", tag, J["id"], 350, screws, "Ø10×100", d * 160,
                          qty=4),
                     Part("관통 볼트", "철물", tag, J["id"], 350, bolts, f"M{J['볼트']}", lift - l * 420, qty=2 * nrow))
            self.log(350, J["id"], tag, J["설명"], 관통볼트=2 * nrow)
        else:
            ph = h * 0.75
            bp = obox(face + EZ * (top - h + 30) - l * 60, d, l, EZ, tp, 120, ph + 20)
            knife = obox(face + d * tp + EZ * (top - h + 40) - l * tp / 2, d, l, EZ, J["판길이"], tp, ph)
            screws = []
            for zz in (top - h + 60, top - h + ph + 10):
                p = face + d * tp + EZ * zz
                screws += self._bolt(p, -d, 10, 100, nut=False)
            pins = []
            nrow = max(2, int((ph - 2 * J["가장자리"]) // J["핀간격"]) + 1)
            for i in range(nrow):
                z = top - h + 40 + J["가장자리"] + i * (ph - 2 * J["가장자리"]) / max(1, nrow - 1)
                for xx in (tp + 60, tp + J["판길이"] - 50):
                    p = face + d * xx - l * bw / 2 + EZ * z
                    pins.append(cyl(p, p + l * bw, J["핀"] / 2, n=10))
            self.add(Part(J["부품"], "철물", tag, J["id"], 350, [bp, knife], f"PL-{tp}×{J['판길이']}"),
                     Part("나사 (등판)", "철물", tag, J["id"], 350, screws, "Ø10×100", d * 160, qty=2),
                     Part("드리프트 핀", "철물", tag, J["id"], 350, pins, f"Ø{J['핀']}", EZ * 350 - l * 380,
                          qty=len(pins)))
            self.log(350, J["id"], tag, J["설명"], 핀=len(pins))

    def joint_base(self, cid):
        c = self.col[cid]
        J = self.kb["접합"]["기둥-기초"]
        x, y = c["xy"]
        z0 = c["z0"]
        fx, fy, fz = J["기초"]
        foot = box([x - fx / 2, y - fy / 2, z0 - fz], [x + fx / 2, y + fy / 2, z0])
        self.add(Part("독립기초", "기초", cid, J["id"], 300, [foot], f"{fx}×{fy}×{fz}", -EZ * 700))
        tp = J["판두께"]
        if self.sys == "강구조":
            g = J["그라우트"]
            s = c["b"] / 2 + J["내밀기"]
            plate = box([x - s, y - s, z0 + g], [x + s, y + s, z0 + g + tp])
            grout = box([x - s + 10, y - s + 10, z0], [x + s - 10, y + s - 10, z0 + g])
            anc = []
            a = c["b"] / 2 + J["내밀기"] / 2
            for sx in (-1, 1):
                for sy in (-1, 1):
                    p = np.array([x + sx * a, y + sy * a, z0 + g + tp + 0.9 * J["앵커"]])
                    anc.append(cyl(p + EZ * 20, p - EZ * (J["앵커길이"] + g + tp), J["앵커"] / 2, n=8))
                    anc.append(hexagon(p - EZ * 0.9 * J["앵커"], p, 1.6 * J["앵커"]))
            self.add(Part(J["부품"], "철물", cid, J["id"], 350, [plate], f"PL-{tp}×{2 * s:.0f}×{2 * s:.0f}"),
                     Part("무수축 그라우트", "채움", cid, J["id"], 350, [grout], f"{g} mm", -EZ * 160),
                     Part("앵커볼트", "철물", cid, J["id"], 350, anc, f"M{J['앵커']}×{J['앵커길이']}", -EZ * 380,
                          qty=4))
        else:
            s = c["b"] / 2 + 50
            plate = box([x - s, y - s, z0], [x + s, y + s, z0 + tp])
            knife = box([x - c["b"] / 2 + 30, y - 5, z0 + tp], [x + c["b"] / 2 - 30, y + 5, z0 + tp + J["날높이"]])
            anc = []
            for sx in (-1, 1):
                for sy in (-1, 1):
                    p = np.array([x + sx * (s - 25), y + sy * (s - 25), z0 + tp + 12])
                    anc.append(cyl(p + EZ * 10, p - EZ * J["앵커길이"], J["앵커"] / 2, n=8))
                    anc.append(hexagon(p - EZ * 12, p, 1.6 * J["앵커"]))
            pins = []
            for zz in (z0 + tp + J["날높이"] * 0.45, z0 + tp + J["날높이"] * 0.8):
                for xx in (-c["b"] / 4, c["b"] / 4):
                    p = np.array([x + xx, y - c["b"] / 2, zz])
                    pins.append(cyl(p, p + EY * c["b"], J["핀"] / 2, n=10))
            self.add(Part(J["부품"], "철물", cid, J["id"], 350, [plate, knife], f"PL-{tp} + 날 {J['날높이']}", -EZ * 300),
                     Part("앵커볼트", "철물", cid, J["id"], 350, anc, f"M{J['앵커']}", -EZ * 520, qty=4),
                     Part("드리프트 핀", "철물", cid, J["id"], 350, pins, f"Ø{J['핀']}", -EY * 400, qty=len(pins)))
        self.log(350, J["id"], cid, J.get("설명", J["부품"]))

    def joint_cap(self, cid):
        c = self.col[cid]
        J = self.kb["접합"]["기둥-머리"]
        x, y = c["xy"]
        s = c["b"] / 2 + (15 if self.sys == "강구조" else 0)
        self.add(Part(J["부품"], "철물", cid, J["id"], 350,
                      [box([x - s, y - s, c["zt"]], [x + s, y + s, c["zt"] + J["판두께"]])], f"PL-{J['판두께']}",
                      EZ * 200))

    def joint_beam_slab(self, bid):
        b = self.beam[bid]
        J = self.kb["접합"]["보-슬래브"]
        p0, p1 = b["p0"], b["p1"]
        L = np.linalg.norm(p1[:2] - p0[:2])
        d = b["d"]
        sol = []
        n = 0
        if self.sys == "강구조":
            for s in np.arange(J["간격"] / 2, L, J["간격"]):
                p = np.r_[p0[:2], b["top"]] + d * s
                sol += [cyl(p, p + EZ * (J["높이"] - 10), J["지름"] / 2, n=8),
                        cyl(p + EZ * (J["높이"] - 10), p + EZ * J["높이"], J["지름"] * 0.8, n=10)]
                n += 1
            ex = np.zeros(3)
        else:
            a = math.radians(J["각도"])
            for k, s in enumerate(np.arange(J["간격"] / 2, L, J["간격"])):
                sgn = 1 if k % 2 == 0 else -1
                ax = _unit(-EZ * math.cos(a) + d * sgn * math.sin(a))
                p = np.r_[p0[:2], b["z"]] + d * s - ax * 5
                sol += [cyl(p, p + ax * J["길이"], J["지름"] / 2, n=6), cyl(p - ax * 4, p, J["지름"], n=8)]
                n += 1
            ex = EZ * (self.lift_slab + 380)
        self.add(Part(J["부품"], "철물", bid, J["id"], 350, sol,
                      f"Ø{J['지름']}" + (f"×{J['길이']}" if "길이" in J else f"×{J['높이']}"), ex, qty=n))
        self.log(350, J["id"], bid, J["설명"], 개수=n, 간격=J["간격"])

    def joint_slab_wall(self, wid):
        w = self.wall[wid]
        J = self.kb["접합"]["슬래브-외피"]
        fr, U = self.wall_frame(wid)
        out = w["n"]
        if self.sys == "강구조":
            wk = self.kb["외피"]
            md, mw = wk["멀리언"]["깊이"], wk["멀리언"]["폭"]
            tp = J["판두께"]
            plates, bolts, arms = [], [], []
            JS = self.kb["접합"]["외피-스크린"]
            sc = wk["스크린"]
            for z in w["levels"]:
                if z > w["z1"] + TOL:
                    continue
                for u in w["us"]:
                    if True:
                        plates.append(fr.box((u - 75, z, u + 75, z + tp), -(w["gap"] + 160), w["gap"] + 160))
                        fin = obox(fr.p(u + mw / 2, z - 80, 0), fr.w, fr.v, fr.u, 120, 200, tp)
                        plates.append(fin)
                        for uu in (u - 45, u + 45):
                            p = fr.p(uu, z + tp, -(w["gap"] + 90))
                            bolts += self._bolt(p + EZ * 0, -EZ, J["볼트"], tp + 80, nut=False)
                        p = fr.p(u + mw / 2 + tp, z + 40, 60)
                        bolts += self._bolt(p, -fr.u, J["볼트"], tp + mw + 20)
                    zz = z + 300
                    arms.append(fr.box((u - JS["단면"] / 2, zz - JS["단면"] / 2, u + JS["단면"] / 2, zz + JS["단면"] / 2),
                                       md, sc["이격"]))
            self.add(Part(J["부품"], "철물", wid, J["id"], 350, plates, f"PL-{tp}", out * 330 + EZ * self.lift_slab * 0),
                     Part("앵커 볼트 (외피)", "철물", wid, J["id"], 350, bolts, f"M{J['볼트']}", out * 330 + EZ * 260,
                          qty=len(bolts) // 2),
                     Part(JS["부품"], "철물", wid, JS["id"], 350, arms, f"□ {JS['단면']}", out * 1300, qty=len(arms)))
            self.log(350, J["id"], wid, J["설명"], 브래킷=len(plates) // 2)
            self.log(350, JS["id"], wid, JS["설명"], 팔=len(arms))
        else:
            t, leg, ln = J["판두께"], J["다리"], J["길이"]
            ang, scr = [], []
            for z in w["levels"]:
                if z > w["z1"] - TOL:
                    continue
                for u in np.arange(J["간격"] / 2, U, J["간격"]):
                    ang.append(fr.box((u - ln / 2, z, u + ln / 2, z + t), -leg, leg))
                    ang.append(fr.box((u - ln / 2, z, u + ln / 2, z + leg), -t, t))
                    for uu in (u - 22, u + 22):
                        p = fr.p(uu, z + t, -leg / 2)
                        scr.append(cyl(p + EZ * 3, p - EZ * 70, J["피스"] / 2, n=6))
                        p = fr.p(uu, z + leg * 0.6, -t)
                        scr.append(cyl(p - fr.w * 3, p + fr.w * 80, J["피스"] / 2, n=6))
            up = EZ * (self.lift_slab + 120)
            self.add(Part(J["부품"], "철물", wid, J["id"], 350, ang, f"L-{leg}×{leg}×{t}×{ln}", up, qty=len(ang) // 2),
                     Part("앵글 피스", "철물", wid, J["id"], 350, scr, f"Ø{J['피스']}", up + EZ * 200, qty=len(scr)))
            self.log(350, J["id"], wid, J["설명"], 앵글=len(ang) // 2)


def detail(coarse, kb, expr="드러냄"):
    return Detailer(coarse, kb, expr).run()
