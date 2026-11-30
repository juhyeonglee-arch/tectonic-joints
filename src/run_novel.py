"""새 결구 후보: 직접 설계 3개 + 생성기(걸쇠 꼴 문법) 1개 → 그림 · 비교 · 3dm · 레이저 판.

python src/run_novel.py 출력폴더
  NOVEL_CACHE=examples/새결구_후보목록.json 이면 생성기 탐색(약 30초)을 건너뛰고 저장된 치수를 쓴다.
  NOVEL_LASER=0 이면 레이저 판 출력을 건너뛴다.
"""
import csv
import json
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from shapely.geometry import box as sbox  # noqa: E402
import rhino3dm as r3  # noqa: E402

from joinery import novel as NV, node3 as N3, pathlock as PL, laser as LZ, geom, render  # noqa: E402,F401
from joinery.raster import render as raster  # noqa: E402
from joinery.export3dm import _layer  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "novel_out"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLORS = {1: np.array([0.86, 0.86, 0.86]), 2: np.array([0.30, 0.52, 0.90]),
          3: np.array([0.15, 0.27, 0.52]), 4: np.array([0.17, 0.17, 0.17]), 5: np.array([0.17, 0.17, 0.17]),
          6: np.array([0.15, 0.27, 0.52])}
HEX = {1: "#dbdbdb", 2: "#4d85e6", 3: "#264685", 4: "#2b2b2b", 5: "#2b2b2b", 6: "#264685"}
RGBA = {1: (200, 200, 200, 255), 2: (77, 133, 230, 255), 3: (38, 70, 133, 255), 4: (43, 43, 43, 255), 5: (43, 43, 43, 255),
        6: (38, 70, 133, 255)}
BLUE, INK, GREY = "#1f4fb4", "#111111", "#555555"
SAY_IN = {"위로": "올려", "아래로": "내려", "+x": "+x로 밀어", "−x": "−x로 밀어", "+y": "+y로 밀어", "−y": "−y로 밀어"}
INV = {"위로": "아래로", "아래로": "위로", "+x": "−x", "−x": "+x", "+y": "−y", "−y": "+y"}


# ------------------------------------------------------------------ 후보 모으기
def candidates():
    cache = os.environ.get("NOVEL_CACHE")
    if cache and os.path.exists(cache):
        saved = json.load(open(cache, encoding="utf-8"))
        gen_q = saved["생성기"]["치수"]
        gen_info = saved["생성기"]
    else:
        res = NV.search_hooks(log=lambda g, f: print("걸쇠 탐색", g, round(f, 1), flush=True) if g % 5 == 0 else None)
        picks = NV.pick_hooks(res, 2)
        best = picks[0]
        gen_q = best[0]
        gen_info = {"탐색한 꼴 수": len(res), "치수": gen_q,
                    "다른 열쇠 꼴 최고": [{"치수": q, "점수": r["score"]} for q, r in picks[1:]]}
    rows = [
        ("A", "연쇄 걸쇠 모서리", "직접 설계", NV.chained_hook()),
        ("B", "열쇠 없는 걸쇠 모서리", "생성기 (걸쇠 꼴 문법 탐색)", NV.hook_family(gen_q, name="열쇠 없는 걸쇠 모서리")),
        ("C", "갈래 기둥 안장 + 빗장", "직접 설계", NV.fork_saddle()),
        ("D", "허리 고리 + 왕관 열쇠", "직접 설계", NV.waist_collar()),
    ]
    if gen_q.get("key") == "none":
        rows[1][3]["idea"] = ("생성기가 찾은 꼴: 열쇠 부재 없이 두 장선 모두 ㄱ자 경로로 건다. 위 장선의 들림 틈 위를 다리 "
                              "뚜껑이 덮어, 위 장선은 '들고 → 빼는' 두 동작으로만 빠진다. 겉에는 맞댐 선 말고 아무것도 안 보인다.")
        rows[1][3]["axes"] = ["1 드러냄↔숨김: 완전 숨김 (보이는 경계가 맞댐과 같음)", "6 다부재 노드: 아래 장선을 위 장선이 잠금",
                              "3 잠금 장치 없음: 열쇠 대신 '경로'가 잠근다"]
    return rows, gen_info


def baselines():
    """비교 기준: 지금 저장소의 세 부재 모서리 후보 (드러냄 1, 숨김 1)."""
    cand = json.load(open(os.path.join(ROOT, "examples", "node3_후보목록.json"), encoding="utf-8"))
    sp = N3.Spec3(leg=120, aw=60, ah=120, ext=150, below=120)
    out = []
    for tgt, ko in (("reveal", "드러냄"), ("hide", "숨김")):
        node = N3.build(sp, cand[tgt][0]["유전자"])
        node.update({"parts": [1, 2, 3], "pull_axes": {2: "+x", 3: "+y"}, "target": tgt, "name": f"기존 {ko} 후보 1"})
        out.append((f"기존 {ko} 후보 1", node))
    return out


# ------------------------------------------------------------------ 그림 도구
def quads(node, present, offs=None, cut=False):
    out = []
    for p in present:
        sl = []
        for z0, z1, d in node["slabs"]:
            g = d.get(p)
            if g is None or g.is_empty:
                continue
            if cut:                               # 노드를 반 잘라 속을 보인다 (y < L/2 쪽 제거)
                L = node["spec"].leg
                g = g.intersection(sbox(-1e4, L / 2, 1e4, 1e4))
                if g.is_empty:
                    continue
            sl.append((z0, z1, g, g))
        out += geom.slab_quads(sl, p, COLORS[p], (offs or {}).get(p, (0, 0, 0)))
    return out


def img(node, present, offs=None, az=-135, el=30, size=620, cut=False):
    q = quads(node, present, offs, cut)
    return raster(q, azim=az, elev=el, size=size)


def frames(node, res):
    """조립 순서 그림 장면: [(제목, 있는 부재, {부재: 띄움})]."""
    c = res["cell"]
    gap = node["spec"].ah * 1.1
    out = []
    have = []
    for i, (p, pth) in enumerate(reversed(res["order"]), 1):
        if not pth:
            have.append(p)
            out.append((f"{i}. {NV.NAMES[p]} 세우기", list(have), {}))
            continue
        # 분해 길의 각 꺾임 점 (먼 곳 → 가까운 곳)
        pts = []
        v = np.zeros(3)
        for j, (d, n) in enumerate(pth):
            u = np.array(PL.DIRV[d], float)
            v = v + u * (gap if j == len(pth) - 1 else n * c)
            pts.append(v.copy())
        pts = pts[::-1]
        segs = list(reversed(pth))
        for j, pt in enumerate(pts):
            d, n = segs[j]
            move = SAY_IN[INV[d]]
            if j < len(pts) - 1:
                t = f"{i}-{j + 1}. {NV.NAMES[p]}: {move} 넣고"
            else:
                t = f"{i}-{j + 1}. {NV.NAMES[p]}: {move}" + (f" {n * c:.0f}mm" if n and len(pts) > 1 else "") + " 끼움"
            if len(pts) == 1:
                t = f"{i}. {NV.NAMES[p]}: {move} 끼움"
            out.append((t, have + [p], {p: tuple(pt)}))
        have.append(p)
    out.append(("다 끼움", list(have), {}))
    return out


def lock_lines(node, r):
    a = r["assembly"]
    c = a["cell"]
    lines = []
    for p in node["parts"]:
        if p == 1:
            continue
        st = r["straight"][p]
        fp = a["full_path"][p]
        pull = node["pull_axes"].get(p)
        s = f"{NV.NAMES[p]}: 곧게 " + (", ".join(st) if st else "못 뺌")
        s += " · 꺾어서 " + ("못 뺌" if fp is None else PL.path_text(fp, c))
        if pull:
            s += " · 축 당김(" + pull + ") " + ("걸림" if pull not in st else "빠짐")
        lines.append(s)
    lines.append("열쇠 부재: " + (", ".join(NV.NAMES[k] for k in a["keys"]) or "없음"))
    if not r["old_assembly_ok"] and a["ok"]:
        lines.append("곧게만 빼는 기존 검사로는 '조립 불가' → 꺾어 끼우는 경로 검사로 처음 조립됨")
    return lines


def strength_lines(r):
    bx, by = r["beam_x"], r["beam_y"]
    return [
        f"다리 노드 단면: 면적 {r['leg_area'] * 100:.0f}% · 휨 단면계수 {r['leg_bend'] * 100:.0f}% 남음",
        f"장선 뿌리 휨 단면계수(몸통 대비): X {bx['bend_root'] * 100:.0f}% · Y {by['bend_root'] * 100:.0f}%",
        f"장선 뿌리 전단 면적: X {bx['root_cm2']:.0f} · Y {by['root_cm2']:.0f} cm² → 여유 {r['root_ratio']:.2f}",
        f"받침 면적: X {bx['bearing_cm2']:.0f} · Y {by['bearing_cm2']:.0f} cm² → 여유 {r['bearing_ratio']:.2f}",
        f"얇은 살 {r['thin'] * 100:.0f}% · 결 방향 짧은 살 {r['short_grain'] * 100:.0f}% (접합부 20mm 안)",
        "(여유 = 가정 하중 5kN 에 대한 대리 판정. 1 이상이면 견딤. 해석 아님)",
    ]


def sheet(tag, title, origin, node, r, expo, path):
    fr = frames(node, r["assembly"])
    ncol = max(5, min(6, len(fr)))
    nrow_f = (len(fr) + ncol - 1) // ncol
    fig = plt.figure(figsize=(22, 6.5 + 3.6 * nrow_f + 3.4), dpi=100, facecolor="white")
    gs = fig.add_gridspec(2 + nrow_f, ncol, height_ratios=[1.5] + [1] * nrow_f + [0.95], hspace=0.12, wspace=0.04,
                          top=0.88, bottom=0.04)
    fig.text(0.03, 0.99, f"{tag}. {title}", fontsize=24, color=INK, va="top")
    fig.text(0.03, 0.952, f"{origin} · {node['spec'].label()} · 판 3mm MDF 적층 가정", fontsize=12, color=BLUE, va="top")
    fig.text(0.03, 0.927, "\n".join(textwrap.wrap(node["idea"], 120)), fontsize=12, color=INK, va="top", linespacing=1.5)
    allp = node["parts"]
    views = [("다 끼운 모습 (바깥 모서리 쪽)", dict(az=-135, el=30)),
             ("안쪽에서 (장선 쪽)", dict(az=45, el=28)),
             ("윗면", dict(az=-90, el=89)),
             ("반 잘라 본 속 (y = 60mm 단면)", dict(az=-72, el=16, cut=True))]
    span = ncol / len(views)
    for i, (t, kw) in enumerate(views):
        a = fig.add_subplot(gs[0, int(round(i * span)):int(round((i + 1) * span))])
        a.imshow(img(node, allp, size=700, **kw)); a.set_axis_off()
        a.set_title(t, fontsize=13, color=INK)
    for k, (t, have, offs) in enumerate(fr):
        a = fig.add_subplot(gs[1 + k // ncol, k % ncol])
        a.imshow(img(node, have, offs, az=-50, el=28, size=520)); a.set_axis_off()
        key = any(p in r["assembly"]["keys"] for p in offs)
        a.set_title(("조립 " if k == 0 else "") + t, fontsize=11, color=BLUE if key else INK, loc="left")
    a = fig.add_subplot(gs[-1, :]); a.set_axis_off()
    cols = [("잠김 — 점수 %.0f / 60" % r["score_lock"], lock_lines(node, r)),
            ("강도 — 점수 %.0f / 40" % r["score_strength"], strength_lines(r)),
            ("드러냄 — 보이는 경계 %.1f (맞댐만 ≈ 10)" % expo[0], node["axes"])]
    for i, (h, ls) in enumerate(cols):
        a.text(i / 3, 1.0, h, fontsize=14, color=BLUE, va="top", transform=a.transAxes)
        body = "\n".join(sum((textwrap.wrap(x, 46) for x in ls), []))
        a.text(i / 3, 0.86, body, fontsize=11.5, color=INK, va="top", linespacing=1.55, transform=a.transAxes)
    fig.text(0.03, 0.008, "회색 = 다리  파랑 = 장선 X  남색 = 장선 Y  검정 = 열쇠·빗장 (다른 재료 권장).  "
             "잠김은 부재를 격자 칸 단위로 6방향 여러 번 옮겨(회전 없음) 빼낼 수 있는지로 따짐.", fontsize=11, color=GREY)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def compare(rows, path):
    """잠김·강도를 나란히 (새 후보 + 기존 후보)."""
    names = [t for t, _, _ in rows]
    lock = [r["score_lock"] for _, _, r in rows]
    st = [r["score_strength"] for _, _, r in rows]
    fig = plt.figure(figsize=(17, 4.2 + 0.55 * len(rows)), dpi=110, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], hspace=0.35, wspace=0.45)
    y = np.arange(len(rows))[::-1]
    for i, (vals, mx, h) in enumerate(((lock, 60, "잠김 (경로 허용) / 60"), (st, 40, "강도 대리 / 40"))):
        a = fig.add_subplot(gs[0, i])
        cols = [BLUE if not n.startswith("기존") else "#9a9a9a" for n in names]
        a.barh(y, vals, color=cols, height=0.62)
        a.set_yticks(y, names, fontsize=11)
        a.set_xlim(min(0, min(vals)) - 2, mx * 1.1)
        for yy, v in zip(y, vals):
            a.text(v + 0.6, yy, f"{v:.0f}", va="center", fontsize=10, color=INK)
        a.set_title(h, fontsize=13, color=INK, loc="left")
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
    a = fig.add_subplot(gs[1, :]); a.set_axis_off()
    head = ["후보", "조립", "열쇠", "꺾어 끼움", "다리 면적", "다리 휨W", "장선 뿌리 휨W", "뿌리 전단 여유", "받침 여유", "보이는 경계"]
    tab = []
    for t, node, r in rows:
        a_ = r["assembly"]
        turns = sum(1 for _, pth in a_["order"] if pth and len(pth) > 1)
        tab.append([t, "됨" if a_["ok"] else "안 됨", ", ".join(NV.NAMES[k] for k in a_["keys"]) or "없음",
                    f"{turns}개 부재", f"{r['leg_area'] * 100:.0f}%", f"{r['leg_bend'] * 100:.0f}%",
                    f"{min(r['beam_x']['bend_root'], r['beam_y']['bend_root']) * 100:.0f}%",
                    f"{r['root_ratio']:.2f}", f"{r['bearing_ratio']:.2f}", f"{r['exposure']:.1f}"])
    tb = a.table(cellText=tab, colLabels=head, loc="upper left", cellLoc="center", colLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(10.5); tb.scale(1, 1.6)
    tb.auto_set_column_width([0])
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if i == 0:
            cell.set_text_props(color="white"); cell.set_facecolor("#111111")
    fig.suptitle("새 결구 후보 비교 — 잠김과 강도를 따로 (파랑 = 새 후보, 회색 = 지금 저장소의 세 부재 모서리 후보)",
                 fontsize=15, color=INK, x=0.02, ha="left")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 3dm
def export3dm(rows, path):
    model = r3.File3dm()
    model.Settings.ModelUnitSystem = r3.UnitSystem.Millimeters
    root = _layer(model, "새결구", (40, 40, 40, 255))
    x = 0.0
    for tag, title, node, r in rows:
        jl = _layer(model, f"{tag} {title}", (40, 40, 40, 255), root)
        offs_ex = {}
        gap = node["spec"].ah * 1.1
        for p, pth in r["assembly"]["order"]:
            if pth:
                offs_ex[p] = NV.path_offset(pth, r["assembly"]["cell"], gap)
        for mode, dy in (("조립", 0.0), ("분해", node["size"][1] + 350)):
            ml = _layer(model, mode, (40, 40, 40, 255), jl)
            for p in node["parts"]:
                ly = _layer(model, NV.NAMES[p], RGBA[p], ml)
                off = offs_ex.get(p, np.zeros(3)) if mode == "분해" else np.zeros(3)
                for z0, z1, d in node["slabs"]:
                    for poly in geom._polys(d.get(p, sbox(0, 0, 0, 0))):
                        crv = r3.PolylineCurve([r3.Point3d(px + x + off[0], py + dy + off[1], z0 + off[2])
                                                for px, py in poly.exterior.coords])
                        ex = r3.Extrusion.Create(crv, -(z1 - z0), True)
                        if ex is None:
                            continue
                        at = r3.ObjectAttributes(); at.LayerIndex = ly.Index; at.Name = f"{tag}_{NV.CODE[p]}_z{z0:.0f}"
                        model.Objects.AddExtrusion(ex, at)
                        for hole in poly.interiors:          # 구멍은 따로 선으로 (고리 확인용)
                            hc = r3.PolylineCurve([r3.Point3d(px + x + off[0], py + dy + off[1], z0 + off[2])
                                                   for px, py in hole.coords])
                            model.Objects.AddCurve(hc, at)
        at = r3.ObjectAttributes(); at.LayerIndex = jl.Index
        model.Objects.AddTextDot(f"{tag}. {title}", r3.Point3d(x + 100, -80, 0), at)
        x += node["size"][0] + 300
    model.Write(path, 7)


# ------------------------------------------------------------------ 레이저
def bed_preview(beds, title, path, P):
    W, H = P.bed
    n = len(beds)
    cols = 3
    rows = (n + cols - 1) // cols
    fig = plt.figure(figsize=(cols * 6.2, rows * 4.6 + 0.8), dpi=80, facecolor="white")
    for i, bed in enumerate(beds):
        a = fig.add_subplot(rows, cols, i + 1)
        a.add_patch(Rectangle((0, 0), W, H, fc="#f4f4f4", ec="#999", lw=0.8))
        for q in bed:
            for poly in geom._polys(q["cut"]):
                v = [np.asarray(poly.exterior.coords)] + [np.asarray(t.coords) for t in poly.interiors]
                cd = sum(([Path.MOVETO] + [Path.LINETO] * (len(t) - 1) for t in v), [])
                a.add_patch(PathPatch(Path(np.concatenate(v), cd), fc=HEX[q["member"]], ec="#111", lw=0.3))
        a.set_xlim(-5, W + 5); a.set_ylim(-5, H + 5); a.set_aspect("equal"); a.set_axis_off()
        a.set_title(f"판{i + 1:02d}.dxf — 부품 {len(bed)}개", fontsize=11, color=INK)
    fig.suptitle(title, fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def laser_out(tag, title, node, out, scales=(1.0, 0.5)):
    rep = {}
    for s in scales:
        P = LZ.Params(t=3.0, kerf=0.2, clear=0.2, pin=4.0, bed=(600.0, 400.0), scale=s)
        st = "1대1" if s == 1 else f"1대{round(1 / s)}_시험"
        d = os.path.join(out, st, f"{tag}_{title.replace(' ', '').replace('+', '_')}")
        os.makedirs(d, exist_ok=True)
        parts, info = LZ.build_parts(node, P, tag)
        beds = LZ.nest(parts, P)
        for bi, bed in enumerate(beds, 1):
            LZ.write_dxf(bed, os.path.join(d, f"{tag}_판{bi:02d}.dxf"), P)
        bed_preview(beds, f"{tag}. {title} ({st}) — 작업대 600×400mm, {len(beds)}판", os.path.join(d, "배치_미리보기.png"), P)
        where = {q["id"]: bi for bi, bed in enumerate(beds, 1) for q in bed}
        with open(os.path.join(d, "판목록.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["판번호", "부재", "아래에서 몇째", "높이 아래(mm)", "높이 위(mm)", "작업대 파일", "핀 구멍 수", "뒤집어 놓기"])
            for q in sorted(parts, key=lambda q: (q["member"], q["k"], q["id"])):
                w.writerow([q["id"], LZ.MEMBER_KO[q["member"]], q["k"], f"{q['z0']:.1f}", f"{q['z1']:.1f}",
                            f"{tag}_판{where[q['id']]:02d}.dxf", len(q["holes"]), "예" if q["top"] else ""])
        rep[st] = {"부품 수": len(parts), "작업대 수": len(beds),
                   "판 수": {LZ.MEMBER_KO[p]: len(info[p]["sheets"]) for p in info},
                   "가는 살 경고(3mm 미만)": LZ.thin_warnings(parts)}
        print(tag, st, "부품", len(parts), "작업대", len(beds), flush=True)
    return rep


# ------------------------------------------------------------------ 실행
def main():
    os.makedirs(OUT, exist_ok=True)
    rows, gen_info = candidates()
    done = []
    summary = {"생성기": gen_info, "후보": {}}
    for tag, title, origin, node in rows:
        r = NV.evaluate(node)
        assert r["overlap_mm3"] < 1.0, f"{title}: 부재가 겹침"
        expo = NV.expression(node, r["grid"])
        r["exposure"], r["expression"] = expo
        sheet(tag, title, origin, node, r, expo, os.path.join(OUT, f"새결구_{tag}_{title.replace(' ', '')}.png"))
        done.append((tag, title, node, r))
        summary["후보"][f"{tag}. {title}"] = {
            "출처": origin, "생각": node["idea"], "표현 축": node["axes"],
            "조립 순서": PL.assembly_steps(r["assembly"], NV.NAMES),
            "잠김": lock_lines(node, r), "강도": strength_lines(r)[:-1],
            "점수": {"잠김": r["score_lock"], "강도": r["score_strength"], "표현": r["expression"],
                   "보이는 경계": r["exposure"]},
            "곧게만 빼는 기존 검사로 조립됨": r["old_assembly_ok"],
            "부재": [NV.NAMES[p] for p in node["parts"]], "치수": node.get("params"),
        }
        print(tag, title, "잠김", r["score_lock"], "강도", r["score_strength"], "표현", r["expression"],
              "열쇠", r["assembly"]["keys"], flush=True)
    base = []
    for title, node in baselines():
        r = NV.evaluate(node)
        r["exposure"], r["expression"] = NV.expression(node, r["grid"])
        base.append((title, node, r))
        summary["후보"][title] = {"점수": {"잠김": r["score_lock"], "강도": r["score_strength"], "표현": r["expression"],
                                       "보이는 경계": r["exposure"]}, "잠김": lock_lines(node, r), "강도": strength_lines(r)[:-1]}
    compare([(f"{t}. {ti}", n, r) for t, ti, n, r in done] + base, os.path.join(OUT, "새결구_비교.png"))
    export3dm(done, os.path.join(OUT, "새결구.3dm"))
    if os.environ.get("NOVEL_LASER", "1") != "0":
        summary["레이저"] = {}
        for tag, title, node, r in done:
            summary["레이저"][tag] = laser_out(tag, title, node, os.path.join(OUT, "레이저"))
    for v in summary["후보"].values():
        v.pop("grid", None)
    with open(os.path.join(OUT, "후보목록.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
