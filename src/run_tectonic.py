"""레퍼런스 미학으로 다시 짠 결구(텍토닉 후보) → 액소 시트 · 비교 · 3dm · 레이저 판.

python src/run_tectonic.py 출력폴더      (TECTONIC_LASER=0 이면 레이저 판 생략)
"""
import json
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from joinery import tectonic as T, novel as NV, pathlock as PL, rock, tectonic_draw as D  # noqa: E402
import run_novel as RN  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "tectonic_out"
INK, BLUE, GREY = D.INK, D.BLUE, D.GREY
PRINCIPLES = ["P1 부재는 끊기지 않고 노드를 지나간다 (05·07·04)",
              "P2 가는 부재, 다발과 틈 (06·07)",
              "P3 결구가 윗면에 무늬로 남는다 (01)",
              "P4 잠금 장치는 다른 재료의 작은 사물 (03·02)",
              "P5 따낸 자리는 최소, 겹침이 곧 구성 (04·05)"]


def step_frames(node, res):
    gap = node["spec"].ah * 1.2
    have, out = [], []
    for i, (p, pth) in enumerate(reversed(res["order"]), 1):
        if not pth:
            have.append(p)
            continue
        v = np.zeros(3)
        for j, (d, n) in enumerate(pth):
            v += np.array(PL.DIRV[d], float) * (gap if j == len(pth) - 1 else n * res["cell"])
        inv = {"위로": "내려", "아래로": "올려", "+x": "−x로 밀어", "−x": "+x로 밀어", "+y": "−y로 밀어", "−y": "+y로 밀어"}
        out.append((f"{D.CIRCLED[i - 1]} {T.NAMES[p]}: {inv[pth[-1][0]]} 끼움", have + [p], {p: tuple(v)}, p in res["keys"]))
        have.append(p)
    return out


def sheet(tag, node, r, path):
    fig = plt.figure(figsize=(24, 15.5), dpi=100, facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.65, 1], width_ratios=[1.35, 1.15, 0.8, 0.8],
                          hspace=0.08, wspace=0.02, left=0.03, right=0.98, top=0.85, bottom=0.03)
    fig.text(0.03, 0.975, f"{tag}. {node['name']}", fontsize=28, color=INK, va="top")
    fig.text(0.03, 0.935, "레퍼런스  " + node["refs"], fontsize=12.5, color=BLUE, va="top")
    fig.text(0.03, 0.912, "\n".join(textwrap.wrap(node["idea"], 150)), fontsize=12.5, color=INK, va="top", linespacing=1.5)
    a = fig.add_subplot(gs[0, 0])
    a.imshow(D.draw(node, node["parts"], az=-128, el=30, size=1000)); a.set_axis_off()
    a.set_title("다 끼운 모습", fontsize=13, color=GREY, loc="left")
    a = fig.add_subplot(gs[0, 1])
    D.exploded_axo(a, node, r["assembly"], T.NAMES, az=-128, el=28, size=1000)
    a.set_title("분해 — 번호 순서로 끼운다, 점선 = 끼우는 길", fontsize=13, color=GREY, loc="left")
    a = fig.add_subplot(gs[0, 2])
    a.imshow(D.draw(node, node["parts"], az=-90, el=89.5, size=800)); a.set_axis_off()
    a.set_title("윗면", fontsize=13, color=GREY, loc="left")
    a = fig.add_subplot(gs[0, 3])
    a.imshow(D.draw(node, node["parts"], az=45, el=22, size=800)); a.set_axis_off()
    a.set_title("안쪽에서", fontsize=13, color=GREY, loc="left")
    fr = step_frames(node, r["assembly"])
    sub = gs[1, :2].subgridspec(1, max(4, len(fr)), wspace=0.02)
    for k, (t, have, offs, key) in enumerate(fr):
        a = fig.add_subplot(sub[0, k])
        a.imshow(D.draw(node, have, offs, az=-128, el=30, size=520)); a.set_axis_off()
        a.set_title(t, fontsize=11.5, color=BLUE if key else INK, loc="left")
    a = fig.add_subplot(gs[1, 2:]); a.set_axis_off()
    bx, by = r["beam_x"], r["beam_y"]
    txt = [("잠김 %.0f / 60" % r["score_lock"],
            ["조립: " + " → ".join(s.split(". ", 1)[1] for s in PL.assembly_steps(r["assembly"], T.NAMES)),
             "열쇠: " + ", ".join(T.NAMES[k] for k in r["assembly"]["keys"]) + " 하나만 빠지고, 장선은 꺾어도 못 뺀다",
             "축 당김(+x, +y): " + ("둘 다 걸림" if all(node["pull_axes"][p] not in r["straight"][p] for p in (2, 3)) else "일부 빠짐"),
             rock.text(rock.node_report(node, T.NAMES))]),
           ("강도 %.0f / 40" % r["score_strength"],
            [f"다리 노드 단면 면적 {r['leg_area'] * 100:.0f}% · 휨W {r['leg_bend'] * 100:.0f}% 남음",
             f"장선 뿌리 전단 여유 {r['root_ratio']:.2f} · 받침 여유 {r['bearing_ratio']:.2f} (가정 5kN, 대리 판정)"]),
           ("표현", node["axes"])]
    y = 1.0
    for h, ls in txt:
        a.text(0, y, h, fontsize=15, color=BLUE, va="top", transform=a.transAxes)
        y -= 0.09
        for l_ in ls:
            for w in textwrap.wrap(l_, 62):
                a.text(0, y, w, fontsize=11.5, color=INK, va="top", transform=a.transAxes)
                y -= 0.068
        y -= 0.03
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def principles(path):
    """원칙 한 장: 1차 후보와 새 후보를 나란히 (왜 바꿨는지)."""
    old = [("1차 A. 연쇄 걸쇠", NV.chained_hook()), ("1차 C. 갈래 안장 + 빗장", NV.fork_saddle())]
    new = [("T1. 네 기둥 꽃 매듭", T.clover_knot()), ("T2. 쪼갠 기둥 + 겹장선 + 빗장", T.split_clamp())]
    fig = plt.figure(figsize=(24, 12), dpi=90, facecolor="white")
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.15, 1, 1], hspace=0.15, left=0.02, right=0.98, top=0.86, bottom=0.03)
    fig.text(0.02, 0.97, "레퍼런스에서 읽은 형태 원칙 → 다시 짠 결구", fontsize=24, color=INK, va="top")
    fig.text(0.02, 0.925, "   ".join(PRINCIPLES), fontsize=12, color=BLUE, va="top")
    for i, (t, n) in enumerate(old):
        a = fig.add_subplot(gs[i, 0]); a.imshow(D.draw(n, n["parts"], size=640)); a.set_axis_off()
        a.set_title(t, fontsize=13, color=GREY, loc="left")
        a = fig.add_subplot(gs[i, 1]); a.imshow(D.draw(n, n["parts"], az=-90, el=89.5, size=640)); a.set_axis_off()
    for i, (t, n) in enumerate(new):
        a = fig.add_subplot(gs[i, 3]); a.imshow(D.draw(n, n["parts"], size=640)); a.set_axis_off()
        a.set_title(t, fontsize=13, color=INK, loc="left")
        a = fig.add_subplot(gs[i, 4]); a.imshow(D.draw(n, n["parts"], az=-90, el=89.5, size=640)); a.set_axis_off()
    fig.text(0.24, 0.885, "1차: 덩어리가 굵고, 장선이 다리 앞에서 끊기고, 결구가 상자 속에 숨는다", fontsize=12.5, color=GREY, ha="center")
    fig.text(0.76, 0.885, "다시 짠 것: 부재가 지나가고, 다발과 틈이 생기고, 잠금 장치가 무늬가 된다", fontsize=12.5, color=INK, ha="center")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    done, summary = [], {"원칙": PRINCIPLES, "후보": {}}
    for i, (name, f) in enumerate(T.CANDIDATES.items(), 1):
        tag = f"T{i}"
        node = f()
        r = NV.evaluate(node)
        assert r["overlap_mm3"] < 1.0, f"{name}: 부재가 겹침"
        r["exposure"], r["expression"] = NV.expression(node, r["grid"])
        sheet(tag, node, r, os.path.join(OUT, f"텍토닉_{tag}_{name.replace(' ', '').replace('+', '_')}.png"))
        done.append((tag, name, node, r))
        summary["후보"][f"{tag}. {name}"] = {
            "레퍼런스": node["refs"], "생각": node["idea"], "표현 축": node["axes"],
            "조립 순서": PL.assembly_steps(r["assembly"], T.NAMES),
            "못 버티는 하중(마찰 없이)": rock.node_report(node, T.NAMES),
            "점수": {"잠김": r["score_lock"], "강도": r["score_strength"], "표현": r["expression"], "보이는 경계": r["exposure"]},
            "다리 면적·휨W": [round(r["leg_area"], 2), round(r["leg_bend"], 2)],
            "뿌리 전단 여유": round(r["root_ratio"], 2), "받침 여유": round(r["bearing_ratio"], 2)}
        print(tag, name, "잠김", r["score_lock"], "강도", r["score_strength"], "표현", r["expression"], flush=True)
    principles(os.path.join(OUT, "텍토닉_원칙.png"))
    rows = [(f"{t}. {n}", node, r) for t, n, node, r in done]
    for t, f in (("A. 연쇄 걸쇠", NV.chained_hook), ("C. 갈래 안장 + 빗장", NV.fork_saddle)):
        node = f(); r = NV.evaluate(node); r["exposure"], r["expression"] = NV.expression(node, r["grid"])
        rows.append((t, node, r))
    for t, node in RN.baselines():
        r = NV.evaluate(node); r["exposure"], r["expression"] = NV.expression(node, r["grid"])
        rows.append((t, node, r))
    RN.compare(rows, os.path.join(OUT, "텍토닉_비교.png"))
    RN.export3dm(done, os.path.join(OUT, "텍토닉.3dm"))
    if os.environ.get("TECTONIC_LASER", "1") != "0":
        summary["레이저"] = {tag: RN.laser_out(tag, name, node, os.path.join(OUT, "레이저")) for tag, name, node, r in done}
    with open(os.path.join(OUT, "후보목록.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
