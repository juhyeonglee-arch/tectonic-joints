"""구조 점수의 강도 대리 지표(휨 단면계수 · 받침 · 장부 뿌리 전단)와 잠김/강도 분리.

확인 그림: test-output/구조점수_잠김과강도.png
"""
import json
import sys

import numpy as np

from conftest import EXAMPLES, SRC

sys.path.insert(0, str(SRC))
from joinery import render  # noqa: E402,F401  (Pretendard 글꼴 등록)
from joinery import check, generator as G, node3 as N  # noqa: E402


def test_bending_drops_more_than_area_for_top_cut():
    """윗면에서 높이의 절반을 따내면 면적은 50%, 휨 단면계수는 25%만 남는다."""
    m = np.ones((10, 4, 20), bool)
    m[4:6, :, 10:] = False
    assert abs(check.bending_left(m, 0) - 0.25) < 0.02


def test_traditional_split_and_bending():
    sp = G.Spec()
    for name, t in G.TRADITIONAL.items():
        r = G.evaluate(G.build(sp, t))
        assert abs(r["score_lock"] + r["score_strength"] - r["score"]) < 0.2, name
        assert 0 < r["A_bend_left"] <= 1, name
    r = G.evaluate(G.build(sp, G.TRADITIONAL["반턱주먹장"]))
    assert r["A_left"] > 0.6 and r["A_bend_left"] < 0.3      # 면적은 만점인데 휨은 약함


def test_node3_hidden_key_tenon_is_weak_in_shear():
    """숨김 후보 1의 열쇠 장선 Y는 맨 아래 층 작은 장부 하나에 매달려 있다."""
    d = json.loads((EXAMPLES / "node3_후보목록.json").read_text(encoding="utf-8"))
    rv = N.evaluate(N.build(N.Spec3(), d["reveal"][0]["유전자"]), "reveal")
    hd = N.evaluate(N.build(N.Spec3(), d["hide"][0]["유전자"]), "hide")
    assert hd["root_ratio"] < 0.2 < rv["root_ratio"]
    assert rv["leg_left"] < hd["leg_left"]                    # 드러냄은 다리를 더 많이 따낸다


def test_figure(out):
    import matplotlib.pyplot as plt

    rows = []
    sp = G.Spec()
    for name, t in G.TRADITIONAL.items():
        r = G.evaluate(G.build(sp, t))
        rows.append((f"{name}", r["score_lock"], r["score_strength"],
                     f"A 면적 {r['A_left'] * 100:.0f}% · 휨 {r['A_bend_left'] * 100:.0f}% · 뿌리 {r['root_ratio']:.2f}"))
    d = json.loads((EXAMPLES / "node3_후보목록.json").read_text(encoding="utf-8"))
    for tgt in ("reveal", "hide"):
        c = d[tgt][0]
        r = N.evaluate(N.build(N.Spec3(), c["유전자"]), tgt)
        rows.append((c["제목"], r["structure_lock"], r["structure_strength"],
                     f"다리 {r['leg_left'] * 100:.0f}% · 받침 {r['bearing_ratio']:.1f} · 뿌리 {r['root_ratio']:.2f}"))
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(rows) + 1.4), dpi=110)
    y = np.arange(len(rows))[::-1]
    lk = [r[1] for r in rows]
    st = [r[2] for r in rows]
    ax.barh(y, lk, color="#1f4fb4", label="잠김 (조립·빠지는 방향·덩어리)")
    ax.barh(y, st, left=lk, color="#b9c3d6", label="강도 대리 (살·결·단면·받침·전단)")
    for yi, r in zip(y, rows):
        ax.text(r[1] + r[2] + 2, yi, r[3], va="center", fontsize=9, color="#444")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 200)
    ax.set_xlabel("구조 점수")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("구조 점수 = 잠김 + 강도 대리   (위 5개: 전통 T맞춤 A150×180·B120×150, 아래 2개: 세 부재 모서리)",
                 fontsize=11, loc="left", color="#111")
    p = out / "구조점수_잠김과강도.png"
    fig.savefig(p, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    assert p.stat().st_size > 20_000
