"""레퍼런스에서 읽은 미학으로 다시 짠 결구 (2026-11-30, 2차).

1차 후보(novel.py)는 잠김은 좋았지만 덩어리가 굵고, 장선이 다리 앞에서 끊기며,
결구가 상자 속에 숨어 '보이는 아름다움'이 없었다. 레퍼런스(refs_20261117 01~07)에서
공통으로 읽히는 원칙을 형태 규칙으로 옮긴다.

  P1 부재는 끊기지 않고 노드를 지나간다 (05, 07, 04)       → 장선이 다리를 관통·비켜 지나 내민다
  P2 가는 부재, 다발과 틈 (06, 07)                          → 다리를 가는 기둥 다발로, 장선은 얇은 판재
  P3 결구가 윗면에 '무늬'로 남는다 (01)                     → 윗면에서 기둥 마구리 + 열쇠가 꽃 모양
  P4 잠금 장치는 다른 재료의 작은 사물 (03, 02)            → 열쇠·쐐기만 다른 재료(파랑)
  P5 따낸 자리는 최소, 겹침이 곧 구성 (04, 05)              → 반턱 한 번으로 서로 잠김
"""
import numpy as np
from shapely.geometry import Point, Polygon, box as sbox
from shapely.ops import unary_union

from .novel import Part, Spec, to_slabs, R

NAMES = {1: "다리", 2: "장선 X", 3: "장선 Y", 4: "열쇠", 5: "빗장", 6: "장선 Y 뒤판"}


def circle(cx, cy, r, n=48):
    return Point(cx, cy).buffer(r, n // 4)


# ====================================================================== T1
def clover_knot(post=50, gap=30, ah=90, proj=50, ext=130, key=30, below=60):
    """네 기둥 꽃 매듭 (레퍼런스 01 · 07 · 06).

    다리는 둥근 기둥 네 개의 다발(클로버 단면). 노드 높이에서 기둥 사이 십자 틈으로
    얇은 장선 두 개가 다리를 관통해 양쪽으로 내민다. 두 장선은 다리 한가운데에서 반턱으로
    서로 잠그고, 기둥 머리 사이 십자 홈에 십자 열쇠를 위에서 꽂는다.
    윗면에는 둥근 기둥 마구리 넷과 그 사이 십자 열쇠가 꽃처럼 드러난다.
    """
    L = 2 * post + gap
    sp = Spec(leg=L, aw=gap, ah=ah, ext=ext, below=below, cell=5.0)
    zb = below
    top = zb + ah
    c0, c1 = post, post + gap                   # 십자 틈
    r = post / 2
    posts = [circle(cx, cy, r) for cx in (r, L - r) for cy in (r, L - r)]
    core = sbox(r, r, L - r, L - r)             # 기둥 사이를 메우는 몸 (노드 아래)
    clover = unary_union(posts + [core])
    cross = unary_union([R(c0, -1, c1, L + 1), R(-1, c0, L + 1, c1)]).intersection(R(0, 0, L, L))
    leg, X, Y, K = Part(), Part(), Part(), Part()
    leg.plus(0, top + key, clover)
    leg.minus(zb, top + key, cross)             # 노드 위로는 네 기둥만 남는다
    half = zb + ah / 2
    X.plus(zb, top, R(-proj, c0, L + ext, c1))
    X.minus(half, top, R(c0, c0, c1, c1))       # 위에서 반턱
    Y.plus(zb, top, R(c0, -proj, c1, L + ext))
    Y.minus(zb, half, R(c0, c0, c1, c1))        # 아래에서 반턱
    K.plus(top, top + key, cross)               # 십자 열쇠 (기둥 머리와 같은 높이)
    node = to_slabs({1: leg, 2: X, 3: Y, 4: K}, sp, "네 기둥 꽃 매듭",
                    (L + ext + proj, L + ext + proj, top + key), {
                        "origin": (-proj, -proj), "target": "reveal",
                        "idea": "둥근 기둥 네 개를 묶은 다리 사이로 얇은 장선 두 개가 끊기지 않고 지나가 양쪽으로 내민다. "
                                "두 장선은 한가운데서 반턱으로 서로를 잠그고, 기둥 머리 사이에 꽂은 십자 열쇠가 위를 누른다. "
                                "윗면에는 기둥 마구리 넷과 파란 십자가 꽃 무늬로 남는다.",
                        "refs": "01 (윗면 꽃 무늬) · 07 (기둥 다발 사이로 지나가 내미는 보) · 06 (다발과 틈) · 02 (재료 대비)",
                        "axes": ["5 관통과 내밀기: 장선이 끊기지 않고 지나감", "4 부재 다발과 틈: 둥근 기둥 넷",
                                 "1 드러냄: 윗면 꽃 무늬", "3 잠금 장치: 십자 열쇠 하나", "2 재료 대비: 열쇠만 파랑"],
                        "pull_axes": {2: "+x", 3: "+y"}, "names": NAMES})
    return node


# ====================================================================== T2
def split_clamp(L=90, leaf=30, t=30, ah=90, pt=20, proj=50, ext=130, below=60, over=40, pin=15, head=10):
    """쪼갠 기둥 + 겹장선 + 빗장 (레퍼런스 06 · 07 · 03).

    다리를 두 쪽(잎)으로 쪼개 그 틈으로 장선 X 를 관통시켜 양쪽으로 내민다.
    장선 Y 는 얇은 판 두 장(겹장선)으로 나눠 다리 바깥 두 면을 끼고 지나가며,
    장선 X 의 내민 부분과 반턱으로 엇갈린다. 마지막으로 네모 빗장 하나를 −x 쪽에서
    겹장선 두 장과 다리 틈을 꿰어 밀어 넣으면, 빗장이 X 를 누르고 겹장선을 붙잡는다.
    X 의 −x 끝은 양옆으로 head 만큼 넓어 다리 −x 면에 걸린다. 이것이 없으면 X 를 +x 로 당길 때
    뒤판(Y2)이 빗장에서 미끄러지며 X 와 함께 빠진다 (rock.py 로 찾음).
    쪼갠 틈, 두 겹 판, 판 밖으로 나온 빗장 머리가 모두 겉에서 읽힌다.
    """
    sp = Spec(leg=L, aw=t, ah=ah, ext=ext, below=below, cell=5.0)
    zb = below
    top = zb + ah
    g0, g1 = leaf, L - leaf                       # 쪼갠 틈 (y)
    xa, xb = -pt, L + pt                          # 겹장선 자리 (x): 다리 −x 면 밖, +x 면 밖
    half = zb + ah / 2
    zin = zb + 60                                 # 다리 속 X 윗면 (빗장 자리)
    zp = (zin, zin + pin)
    leg, X, Y1, Y2, B = Part(), Part(), Part(), Part(), Part()
    leg.plus(0, top + over, R(0, 0, L, L))
    leg.minus(zb, top + over, R(0, g0, L, g1))    # 틈은 위로 열린다 → 두 잎
    X.plus(zb, top, R(xa, g0, L + ext, g1))      # −x 끝은 겹장선 바깥면과 같은 면 (마구리가 판 속에 보인다)
    X.minus(zin, top, R(0, g0, L, g1))            # 다리 속에서는 낮게 (위에 빗장)
    X.minus(half, top, R(xa, g0, 0, g1))          # 겹장선과 반턱 (위에서)
    X.minus(half, top, R(L, g0, xb, g1))
    X.plus(zb, half, R(xa, g0 - head, 0, g1 + head))      # 넓은 끝: 다리 −x 면에 걸림
    for Yp, x0, x1, e in ((Y1, xa, 0, head), (Y2, L, xb, 0)):
        Yp.plus(zb, top, R(x0, -proj, x1, L + ext))
        Yp.minus(zb, half, R(x0, g0 - e, x1, g1 + e))     # 반턱 (아래에서)
        Yp.minus(zp[0], zp[1], R(x0, g0 + 7.5, x1, g1 - 7.5))  # 빗장 구멍
    B.plus(zp[0], zp[1], R(xa - 15, g0 + 7.5, xb, g1 - 7.5))     # 끝은 뒤판 바깥면과 같은 면
    B.plus(zp[0] - 5, zp[1] + 5, R(xa - 15, g0 + 2.5, xa, g1 - 2.5))   # 빗장 머리 (구멍보다 크다)
    parts = {1: leg, 2: X, 3: Y1, 6: Y2, 5: B}
    node = to_slabs(parts, sp, "쪼갠 기둥 + 겹장선 + 빗장",
                    (L + ext + pt + 20, L + ext + proj, top + over), {
                        "origin": (xa - 20, -proj), "target": "reveal",
                        "idea": "다리를 두 쪽으로 쪼개 그 틈으로 장선 X 가 끊기지 않고 지나간다. 장선 Y 는 얇은 판 두 장으로 "
                                "나뉘어 쪼갠 다리를 양쪽에서 끼고 지나가며 X 와 반턱으로 엇갈린다. 판 두 장과 다리 틈을 "
                                "꿰는 파란 빗장 하나가 X 를 누르고 판을 붙잡는다.",
                        "refs": "06 (쪼갠 기둥과 틈, 철물을 숨기지 않음) · 07 (기둥을 끼고 지나가 내미는 보, 볼트) · 03 (잠금 사물)",
                        "axes": ["4 부재 다발과 틈: 쪼갠 다리, 겹장선", "5 관통과 내밀기: X 관통, 겹장선 끼고 지나감",
                                 "3 잠금 장치: 판 밖으로 나온 빗장 머리", "2 재료 대비: 빗장만 파랑"],
                        "pull_axes": {2: "+x", 3: "+y", 6: "+y"}, "names": NAMES})
    return node


CANDIDATES = {"네 기둥 꽃 매듭": clover_knot, "쪼갠 기둥 + 겹장선 + 빗장": split_clamp}
