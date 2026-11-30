"""경로 잠김: 부재를 '꺾어서' 빼낼 수 있는가.

assembly.py 는 부재를 한 방향으로 곧게 밀어서만 뺀다. 그러면 "들어 올린 뒤 옆으로
빼야 하는" 걸쇠(hook)·열쇠구멍 꼴 맞춤은 조립 불가로 나온다.
여기서는 부재 하나를 격자 칸 단위로 6방향 아무렇게나 여러 번 옮겨(회전 없음)
다른 부재와 겹치지 않고 밖으로 나갈 수 있는지를 정확히 따진다.

방법 (구성 공간)
  옮김 t 마다 '겹치는 칸 수' = mover 와 fixed 의 상호상관 → FFT 한 번으로 모든 t를 계산.
  겹침 0인 t 들이 '움직일 수 있는 자리'. 원점(조립 상태)에서 이 자리들을 6이웃으로
  이어 가서 두 부재 상자가 완전히 떨어지는 바깥까지 닿으면 빠진다.
  가장 짧은 길을 찾은 뒤, 같은 방향 칸을 묶어 [(방향, mm), ...] 로 돌려준다.
"""
import numpy as np
from scipy import ndimage

DIR6 = {(0, 0, 1): "위로", (0, 0, -1): "아래로", (1, 0, 0): "+x", (-1, 0, 0): "−x",
        (0, 1, 0): "+y", (0, -1, 0): "−y"}
DIRV = {v: np.array(k) for k, v in DIR6.items()}


def _bbox(m):
    idx = np.argwhere(m)
    return idx.min(0), idx.max(0) + 1


def free_space(mover, fixed):
    """→ (free, origin) free[i,j,k] = 옮김 (i,j,k)-origin 에서 겹침 없음.
    free 둘레 한 겹은 '완전히 떨어진 바깥'(True)."""
    m0, m1 = _bbox(mover)
    f0, f1 = _bbox(fixed)
    m = mover[m0[0]:m1[0], m0[1]:m1[1], m0[2]:m1[2]].astype(np.float32)
    f = fixed[f0[0]:f1[0], f0[1]:f1[1], f0[2]:f1[2]].astype(np.float32)
    sm, sf = np.array(m.shape), np.array(f.shape)
    size = sm + sf - 1
    fs = [int(2 ** np.ceil(np.log2(s))) if s > 64 else int(s) for s in size]
    # 상관 c[t] = sum_x m[x] f[x + t],  t = -(sm-1) .. sf-1  (잘린 좌표계)
    Fm = np.fft.rfftn(m[::-1, ::-1, ::-1], fs, axes=(0, 1, 2))
    Ff = np.fft.rfftn(f, fs, axes=(0, 1, 2))
    c = np.fft.irfftn(Fm * Ff, fs, axes=(0, 1, 2))[:size[0], :size[1], :size[2]]
    free = c < 0.5
    # 잘린 좌표의 옮김 t' 와 원래 옮김 t 의 관계: t = t' + (f0 - m0)
    # c 의 인덱스 i 는 t' = i - (sm - 1)
    origin = (sm - 1) - (f0 - m0)
    free = np.pad(free, 1, constant_values=True)
    return free, origin + 1


def escape_path(mover, fixed, max_cells=None):
    """mover 를 fixed 사이에서 빼낼 수 있으면 [(방향, 칸 수), ...], 없으면 None."""
    if not fixed.any() or not mover.any():
        return [("위로", 0)]
    free, o = free_space(mover, fixed)
    o = tuple(int(v) for v in o)
    if not all(0 <= o[i] < free.shape[i] for i in range(3)) or not free[o]:
        # 원점이 상관 범위 밖 = 이미 떨어져 있음
        if not all(0 <= o[i] < free.shape[i] for i in range(3)):
            return []
        raise ValueError("조립 상태에서 이미 겹침")
    lab, _ = ndimage.label(free)
    comp = lab == lab[o]
    edge = np.zeros_like(comp)
    edge[0, :, :] = edge[-1, :, :] = True
    edge[:, 0, :] = edge[:, -1, :] = True
    edge[:, :, 0] = edge[:, :, -1] = True
    if not (comp & edge).any():
        return None
    # 바깥에서부터 거리(칸) — 제약된 너비 우선
    dist = np.full(free.shape, -1, np.int32)
    front = comp & edge
    dist[front] = 0
    d = 0
    st = ndimage.generate_binary_structure(3, 1)
    while dist[o] < 0:
        d += 1
        nxt = ndimage.binary_dilation(front, st) & comp & (dist < 0)
        if not nxt.any():
            return None
        dist[nxt] = d
        front = nxt
        if max_cells and d > max_cells:
            return None
    # 거꾸로 따라가기: 같은 방향을 오래 유지 (꺾는 횟수 최소)
    p = np.array(o)
    path = []
    last = None
    while dist[tuple(p)] > 0:
        cur = dist[tuple(p)]
        cands = []
        for v in DIR6:
            q = p + v
            if all(0 <= q[i] < free.shape[i] for i in range(3)) and dist[tuple(q)] == cur - 1:
                cands.append(v)
        v = last if last in cands else _pref(cands)
        path.append(DIR6[v])
        p = p + v
        last = v
    return _compress(path)


def _pref(cands):
    """같은 거리면 위로 → +x → +y … 순으로 (들어 올리는 길을 먼저 본다)."""
    order = [(0, 0, 1), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, -1)]
    for v in order:
        if v in cands:
            return v
    return cands[0]


def _compress(path):
    out = []
    for d in path:
        if out and out[-1][0] == d:
            out[-1][1] += 1
        else:
            out.append([d, 1])
    # 마지막 구간은 '완전히 떨어질 때까지' 이므로 길이는 참고값
    return [(d, n) for d, n in out]


def path_text(path, cell):
    if path is None:
        return "못 뺌"
    if not path:
        return "떨어져 있음"
    segs = [f"{d} {n * cell:.0f}mm" for d, n in path[:-1]] + [path[-1][0] + ("" if path[-1][0] in ("위로", "아래로") else " 쪽으로") + " 끝까지"]
    return " → ".join(segs)


def disassemble(g, base=1, cell=1.0):
    """경로 허용 분해 순서 (깊이 우선). 곧은 길이 있으면 그것을, 없으면 꺾인 길을 쓴다.

    반환 dict(ok, order=[(부재, 길)], keys=[다 조립된 상태에서 빠지는 부재],
              locked={부재: 다 조립된 상태에서 못 빠짐 여부}, full_path={부재: 길 또는 None})
    """
    parts = sorted(int(p) for p in np.unique(g) if p)
    masks = {p: g == p for p in parts}

    from .assembly import free_along

    def path_for(p, remaining):
        fixed = np.zeros_like(masks[p])
        for q in remaining:
            if q != p:
                fixed |= masks[q]
        for v, name in DIR6.items():                # 곧은 길이 있으면 그것 (위로 먼저)
            if free_along(masks[p], fixed, v):
                return [(name, 0)]
        return escape_path(masks[p], fixed)

    full = {p: (path_for(p, parts) if p != base else None) for p in parts}
    keys = [p for p in parts if p != base and full[p] is not None]
    memo = {}

    def dfs(remaining):
        k = tuple(remaining)
        if k in memo:
            return memo[k]
        if remaining == [base] or len(remaining) == 1:
            return [(remaining[0], [])]
        best = None
        for p in remaining:
            if p == base:
                continue
            pth = full[p] if len(remaining) == len(parts) else path_for(p, remaining)
            if pth is None:
                continue
            rest = dfs([q for q in remaining if q != p])
            if rest is not None:
                cand = [(p, pth)] + rest
                # 꺾는 횟수가 적은 순서를 고른다
                if best is None or _turns(cand) < _turns(best):
                    best = cand
        memo[k] = best
        return best

    order = dfs(list(parts))
    return {"ok": order is not None, "order": order or [], "keys": keys,
            "full_path": full, "cell": cell}


def _turns(order):
    return sum(max(0, len(pth) - 1) for _, pth in order)


def assembly_steps(res, names):
    """조립 순서 문장 목록 (분해의 역순, 길도 거꾸로)."""
    if not res["ok"]:
        return ["조립 불가: 어떤 순서·경로로도 부재를 뺄 수 없음"]
    inv = {"위로": "아래로", "아래로": "위로", "+x": "−x", "−x": "+x", "+y": "−y", "−y": "+y"}
    say = {"아래로": "내려", "위로": "올려", "−x": "−x로 밀어", "+x": "+x로 밀어",
           "−y": "−y로 밀어", "+y": "+y로 밀어"}
    c = res["cell"]
    out = []
    for i, (p, pth) in enumerate(reversed(res["order"]), 1):
        if not pth:
            out.append(f"{i}. {names[p]} 놓기")
            continue
        segs = []
        for j, (d, n) in enumerate(reversed(pth)):
            dd = inv[d]
            segs.append(f"{say[dd]}" + ("" if j == 0 or n == 0 else f" {n * c:.0f}mm"))
        out.append(f"{i}. {names[p]}: " + " → ".join(segs) + (" (꺾어 끼움)" if len(pth) > 1 else ""))
    return out
