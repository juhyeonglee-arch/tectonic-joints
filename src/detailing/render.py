"""상세도 그림: 정사영 액소노메트릭, 분해, 번호 붙은 지시선과 범례.

결구 그림과 같은 소프트웨어 렌더러(깊이 버퍼 + 면 경계 윤곽선)를 쓰고, 무채색 + 블루로 칠한다.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from scipy import ndimage  # noqa: E402

from joinery.raster import _tri, view_matrix  # noqa: E402
from .geom import clip  # noqa: E402

_FONT = os.path.join(os.path.dirname(__file__), "..", "joinery", "fonts", "PretendardVariable.ttf")
font_manager.fontManager.addfont(_FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=_FONT).get_name()

BLUE = np.array([0.24, 0.47, 0.85])
CAT = {
    "구조": (0.80, 0.80, 0.80), "판재": (0.86, 0.86, 0.84), "마감": (0.95, 0.95, 0.95),
    "단열": (0.98, 0.98, 0.98), "채움": (0.88, 0.88, 0.88), "막": (0.62, 0.76, 0.96),
    "철물": tuple(BLUE), "유리": (0.84, 0.91, 0.99), "스크린": (0.55, 0.55, 0.55),
    "기초": (0.90, 0.90, 0.90), "개략": (0.86, 0.86, 0.86),
}


def select(parts, lod):
    """LOD 100·200 은 그 단계 덩어리만, 300·350 은 그 단계까지의 상세 부품."""
    if lod <= 200:
        return [p for p in parts if p.lod == lod]
    return [p for p in parts if p.cat != "개략" and p.lod <= lod]


def draw(parts, azim=-58, elev=30, size=1600, explode=0.0, box=None, pad=0.04,
         light=(0.4, -0.55, 0.75)):
    """→ (이미지 H×W×3, 부품 번호 지도 H×W, 화면 좌표 함수)."""
    R, fwd = view_matrix(azim, elev)
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    items = []
    for pi, p in enumerate(parts):
        off = p.explode * explode
        for s in p.solids:
            s2 = s.moved(off) if explode else s
            if box is not None:
                s2 = clip(s2, box[0] + off, box[1] + off) if explode else clip(s2, *box)
                if s2 is None:
                    continue
            items.append((pi, s2))
    if not items:
        raise ValueError("그릴 부품이 없음")
    pts = np.concatenate([s.points() for _, s in items]) @ R.T
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    span = (hi - lo).max() * (1 + 2 * pad)
    ctr = (lo + hi) / 2
    scale = size / span
    W = int(size * min(1.0, (hi - lo)[0] * (1 + 2 * pad) / span) + 0.5)
    H = int(size * min(1.0, (hi - lo)[1] * (1 + 2 * pad) / span) + 0.5)
    W, H = max(W, 200), max(H, 200)
    zbuf = np.full((H, W), -np.inf)
    kid = np.full((H, W), -1, np.int32)
    img = np.ones((H, W, 3))
    owner = []
    for si, (pi, s) in enumerate(items):
        col = np.asarray(CAT.get(parts[pi].cat, (0.8, 0.8, 0.8)))
        for poly, n, fi in s.faces():
            if n @ fwd <= 1e-9:
                continue
            k = len(owner)
            owner.append((pi, si, fi))
            pp = poly @ R.T
            sx = (pp[:, 0] - ctr[0]) * scale + W / 2
            sy = H / 2 - (pp[:, 1] - ctr[1]) * scale
            shade = 0.80 + 0.20 * max(0.0, float(n @ L))
            c = np.clip(col * shade, 0, 1)
            for t in range(1, len(poly) - 1):
                idx = [0, t, t + 1]
                _tri(sx[idx], sy[idx], pp[idx, 2], c, k, zbuf, kid, img)
    # 윤곽선: (부품, 조각, 면) 이 바뀌는 자리
    fk = np.full(len(owner) + 1, -1, np.int64)
    lut = {}
    for k, (pi, si, fi) in enumerate(owner):
        fk[k] = lut.setdefault((pi, si, fi), len(lut))
    face = np.where(kid >= 0, fk[kid], -1)
    edge = np.zeros((H, W), bool)
    edge[:, 1:] |= face[:, 1:] != face[:, :-1]
    edge[1:, :] |= face[1:, :] != face[:-1, :]
    img[edge] = img[edge] * 0.1 + np.array([0.08, 0.08, 0.08]) * 0.9
    pmap = np.full((H, W), -1, np.int32)
    own = np.array([o[0] for o in owner] + [-1], np.int32)
    pmap = np.where(kid >= 0, own[kid], -1)

    def proj(P):
        q = np.asarray(P, float) @ R.T
        return (q[..., 0] - ctr[0]) * scale + W / 2, H / 2 - (q[..., 1] - ctr[1]) * scale

    return img, pmap, proj


def anchors(parts, pmap, min_px=30):
    """부품 종류마다 가장 잘 보이는 점 (그 종류 영역 안쪽으로 가장 깊은 픽셀)."""
    kinds = []
    for p in parts:
        if p.kind not in kinds:
            kinds.append(p.kind)
    kind_of = np.array([kinds.index(p.kind) for p in parts] + [-1])
    km = np.where(pmap >= 0, kind_of[pmap], -1)
    out = []
    for k, name in enumerate(kinds):
        m = km == k
        if m.sum() < min_px:
            continue
        dt = ndimage.distance_transform_edt(m)
        y, x = np.unravel_index(np.argmax(dt), dt.shape)
        spec = next(p.spec for p in parts if p.kind == name)
        out.append((name, spec, x, y))
    return out


def sheet(parts, path, title, sub="", explode=1.0, box=None, azim=-58, elev=30, size=1700,
          labels=True, legend_note=""):
    img, pmap, _ = draw(parts, azim, elev, size, explode, box)
    H, W = img.shape[:2]
    an = anchors(parts, pmap) if labels else []
    an.sort(key=lambda a: a[3])
    left = 0.20 if labels else 0.02
    figw = 15
    figh = max(8.0, min(figw * 0.75 * H / W / 0.90, 26.0))
    fig = plt.figure(figsize=(figw, figh), dpi=130, facecolor="white")
    ax = fig.add_axes([left, 0.03, 0.75, 0.90])
    ax.imshow(img, interpolation="lanczos")
    ax.set_axis_off()
    ax.apply_aspect()
    fig.text(0.98, 0.975, title, ha="right", va="top", fontsize=20, color="#111")
    if sub:
        fig.text(0.98, 0.945, sub, ha="right", va="top", fontsize=11, color="#444")
    if labels and an:
        n = len(an)
        ys = np.linspace(0.92, 0.06, n) if n > 1 else [0.5]
        for i, ((name, spec, x, y), fy) in enumerate(zip(an, ys)):
            fx = 0.055
            # 그림 좌표 → 그림 전체 좌표
            px, py = ax.transData.transform((x, y))
            gx, gy = fig.transFigure.inverted().transform((px, py))
            fig.add_artist(matplotlib.lines.Line2D([fx + 0.012, left - 0.005, gx], [fy, fy, gy],
                                                   lw=0.55, color="#222", transform=fig.transFigure))
            fig.add_artist(matplotlib.patches.Circle((gx, gy), 0.0022, transform=fig.transFigure,
                                                     color="#222"))
            fig.text(fx, fy, f"{i + 1}", ha="center", va="center", fontsize=8.5,
                     bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec="#222", lw=0.6))
            fig.text(fx + 0.018, fy + 0.006, name, ha="left", va="bottom", fontsize=8.5, color="#111")
            fig.text(fx + 0.018, fy - 0.004, spec, ha="left", va="top", fontsize=7, color="#3d78d9")
    if legend_note:
        fig.text(0.98, 0.02, legend_note, ha="right", va="bottom", fontsize=9, color="#444")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return an


def strip(stages, path, title, azim=-58, elev=30, size=900):
    """LOD 단계 그림을 한 줄로: stages = [(이름, 부품, 분해)]."""
    imgs = [draw(p, azim, elev, size, ex)[0] for _, p, ex in stages]
    fig, axs = plt.subplots(1, len(imgs), figsize=(5.2 * len(imgs), 6.4), dpi=130, facecolor="white")
    for ax, (name, _, _), im in zip(np.atleast_1d(axs), stages, imgs):
        ax.imshow(im, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(name, fontsize=14, loc="left", color="#111")
    fig.suptitle(title, x=0.01, ha="left", fontsize=17, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
