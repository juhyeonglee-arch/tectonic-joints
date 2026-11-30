"""기하: 모든 부품은 각기둥(바닥 다각형 + 밀어낸 벡터)의 모음이다."""
from dataclasses import dataclass, field

import numpy as np

EX, EY, EZ = np.eye(3)


def _axis_aligned(v):
    v = np.asarray(v, float)
    return int(np.count_nonzero(np.abs(v) > 1e-9)) == 1


class Solid:
    """바닥 다각형 base(n×3, 한 평면) 를 vec 만큼 밀어낸 각기둥."""

    def __init__(self, base, vec, smooth=False):
        self.base = np.asarray(base, float)
        self.vec = np.asarray(vec, float)
        self.smooth = smooth          # 원기둥: 옆면을 한 덩어리로 (윤곽선 없음)

    # 축에 나란한 상자인가 (자르기·벗겨내기에 씀)
    @property
    def aabb(self):
        if len(self.base) != 4 or not _axis_aligned(self.vec):
            return None
        e1, e2 = self.base[1] - self.base[0], self.base[3] - self.base[0]
        if not (_axis_aligned(e1) and _axis_aligned(e2)):
            return None
        return self.bbox()

    def points(self):
        return np.vstack([self.base, self.base + self.vec])

    def bbox(self):
        p = self.points()
        return p.min(0), p.max(0)

    def centroid(self):
        return self.base.mean(0) + self.vec / 2

    def moved(self, d):
        return Solid(self.base + d, self.vec, self.smooth)

    def faces(self):
        """[(다각형 k×3, 바깥 법선, 면 번호)] — 옆면 번호는 smooth 이면 모두 2."""
        b, t = self.base, self.base + self.vec
        n = len(b)
        nb = newell(b)
        if nb @ self.vec > 0:          # 바닥 법선은 vec 반대쪽이어야 바깥
            b, t = b[::-1], t[::-1]
        vh = self.vec / np.linalg.norm(self.vec)
        out = [(b, -vh, 0), (t[::-1], vh, 1)]
        c = self.centroid()
        for i in range(n):
            j = (i + 1) % n
            q = np.array([b[i], b[j], t[j], t[i]])
            nn = newell(q)
            ln = np.linalg.norm(nn)
            if ln < 1e-12:
                continue
            nn = nn / ln
            if nn @ (q.mean(0) - c) < 0:
                nn, q = -nn, q[::-1]
            out.append((q, nn, 2 if self.smooth else 2 + i))
        return out


def newell(poly):
    p = np.asarray(poly, float)
    q = np.roll(p, -1, 0)
    return np.array([np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])),
                     np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])),
                     np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1]))])


def box(lo, hi):
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    b = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]],
                  [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]]], float)
    return Solid(b, [0, 0, hi[2] - lo[2]])


def obox(o, u, v, w, su, sv, sw):
    """원점 o 에서 u·v 방향 su×sv 사각형을 w 방향 sw 만큼 밀어낸 상자."""
    o, u, v, w = (np.asarray(a, float) for a in (o, u, v, w))
    b = np.array([o, o + u * su, o + u * su + v * sv, o + v * sv])
    return Solid(b, w * sw)


def cbox(center, axes, size):
    """중심·축(3×3 행)·크기로 상자."""
    c = np.asarray(center, float)
    u, v, w = (np.asarray(a, float) for a in axes)
    su, sv, sw = size
    o = c - u * su / 2 - v * sv / 2 - w * sw / 2
    return obox(o, u, v, w, su, sv, sw)


def frame_for(axis):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    ref = EZ if abs(a[2]) < 0.9 else EX
    u = np.cross(a, ref)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u), a


def cyl(p0, p1, r, n=12, phase=0.0):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u, v, _ = frame_for(p1 - p0)
    ang = phase + np.arange(n) * 2 * np.pi / n
    base = p0 + r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    return Solid(base, p1 - p0, smooth=n > 6)


def hexagon(p0, p1, s):
    """볼트 머리·너트: 맞변 거리 s 인 육각기둥."""
    return Solid(cyl(p0, p1, s / np.sqrt(3), n=6, phase=np.pi / 6).base, np.asarray(p1, float) - p0)


def clip(solid, lo, hi):
    """축 상자는 잘라서, 나머지는 중심이 안에 있으면 그대로. 밖이면 None."""
    bb = solid.aabb
    if bb is None:
        c = solid.centroid()
        return solid if np.all(c >= lo) and np.all(c <= hi) else None
    a, b = np.maximum(bb[0], lo), np.minimum(bb[1], hi)
    if np.any(b - a <= 1e-6):
        return None
    if np.allclose(a, bb[0]) and np.allclose(b, bb[1]):
        return solid
    return box(a, b)


@dataclass
class Part:
    kind: str                 # 부품 종류 (그림 번호·목록의 단위)
    cat: str                  # 범주: 구조/판재/마감/단열/막/채움/철물/유리/스크린/기초/개략
    elem: str                 # 어느 개략 요소에서 나왔나
    rule: str                 # 어떤 규칙이 만들었나
    lod: int
    solids: list
    spec: str = ""
    explode: np.ndarray = field(default_factory=lambda: np.zeros(3))
    qty: float = 1
    unit: str = "개"

    def bbox(self):
        p = np.vstack([s.points() for s in self.solids])
        return p.min(0), p.max(0)
