"""실행 스크립트를 그대로 돌리면서, 저장하는 그림마다 글끼리 겹치는지 본다. 겹치면 실패로 끝낸다.

python tests/figcheck.py src/run_xxx.py 인자...
"""
import os
import runpy
import sys

from matplotlib.figure import Figure
from matplotlib.text import Text


def overlaps(fig):
    """겹쳐서 안 읽히는 글의 짝 [(글, 글)]."""
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    hidden = {t for ax in fig.findobj(lambda a: hasattr(a, "axison")) if not ax.axison
              for axis in (ax.xaxis, ax.yaxis) for t in axis.findobj(Text)}
    box = [(t.get_text(), t.get_window_extent(r)) for t in fig.findobj(Text)
           if t not in hidden and t.get_visible() and t.get_text().strip()]
    out = []
    for i, (s, a) in enumerate(box):
        for u, b in box[i + 1:]:
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > 1 and h > 0.2 * min(a.height, b.height):      # 글 상자의 위아래 여백끼리 닿는 것은 괜찮다
                out.append((s, u))
    return out


def main():
    bad = []
    save = Figure.savefig

    def checked(fig, path, *a, **k):
        bad.extend(f"{os.path.basename(str(path))}: {s[:40]!r} × {u[:40]!r}" for s, u in overlaps(fig))
        return save(fig, path, *a, **k)

    Figure.savefig = checked
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
    if bad:
        sys.exit("그림의 글이 겹침\n" + "\n".join(bad))


if __name__ == "__main__":
    main()
