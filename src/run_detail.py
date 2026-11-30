"""개략 모델 → 상세도 수준 자동 상세화.

python src/run_detail.py 출력폴더 [개략모델.json | 개략모델.3dm]

입력을 주지 않으면 examples/개략모델_예제.json. 라이노에서는 레이어 '기둥' '보'(선),
'슬래브'(닫힌 폴리선), '외피'(세로 사각형 폴리선)로 그리면 된다.
환경변수: DT_SYSTEMS=강구조,CLT  DT_EXPRS=드러냄,숨김  DT_SIZE=1700 (그림 크기)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from detailing import export as E  # noqa: E402
from detailing import render as R  # noqa: E402
from detailing.engine import detail  # noqa: E402
from detailing.model import load, load_kb, systems, write_3dm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def node_box(det):
    """확대할 접합부: 외피가 있는 쪽 첫 기둥의 첫 층 보 높이."""
    cid = sorted(det.col)[0]
    c = det.col[cid]
    z = det.levels[0]
    x, y = c["xy"]
    return cid, (np.array([x - 1300, y - 1500, z - 1300]), np.array([x + 1500, y + 1500, z + 700]))


COLUMN_SIDE = {"핀플레이트", "노출 강재 행거 등판", "나이프 플레이트", "래그 스크루", "나사 (등판)"}
FLOOR = {"마감", "단열", "막", "채움"}


def node_parts(det, cid, parts):
    """접합 확대용: 바닥 마감층은 빼고, 보를 기둥에서 떼어 내 접합 철물이 보이게 한다."""
    from dataclasses import replace
    out = []
    dirs = {bid: d for bid, b in det.beam.items() for c, d in b["ends"] if c == cid}
    for p in parts:
        if p.cat in FLOOR and p.elem in det.slab or p.cat in ("유리", "스크린") or p.elem.startswith("W"):
            continue
        ex = p.explode.copy()
        if p.kind == "보" and p.elem in dirs:
            ex = ex + dirs[p.elem] * 900
        for bid, d in dirs.items():
            if p.elem == f"{cid}–{bid}" and p.kind not in COLUMN_SIDE:
                ex = ex + d * 450
        out.append(replace(p, explode=ex))
    return out


def main(out, src=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(src) if src else ROOT / "examples" / "개략모델_예제.json"
    m = load(src)
    write_3dm(m, out / "개략모델.3dm")
    syss = [s for s in os.environ.get("DT_SYSTEMS", ",".join(systems())).split(",") if s]
    exprs = [s for s in os.environ.get("DT_EXPRS", "드러냄,숨김").split(",") if s]
    size = int(os.environ.get("DT_SIZE", "1700"))
    summary = []
    for sysname in syss:
        kb = load_kb(sysname)
        for ex in exprs:
            t0 = time.time()
            det = detail(m, kb, ex)
            d = out / f"{sysname}_{ex}"
            d.mkdir(exist_ok=True)
            ps = R.select(det.parts, 350)
            sub = f"{m.name} · LOD 350 · 표현 목표 '{ex}'"
            R.sheet(ps, d / "분해_액소노메트릭.png", f"{sysname} · {ex}", sub + " · 분해", explode=1.0, size=size)
            R.sheet(ps, d / "조립_액소노메트릭.png", f"{sysname} · {ex}", sub + " · 조립", explode=0.0,
                    size=size, labels=False)
            cid, bx = node_box(det)
            inner = node_parts(det, cid, ps)
            R.sheet(inner, d / "확대_기둥보접합.png", f"{sysname} · {ex} · 기둥-보 접합",
                    f"{cid} 둘레, 외피를 빼고 안쪽에서 봄 · 분해", explode=0.7, box=bx, azim=38, elev=20,
                    size=size)
            R.sheet(ps, d / "확대_슬래브외피.png", f"{sysname} · {ex} · 슬래브-외피",
                    f"{cid} 둘레 · 분해", explode=0.6, box=bx, azim=-50, elev=26, size=size)
            stages = [("LOD 100 개략", R.select(det.parts, 100), 0), ("LOD 200 치수", R.select(det.parts, 200), 0),
                      ("LOD 300 단면·층구성", R.select(det.parts, 300), 0), ("LOD 350 접합·분해", ps, 1.0)]
            R.strip(stages, d / "LOD_단계.png", f"{sysname} · {ex} — 개략에서 상세로")
            n3 = E.write_3dm(det.parts, d / "상세.3dm")
            rows = E.write_bom(det.parts, d / "부품목록.csv")
            E.write_trace(det, d / "규칙기록.md", d / "규칙기록.json")
            summary.append((sysname, ex, len(ps), n3, len(rows), len(det.trace), time.time() - t0))
            print(f"{sysname}·{ex}: 부품 {len(ps)}종/묶음, 3dm 객체 {n3}, 목록 {len(rows)}줄, 규칙 {len(det.trace)}건 "
                  f"({time.time() - t0:.1f}초)")
    if len(summary) > 1:
        compare(out, syss, exprs)
    return summary


def compare(out, syss, exprs):
    """같은 개략 모델 → 체계 × 표현 목표별 기둥-보 접합 확대를 한 장에."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(syss), len(exprs), figsize=(7 * len(exprs), 6.5 * len(syss)), dpi=120,
                            facecolor="white", squeeze=False)
    for i, s in enumerate(syss):
        for j, e in enumerate(exprs):
            im = plt.imread(out / f"{s}_{e}" / "확대_기둥보접합.png")
            axs[i][j].imshow(im)
            axs[i][j].set_axis_off()
    fig.suptitle("같은 개략 모델 · 체계(행) × 표현 목표(열)", x=0.01, ha="left", fontsize=18)
    fig.tight_layout()
    fig.savefig(out / "체계_표현_비교.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
