"""글 겹침 검사가 겹친 글만 잡는지."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figcheck import overlaps  # noqa: E402


def _fig(x):
    fig, ax = plt.subplots()
    ax.set_axis_off()                       # 안 보이는 눈금 글은 세지 않는다
    ax.text(0.0, 0.0, "blue line", fontsize=20)
    ax.text(x, 0.0, "title", fontsize=20)
    return fig


def test_겹친_글만_잡는다():
    assert overlaps(_fig(0.1)) == [("blue line", "title")]
    assert overlaps(_fig(0.7)) == []
    plt.close("all")
