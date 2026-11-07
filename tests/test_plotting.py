import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from jslr import plotting as P


def test_dark_twin_uses_slide_colours_and_background(tmp_path):
    fig, ax = plt.subplots()
    bar = ax.bar([0, 1], [1, 2], color="#2a78d6")
    pts = ax.scatter([0, 1], [1, 2], color="#eb6834")
    (line,) = ax.plot([0, 1], [0, 1], color="#2a78d6")
    other = ax.bar([2], [1], color="#6250d6")                 # not a slide colour: kept
    ax.set_title("title")
    path = tmp_path / "f.png"
    fig.savefig(path)
    dark = P.save_dark(fig, path)
    assert dark.name == "f_dark.png" and dark.exists()
    assert matplotlib.colors.to_hex(bar.patches[0].get_facecolor()).lower() == "#1fa595"
    assert matplotlib.colors.to_hex(pts.get_facecolor()[0]).lower() == "#d9772b"
    assert matplotlib.colors.to_hex(line.get_color()).lower() == "#1fa595"
    assert matplotlib.colors.to_hex(other.patches[0].get_facecolor()).lower() == "#6250d6"
    assert matplotlib.colors.to_hex(fig.get_facecolor()).lower() == "#16212e"
    assert matplotlib.colors.to_hex(ax.title.get_color()).lower() == "#e6edf3"
    plt.close(fig)
