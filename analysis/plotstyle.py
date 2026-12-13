"""Shared figure style for the report and poster (all persons).

Codifies the convention A's figures set (analysis/rq3_speedup.py, analysis/train_curves.py):
**colour = engine** — vLLM blue, SparseSpec orange, everywhere. Other encodings never reuse
those hues:
  * the speculation-off SparseSpec engine is aqua;
  * reference / noise-floor rows are muted grey;
  * the rollout phase is a tint of the arm's colour: full batch = solid, tail = light tint
    (so a stacked bar keeps its engine identity);
  * a second condition of the same arm (e.g. T = 0.65 vs T = 1.0) changes the line style or
    marker, not the hue.
Text and axes use INK / MUTED / GRID, never a series colour. Palette: categorical slots 1-3
(blue, orange, aqua) of the dataviz reference palette, light mode; in that order they pass its
colour-vision-deficiency gates. Identity is never colour alone: every figure also labels arms.

    from analysis import plotstyle as ps      # scripts run as `PYTHONPATH=. python analysis/x.py`
    ax.bar(x, y, color=ps.ARM["SparseSpec"]); ps.style(ax); ps.save(fig, "rq1_something")
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"

VLLM, SPARSESPEC, SPEC_OFF = "#2a78d6", "#eb6834", "#1baf7a"
ARM = {"vLLM": VLLM, "SparseSpec": SPARSESPEC, "SparseSpec, no spec.": SPEC_OFF}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"
BAND = "#eef4fb"  # equivalence-margin / CI band fill


def tint(hex_color: str, amount: float = 0.55) -> str:
    """Mix a colour with white; amount 0 = unchanged, 1 = white. Tail phase uses 0.55."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    mix = lambda c: round(c + (255 - c) * amount)  # noqa: E731
    return "#{:02x}{:02x}{:02x}".format(mix(r), mix(g), mix(b))


def phase_colors(arm: str) -> tuple[str, str]:
    """(full-batch colour, tail colour) for an arm."""
    c = ARM[arm]
    return c, tint(c)


def style(ax, grid_axis: str = "y", labelsize: float | None = None) -> None:
    """A's axis style: no top/right spines, muted spines and ticks, light grid behind the data."""
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    kw = {"labelsize": labelsize} if labelsize else {}
    ax.tick_params(colors=MUTED, labelcolor=INK, **kw)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(ax, text: str, **kw) -> None:
    ax.set_title(text, loc="left", color=INK, **kw)


def save(fig, name: str, out_dir: Path | None = None) -> None:
    d = out_dir or FIG
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(d / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


POSTER_RC = {
    "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5, "legend.fontsize": 12.5, "axes.linewidth": 1.1, "lines.linewidth": 2.6,
    "lines.markersize": 8, "pdf.fonttype": 42,
    # Latin Modern Sans (analysis/fonts/, GUST Font License) to match the poster's lmodern text;
    # DejaVu Sans is the fallback for any glyph it lacks. Registered in poster_rc().
    "font.family": ["Latin Modern Sans", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
}
FONT_DIR = Path(__file__).resolve().parent / "fonts"


@contextmanager
def poster_rc():
    """Larger type and lines for figures drawn about 7 in wide and shown about 10 in wide."""
    from matplotlib import font_manager

    for f in sorted(FONT_DIR.glob("*.otf")):
        font_manager.fontManager.addfont(str(f))
    with plt.rc_context(POSTER_RC):
        yield
