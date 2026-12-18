"""Styles and figure output shared by the figure scripts."""

import matplotlib.pyplot as plt

from scripts.shared.paths import PLOTS_DIR

INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#ffffff"


def apply_style(label_size: int = 24, tick_size: int = 16) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 12,
            "axes.titlesize": 20,
            "axes.labelsize": label_size,
            "xtick.labelsize": tick_size,
            "ytick.labelsize": tick_size,
            "legend.fontsize": 12,
            "figure.titlesize": 22,
        }
    )


def clean_axes(ax) -> None:
    """Hide the top and right spines and mute the others."""
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=MUTED, which="both", labelcolor=INK)
    ax.set_axisbelow(True)


def power_of_ten(axis) -> None:
    """Label an axis that holds log10 values as 10^Y, at integer ticks."""
    axis.set_major_locator(plt.MaxNLocator(integer=True))
    axis.set_major_formatter(plt.FuncFormatter(lambda v, _: rf"$10^{{{int(round(v))}}}$"))


def save(fig, name: str, dpi: int = 300) -> None:
    """Write <name>.png and <name>.pdf, then close the figure."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        path = PLOTS_DIR / f"{name}.{extension}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"wrote {path}")
    plt.close(fig)
