"""The ill-conditioned MSA cubic root in LAL, and its effect on the ripple-LAL mismatch.

`plot_root_gap`: float64 error of the root gap against m, the elliptic parameter of Eq. 25 of
arXiv:1703.03967 (the dimensionless separation of the two upper roots), for LAL's
trigonometric formula and ripple's deflated cubic, against 100-digit roots.

`plot_lal_roots`: ripple against LAL, compared with ripple against ripple with the spin-cubic roots
taken from LAL's formula, and everything ripple derives from them. Nothing is fitted, and LAL is
not called here.
"""

import matplotlib.pyplot as plt
import numpy as np

from scripts.shared.paths import paper_config
from scripts.shared.plot_style import INK, apply_style, save
from scripts.shared.results import read


def clip(values):
    """Exact zeros are drawn at the smallest nonzero value of the axis."""
    values = np.asarray(values, float)
    return np.maximum(values, values[values > 0].min())


def plot_root_gap() -> None:
    probe = read(paper_config()["msa"]["root_gap"]).query("ok")
    u = 2.0**-53
    m = probe.rho.to_numpy()
    fig, ax = plt.subplots(figsize=(8, 6))
    for column, color, label in (
        ("gap_err_trig", "#e34948", "LAL"),
        ("gap_err_defl", "#2a78d6", "ripple"),
    ):
        ax.scatter(m, clip(probe[column]), s=7, color=color, alpha=0.7, lw=0, label=label)
    line = np.geomspace(m.min(), m.max(), 50)
    ax.plot(line, 4 / 27 * u / line**2, color=INK, lw=1.2, ls="--", label=r"$\frac{4}{27}\,u/m^2$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(ls="--", alpha=0.5)
    ax.set_xlabel(r"$m = (S_+^2 - S_-^2)\,/\,(S_+^2 - S_3^2)$")
    ax.set_ylabel(r"$|R_m/R^{\text{mpmath}}_m| - 1$")
    ax.legend(fontsize=16, markerscale=3)
    save(fig, "msa_root_gap", dpi=200)


def plot_lal_roots() -> None:
    table = read(paper_config()["msa"]["lal_roots"]).query("ok")
    x, y = clip(table.mm_std), clip(table.mm_roots)
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    ax.scatter(x, y, s=10, alpha=0.8, lw=0)
    limits = (min(x.min(), y.min()) / 2, 2 * max(x.max(), y.max()))
    ax.plot(limits, limits, color="k", ls=":", lw=2, alpha=0.9)
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
    ax.set_xlabel(r"$1 - \mathcal{M}_{\text{ripple-LAL}}$", fontsize=19)
    ax.set_ylabel(r"$1 - \mathcal{M}_{\text{ripple-ripple}}$ (LAL roots)", fontsize=19)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", ls="--", alpha=0.6)
    fig.tight_layout()
    save(fig, "msa_ripple_ripple_lal_roots_vs_lal", dpi=200)


if __name__ == "__main__":
    apply_style()
    plot_root_gap()
    plot_lal_roots()
