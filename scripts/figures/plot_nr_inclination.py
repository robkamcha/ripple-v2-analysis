"""BBH mismatch CDFs against SXS at fixed inclinations of 0 and 60 deg.

Aligned-spin models are scored on the aligned-spin simulations and precessing models on the
precessing ones.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.shared.paths import paper_config
from scripts.shared.plot_style import apply_style, save
from scripts.shared.results import read

# legend name -> (model, NR mode content, colour)
MODELS = {
    "XAS": ("IMRPhenomXAS", "22", "#196412"),
    "XHM": ("IMRPhenomXHM", "hm", "#5CE3F5"),
    "XP": ("IMRPhenomXP", "22", "tab:red"),
    "XPHM": ("IMRPhenomXPHM", "hm", "#be24c4"),
    "D": ("IMRPhenomD", "22", "tab:gray"),
    "HM": ("IMRPhenomHM", "hm", "#dd8725"),
    "Pv2": ("IMRPhenomPv2", "22", "lightseagreen"),
}


def main() -> None:
    files = paper_config()["nr"]["inclination"]
    fig, axes = plt.subplots(2, 1, figsize=(6, 10), sharey=True)
    for ax, iota in zip(axes, (0, 60)):
        df = pd.concat([read(name.format(iota=iota)) for name in files])
        for name, (model, modes, color) in MODELS.items():
            rows = df[(df["model"] == model) & (df["nr_modes"] == modes)]
            # simulations that failed to load (error rows) have no mismatch and are dropped
            values = np.sort(rows["mismatch_opt"].dropna().values)
            # at 0 deg XAS and XHM coincide, so draw XHM dash-dotted over a thicker XAS
            style = dict(lw=2)
            if iota == 0 and name == "XAS":
                style = dict(lw=3)
            elif iota == 0 and name == "XHM":
                style = dict(lw=2, ls="-.")
            cdf = np.arange(1, len(values) + 1) / len(values)
            ax.plot(values, cdf, label=name, c=color, **style)
        ax.set_xscale("log")
        ax.set_title(rf"$\theta_{{\text{{JN}}}} = {iota}^\circ$")
        ax.grid(ls="--", alpha=0.7)
        ax.set_ylabel("CDF", fontsize=20)
    axes[1].set_xlabel(r"$1 - \mathcal{M}_{\text{Phenom - NR}}$")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        frameon=False,
        fontsize=16,
    )
    fig.tight_layout()
    save(fig, "nr_catalog_comparison_iota0_iota60")


if __name__ == "__main__":
    apply_style()
    main()
