"""CDFs of the ripple-LAL differences that come from autodiff against LAL's finite differences.

Top: the Pv2 models, unmaximised overlap loss and loss maximised over t_c and phi_c.
Bottom: XHM and XPHM, with all modes and with the (3,2) mode removed.

All curves of the bottom panel are against LAL with multibanding off. The solid ones show the worse
polarisation, the "no (3,2)" ones the mean of the two.
"""

import matplotlib.pyplot as plt
import numpy as np

from scripts.shared.plot_style import (
    GRID,
    INK,
    SURFACE,
    apply_style,
    clean_axes,
    power_of_ten,
    save,
)
from scripts.shared.results import LOSS_FLOOR, mean_pol, waveform_run

THICK, THIN = 3, 1.8


def maximised(model):
    """(unmaximised, maximised) losses from the run that records both."""
    df = waveform_run("maximised_olmax", model)
    return mean_pol(df["ol_p"], df["ol_c"]), mean_pol(df["mmol_p"], df["mmol_c"])


def all_modes(model):
    df = waveform_run("patched", model)
    return np.maximum(df["ol_dist_p"], df["ol_dist_c"]).to_numpy()


def without_32(model):
    df = waveform_run("patched", f"{model}_no32")
    return mean_pol(df["ol_p"], df["ol_c"])


def main() -> None:
    pv2, pv2_max = maximised("IMRPhenomPv2")
    nrt, nrt_max = maximised("IMRPhenomPv2_NRTidalv2")
    # (values, legend label or None, colour, linestyle, linewidth), one list per panel
    panels = [
        [
            (pv2, "Pv2", "lightseagreen", "-", THICK),
            (pv2_max, None, "lightseagreen", "--", THICK),
            (nrt, "Pv2_NRTv2", "tab:purple", "-", THIN),
            (nrt_max, None, "tab:purple", "--", THIN),
        ],
        [
            (all_modes("IMRPhenomXHM"), "XHM", "#5CE3F5", "-", THICK),
            (without_32("IMRPhenomXHM"), None, "#5CE3F5", "--", THICK),
            (all_modes("IMRPhenomXPHM"), "XPHM", "#be24c4", "-", THIN),
            (without_32("IMRPhenomXPHM"), None, "#be24c4", "--", THIN),
        ],
    ]
    fig, axes = plt.subplots(2, 1, figsize=(7, 10), sharex=True, facecolor=SURFACE)
    for ax, curves in zip(axes, panels):
        for values, label, color, linestyle, linewidth in curves:
            ax.ecdf(
                np.log10(np.clip(values, LOSS_FLOOR, None)),
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
            )
        power_of_ten(ax.xaxis)
        ax.set_ylim(0, 1.02)
        ax.grid(True, which="major", color=GRID, linewidth=0.8)
        clean_axes(ax)
        ax.set_ylabel("CDF", color=INK)
    axes[1].set_xlabel(r"$1 - \mathcal{M}_{\text{ripple - LAL}}$", color=INK)

    legends = [
        ("maximised match", "upper left", (0.15, 0.98)),
        ("no (3,2)", "upper right", (0.99, 0.98)),
    ]
    for ax, (dashed, loc, anchor) in zip(axes, legends):
        handles, labels = ax.get_legend_handles_labels()
        handles.append(plt.Line2D([], [], color="black", linestyle="--", linewidth=2))
        ax.legend(
            handles,
            labels + [dashed],
            loc=loc,
            bbox_to_anchor=anchor,
            labelcolor=INK,
            fontsize=16,
        )
    fig.tight_layout()
    save(fig, "ad_fd_mismatch_cdf_vertical")


if __name__ == "__main__":
    apply_style(label_size=20, tick_size=14)
    main()
