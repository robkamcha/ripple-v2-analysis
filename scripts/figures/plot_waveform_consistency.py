"""ripple against LAL: mismatch per waveform model, and per mode for the higher-mode models."""

import json

import matplotlib.pyplot as plt
import numpy as np

from scripts.shared.paths import input_path, paper_config
from scripts.shared.plot_style import (
    GRID,
    INK,
    MUTED,
    SURFACE,
    apply_style,
    clean_axes,
    power_of_ten,
    save,
)
from scripts.shared.results import log_loss, mean_pol, waveform_run

GROUP_COLORS = {"bbh": "#2a78d6", "bns": "#1baf7a", "nsbh": "#eda100"}
MODEL_COLORS = {"IMRPhenomHM": "#dd8725", "IMRPhenomXHM": "#5CE3F5", "IMRPhenomXPHM": "#be24c4"}
MODES = {
    "IMRPhenomHM": ["21", "22", "32", "33", "43", "44"],
    "IMRPhenomXHM": ["21", "22", "32", "33", "44"],
    "IMRPhenomXPHM": ["21", "22", "32", "33", "44"],
}
YLABEL = r"$1 - \mathcal{M}_{\text{ripple - LAL}}$"


def box(ax, data, position, color):
    artists = ax.boxplot(
        [data],
        positions=[position],
        widths=0.6,
        patch_artist=True,
        showfliers=True,
        flierprops={"markersize": 2, "markeredgecolor": "none", "alpha": 0.3},
        medianprops={"color": INK},
        whiskerprops={"color": MUTED},
        capprops={"color": MUTED},
    )
    artists["boxes"][0].set(facecolor=color, edgecolor=color, alpha=0.75)
    artists["fliers"][0].set_markerfacecolor(color)


def grid(ax):
    ax.grid(True, which="major", axis="y", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", axis="y", color=GRID, linewidth=0.4, alpha=0.5)
    clean_axes(ax)


def plot_by_waveform() -> None:
    config = paper_config()["waveforms"]
    series = [(model, group) for group in GROUP_COLORS for model in config[group]]
    fig, ax = plt.subplots(figsize=(15, 7), facecolor=SURFACE)
    for position, (model, group) in enumerate(series):
        df = waveform_run(config["model_runs"].get(model, "default"), model)
        box(ax, log_loss(mean_pol(df["ol_p"], df["ol_c"])), position, GROUP_COLORS[group])

    power_of_ten(ax.yaxis)
    ax.set_xticks(np.arange(len(series)))
    ax.set_xticklabels([model for model, _ in series], rotation=40, ha="right", color=INK)
    ax.set_ylabel(YLABEL, color=INK)
    grid(ax)
    span = dict(xmin=-0.5, xmax=len(series) - 0.5, linewidth=1.3, alpha=0.7)
    ax.hlines(y=-16, color="k", linestyle="--", **span)
    ax.hlines(y=-6, color="r", linestyle="-.", **span)
    fig.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()],
        labels=[group.upper() for group in GROUP_COLORS],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        frameon=False,
        labelcolor=INK,
        fontsize=16,
    )
    fig.tight_layout()
    save(fig, "mismatch_by_waveform")


def mode_loss(model: str, mode: str):
    directory = paper_config()["modes"]
    data = json.loads(input_path(f"{directory}/lal_{model}_{mode}.json").read_text())
    return mean_pol(data["overlap_loss_p"], data["overlap_loss_c"])


def plot_by_mode() -> None:
    all_modes = sorted({mode for modes in MODES.values() for mode in modes})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True, facecolor=SURFACE)
    for ax, mode in zip(axes.flat, all_modes):
        for slot, (model, modes) in enumerate(MODES.items()):
            if mode in modes:
                box(ax, log_loss(mode_loss(model, mode)), slot, MODEL_COLORS[model])
        ax.set_title(rf"$(\ell, m) = ({mode[0]}, {mode[1]})$", color=INK, fontsize=18)
        ax.set_xlim(-0.7, len(MODES) - 0.3)
        ax.set_xticks([])
        grid(ax)
    for ax in axes.flat[len(all_modes) :]:
        ax.set_visible(False)

    power_of_ten(axes[0, 0].yaxis)
    for ax in axes[:, 0]:
        ax.set_ylabel(YLABEL, color=INK)
    fig.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in MODEL_COLORS.values()],
        labels=list(MODEL_COLORS),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=len(MODEL_COLORS),
        frameon=False,
        labelcolor=INK,
        fontsize=18,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=3, w_pad=3)
    save(fig, "mismatch_by_mode")


if __name__ == "__main__":
    apply_style(label_size=20, tick_size=14)
    plot_by_waveform()
    plot_by_mode()
