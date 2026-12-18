"""Tidal models against the 18 TEOBResumS-NR hybrids of the CoRe database (Hyb:0001-0018)."""

import matplotlib.pyplot as plt
import pandas as pd

from scripts.shared.paths import paper_config
from scripts.shared.plot_style import apply_style, save
from scripts.shared.results import read

SERIES = [
    ("IMRPhenomXAS_NRTidalv3", "tab:green", "o"),
    ("IMRPhenomD_NRTidalv2", "tab:orange", "s"),
    ("IMRPhenomPv2_NRTidalv2", "tab:purple", "D"),
    ("TaylorF2", "tab:blue", "v"),
]


def load() -> pd.DataFrame:
    """ripple mismatch per hybrid (rows) and model (columns)."""
    tables = pd.concat([read(name) for name in paper_config()["nr"]["hybrids"]])
    columns = {}
    for model, *_ in SERIES:
        rows = tables[(tables["model"] == model) & (tables["nr_modes"] == "22")]
        flagged = rows[rows["ripple_lal_flag"].notna()]
        if len(flagged):
            print(f"WARNING: {len(flagged)} rows of {model} where ripple and LAL disagree")
        columns[model] = rows.set_index("nr_id")["mismatch_opt"]
    summary = pd.DataFrame(columns)
    if summary.isna().any().any():
        raise ValueError("the models were not scored on the same set of hybrids")
    return summary.sort_index().reset_index(drop=True)


def main() -> None:
    summary = load()
    fig, ax = plt.subplots(figsize=(8, 6))
    for model, color, marker in SERIES:
        ax.scatter(
            summary.index,
            summary[model],
            marker=marker,
            label=model,
            c=color,
            alpha=0.7,
            s=40,
            zorder=2,
        )
    # dividers and names for the equal-mass, unequal-mass and spinning hybrids
    bottom, top = ax.get_ylim()
    top += 5e-3  # top of the dividers, also the top of the axes
    for x, text in ((1.2, "equal mass"), (6.65, "unequal mass"), (13.8, "spinning")):
        ax.text(x, 1.2e-2, text, color="k", alpha=0.8, va="center", ha="left")
    for x in (5.5, 11.5):
        ax.vlines(x, ymin=bottom, ymax=top, ls="--", color="k", alpha=0.7)

    ax.set_yscale("log")
    ax.set_ylim(top=top)
    ax.set_xlabel("TEOBResumS-NR Hybrid index", fontsize=18)
    ax.set_ylabel(r"$1 - \mathcal{M}_{\text{Phenom - HybNR}}$")
    ax.set_xticks(ticks=summary.index, labels=summary.index + 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=15)
    ax.grid(ls="--", alpha=0.7)
    save(fig, "TEOBResumS-NR_hybrids_ripple_vs_LAL_mismatch_stacked")


if __name__ == "__main__":
    apply_style()
    main()
