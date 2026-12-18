"""The GW170817 posterior from bilby (dynesty, LAL) and jim (BlackJAX NS-AW, ripple).

A corner plot of M_c, q, chi_eff, chi_p, the two tidal combinations, theta_JN and d_L, with the
sky position on an all-sky map and a zoom on it. Reads the outputs of the two samplers, which are
not part of the figure data, so `scripts.reproduce_paper` does not run this script:

    python -m scripts.figures.plot_gw170817
"""

import json

import corner
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator

from scripts.shared.paths import OUTDIR
from scripts.shared.plot_style import GRID, INK, MUTED, apply_style, save

LABEL = "GW170817_XP_NRTidalv3"
NAME = "GW170817_BNS_prec_comp_corner_smooth_interesting_posteriorV2"

BILBY_COLOR = "#2a78d6"
JIM_COLOR = "#bb2727"

# jim's names of the sampled parameters -> bilby's, where they differ.
JIM_TO_BILBY = {"M_c": "chirp_mass", "q": "mass_ratio", "d_L": "luminosity_distance"}
SAMPLED = ["M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "lambda_1", "lambda_2",
           "theta_jn", "d_L", "ra", "dec"]
PANELS = {
    "M_c": r"$\mathcal{M}_c$ [$\mathrm{M}_\odot$]",
    "q": r"$q$",
    "chi_eff": r"$\chi_\mathrm{eff}$",
    "chi_p": r"$\chi_p$",
    "lambda_tilde": r"$\tilde{\Lambda}$",
    "delta_lambda_tilde": r"$\delta\tilde{\Lambda}$",
    "theta_jn": r"$\theta_{JN}$ [rad]",
    "d_L": r"$d_L$ [Mpc]",
}


def add_derived(p: dict) -> dict:
    """Add chi_eff, chi_p (Schmidt et al. 2015) and the tidal combinations; q = m2/m1 <= 1."""
    q = p["q"]
    m1 = p["M_c"] * (1 + q) ** 0.2 / q**0.6
    m2 = q * m1
    p["chi_eff"] = (m1 * p["a_1"] * np.cos(p["tilt_1"]) + m2 * p["a_2"] * np.cos(p["tilt_2"])) / (
        m1 + m2
    )
    p["chi_p"] = np.maximum(
        p["a_1"] * np.sin(p["tilt_1"]),
        (4 * q + 3) / (4 + 3 * q) * q * p["a_2"] * np.sin(p["tilt_2"]),
    )
    # Wade et al. 2014, Eqs. 5 and 6, as in bilby.gw.conversion.
    eta = m1 * m2 / (m1 + m2) ** 2
    total, difference = p["lambda_1"] + p["lambda_2"], p["lambda_1"] - p["lambda_2"]
    asymmetry = np.sqrt(np.maximum(1 - 4 * eta, 0))
    p["lambda_tilde"] = 8 / 13 * (
        (1 + 7 * eta - 31 * eta**2) * total + asymmetry * (1 + 9 * eta - 11 * eta**2) * difference
    )
    p["delta_lambda_tilde"] = 0.5 * (
        asymmetry * (1 - 13272 / 1319 * eta + 8944 / 1319 * eta**2) * total
        + (1 - 15910 / 1319 * eta + 32850 / 1319 * eta**2 + 3380 / 1319 * eta**3) * difference
    )
    return p


def read_posteriors() -> tuple[dict, dict]:
    bilby_path = OUTDIR / "pe" / "bilby" / f"{LABEL}_result.json"
    jim_path = OUTDIR / "pe" / "jim" / f"{LABEL}_samples.npz"
    for path in (bilby_path, jim_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; see study 4 in the README")
    content = json.loads(bilby_path.read_text())["posterior"]["content"]
    bilby = {name: np.asarray(content[JIM_TO_BILBY.get(name, name)], float) for name in SAMPLED}
    with np.load(jim_path) as samples:
        jim = {name: np.asarray(samples[name], float) for name in SAMPLED}
    return add_derived(bilby), add_derived(jim)


def corner_panels(bilby: dict, jim: dict):
    fig = None
    for samples, color in ((bilby, BILBY_COLOR), (jim, JIM_COLOR)):
        fig = corner.corner(
            np.column_stack([samples[name] for name in PANELS]),
            fig=fig,
            labels=list(PANELS.values()),
            color=color,
            plot_datapoints=False,
            hist_kwargs={"density": True},
            smooth=1.0,
            max_n_ticks=4,
        )
    axes = np.array(fig.axes).reshape(len(PANELS), len(PANELS))
    # M_c spans ~4e-4, where matplotlib would print an offset on top of the axis label.
    for ax in axes[:, list(PANELS).index("M_c")]:
        ax.xaxis.set_major_locator(MultipleLocator(1e-4))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    return fig, axes


def sky_panels(fig, axes, bilby: dict, jim: dict) -> None:
    """An all-sky map and a zoom on the posterior, in the empty upper triangle."""
    ndim = len(PANELS)

    # Mollweide map over rows 0-1, columns 3 to the last; anchored top-left (2:1 aspect).
    first, last = axes[0, 3].get_position(), axes[1, ndim - 1].get_position()
    ax_sky = fig.add_axes(
        [first.x0, last.y0 - 0.01, last.x1 - first.x0, first.y1 - last.y0 - 0.01],
        projection="mollweide",
    )
    ax_sky.set_anchor("NW")

    # Square zoom in the right-hand columns, below the map.
    left = axes[0, ndim - 3].get_position().x0 + 0.45 * axes[0, ndim - 3].get_position().width
    right = axes[0, ndim - 1].get_position().x1
    width = 0.7 * (right - left)
    height = width * fig.get_figwidth() / fig.get_figheight()
    box = axes[2, ndim - 1].get_position()
    top = box.y1 - 0.15 * box.height
    ax_zoom = fig.add_axes([right - width, top - height, width, height])

    posteriors = [(np.column_stack([s["ra"], s["dec"]]), color)
                  for s, color in ((bilby, BILBY_COLOR), (jim, JIM_COLOR))]
    # Frame the 5-95 % range of both runs together, padded by a quarter on each side.
    low, high = np.percentile(np.vstack([sky for sky, _ in posteriors]), [5, 95], axis=0)
    pad = 0.25 * (high - low)
    (ra0, ra1), (dec0, dec1) = zip(low - pad, high + pad)

    # All-sky map with RA increasing leftwards, centred on 12h: x = pi - ra.
    # corner.hist2d sets the limits, which geographic axes refuse.
    ax_sky.set_xlim = ax_sky.set_ylim = lambda *args, **kwargs: None
    x0, x1, y0, y1 = np.pi - ra1, np.pi - ra0, dec0, dec1
    for sky, color in posteriors:
        corner.hist2d(np.pi - sky[:, 0], sky[:, 1], ax=ax_sky, color=color,
                      range=[(x0, x1), (y0, y1)], bins=40, plot_datapoints=False, smooth=1.0)
    ax_sky.grid(True, color=GRID, lw=0.8)
    ax_sky.set_axisbelow(True)
    degrees = np.arange(-150, 151, 30)
    ax_sky.set_xticks(np.deg2rad(degrees))
    ax_sky.set_xticklabels([f"{(180 - d) / 15:g}h" for d in degrees], color=MUTED, fontsize=12)
    ax_sky.tick_params(axis="y", labelcolor=MUTED, labelsize=12)
    for spine in ax_sky.spines.values():
        spine.set_edgecolor(MUTED)
    ax_sky.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=INK, lw=1.2)

    zoom = [tuple(np.rad2deg([ra0, ra1])), tuple(np.rad2deg([dec0, dec1]))]
    for sky, color in posteriors:
        corner.hist2d(*np.rad2deg(sky).T, ax=ax_zoom, color=color, range=zoom, bins=40,
                      plot_datapoints=False, smooth=1.0)
    ax_zoom.set_xlim(zoom[0][::-1])  # RA increases leftwards, as on the map
    ax_zoom.set_ylim(zoom[1])
    ax_zoom.set_xlabel(r"$\alpha$ [deg]")
    ax_zoom.set_ylabel(r"$\delta$ [deg]")
    ax_zoom.tick_params(labelsize=14)
    ax_zoom.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax_zoom.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax_zoom.grid(True, color=GRID, lw=0.8)
    ax_zoom.set_axisbelow(True)
    for spine in ax_zoom.spines.values():
        spine.set_edgecolor(INK)
        spine.set_linewidth(1.2)

    # From the right-hand corners of the box on the map to the left-hand corners of the zoom.
    for y_box, y_zoom in ((y1, 1.0), (y0, 0.0)):
        fig.add_artist(ConnectionPatch(
            xyA=(x1, y_box), coordsA=ax_sky.transData, axesA=ax_sky,
            xyB=(0.0, y_zoom), coordsB=ax_zoom.transAxes, axesB=ax_zoom,
            color=INK, lw=0.8, ls=":",
        ))


def main() -> None:
    apply_style(label_size=20, tick_size=14)
    bilby, jim = read_posteriors()
    fig, axes = corner_panels(bilby, jim)
    sky_panels(fig, axes, bilby, jim)
    fig.legend(
        handles=[
            Line2D([0], [0], color=BILBY_COLOR, lw=2, label="dynesty"),
            Line2D([0], [0], color=JIM_COLOR, lw=2, label="Blackjax\nNS-AW"),
        ],
        loc="upper right",
        frameon=False,
        labelcolor=INK,
        fontsize=30,
    )
    save(fig, NAME)


if __name__ == "__main__":
    main()
