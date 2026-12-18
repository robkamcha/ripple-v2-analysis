"""Merge ripple and LAL timing results into one comparison table and figure.

Reads every ``*_ripple.json`` and ``*_lal.json`` under ``results/``, pairs them by
waveform, and writes ``results/comparison.json`` plus, unless ``--no-plot``,
``figures/timing_ripple_vs_lal.{png,pdf}``.

Two speedups are reported per waveform, and they answer different questions:

- ``speedup_vs_lal_single_core`` -- one GPU against one CPU core. This is the
  implementation-level comparison.
- ``speedup_vs_lal_wall`` -- one GPU against the whole CPU node LAL actually ran on.
  This is the practical one, and is smaller by roughly the thread count.

Both jobs record a fingerprint of their parameter arrays; a mismatch means the two
backends did not evaluate the same waveforms and the ratio is meaningless, so it is
reported as a warning rather than silently averaged away.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT.parent / "figures"

# The three slots used here are taken in fixed order and are validated
# colourblind-safe against a light surface (worst adjacent pair dE 9.2 deutan).
PALETTE = [
    "#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7",
    "#e34948", "#e87ba4", "#eb6834", "#17becf", "#8c5a2b", "#6d6a63",
]
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#ffffff"

RIPPLE_COLOR = PALETTE[0]   # blue
LAL_WALL_COLOR = PALETTE[7]  # orange
LAL_CORE_COLOR = PALETTE[1]  # aqua


def load(results_dir: Path, pattern: str) -> dict[str, dict]:
    """Load result JSONs matching ``pattern``, keyed by waveform name."""
    out = {}
    for path in sorted(results_dir.rglob(pattern)):
        data = json.loads(path.read_text())
        out[data["waveform"]] = data
    return out


def compare(ripple: dict, lal: dict) -> list[dict]:
    """Pair results by waveform and compute speedups."""
    rows = []
    for name in sorted(set(ripple) & set(lal)):
        r, l = ripple[name], lal[name]
        r_total = r["mean_execution_time_s"]

        # Scale LAL to the same N if the two jobs used different counts, or if the
        # LAL run was truncated by its time budget.
        n_ripple = r["n_waveforms"]
        n_lal = l["n_completed"]
        scale = n_ripple / n_lal
        lal_wall = l["total_wall_time_s"] * scale
        lal_core = l["aggregate_cpu_time_s"] * scale

        rows.append({
            "waveform": name,
            "n_waveforms": n_ripple,
            "duration_s": r["duration"],
            # Results written before the tag existed lack it; rebuild it from the duration.
            "duration_tag": r.get("duration_tag") or f"T{r['duration']:g}",
            "n_frequency_bins": r["n_frequency_bins"],
            "params_match": r["params_fingerprint"] == l["params_fingerprint"],
            # Parameters do not depend on the segment length, so the fingerprint
            # cannot catch a duration mismatch -- check it separately.
            "grid_match": (r["duration"] == l["duration"]
                           and r["minimum_frequency"] == l["minimum_frequency"]
                           and r["maximum_frequency"] == l["maximum_frequency"]),
            "lal_scaled_from_n": n_lal if scale != 1.0 else None,
            "ripple_device": r["device_name"],
            "ripple_precision": r["precision"],
            "ripple_total_s": r_total,
            "ripple_per_waveform_ms": r["time_per_waveform_ms"],
            "ripple_waveforms_per_second": r["waveforms_per_second"],
            "lal_cpu_model": l["cpu_model"],
            "lal_n_threads": l["n_threads"],
            "lal_executor": l.get("executor", "thread"),  # older results are thread pools
            "lal_hostname": l.get("hostname"),
            "lal_wall_s": lal_wall,
            "lal_single_core_s": lal_core,
            "lal_wall_per_waveform_ms": l["wall_time_per_waveform_ms"],
            "lal_single_core_per_waveform_ms": l["single_core_time_per_waveform_ms"],
            "lal_parallel_efficiency": l["parallel_efficiency"],
            "speedup_vs_lal_wall": lal_wall / r_total,
            "speedup_vs_lal_single_core": lal_core / r_total,
        })
    return rows


def style_axis(ax, xlabel: str) -> None:
    ax.set_xscale("log")
    ax.set_xlabel(xlabel, color=INK)
    ax.grid(True, which="major", axis="x", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", axis="x", color=GRID, linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def plot(rows: list[dict], figures_dir: Path, figure_name: str = "timing_ripple_vs_lal") -> Path:
    """Draw a dumbbell plot of the three runtimes per waveform.

    Dots on a log axis rather than bars: the runtimes span several orders of
    magnitude, and once the axis is logarithmic a bar's *length* no longer encodes
    its value proportionally. Position still does.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    names = [r["waveform"] for r in rows]
    # Segment length varies by source class (32 s BBH, 128 s BNS) and drives the
    # bin count, so it belongs on the tick: without it the rows look directly
    # comparable when they are not.
    tick_labels = [f"{r['waveform']}  ({r['duration_tag']})" for r in rows]
    y = np.arange(len(names))
    threads = rows[0]["lal_n_threads"]
    device = rows[0]["ripple_device"]
    device_label = f"{device} GPU" if device.lower() != "cpu" else "CPU"

    fig, ax = plt.subplots(figsize=(10, 0.34 * len(names) + 2.4), facecolor=SURFACE)

    # Fixed slot order; never cycled.
    series = [
        (f"ripple, {device_label}", "ripple_total_s", RIPPLE_COLOR, "o"),
        (f"LAL, {threads} CPU cores", "lal_wall_s", LAL_WALL_COLOR, "s"),
        ("LAL, 1 CPU core", "lal_single_core_s", LAL_CORE_COLOR, "D"),
    ]

    # Connector first, so the markers sit on top of it.
    for i, r in enumerate(rows):
        values = [r[key] for _, key, _, _ in series]
        ax.plot([min(values), max(values)], [i, i], color=GRID, linewidth=2, zorder=1)

    for label, key, color, marker in series:
        ax.plot(
            [r[key] for r in rows], y,
            linestyle="none", marker=marker, markersize=9,
            color=color, markeredgecolor=SURFACE, markeredgewidth=2,
            label=label, zorder=3,
        )

    # Direct-label the three series on the top row only; the legend carries the
    # rest. A label on every point would bury the data.
    for label, key, color, _ in series:
        ax.annotate(
            label, (rows[0][key], 0), textcoords="offset points", xytext=(0, 13),
            ha="center", fontsize=8, color=color, zorder=4,
        )

    # Speedup against a single core, at the right end of each row.
    for i, r in enumerate(rows):
        ax.annotate(
            f"  {r['speedup_vs_lal_single_core']:,.0f}x",
            (r["lal_single_core_s"], i), textcoords="offset points", xytext=(8, 0),
            va="center", fontsize=8, color=MUTED,
        )

    ax.set_yticks(y, tick_labels, color=INK)
    ax.set_ylim(len(names) - 0.5, -1.0)  # extra headroom for the direct labels

    counts = {r["n_waveforms"] for r in rows}
    n_label = f"{counts.pop():,}" if len(counts) == 1 else "N"
    style_axis(ax, f"Time to evaluate {n_label} waveforms (s)")
    ax.set_title(
        "Waveform evaluation runtime: ripple on GPU vs LAL on CPU",
        color=INK, loc="left", pad=16,
    )

    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
        labelcolor=INK,
    )
    fig.tight_layout()

    figures_dir.mkdir(parents=True, exist_ok=True)
    out_base = figures_dir / figure_name
    for ext in ("png", "pdf"):
        fig.savefig(out_base.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument(
        "--results-dir", default=str(RESULTS_DIR),
        help="Directory searched recursively for *_ripple.json and *_lal.json",
    )
    parser.add_argument(
        "--lal-dir", default=None,
        help="Search this directory for the LAL results instead (e.g. results_workstation)",
    )
    parser.add_argument(
        "--lal-pattern", default="*_lal.json",
        help="Glob for LAL results, e.g. '*_lal_workstation.json'",
    )
    parser.add_argument(
        "--figure-name", default="timing_ripple_vs_lal",
        help="Figure basename; change it so a committed figure is not overwritten",
    )
    parser.add_argument("--figures-dir", default=str(FIGURES_DIR))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output = Path(args.output) if args.output else results_dir / "comparison.json"

    ripple = load(results_dir, "*_ripple.json")
    lal = load(Path(args.lal_dir) if args.lal_dir else results_dir, args.lal_pattern)
    if not ripple or not lal:
        raise SystemExit(
            f"Need both backends' results under {results_dir} "
            f"(found {len(ripple)} ripple, {len(lal)} lal)."
        )

    rows = compare(ripple, lal)
    if not rows:
        raise SystemExit("No waveform was timed by both backends.")

    for row in rows:
        if not row["params_match"]:
            print(
                f"WARNING: {row['waveform']} parameter fingerprints differ between "
                f"backends -- the two runs used different seeds, and the reported "
                f"speedup is not a like-for-like comparison."
            )
        if not row["grid_match"]:
            print(
                f"WARNING: {row['waveform']} frequency grids differ between backends "
                f"(ripple {ripple[row['waveform']]['duration']} s vs LAL "
                f"{lal[row['waveform']]['duration']} s) -- cost scales with the number "
                f"of frequency bins, so the speedup is not meaningful."
            )
        if row["lal_scaled_from_n"]:
            print(
                f"NOTE: {row['waveform']} LAL result scaled from "
                f"{row['lal_scaled_from_n']:,} to {row['n_waveforms']:,} waveforms."
            )

    only_ripple = sorted(set(ripple) - set(lal))
    only_lal = sorted(set(lal) - set(ripple))
    if only_ripple:
        print(f"NOTE: ripple-only results (no LAL pair): {', '.join(only_ripple)}")
    if only_lal:
        print(f"NOTE: LAL-only results (no ripple pair): {', '.join(only_lal)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"comparisons": rows}, indent=2))
    print(f"Wrote {output}")

    for row in rows:
        print(
            f"  {row['waveform']:<26} {row['duration_tag']:>5} | "
            f"ripple {row['ripple_total_s']:>9.2f} s | "
            f"LAL {row['lal_wall_s']:>10.1f} s wall / {row['lal_single_core_s']:>11.1f} s "
            f"1-core | {row['speedup_vs_lal_single_core']:>8,.0f}x"
        )

    if not args.no_plot:
        out_base = plot(rows, Path(args.figures_dir), args.figure_name)
        print(f"Wrote {out_base}.png and {out_base}.pdf")


if __name__ == "__main__":
    main()
