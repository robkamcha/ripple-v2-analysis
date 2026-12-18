"""The paper's two tables and the numbers quoted in its text.

    plots/table_nsbh_nr.csv     IMRPhenomNSBH against the SXS NSBH simulations
    plots/table_speedup.csv     runtimes and speedup of ripple on a GPU over LALSuite on CPU

In the speedup table, ``speedup_vs_32_cores`` is the LAL wall time over the GPU time, and
``equivalent_cores`` is the CPU time summed over the LAL workers over the GPU time.
"""

import numpy as np

from scripts.benchmarks.timing_comparison.merge_results import compare, load
from scripts.shared.paths import OUTDIR, PLOTS_DIR, input_path, paper_config
from scripts.shared.results import mean_pol, read, waveform_run

SPEEDUP_COLUMNS = {
    "waveform": "waveform",
    "duration_s": "segment_s",
    "ripple_total_s": "gpu_runtime_s",
    "lal_wall_s": "lal_wall_s",
    "lal_single_core_s": "lal_cpu_s",
    "speedup_vs_lal_wall": "speedup_vs_32_cores",
    "speedup_vs_lal_single_core": "equivalent_cores",
}


def write(rows: list[dict], name: str) -> None:
    PLOTS_DIR.mkdir(exist_ok=True)
    lines = [",".join(rows[0])] + [",".join(str(value) for value in row.values()) for row in rows]
    (PLOTS_DIR / name).write_text("\n".join(lines) + "\n")
    print(f"wrote {PLOTS_DIR / name}")


def nsbh_table() -> None:
    table = read(paper_config()["nr"]["nsbh"]).sort_values("nr_id")
    rows = [
        {
            "nr_id": row.nr_id,
            "mismatch_ripple": row.mismatch_opt,
            "log10_mismatch_ripple": round(float(np.log10(row.mismatch_opt)), 2),
            "mismatch_lal": row.mismatch_lal_opt,
        }
        for row in table.itertuples()
    ]
    write(rows, "table_nsbh_nr.csv")


def speedup_table() -> None:
    config = paper_config()
    models = [model for group in ("bbh", "bns", "nsbh") for model in config["waveforms"][group]]
    runs = {}
    for side in ("gpu", "lal"):
        directory = OUTDIR / config["speed"][side]
        runs[side] = load(directory, "*_ripple.json" if side == "gpu" else "*_lal*.json")
        missing = sorted(set(models) - set(runs[side]))
        if missing:
            raise FileNotFoundError(f"{directory} has no timing for {', '.join(missing)}")
    by_model = {row["waveform"]: row for row in compare(runs["gpu"], runs["lal"])}
    rows = []
    for model in models:
        row = by_model[model]
        if not row["grid_match"]:
            raise ValueError(f"{model}: ripple and LAL were timed on different frequency grids")
        rows.append({new: row[old] for old, new in SPEEDUP_COLUMNS.items()})
    write(rows, "table_speedup.csv")


def text_numbers() -> None:
    xp = waveform_run("default", "IMRPhenomXP_NRTidalv3")
    loss = mean_pol(xp["ol_p"], xp["ol_c"])
    above = int((loss > 1e-6).sum())
    print(f"IMRPhenomXP_NRTidalv3: {above} of {len(loss)} draws above 1e-6 ({above / len(loss):.1%})")
    pv2 = waveform_run("default", "IMRPhenomPv2")
    print(f"IMRPhenomPv2: median mismatch {np.median(mean_pol(pv2['ol_p'], pv2['ol_c'])):.1e}")
    rounding_numbers()


def rounding_numbers() -> None:
    """The draws in the tail, with LAL's roots and with a coefficient moved by one unit."""
    table = read(paper_config()["msa"]["rounding"])
    tail = table[table.mm_std > 1e-6]
    variants = tail.filter(like="mm_resid").clip(lower=1e-16)
    spread = np.median(variants.max(axis=1) / variants.min(axis=1))
    print(
        f"MSA: of {len(tail)} draws above 1e-6, {(tail.mm_resid <= 1e-6).sum()} fall below it with "
        f"LAL's roots, {(variants.min(axis=1) <= 1e-6).sum()} with the best last-bit variant of each; "
        f"median spread between variants {spread:.0e}"
    )


def main() -> None:
    nsbh_table()
    speedup_table()
    text_numbers()


if __name__ == "__main__":
    main()
