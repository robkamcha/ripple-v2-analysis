"""Regenerate the paper figures and tables from the saved results in outdir/."""

import os
import subprocess
import sys

from scripts.shared.paths import BASE_DIR

FIGURE_COMMANDS = (
    "plot_waveform_consistency",
    "plot_autodiff",
    "plot_nr_inclination",
    "plot_nr_hybrids",
    "plot_msa",
    "make_tables",
)


def main() -> None:
    environment = dict(os.environ, MPLBACKEND="Agg")
    for command in FIGURE_COMMANDS:
        subprocess.run(
            [sys.executable, "-B", "-m", f"scripts.figures.{command}"],
            cwd=BASE_DIR,
            env=environment,
            check=True,
        )


if __name__ == "__main__":
    main()
