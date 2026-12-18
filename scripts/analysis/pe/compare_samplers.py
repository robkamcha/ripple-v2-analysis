"""bilby (LAL, CPU) against jim (ripple, GPU) on the GW170817 posterior.

Prints the medians and the Jensen-Shannon divergence between the two runs for every parameter,
and writes the table to outdir/pe/js_divergence_<model>.csv.

    python compare_samplers.py --bilby <..._result.json> --jim <..._samples.npz>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import gw170817_common as cfg

# jim's parameter names -> bilby's; the others are spelled the same in both.
JIM_TO_BILBY = {
    "M_c": "chirp_mass", "q": "mass_ratio", "s1_z": "chi_1", "s2_z": "chi_2",
    "iota": "theta_jn", "d_L": "luminosity_distance", "t_c": "geocent_time", "phase_c": "phase",
}
N_BINS = 100


def read_bilby(path: Path) -> pd.DataFrame:
    """The posterior table of a bilby result file."""
    return pd.DataFrame(json.loads(path.read_text())["posterior"]["content"])


def js_divergence(a: np.ndarray, b: np.ndarray) -> float:
    """In bits (0 = identical, 1 = disjoint), from histograms on shared bins."""
    edges = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), N_BINS + 1)
    p, q = (np.histogram(x, bins=edges)[0] / len(x) for x in (a, b))
    m = 0.5 * (p + q)

    def kl(u):
        return float(np.sum(u[u > 0] * np.log2(u[u > 0] / m[u > 0])))

    return 0.5 * (kl(p) + kl(q))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bilby", type=Path, required=True, help="bilby result json")
    parser.add_argument("--jim", type=Path, required=True, help="jim samples npz")
    parser.add_argument("--out", type=Path, default=None, help="output CSV")
    args = parser.parse_args()

    bilby = read_bilby(args.bilby)
    with np.load(args.jim) as f:
        jim = {name: np.asarray(f[name]) for name in f.files if name != "log_likelihood"}
    precessing = "a_1" in jim

    rows = {}
    for name, samples in jim.items():
        column = JIM_TO_BILBY.get(name, name)
        other = bilby[column].to_numpy(dtype=float)
        if name == "t_c":
            other = other - cfg.TRIGGER_TIME  # jim's t_c is an offset from the trigger time
        rows[name] = {
            "bilby_median": np.median(other),
            "jim_median": np.median(samples),
            "js_bilby_jim": js_divergence(other, samples),
        }
    table = pd.DataFrame(rows).T
    table.index.name = "parameter"
    model = "IMRPhenomXP_NRTidalv3" if precessing else "IMRPhenomXAS_NRTidalv3"
    out = args.out or cfg.DEFAULT_DATA.parents[1] / f"js_divergence_{model}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out)
    print(f"{model}: {len(bilby)} bilby samples, {len(next(iter(jim.values())))} jim samples")
    print(table.to_string(float_format=lambda v: f"{v:.4g}"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
