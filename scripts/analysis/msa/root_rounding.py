"""How far last-bit changes move ripple-with-LAL's-roots against LAL, on the draws in either tail.

root_substitution leaves a few draws on which ripple with LAL's roots still differs from LAL. This
repeats it on every draw with a mismatch above 1e-6, either ripple's own against LAL or what is
left with LAL's roots, with one of the cubic's coefficients B, C, D moved by one unit in the last
place, up or down. A last variant takes the per-frequency acos and cos from glibc, as LAL, instead
of from NumPy.

-> outdir/msa/lal_roots_rounding.csv, one row per draw:
    mm_std          ripple as shipped against LAL
    mm_resid        ripple with LAL's roots against LAL, as in root_substitution
    mm_resid_B_up   ... with B moved one unit in the last place up, and so on for B, C, D
    mm_resid_glibc  ... with glibc's acos and cos along the frequencies

Run root_substitution first; it names the draws.

    python -m scripts.analysis.msa.root_rounding --workers 8
"""

import argparse
import math
import multiprocessing as mproc
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analysis.msa import common
from scripts.analysis.msa import root_substitution as substitution

TAIL = 1e-6
SHIFTS = {
    f"{name}_{direction}": (index, towards)
    for index, name in enumerate("BCD")
    for direction, towards in (("up", np.inf), ("down", -np.inf))
}
VARIANTS = ("as_is", *SHIFTS, "glibc")
_ORIGINAL = substitution.lal_roots


def shifted(index, towards):
    """LAL's roots from coefficients of which number ``index`` is moved towards ``towards``."""

    def roots(coefficients, *args):
        def moved(*inputs):
            out = [np.asarray(value, dtype=np.float64) for value in coefficients(*inputs)]
            out[index] = np.nextafter(out[index], towards)
            return out

        return _ORIGINAL(moved, *args)

    return roots


def run(task):
    variant, draw = task
    substitution.lal_roots = shifted(*SHIFTS[variant]) if variant in SHIFTS else _ORIGINAL
    glibc = variant == "glibc"
    substitution.ARRAY_ACOS = np.vectorize(math.acos) if glibc else np.arccos
    substitution.ARRAY_COS = np.vectorize(math.cos) if glibc else np.cos
    result = substitution.analyse(draw)
    if not result["ok"]:
        raise RuntimeError(f"row {result['row']}, {variant}: {result['err']}")
    return variant, result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--propagated", type=Path, default=common.DATA / "lal_roots_propagated.csv")
    ap.add_argument("--out", type=Path, default=common.DATA / "lal_roots_rounding.csv")
    a = ap.parse_args()
    propagated = pd.read_csv(a.propagated).set_index("row")
    rows = propagated[(propagated.mm_std > TAIL) | (propagated.mm_resid > TAIL)].index
    draws = pd.read_csv(common.DRAWS_CSV).loc[rows]
    tasks = [(variant, draw) for variant in VARIANTS for draw in draws.iterrows()]
    results = {}
    with ProcessPoolExecutor(
        max_workers=a.workers,
        mp_context=mproc.get_context("spawn"),
        initializer=substitution._init,
    ) as pool:
        futures = [pool.submit(run, task) for task in tasks]
        for n, future in enumerate(as_completed(futures), 1):
            variant, result = future.result()
            results.setdefault(result["row"], {})[variant] = result
            if n % 50 == 0 or n == len(futures):
                print(f"{n}/{len(futures)} done", flush=True)
    table = pd.DataFrame(
        {
            "row": row,
            "mm_std": by_variant["as_is"]["mm_std"],
            "mm_resid": by_variant["as_is"]["mm_resid"],
            **{f"mm_resid_{v}": by_variant[v]["mm_resid"] for v in VARIANTS[1:]},
        }
        for row, by_variant in results.items()
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.sort_values("row").to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(table)} draws")


if __name__ == "__main__":
    main()
