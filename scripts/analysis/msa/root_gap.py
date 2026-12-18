"""Where LAL's cubic root solve becomes unstable: the close-pair separation of the MSA roots.

For every BNS draw, the MSA spin cubic of the initialisation (f_ref = 5 Hz) is solved
  exact     in 100 significant digits (LAL's trigonometric formula),
  trig      in float64 with LAL's trigonometric formula        (Python floats + glibc, as LAL),
  deflated  in float64 with ripple's deflated-cubic formula.

-> outdir/msa/root_gap_probe.csv, one row per draw:
  rho        (S+^2 - S-^2) / (S+^2 - S3^2), exact: the separation of the two close roots relative
             to their distance from the third (m in arXiv:1703.03967 Eq. 25). The trig formula's
             arccos argument is a = -1 + e with e ~ (27/8) rho^2, so one rounding step
             u = 2^-53 in a moves the gap by u / (2e) ~ (4/27) u / rho^2 (relative).
  e          1 + a, exact
  gap_err_trig, gap_err_defl   |gap_float64 / gap_exact - 1| for the two formulas
  om_err_trig, om_err_defl     the same for Omega_z,0
  gap_err_pred                 u / (2e), the one-rounding-step prediction

Needs mpmath, no LAL and no ripple.

    python -m scripts.analysis.msa.root_gap --workers 6 [--rows 0,1,2]
"""

import argparse
import multiprocessing as mproc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
import pandas as pd

from scripts.analysis.msa import msa_formulas as pc
from scripts.shared.paths import BASE_DIR, OUTDIR, paper_config

U = 2.0**-53
DPS = 100


def analyse(item):
    row_id, row = item
    try:
        mp.mp.dps = DPS
        x = pc.msa(row, pc.MP(), "trig")
        gap_x = x["Spsq"] - x["Smsq"]
        out = dict(
            row=row_id,
            ok=True,
            err="",
            rho=float(gap_x / (x["Spsq"] - x["S3sq"])),
            e=float(x["e"]),
            S3sq=float(x["S3sq"]),
            Smsq=float(x["Smsq"]),
            Spsq=float(x["Spsq"]),
            Omegaz0=float(x["Omegaz0"]),
            gap_err_pred=U / (2 * float(x["e"])),
        )
        for rt, tag in (("trig", "trig"), ("deflated", "defl")):
            f = pc.msa(row, pc.F64(), rt)
            out[f"gap_err_{tag}"] = float(abs(mp.mpf(f["Spsq"] - f["Smsq"]) / gap_x - 1))
            out[f"om_err_{tag}"] = float(abs(mp.mpf(f["Omegaz0"]) / x["Omegaz0"] - 1))
        return out
    except Exception as exc:  # noqa: BLE001
        return dict(row=row_id, ok=False, err=f"{type(exc).__name__}: {exc}"[:200])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rows", help="comma-separated rows of the draws file (default: all)")
    ap.add_argument("--out", type=Path, default=OUTDIR / "msa" / "root_gap_probe.csv")
    a = ap.parse_args()
    acc = pd.read_csv(BASE_DIR / paper_config()["msa"]["draws"])
    acc = acc[acc.overlap_loss.notna()]
    if a.rows:
        acc = acc.loc[[int(r) for r in a.rows.split(",")]]
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mproc.get_context("spawn")) as pool:
        res = list(pool.map(analyse, acc.iterrows(), chunksize=32))
    out = pd.DataFrame(res).merge(acc[["overlap_loss"]], left_on="row", right_index=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {out.ok.sum()}/{len(out)} ok")


if __name__ == "__main__":
    main()
