# SXS BHNS vs IMRPhenomNSBH

The `--bhns` mode of `nr_catalog_comparison.py`: ripple and LAL `IMRPhenomNSBH` against the
SXS BHNS catalogue. The saved result is `nr_catalog_comparison_bhns.csv`.

Run with `bash scripts/analysis/nr/run_nr.sh sxs-nsbh` from the repository root. It computes the
tidal deformabilities from the EOS (`bhns_lambda.py`, into `bhns_lambda.json`) and runs the
comparison with ripple at `e2a0b08`.

- Only non-precessing simulations (`--aligned-only`): NSBH is aligned-spin, so SXS:BHNS:0010 (BH spin tilted 45 deg) is excluded.
- Masses are physical (metadata is in G=c=M_sun=1); strain time is in units of M_tot, metadata times/frequencies are in M_sun and are converted.
- The catalogue has no Lambda; `bhns_lambda.py` solves TOV + l=2 Love number from the EOS string (NS mass taken as gravitational mass).
- Band 20 Hz (raised to 1.08 x NR start) to 4096 Hz, ET-D PSD, iota = 60 deg, as the BBH runs otherwise.
- `post_peak_M` column: NR time after the (2,2) peak. Runs below 200 M (0005, 0009 here) were stopped before the ringdown decayed; the taper is moved earlier for them.
- NS spin: `reference_dimensionless_spin2` is NaN for most runs, so the initial-data value is used (0005, 0007: -0.2).
