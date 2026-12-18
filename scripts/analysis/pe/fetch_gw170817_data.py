"""Download GW170817 from GWOSC and estimate the PSDs once, for both samplers.

bilby_run_gw170817.py and jim_run_gw170817.py both read the file this writes (--data).
Because the analysis strain and the PSD live in one file, the two samplers cannot differ in
noise realisation, window or PSD estimator -- which is the point of using real data here.

run_gw170817.sh runs it first, with --if-missing.

The PSD is a median-averaged Welch estimate with a Tukey window, the same recipe as bilby's
GW190425 example, but over 2048 s (jim's GW170817 example) and with the FFT length set to
the analysis duration so the PSD already sits on the data's frequency grid and neither code
has to interpolate it.

L1 has a loud glitch about 1.1 s before the merger, so its analysis segment is read from
GWOSC's glitch-subtracted file (DCC P1700349) instead of the standard open data.  That file
starts after the PSD segment does, so the PSDs (L1 included) come from the standard data;
the glitch is outside the PSD segment.  H1 and V1 are the standard data throughout.

    python fetch_gw170817_data.py    # environments/pe_bilby.txt or pe_jim.txt

The default --out is outdir/pe/data/GW170817.npz at the repository root.
"""

import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

import h5py
import numpy as np
from gwpy.timeseries import TimeSeries

import gw170817_common as cfg

L1_CLEAN_SHA256 = "f6bad02d25ffd645048d56e34f941b0a219a34afac2170f658151c5b7e71fea2"


def retry(download, attempts=5):
    """Call ``download``, retrying with a growing pause: GWOSC connections time out at times."""
    for attempt in range(1, attempts + 1):
        try:
            return download()
        except Exception as error:  # noqa: BLE001  (gwpy raises exception groups)
            if attempt == attempts:
                raise
            print(f"download failed ({error}); retry {attempt} of {attempts - 1}")
            time.sleep(30 * attempt)


def read_l1_clean(directory, start, end):
    """Download (once) and crop the glitch-subtracted L1 strain."""
    path = directory / cfg.L1_CLEAN_URL.rsplit("/", 1)[1]
    if not path.exists():
        print(f"L1: downloading {cfg.L1_CLEAN_URL}")
        directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.partial-{os.getpid()}")
        retry(lambda: urllib.request.urlretrieve(cfg.L1_CLEAN_URL, partial))
        os.replace(partial, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != L1_CLEAN_SHA256:
        raise ValueError(f"{path}: sha256 {digest}, expected {L1_CLEAN_SHA256}")
    with h5py.File(path, "r") as h5:
        strain = TimeSeries(
            h5["strain/Strain"][()],
            t0=h5["meta/GPSstart"][()],
            dt=h5["strain/Strain"].attrs["Xspacing"],
        )
    return strain.crop(start, end)


parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, default=cfg.DEFAULT_DATA, help="output .npz")
parser.add_argument(
    "--psd-duration", type=float, default=cfg.PSD_DURATION, help="seconds of PSD data"
)
parser.add_argument(
    "--if-missing", action="store_true", help="do nothing if --out already exists"
)
args = parser.parse_args()

if args.if_missing and args.out.exists():
    print(f"{args.out} exists, not fetching")
    raise SystemExit

start = cfg.SEGMENT_START
end = start + cfg.DURATION
psd_start = start - args.psd_duration
psd_alpha = 2 * cfg.ROLL_OFF / cfg.DURATION

arrays = {
    "segment_start": start,
    "duration": cfg.DURATION,
    "sampling_frequency": cfg.SAMPLING_FREQUENCY,
    "trigger_time": cfg.TRIGGER_TIME,
    "l1_analysis_source": cfg.L1_CLEAN_URL,
}
meta = {
    "analysis_segment": [start, end],
    "psd_segment": [psd_start, start],
    "l1_analysis_source": cfg.L1_CLEAN_URL,
    "psd_method": "gwpy TimeSeries.psd, method=median",
    "psd_fftlength": cfg.DURATION,
    "psd_overlap": cfg.PSD_OVERLAP,
    "psd_window": f"tukey(alpha={psd_alpha})",
}

for ifo in cfg.DETECTORS:
    print(f"{ifo}: fetching analysis segment [{start}, {end}]")
    if ifo == "L1":
        strain = read_l1_clean(args.out.parent, start, end)
    else:
        strain = retry(lambda: TimeSeries.fetch_open_data(ifo, start, end))
    print(f"{ifo}: fetching PSD segment [{psd_start}, {start}]")
    psd_data = retry(lambda: TimeSeries.fetch_open_data(ifo, psd_start, start))

    for name, ts in (("analysis", strain), ("psd", psd_data)):
        if not np.isclose(ts.sample_rate.value, cfg.SAMPLING_FREQUENCY):
            raise ValueError(f"{ifo} {name}: sample rate {ts.sample_rate}")
        if not np.all(np.isfinite(ts.value)):
            raise ValueError(f"{ifo} {name}: {np.sum(~np.isfinite(ts.value))} non-finite samples")
    if not np.isclose(strain.epoch.value, start):
        raise ValueError(f"{ifo}: data start {strain.epoch.value}, expected {start}")
    if len(strain) != int(cfg.DURATION * cfg.SAMPLING_FREQUENCY):
        raise ValueError(f"{ifo}: {len(strain)} samples in analysis segment")

    psd = psd_data.psd(
        fftlength=cfg.DURATION,
        overlap=cfg.PSD_OVERLAP,
        window=("tukey", psd_alpha),
        method="median",
    )
    n_freq = len(strain) // 2 + 1
    if len(psd) != n_freq:
        raise ValueError(f"{ifo}: PSD has {len(psd)} bins, data has {n_freq}")

    arrays[f"{ifo}_strain"] = np.asarray(strain.value, dtype=np.float64)
    arrays[f"{ifo}_psd_frequencies"] = np.asarray(psd.frequencies.value, dtype=np.float64)
    arrays[f"{ifo}_psd"] = np.asarray(psd.value, dtype=np.float64)

    band = (psd.frequencies.value > 100) & (psd.frequencies.value < 101)
    print(
        f"{ifo}: ASD at 100 Hz = {np.sqrt(psd.value[band].mean()):.2e} /sqrt(Hz), "
        f"strain rms = {strain.value.std():.2e}"
    )

args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
# The .npz is what readers (and --if-missing) look for, so it is renamed into place last.
# np.savez appends ".npz" to names that lack it, hence the name below.
tmp = args.out.with_name(f"{args.out.stem}.partial-{os.getpid()}.npz")
np.savez(tmp, **arrays)
os.replace(tmp, args.out)
print(f"wrote {args.out}")
