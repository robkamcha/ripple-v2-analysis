"""Pack the data the figures and tables read into data/, ready to upload to Zenodo.

The file list is not kept by hand: the figure and table scripts are run, and every file they open under
outdir/ goes into the archive, together with copies of the two inputs of the MSA analysis that the
repository tracks. Host names are removed from the copies.

The GW170817 posteriors go into a second archive, so that they can be added to the upload later
without changing the first. It is written when outdir/pe/ holds a bilby result and jim samples of
the same model (bilby/<label>_result.json and jim/<label>_samples.npz, the names the samplers
write). Local paths are removed from the bilby result.

    python -m scripts.data.make_release
"""

import hashlib
import json
import os
import re
import runpy
import sys
import zipfile
from pathlib import Path

import matplotlib

from scripts.reproduce_paper import FIGURE_COMMANDS
from scripts.shared.paths import BASE_DIR, OUTDIR, paper_config

RELEASE = BASE_DIR / "data"
LOCAL_PATH = re.compile(r"/(?:home|Users)/[^\s\"',:]+")
ARCHIVE = "ripple-v2-figure-data.zip"
POSTERIORS = "ripple-v2-pe-posteriors.zip"
POSTERIORS_README = """# GW170817 posteriors

bilby (LALSuite) and jim (ripple) on GW170817 with the glitch-subtracted L1 strain. Extract this
archive in the root of the analysis code, then run
`bash scripts/analysis/pe/run_gw170817.sh compare` (set APPROXIMANT for the model) for the
Jensen-Shannon divergences, or `python -m scripts.figures.plot_gw170817` for the corner plot.

`outdir/pe/bilby/<label>_result.json` is bilby's result file and
`outdir/pe/jim/<label>_samples.npz` holds jim's equal-weight samples and
`outdir/pe/jim/<label>_nested.npz` its nested-sampling record.
"""
DESCRIPTION = Path(__file__).with_name("DATA_README.md")


def files_read_by_figures() -> set[str]:
    """Run the figure and table scripts and record the files they open under outdir/."""
    opened: set[str] = set()

    def record(event, args):
        if event == "open" and isinstance(args[0], (str, os.PathLike)):
            path = Path(os.fsdecode(args[0]))
            if path.is_relative_to(OUTDIR):
                opened.add(path.relative_to(OUTDIR).as_posix())

    sys.addaudithook(record)
    matplotlib.use("Agg")
    for command in FIGURE_COMMANDS:
        runpy.run_module(f"scripts.figures.{command}", run_name="__main__")
    return set(opened)


def contents(relative: str) -> bytes:
    """The file as released."""
    data = (OUTDIR / relative).read_bytes()
    if relative.endswith(".json"):
        record = json.loads(data)
        hosts = [record.pop("hostname", None), record.get("hardware", {}).pop("host", None)]
        if any(host is not None for host in hosts):
            data = json.dumps(record).encode()
    return data


def without_local_paths(value):
    """``value`` (parsed JSON) with absolute paths under a home directory cut to their last part."""
    if isinstance(value, dict):
        return {key: without_local_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_local_paths(item) for item in value]
    if isinstance(value, str):
        return LOCAL_PATH.sub(lambda match: match.group(0).rstrip("/").rsplit("/", 1)[1], value)
    return value


def pack_posteriors() -> None:
    """Write the posterior archive from the sampler outputs in outdir/pe/, if there are any."""
    pairs = []
    for result in sorted((OUTDIR / "pe" / "bilby").glob("*_result.json")):
        label = result.name.removesuffix("_result.json")
        samples = OUTDIR / "pe" / "jim" / f"{label}_samples.npz"
        if samples.exists():
            pairs.append((result, samples))
        else:
            print(f"posteriors: {label} has no jim samples, not packed")
    if not pairs:
        print(f"posteriors: none, {POSTERIORS} not written")
        return
    with zipfile.ZipFile(RELEASE / POSTERIORS, "w", zipfile.ZIP_DEFLATED) as archive:
        for result, samples in pairs:
            record = without_local_paths(json.loads(result.read_text()))
            archive.writestr(f"outdir/pe/bilby/{result.name}", json.dumps(record))
            archive.write(samples, f"outdir/pe/jim/{samples.name}")
            # jim keeps its sampling time and evidence here; bilby's are in its result file.
            nested = samples.with_name(samples.name.replace("_samples.npz", "_nested.npz"))
            if nested.exists():
                archive.write(nested, f"outdir/pe/jim/{nested.name}")
        archive.writestr("outdir/pe/README.md", POSTERIORS_README)
    print(f"wrote {RELEASE / POSTERIORS}: {len(pairs)} bilby-jim pairs")


def main() -> None:
    names = files_read_by_figures()
    files = {name: contents(name) for name in names}
    for key in ("draws", "psd"):
        path = BASE_DIR / paper_config()["msa"][key]
        files[f"msa/{path.name}"] = path.read_bytes()
    RELEASE.mkdir(exist_ok=True)
    checksums = []
    with zipfile.ZipFile(RELEASE / ARCHIVE, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(f"outdir/{name}", data)
            checksums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        archive.writestr("outdir/SHA256SUMS", "".join(checksums))
        archive.write(DESCRIPTION, "outdir/DATA_README.md")
    # Zenodo shows files side by side, so the description is also uploaded on its own.
    (RELEASE / "README.md").write_bytes(DESCRIPTION.read_bytes())
    size = (RELEASE / ARCHIVE).stat().st_size / 1e6
    print(f"wrote {RELEASE / ARCHIVE}: {len(files)} data files, {size:.0f} MB")
    pack_posteriors()


if __name__ == "__main__":
    main()
