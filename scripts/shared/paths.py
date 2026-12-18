"""Repository paths."""

import json
import os
from pathlib import Path

BASE_DIR = Path(os.environ.get("RIPPLE_ANALYSIS_ROOT", Path(__file__).resolve().parents[2]))
OUTDIR = BASE_DIR / "outdir"
PLOTS_DIR = BASE_DIR / "plots"
PAPER_CONFIG = BASE_DIR / "configs" / "paper.json"


def paper_config() -> dict:
    return json.loads(PAPER_CONFIG.read_text())


def input_path(relative: str) -> Path:
    """A saved analysis input under outdir/, with a hint if it has not been collected."""
    path = OUTDIR / relative
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; see the README on the data release and the studies")
    return path
