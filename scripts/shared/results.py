"""Loading of the saved results and the reductions shared between figures."""

import numpy as np
import pandas as pd

from scripts.shared.paths import input_path, paper_config

# Losses below this are drawn at it. Exact zeros (the (AB - C^2) overlap bottoms out at ~1e-16
# and rounds to 0) are kept there rather than dropped, so a median reflects them.
LOSS_FLOOR = 1e-17


def mean_pol(p, c):
    """Average of the plus and cross polarisations."""
    return (np.asarray(p, float) + np.asarray(c, float)) / 2


def log_loss(loss):
    loss = np.asarray(loss, float)
    return np.log10(np.clip(loss[~np.isnan(loss)], LOSS_FLOOR, None))


def read(relative: str) -> pd.DataFrame:
    return pd.read_csv(input_path(relative))


def waveform_run(run: str, model: str) -> pd.DataFrame:
    """Successful draws of one ripple-against-LAL run; `run` is a key of configs/paper.json."""
    config = paper_config()["waveforms"]
    duration = 32 if model.removesuffix("_no32") in config["bbh"] else 128
    df = read(f"{config['runs'][run]}/{model}_n10000_T{duration}_maxmatch.csv")
    return df[df["status"] == "ok"]
