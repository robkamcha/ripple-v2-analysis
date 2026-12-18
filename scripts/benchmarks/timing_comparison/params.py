"""Shared parameter and frequency-grid construction for the ripple/LAL timing benchmark.

Both backends must evaluate *the same* waveforms, otherwise the comparison measures
two different random draws rather than two implementations. This module is the single
source of truth: ``build_params(waveform, n, seed)`` is a pure function of its
arguments, so the GPU job and the CPU job -- which run on different clusters, hours
apart -- reproduce byte-identical inputs.

Parameter selection is driven by ``wf.parameter_names`` rather than a hardcoded
per-model branch. That matters for ``IMRPhenomXP_NRTidalv3``, which is both tidal and
precessing; a branch that tests ``is_precessing`` before ``is_tidal`` silently drops its tidal
parameters.
"""

from dataclasses import dataclass

import numpy as np

import ripplegw
from bench_utils import (
    generate_bbh_parameters,
    generate_bns_parameters,
)
from ripplegw.conversions import ms_to_Mc_eta

# Segment length, chosen per source class rather than fixed: a BNS stays in band
# far longer than a BBH, so timing both on one duration would either truncate the
# BNS signal or make the BBH pay for frequency bins it does not need. These are
# the durations of the mismatch comparisons; the speedup study passes --duration 4.
DEFAULT_DURATION_BBH = 32.0
DEFAULT_DURATION_BNS = 128.0

DEFAULT_F_MIN = 5.0
DEFAULT_F_MAX = 2048.0
DEFAULT_F_REF = 50.0
DEFAULT_SEED = 42


def default_duration(waveform: str) -> float:
    """Segment length for ``waveform``: 128 s for tidal (BNS) models, 32 s otherwise.

    Driven by the registry's ``is_tidal`` flag, the same signal that selects the
    mass range in ``_raw_draw``, so a newly registered model gets the right
    duration with no edit here.
    """
    metadata = check_cbc(waveform)
    return DEFAULT_DURATION_BNS if metadata.get("is_tidal") else DEFAULT_DURATION_BBH


def duration_tag(duration: float) -> str:
    """Filename tag for a segment length: ``T32``, ``T128``, ``T4.5``.

    The ``T{int(T)}`` tag of the result file names.
    """
    return f"T{int(duration)}" if float(duration).is_integer() else f"T{duration}"


@dataclass(frozen=True)
class Grid:
    """The frequency grid both backends evaluate on.

    ripple only needs ``axis``. LAL needs the *unmasked* band description
    (``df``, ``f_min``, ``f_max``, ``f_ref``) because it builds its own array
    internally starting from 0 Hz.
    """

    duration: float  # no default: it depends on the waveform, see default_duration
    f_min: float = DEFAULT_F_MIN
    f_max: float = DEFAULT_F_MAX
    f_ref: float = DEFAULT_F_REF

    @property
    def df(self) -> float:
        return 1.0 / self.duration

    @property
    def axis(self) -> np.ndarray:
        return np.arange(self.f_min, self.f_max, self.df)

    @property
    def n_bins(self) -> int:
        return len(self.axis)

    def as_dict(self) -> dict:
        return {
            "duration": self.duration,
            "duration_tag": duration_tag(self.duration),
            "minimum_frequency": self.f_min,
            "maximum_frequency": self.f_max,
            "reference_frequency": self.f_ref,
            "df": self.df,
            "n_frequency_bins": self.n_bins,
        }


def check_cbc(waveform: str) -> dict:
    """Return ``waveform``'s registry metadata, rejecting non-CBC sources.

    Timing only covers CBC models, which share one parameterisation
    (``M_c``/``eta``/spins/``d_L``/``phase_c``/``iota``). Bursts and continuous-wave
    sources have their own and are not handled here.
    """
    metadata = ripplegw.get_waveform_metadata(waveform)
    if metadata.get("source_type") != "cbc":
        raise ValueError(
            f"Timing only supports CBC waveforms; {waveform!r} has "
            f"source_type={metadata.get('source_type')!r}."
        )
    return metadata


def _precessing_spins(a_1, a_2, key_offset, n, seed):
    """Draw spin directions and rescale them to the given magnitudes.

    ``generate_bns_parameters`` returns aligned spins only, so a tidal *and*
    precessing model (IMRPhenomXP_NRTidalv3) needs the transverse components
    filled in. Built the same way ``generate_bbh_parameters`` does, from a
    disjoint set of PRNG keys so the two draws stay independent.
    """
    import jax

    keys = jax.random.split(jax.random.PRNGKey(seed + key_offset), 6)

    def unit_vector(k0, k1, k2, magnitude):
        raw = np.stack(
            [
                np.asarray(
                    jax.random.uniform(k, shape=(n,), minval=-1.0, maxval=1.0)
                )
                for k in (k0, k1, k2)
            ]
        )
        return magnitude * raw / np.linalg.norm(raw, axis=0)

    s1 = unit_vector(keys[0], keys[1], keys[2], np.abs(a_1))
    s2 = unit_vector(keys[3], keys[4], keys[5], np.abs(a_2))
    return s1, s2


def _raw_draw(is_tidal: bool, is_precessing: bool, n: int, seed: int) -> dict:
    """Draw the superset of source parameters, as numpy arrays.

    Mass range comes from the tidal flag: NS masses (1.2-3 Msun) for tidal models,
    BH masses (10-100 Msun) otherwise. Cost per waveform depends strongly on total
    mass -- a lighter binary spends more cycles in band -- so this choice is not
    cosmetic for a timing benchmark.
    """
    generator = generate_bns_parameters if is_tidal else generate_bbh_parameters
    raw = {k: np.asarray(v, dtype=np.float64) for k, v in generator(n, seed=seed).items()}

    if is_precessing and "spin_1x" not in raw:
        # Tidal generator gives aligned spins only; fill in the transverse parts.
        s1, s2 = _precessing_spins(raw["a_1"], raw["a_2"], key_offset=1000, n=n, seed=seed)
        raw.update(
            spin_1x=s1[0], spin_1y=s1[1], spin_1z=s1[2],
            spin_2x=s2[0], spin_2y=s2[1], spin_2z=s2[2],
        )

    m_c, eta = ms_to_Mc_eta(np.array([raw["mass_1"], raw["mass_2"]]))

    # Everything a registered CBC model might ask for, keyed by ripple's own names.
    superset = {
        "M_c": np.asarray(m_c, dtype=np.float64),
        "eta": np.asarray(eta, dtype=np.float64),
        "s1_z": raw["a_1"],
        "s2_z": raw["a_2"],
        "d_L": raw["luminosity_distance"],
        "phase_c": raw["phase"],
        "iota": raw["theta_jn"],
    }
    if is_precessing:
        superset.update(
            s1_x=raw["spin_1x"], s1_y=raw["spin_1y"], s1_z=raw["spin_1z"],
            s2_x=raw["spin_2x"], s2_y=raw["spin_2y"], s2_z=raw["spin_2z"],
        )
    if is_tidal:
        superset.update(lambda_1=raw["lambda_1"], lambda_2=raw["lambda_2"])
    return superset


def build_params(
    waveform: str, n: int, seed: int = DEFAULT_SEED, f_ref: float = DEFAULT_F_REF
) -> dict[str, np.ndarray]:
    """Build ``n`` parameter sets for ``waveform``, as a dict of numpy arrays.

    Pure in ``(waveform, n, seed, f_ref)``: the ripple and LAL jobs call this
    independently and must get identical arrays.

    Returns:
        A dict whose keys are exactly ``wf.parameter_names``, each mapping to a
        ``(n,)`` float64 array.

    Raises:
        ValueError: If ``waveform`` is not a registered CBC model, or if the model
            asks for a parameter this module does not know how to draw.
    """
    metadata = check_cbc(waveform)
    superset = _raw_draw(
        is_tidal=bool(metadata.get("is_tidal")),
        is_precessing=bool(metadata.get("is_precessing")),
        n=n,
        seed=seed,
    )

    wanted = ripplegw.waveform(waveform, f_ref=f_ref).parameter_names
    missing = [name for name in wanted if name not in superset]
    if missing:
        raise ValueError(
            f"{waveform!r} requires parameters this benchmark does not generate: "
            f"{missing}. Registry metadata was {metadata}."
        )
    return {name: superset[name] for name in wanted}


def row(params: dict[str, np.ndarray], i: int) -> dict[str, float]:
    """Extract parameter set ``i`` as a dict of plain Python floats (for LAL)."""
    return {k: float(v[i]) for k, v in params.items()}


def fingerprint(params: dict[str, np.ndarray]) -> str:
    """A short hash of the parameter arrays.

    Written into both result JSONs so the merge step can *prove* the two backends
    saw the same inputs, rather than assuming it from a matching seed.
    """
    import hashlib

    digest = hashlib.sha256()
    for name in sorted(params):
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(params[name], dtype=np.float64).tobytes())
    return digest.hexdigest()[:16]
