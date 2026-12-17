"""Connect the detector, optical likelihood and finite-track search."""

from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform


PACKAGE = Path(__file__).resolve().parent
MODEL = PACKAGE / "model"


def limit_threads():
    """Use one numerical thread in each worker process."""
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"


@lru_cache(maxsize=1)
def initialize():
    """Initialize read-only fit resources and a versioned local compiler cache."""
    limit_threads()
    from llvmlite.binding import get_host_cpu_features, get_host_cpu_name
    import numba

    # Numba embeds calibration constants. Cache entries must also depend on
    # the source and data that generated those constants.
    identity = {
        "model": sha256((MODEL / "manifest.json").read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": get_host_cpu_name(),
        "features": get_host_cpu_features().flatten(),
        "dependencies": {
            name: version(name) for name in ("numpy", "scipy", "numba", "llvmlite", "threadpoolctl")
        },
    }
    # Compiled geometry constants are specific to the run's active PMT survey.
    from wcte_duet._solver import detector_profile

    if detector_profile.is_data():
        identity["survey"] = detector_profile.fingerprint()
    fingerprint = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache_root = Path(os.environ.get("WCTE_NUMBA_CACHE", Path.home() / ".cache" / "wcte"))
    cache = cache_root / fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    numba.config.CACHE_DIR = str(cache)
    from .compiler_cache import configure

    configure(numba, (MODEL / "manifest.json").read_bytes())

    from .model.delta_coupled import analytic_knockon
    from .model.exact_containment import pair_domes
    from .model.calibrated_response import readout
    from .model.search.fast_knockon import install
    from .model.search.fast_domes import certificate
    from .model.search.exact_series import positive_without_source

    install(analytic_knockon)
    readout.positive = positive_without_source
    pair_domes.certificate = certificate
