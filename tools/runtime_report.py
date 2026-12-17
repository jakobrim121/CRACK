"""Record this worker's numerical environment before a production run."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import wcte_duet
from wcte_duet.api import _configure
from wcte_duet.integrity import verify_assets


def source_hash() -> str:
    """Hash the installed code and detector data, excluding interpreter caches."""
    root = Path(wcte_duet.__file__).resolve().parent
    files = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"
    }
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def report(detector: str, active_pmt_ids=None) -> dict:
    """Probe the backends without fitting an event or exporting private paths."""
    verified = verify_assets()
    _configure(detector, active_pmt_ids)

    from llvmlite.binding import get_host_cpu_name
    from threadpoolctl import threadpool_info

    from wcte_duet._solver.optics.model.detector.wctering.receiver import (
        seed_values,
    )
    from wcte_duet._solver.optics.model.detector.wctering.seeding import (
        native_point,
    )
    from wcte_duet._solver.optics.model.search import charged_subintervals

    packages = ("numpy", "scipy", "numba", "llvmlite", "threadpoolctl")
    keys = ("internal_api", "version", "architecture", "threading_layer")
    return {
        "duet": wcte_duet.__version__,
        "source_sha256": source_hash(),
        "verified_files": verified,
        "detector": detector,
        "active_mask_sha256": hashlib.sha256(active_pmt_ids.astype("<i8").tobytes()).hexdigest()
        if active_pmt_ids is not None
        else None,
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu": str(get_host_cpu_name()),
        "libc": platform.libc_ver(),
        "packages": {name: version(name) for name in packages},
        "native_timing_seed": native_point.LIBRARY is not None,
        "native_optical_seed": seed_values.native_kernel() is not None,
        "native_charged_light": charged_subintervals.kernel() is not None,
        "libraries": [{key: lib.get(key) for key in keys} for lib in threadpool_info()],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=["simulation", "wcte"], required=True)
    parser.add_argument("--active-pmts", type=Path)
    args = parser.parse_args()
    mask = wcte_duet.load_active_pmts(args.active_pmts) if args.active_pmts else None
    print(json.dumps(report(args.detector, mask), indent=2, sort_keys=True))
