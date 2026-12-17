"""Compile the optional optical kernels once, without changing CPU threading.

All kernels use one CPU. Vector lanes process independent quadrature nodes;
they do not create worker threads. Unsupported platforms use the Python/Numba
implementations. Physics algebra keeps contraction disabled. The optional ordered-math helpers
use explicit FMA instructions only to reproduce the verified scalar library.
"""

import ctypes
import hashlib
from functools import lru_cache
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import numpy as np

ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
INTEGERS = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
FINITE_ARGUMENTS = [
    ctypes.c_size_t,
    ARRAY,
    ARRAY,
    ARRAY,
    ctypes.c_size_t,
    ARRAY,
    ARRAY,
    ARRAY,
    ARRAY,
    INTEGERS,
]


@lru_cache(maxsize=1)
def verified_math_library():
    """Only use the SIMD adaptation with the exact independently tested libm.

    Another libc build can use different coefficients or contraction rules.
    Unknown libraries retain system scalar calls; a version string is not proof
    of arithmetic compatibility. This hash identifies software, never events.
    """
    expected = "2309ff027f58037e2be0604e93f23da016e7b2e7a96e62eaa02c892f5d6fc2b2"
    try:
        paths = {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if line.split()[-1].endswith("/libm.so.6")
        }
        return (
            len(paths) == 1
            and hashlib.sha256(Path(paths.pop()).read_bytes()).hexdigest() == expected
        )
    except OSError:
        return False


def load_library(names, *, vector_math):
    """Load a source/options-addressed binary, or return None for the fallback."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return None
    try:
        features = Path("/proc/cpuinfo").read_text()
    except OSError:
        return None
    if "avx2" not in features:
        return None
    ordered = (
        (
            any(
                name in names
                for name in ("point.c", "angular_panels.c", "seed_values.c", "charge_derivatives.c")
            )
        )
        and "fma" in features
        and verified_math_library()
    )
    if ordered:
        names = (*names, "math_tables.c")
    sources = [Path(__file__).with_name(name) for name in names]
    # Source and included headers jointly define a cached native binary.
    headers = sorted(Path(__file__).parent.glob("*.h"))
    options = [
        "-O3",
        "-mavx2",
        "-ffp-contract=off",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-shared",
        "-fPIC",
    ]
    if ordered:
        options += ["-mfma", "-DORDERED_MATH=1"]
    if not vector_math:
        options += ["-DREFERENCE_MATH=1"]
    if (vector_math or ordered) and "avx512f" in features and "avx512dq" in features:
        options += ["-mavx512f", "-mavx512dq", "-DLANES=8", "-DPOINT_LANES=8"]
    # Optical-only override leaves timing seeding's compiler unchanged.
    # Different compilers must not silently share the same cached binary.
    compiler = os.environ.get("WCTE_OPTICS_CC", os.environ.get("CC", "cc"))
    libraries = ["-lmvec", "-lm"] if vector_math else ["-lm"]
    return compile_library(compiler, sources, headers, options, libraries)


def compile_library(compiler, sources, headers, options, libraries):
    """Reuse an optional native library only within this user's private cache.

    Hash source, flags and platform together. Build in an isolated directory
    before publishing so parallel workers never load a partially written file.
    """
    identity = hashlib.sha256()
    settings = (
        compiler,
        options,
        libraries,
        platform.system(),
        platform.machine(),
        platform.libc_ver(),
    )
    identity.update(repr(settings).encode())
    for source in [*sources, *headers]:
        identity.update(source.name.encode())
        identity.update(hashlib.sha256(source.read_bytes()).digest())
    default = Path.home() / ".cache" / "wcte"
    cache = Path(os.environ.get("WCTE_CACHE_DIR", default)) / "wctering"
    target = cache / (identity.hexdigest() + ".so")
    try:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = cache.lstat()
        if cache.is_symlink() or info.st_mode & 0o077:
            return None
        if hasattr(os, "getuid") and info.st_uid != os.getuid():
            return None
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                built = Path(temporary) / "kernel.so"
                subprocess.run(
                    [compiler, *options, *map(str, sources), "-o", str(built), *libraries],
                    check=True,
                    capture_output=True,
                    timeout=60,
                )
                os.replace(built, target)
        return ctypes.CDLL(str(target))
    except (OSError, subprocess.SubprocessError):
        return None
