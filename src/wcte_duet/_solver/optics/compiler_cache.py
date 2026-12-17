"""Locate compiled fitter kernels by their installed model identity and relative source path."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from numba.core.caching import UserProvidedCacheLocator

PACKAGE = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def source_digest(filename):
    return sha256(Path(filename).read_bytes()).hexdigest()


class PackageCacheLocator(UserProvidedCacheLocator):
    @classmethod
    def from_function(cls, py_func, py_file):
        # Numba keeps its normal location and invalidation rules for third-party modules.
        if not Path(py_file).resolve().is_relative_to(PACKAGE):
            return None
        return super().from_function(py_func, py_file)

    @classmethod
    def get_suitable_cache_subpath(cls, py_file):
        relative = Path(py_file).resolve().parent.relative_to(PACKAGE)
        return str(Path("wcte-package") / relative)

    def get_source_stamp(self):
        return source_digest(self._py_file)


def configure(numba, manifest):
    """Enable cross-install reuse for an intact model while respecting user-selected locators."""
    if not hasattr(numba.config, "CACHE_LOCATOR_CLASSES") or numba.config.CACHE_LOCATOR_CLASSES:
        return
    import json
    from numba.core.caching import CacheImpl

    records = json.loads(manifest)
    root = PACKAGE.parent
    try:
        if any(source_digest(root / name) != expected for name, expected in records.items()):
            return
        if any(str(path.relative_to(root)) not in records for path in PACKAGE.rglob("*.py")):
            return
    except OSError:
        return
    defaults = [c.__module__ + "." + c.__name__ for c in CacheImpl._locator_classes]
    numba.config.CACHE_LOCATOR_CLASSES = ",".join([__name__ + ".PackageCacheLocator", *defaults])
