"""Bound the lifetime of numerical engine overrides to one call stack.

The underlying solver exports functions as module attributes and caches
compiled kernels process-wide. A fit may temporarily request an alternative
review or record an intermediate hypothesis. Always restore the previous
binding, including nested scopes and exceptions. The public API serializes
fits within a worker. Parallel fits use separate processes.
"""

from contextlib import contextmanager
from typing import Any, Iterator


@contextmanager
def replace_attribute(owner: Any, name: str, value: Any) -> Iterator[None]:
    """Replace an existing class or module binding, preserving descriptors."""
    inherited = name not in vars(owner)
    previous = getattr(owner, name) if inherited else vars(owner)[name]
    setattr(owner, name, value)
    try:
        yield
    finally:
        if inherited:
            delattr(owner, name)
        else:
            setattr(owner, name, previous)
