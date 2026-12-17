"""Verify packaged numerical resources before running a production batch."""

import json
from hashlib import sha256
from pathlib import Path

_ROOT = Path(__file__).resolve().parent


def verified_path(name: str) -> Path:
    """Check a numerical table once at its point of use."""
    expected = json.loads((_ROOT / "assets.json").read_text(encoding="utf-8"))[name]
    path = _ROOT / "_solver" / name
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Incorrect detector file {name}")
    return path


def verify_assets() -> int:
    """Raise on a missing or modified resource and return the number verified."""
    files = json.loads((_ROOT / "assets.json").read_text(encoding="utf-8"))
    engine = _ROOT / "_solver" / "optics"
    for name, expected in files.items():
        if sha256((_ROOT / "_solver" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Incorrect detector file {name}")
    model = json.loads((engine / "model" / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in model.items():
        if sha256((engine / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Incorrect engine file {name}")
    return len(set(files) | {"optics/" + name for name in model})
