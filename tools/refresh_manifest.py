"""Refresh release hashes only after reviewing numerical or calibration changes."""

import json
from hashlib import sha256
from pathlib import Path


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_hashes(root: Path, entries: list[Path], destination: Path) -> None:
    hashes = {file.relative_to(root).as_posix(): digest(file) for file in sorted(entries)}
    destination.write_bytes((json.dumps(hashes, indent=2) + "\n").encode())


def main() -> None:
    package = Path(__file__).resolve().parents[1] / "src" / "wcte_duet"
    solver = package / "_solver"
    engine = solver / "optics"
    index = engine / "model" / "manifest.json"

    def files(directory):
        return [
            f
            for f in directory.rglob("*")
            if f.is_file()
            and f.suffix not in (".pyc", ".pyo")
            and not any(
                x.startswith(".") or x == "__pycache__" for x in f.relative_to(directory).parts
            )
        ]

    write_hashes(engine, [f for f in files(engine) if f != index], index)
    write_hashes(
        solver,
        [f for f in files(solver) if not f.is_relative_to(engine) or f == index],
        package / "assets.json",
    )


if __name__ == "__main__":
    main()
