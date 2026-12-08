"""Persistent named random seeds."""
from __future__ import annotations

from dataclasses import dataclass
import csv
import os
from pathlib import Path
import secrets
import tempfile


@dataclass(frozen=True)
class SavedSeed:
    name: str
    seed: int


def default_seed_path() -> Path:
    """Return the per-user location used for the seed library."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "Glowbug" / "seeds.csv"
    base = os.environ.get("XDG_DATA_HOME")
    return (Path(base) if base else Path.home() / ".local" / "share") / "glowbug" / "seeds.csv"


def _valid_seed(name: str, seed: int) -> SavedSeed:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("seed name must not be empty")
    if "\r" in name or "\n" in name:
        raise ValueError("seed name must fit on one line")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return SavedSeed(name.strip(), seed)


def _parse_seed(value: str) -> int:
    # Parse in small chunks so Python's configurable maximum decimal-string
    # length does not impose a cap on saved seeds.
    digits = value[1:] if value.startswith("+") else value
    if not digits or any(char < "0" or char > "9" for char in digits):
        raise ValueError("invalid seed")
    number = 0
    first = len(digits) % 9 or 9
    number = int(digits[:first])
    for offset in range(first, len(digits), 9):
        number = number * 1_000_000_000 + int(digits[offset:offset + 9])
    return number


def _load_seeds(path: str | Path | None = None) -> list[SavedSeed]:
    source = Path(path) if path is not None else default_seed_path()
    if not source.exists():
        return []
    result: list[SavedSeed] = []
    with source.open("r", encoding="utf-8", newline="") as stream:
        for row_number, row in enumerate(csv.reader(stream, strict=True), 1):
            if len(row) != 2:
                raise ValueError(f"seed CSV row {row_number} must have exactly two columns")
            name = row[0]
            try:
                seed = _parse_seed(row[1])
            except ValueError as exc:
                raise ValueError(f"seed CSV row {row_number} has an invalid seed") from exc
            try:
                result.append(_valid_seed(name, seed))
            except ValueError as exc:
                raise ValueError(f"seed CSV row {row_number}: {exc}") from exc
    return result


def load_seeds(path: str | Path | None = None) -> list[SavedSeed]:
    try:
        return _load_seeds(path)
    except csv.Error as error:
        raise ValueError(f"Invalid seed CSV: {error}") from error


def save_seed(name: str, seed: int, path: str | Path | None = None) -> SavedSeed:
    saved = _valid_seed(name, seed)
    destination = Path(path) if path is not None else default_seed_path()
    entries = load_seeds(destination)
    folded = saved.name.casefold()
    entries = [entry for entry in entries if entry.name.casefold() != folded]
    entries.append(saved)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=destination.parent, delete=False) as stream:
            temporary = stream.name
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerows((entry.name, str(entry.seed)) for entry in entries)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return saved


def random_seed() -> int:
    return secrets.randbits(32)
