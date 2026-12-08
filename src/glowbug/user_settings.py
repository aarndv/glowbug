"""Persistent per-user UI preferences (separate from run configs and presets)."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

from .families import family_palette_names
from .seeds import default_seed_path

DEFAULT_GRAPH_MAX_GENERATIONS = 100


@dataclass(frozen=True)
class UserSettings:
    family_palette: str = "Observable 10"
    graph_max_generations: int = DEFAULT_GRAPH_MAX_GENERATIONS


def default_user_settings_path() -> Path:
    """Return the per-user location used for UI preferences."""
    return default_seed_path().parent / "user-settings.json"


def load_user_settings(path: str | Path | None = None) -> UserSettings:
    source = Path(path) if path is not None else default_user_settings_path()
    try:
        if not source.exists():
            return UserSettings()
        with source.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return UserSettings()
    if not isinstance(data, dict):
        return UserSettings()
    palette = data.get("family_palette", "Observable 10")
    if not isinstance(palette, str) or palette not in family_palette_names():
        palette = "Observable 10"
    max_gens = data.get("graph_max_generations", DEFAULT_GRAPH_MAX_GENERATIONS)
    if isinstance(max_gens, bool) or not isinstance(max_gens, int) or max_gens < 0:
        max_gens = DEFAULT_GRAPH_MAX_GENERATIONS
    return UserSettings(family_palette=palette, graph_max_generations=max_gens)


def save_user_settings(settings: UserSettings, path: str | Path | None = None) -> UserSettings:
    palette = settings.family_palette if settings.family_palette in family_palette_names() else "Observable 10"
    max_gens = max(0, int(settings.graph_max_generations))
    saved = UserSettings(family_palette=palette, graph_max_generations=max_gens)
    destination = Path(path) if path is not None else default_user_settings_path()
    data = {
        "version": 1,
        "family_palette": saved.family_palette,
        "graph_max_generations": saved.graph_max_generations,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=destination.parent, delete=False) as stream:
            temporary = stream.name
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return saved
