"""Stable, readable identity helpers for evolved specimen families."""
from __future__ import annotations

import hashlib
import random
import re


_FOUNDER_WORDS = (
    "Copper", "Cinder", "Velvet", "Amber", "Silver", "Willow", "Moss", "Saffron",
    "Marble", "Indigo", "Bramble", "Cobalt", "Clover", "Ember", "Juniper", "Pearl",
)
_INSECTS = ("Moth", "Beetle", "Skipper", "Firefly", "Katydid", "Dragonfly", "Weevil", "Cicada")


def founder_family(index: int, name_rng: random.Random) -> str:
    """Return a unique, stable 1-based founder family name for this run."""
    if index < 1:
        raise ValueError("founder index must be 1-based")
    # The supplied name stream controls the palette; the index guarantees uniqueness.
    base = f"{name_rng.choice(_FOUNDER_WORDS)} {name_rng.choice(_INSECTS)}"
    return f"{base} {index:02d}"


def specimen_name(family_name: str, generation: int, candidate: int,
                  parent_codes: tuple[str, ...] = ()) -> str:
    """Name a specimen with a compact primary-parent branch and unique run coordinates."""
    family = str(family_name).strip() or "Unassigned"
    parent = re.search(r"\bG(\d+)-(\d+)", parent_codes[0]) if parent_codes else None
    branch = f" / P{parent[1]}-{parent[2]}" if parent else ""
    return f"{family} G{max(0, int(generation)):02d}-{max(0, int(candidate)):02d}{branch}"


def family_color(family_name: str) -> tuple[int, int, int]:
    """Return a deterministic readable RGB color derived only from the family name."""
    digest = hashlib.blake2b(str(family_name).encode("utf-8"), digest_size=8).digest()
    founder = re.search(r" (\d+)$", str(family_name))
    # Spread numbered founders around the wheel instead of allowing hash hues
    # to put adjacent families almost on top of one another.
    hue = (int(founder[1]) * 0.618033988749895) % 1 if founder else int.from_bytes(digest[:4], "big") / 2**32
    # HSV with fixed saturation/value, converted without random or process hash state.
    h = hue * 6
    sector = int(h)
    f = h - sector
    v, s = 218, 0.58
    p, q, t = round(v * (1 - s)), round(v * (1 - s * f)), round(v * (1 - s * (1 - f)))
    rgb = ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))[sector % 6]
    return tuple(int(channel) for channel in rgb)
