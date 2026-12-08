"""Stable, readable identity helpers and continuous gradient themes for specimen families."""
from __future__ import annotations

import hashlib
import random
import re
from math import pi, sqrt


_FOUNDER_WORDS = (
    "Copper", "Cinder", "Velvet", "Amber", "Silver", "Willow", "Moss", "Saffron",
    "Marble", "Indigo", "Bramble", "Cobalt", "Clover", "Ember", "Juniper", "Pearl",
)
_INSECTS = ("Moth", "Beetle", "Skipper", "Firefly", "Katydid", "Dragonfly", "Weevil", "Cicada")
_GOLDEN_RATIO = 0.618033988749895


def _hex(value: str) -> tuple[int, int, int]:
    raw = value.lstrip("#")
    return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))


# Curated dark-mode graph palettes ordered smoothly as continuous gradient stops
# so golden-ratio sampling yields unique, vivid colors for any number of families.
FAMILY_PALETTES: dict[str, tuple[str, tuple[tuple[int, int, int], ...]]] = {
    "Observable 10": (
        "Crisp modern graph gradient from cobalt and teal to gold, coral, and violet",
        tuple(_hex(c) for c in (
            "#4269D0", "#97BBF5", "#6CC5B0", "#3CA951",
            "#EFB118", "#E39E6D", "#FF725C", "#FF8AB7", "#A463F2",
        )),
    ),
    "Paul Tol Vibrant": (
        "Colorblind-safe scientific gradient with strong dark-mode contrast",
        tuple(_hex(c) for c in (
            "#33BBEE", "#009988", "#44AA99", "#DDCC77",
            "#EE7733", "#CC3311", "#EE3377", "#AA4499", "#88CCEE",
        )),
    ),
    "Okabe-Ito": (
        "Accessible scientific gold standard range adapted for dark canvases",
        tuple(_hex(c) for c in (
            "#3B8ED0", "#56B4E9", "#009E73", "#F0E442",
            "#E69F00", "#D55E00", "#CC79A7",
        )),
    ),
    "Tableau 10": (
        "Classic data visualization spectrum from steel blue through gold to rose",
        tuple(_hex(c) for c in (
            "#5B8EC9", "#76B7B2", "#59A14F", "#EDC948",
            "#F28E2B", "#E15759", "#FF9DA7", "#B07AA1",
        )),
    ),
    "Nord Aurora": (
        "Calm Nordic editorial gradient for low eye strain",
        tuple(_hex(c) for c in (
            "#81A1C1", "#88C0D0", "#8FBCBB", "#A3BE8C",
            "#EBCB8B", "#D08770", "#BF616A", "#B48EAD",
        )),
    ),
    "Golden Wheel": (
        "Full continuous HSV spectrum for maximum hue separation",
        (),
    ),
}

_ACTIVE_PALETTE = "Observable 10"


def family_palette_names() -> tuple[str, ...]:
    return tuple(FAMILY_PALETTES.keys())


def active_family_palette() -> str:
    return _ACTIVE_PALETTE


def set_family_palette(name: str) -> None:
    global _ACTIVE_PALETTE
    if name in FAMILY_PALETTES:
        _ACTIVE_PALETTE = name


def family_palette_description(name: str) -> str:
    return FAMILY_PALETTES.get(name, ("", ()))[0]


def _procedural_color(t: float) -> tuple[int, int, int]:
    hue = t % 1.0
    h = hue * 6.0
    sector = int(h)
    f = h - sector
    v, s = 218, 0.58
    p, q, u = round(v * (1 - s)), round(v * (1 - s * f)), round(v * (1 - s * (1 - f)))
    rgb = ((v, u, p), (q, v, p), (p, v, u), (p, q, v), (u, p, v), (v, p, q))[sector % 6]
    return tuple(int(channel) for channel in rgb)


def sample_palette_gradient(name: str, t: float) -> tuple[int, int, int]:
    """Sample a theme's continuous multi-stop gradient at position t in [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    stops = FAMILY_PALETTES.get(name, ("", ()))[1]
    if not stops:
        return _procedural_color(t)
    if len(stops) == 1:
        return stops[0]
    scaled = t * (len(stops) - 1)
    idx = min(len(stops) - 2, int(scaled))
    frac = scaled - idx
    c0, c1 = stops[idx], stops[idx + 1]
    return (
        round(c0[0] + (c1[0] - c0[0]) * frac),
        round(c0[1] + (c1[1] - c0[1]) * frac),
        round(c0[2] + (c1[2] - c0[2]) * frac),
    )


def family_palette_swatches(name: str, steps: int = 32) -> tuple[tuple[int, int, int], ...]:
    """Return evenly sampled gradient colors for rendering a smooth theme preview bar."""
    if steps <= 1:
        return (sample_palette_gradient(name, 0.5),)
    return tuple(sample_palette_gradient(name, i / (steps - 1)) for i in range(steps))


def founder_family(index: int, name_rng: random.Random) -> str:
    """Return a unique, stable 1-based founder family name for this run."""
    if index < 1:
        raise ValueError("founder index must be 1-based")
    base = f"{name_rng.choice(_FOUNDER_WORDS)} {name_rng.choice(_INSECTS)}"
    return f"{base} {index:02d}"


def specimen_name(family_name: str, generation: int, candidate: int,
                  parent_codes: tuple[str, ...] = ()) -> str:
    """Name a specimen with a compact primary-parent branch and unique run coordinates."""
    family = str(family_name).strip() or "Unassigned"
    parent = re.search(r"\bG(\d+)-(\d+)", parent_codes[0]) if parent_codes else None
    branch = f" / P{parent[1]}-{parent[2]}" if parent else ""
    return f"{family} G{max(0, int(generation)):02d}-{max(0, int(candidate)):02d}{branch}"


def similar_detectors(angles, reference):
    """Keep a family close to its reference morphology, without angle drift."""
    if len(angles) != len(reference):
        return False
    a, b = sorted(angles), sorted(reference)
    n = len(a)
    for offset in range(n):
        differences = [abs((a[i] - b[(i + offset) % n] + pi) % (2 * pi) - pi) for i in range(n)]
        if max(differences, default=0) <= pi / 12 and sqrt(sum(d * d for d in differences) / n) <= pi / 22.5:
            return True
    return False


def branch_family(family, generation, candidate):
    return f"{family.partition(' / ')[0]} / R{generation}.{candidate:02d}"


def short_family_name(family):
    base, separator, branch = family.partition(" / ")
    words = base.split()
    if separator:
        return f"{''.join(w[0] for w in words[:-1])}{words[-1]}/{branch}"
    return f"{words[0][0]}. {words[-2]} {words[-1]}" if len(words) > 2 and words[-1].isdigit() else family


def family_color(family_name: str) -> tuple[int, int, int]:
    """Return a unique, deterministic RGB color sampled from the active theme gradient."""
    text = str(family_name)
    founder = re.search(r" (\d+)$", text)
    if founder:
        # Low-discrepancy golden-ratio sampling spreads every family across the
        # full gradient range without ever repeating colors.
        t = (int(founder[1]) * _GOLDEN_RATIO) % 1.0
    else:
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
        t = int.from_bytes(digest[:4], "big") / (2**32 - 1)
    return sample_palette_gradient(_ACTIVE_PALETTE, t)
