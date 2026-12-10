"""Stable, readable identity helpers and continuous gradient themes for specimen families."""
from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
import hashlib
import random
import re
from math import pi, sqrt


_FOUNDER_WORDS = (
    # Original 16
    "Copper", "Cinder", "Velvet", "Amber", "Silver", "Willow", "Moss", "Saffron",
    "Marble", "Indigo", "Bramble", "Cobalt", "Clover", "Ember", "Juniper", "Pearl",
    # Minerals, gems, and metals
    "Garnet", "Ochre", "Lapis", "Onyx", "Quartz", "Beryl", "Opal", "Topaz",
    "Jasper", "Pyrite", "Slate", "Flint", "Pewter", "Bronze", "Gilded", "Mica",
    "Agate", "Basalt", "Brass", "Chalk", "Chrome", "Citrine", "Gilt", "Granite",
    "Iron", "Jade", "Jet", "Loam", "Marl", "Nickel", "Pumice", "Ruby",
    "Rust", "Shale", "Spinel", "Steel", "Sulfur", "Talc", "Zinc", "Zircon",
    # Botanical and natural
    "Cedar", "Alder", "Rowan", "Briar", "Thistle", "Sorrel", "Lichen", "Fern",
    "Hazel", "Linden", "Yarrow", "Laurel", "Myrtle", "Nettle", "Tansy", "Balsam",
    "Fennel", "Sedge", "Birch", "Aspen",
    "Acorn", "Anise", "Aster", "Beech", "Bracken", "Burdock", "Camphor", "Catkin",
    "Crocus", "Cypress", "Elder", "Elm", "Flax", "Gorse", "Hawthorn", "Heather",
    "Hemlock", "Holly", "Ivy", "Kelp", "Larch", "Lotus", "Lupine", "Mallow",
    "Maple", "Oak", "Olive", "Orchid", "Pine", "Poppy", "Reed", "Sage",
    "Spruce", "Sumac", "Thyme", "Yew",
    # Light, color, weather, and terrain
    "Vesper", "Solstice", "Dusk", "Dawn", "Crimson", "Russet", "Teal", "Coral",
    "Ivory", "Sable", "Umber", "Cerise", "Lumen", "Prism", "Zephyr", "Frost",
    "Mist", "Tide", "Rime", "Glint", "Cairn", "Sunlit", "Starlit", "Ash",
    "Aura", "Azure", "Blaze", "Breeze", "Brine", "Cirrus", "Comet", "Crag",
    "Cyan", "Dew", "Drift", "Dune", "Eclipse", "Fen", "Fjord", "Flare",
    "Gale", "Glade", "Gleam", "Haze", "Heath", "Luster", "Mauve", "Meadow",
    "Moor", "Nacre", "Nimbus", "Nocturne", "Nova", "Scarlet", "Sepia", "Sheen",
    "Squall", "Tarn", "Tawny", "Twilight", "Vale", "Verdant", "Wisp", "Zenith",
)
_INSECTS = (
    # Original 8
    "Moth", "Beetle", "Skipper", "Firefly", "Katydid", "Dragonfly", "Weevil", "Cicada",
    # Expanded arthropods and winged creatures
    "Scarab", "Lacewing", "Mantis", "Cricket", "Mayfly", "Damselfly", "Hornet", "Sawfly",
    "Stonefly", "Hoverfly", "Caddisfly", "Strider", "Swallowtail", "Monarch", "Fritillary",
    "Hairstreak", "Sphinx", "Locust", "Wasp", "Glowworm", "Weaver", "Longhorn", "Darter",
    "Hawker", "Skimmer", "Chafer", "Bumble", "Midge",
    # Butterflies and moths
    "Admiral", "Apollo", "Burnet", "Clearwing", "Footman", "Geometer", "Looper", "Luna",
    "Morpho", "Owlet", "Ringlet", "Satyr", "Silkmoth", "Underwing", "Viceroy",
    # Beetles and true bugs
    "Borer", "Carabid", "Darkling", "Earwig", "Harlequin", "Ladybird", "Leafhopper",
    "Planthopper", "Rove", "Shieldbug", "Stag", "Treehopper", "Whirligig",
    # Winged, nocturnal, and woodland arthropods
    "Antlion", "Backswimmer", "Centipede", "Cranefly", "Dobsonfly", "Drone", "Gnat",
    "Grasshopper", "Harvestman", "Ichneumon", "Lanternfly", "Leafcutter", "Millipede",
    "Orbweaver", "Pillbug", "Robberfly", "Scorpionfly", "Silverfish", "Snakefly",
    "Spittlebug", "Springtail", "Walkingstick",
)
_TOTAL_BASE_PAIRS = len(_FOUNDER_WORDS) * len(_INSECTS)
_ROMAN_NUMERALS = ("II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII")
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
    "Catppuccin Mocha": (
        "Pastel-vivid dark theme from sapphire and teal to peach and mauve",
        tuple(_hex(c) for c in (
            "#74C7EC", "#89DCEB", "#94E2D5", "#A6E3A1",
            "#F9E2AF", "#FAB387", "#F38BA8", "#CBA6F7", "#89B4FA",
        )),
    ),
    "Tokyo Night": (
        "Electric midnight palette of cyan, mint, amber, rose, and violet",
        tuple(_hex(c) for c in (
            "#7AA2F7", "#7DCFFF", "#73DACA", "#9ECE6A",
            "#E0AF68", "#FF9E64", "#F7768E", "#BB9AF7",
        )),
    ),
    "Dracula Vivid": (
        "High-contrast neon cyan, green, yellow, orange, pink, and purple",
        tuple(_hex(c) for c in (
            "#8BE9FD", "#50FA7B", "#F1FA8C", "#FFB86C",
            "#FF5555", "#FF79C6", "#BD93F9",
        )),
    ),
    "Solarized Accent": (
        "Balanced classic accents from cyan and green to amber and magenta",
        tuple(_hex(c) for c in (
            "#268BD2", "#2AA198", "#859900", "#B58900",
            "#CB4B16", "#DC322F", "#D33682", "#6C71C4",
        )),
    ),
    "Viridis Plasma": (
        "Perceptually uniform scientific gradient from violet through coral to gold",
        tuple(_hex(c) for c in (
            "#414487", "#2A788E", "#22A884", "#7AD151",
            "#FDE725", "#FCA636", "#E16462", "#B12A90",
        )),
    ),
    "Bioluminescent Reef": (
        "Deep-sea glow from aqua and seafoam through lime and coral to rose",
        tuple(_hex(c) for c in (
            "#00D2FF", "#3AEDB8", "#8BF57A", "#FFE066",
            "#FF8C61", "#FF5C8A", "#C77DFF",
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


def _roman_numeral(n: int) -> str:
    if 2 <= n <= len(_ROMAN_NUMERALS) + 1:
        return _ROMAN_NUMERALS[n - 2]
    parts: list[str] = []
    remaining = max(1, int(n))
    for value, symbol in (
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
        (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    ):
        while remaining >= value:
            parts.append(symbol)
            remaining -= value
    return "".join(parts)


def _pick_unique_name(
    rng: random.Random,
    used: set[str] | Iterable[str] | None = None,
    *,
    avoid_word: str | None = None,
    avoid_insect: str | None = None,
) -> str:
    words = tuple(w for w in _FOUNDER_WORDS if w != avoid_word) if avoid_word else _FOUNDER_WORDS
    insects = tuple(i for i in _INSECTS if i != avoid_insect) if avoid_insect else _INSECTS
    if not words:
        words = _FOUNDER_WORDS
    if not insects:
        insects = _INSECTS

    if used is None:
        return f"{rng.choice(words)} {rng.choice(insects)}"

    used_lookup = used if isinstance(used, (set, frozenset, dict)) else set(used)

    if len(used_lookup) < _TOTAL_BASE_PAIRS:
        # Fast path: random sampling preferring both a distinct modifier and species.
        for _ in range(64):
            cand = f"{rng.choice(words)} {rng.choice(insects)}"
            if cand not in used_lookup:
                return cand

        # Single deterministic scan when the base pool is nearly saturated,
        # visiting preferred (non-avoided) pairs first before any avoided ones.
        w_offset = rng.randrange(len(words))
        i_offset = rng.randrange(len(insects))
        ordered_words = [words[(w_offset + wi) % len(words)] for wi in range(len(words))]
        if avoid_word and len(words) < len(_FOUNDER_WORDS):
            ordered_words.append(avoid_word)
        ordered_insects = [insects[(i_offset + ii) % len(insects)] for ii in range(len(insects))]
        if avoid_insect and len(insects) < len(_INSECTS):
            ordered_insects.append(avoid_insect)
        for w in ordered_words:
            for ins in ordered_insects:
                cand = f"{w} {ins}"
                if cand not in used_lookup:
                    return cand

    # O(1) expected-time Roman numeral fallback once the base pair pool is exhausted.
    tier = max(2, len(used_lookup) // _TOTAL_BASE_PAIRS + 1)
    for _ in range(32):
        base = f"{rng.choice(words)} {rng.choice(insects)}"
        cand = f"{base} {_roman_numeral(tier)}"
        if cand not in used_lookup:
            return cand
    base = f"{rng.choice(words)} {rng.choice(insects)}"
    n = tier + 1
    while True:
        cand = f"{base} {_roman_numeral(n)}"
        if cand not in used_lookup:
            return cand
        n += 1


def founder_family(
    index: int,
    name_rng: random.Random,
    *,
    used: set[str] | Iterable[str] | None = None,
) -> str:
    """Return a clean, unique 1-based founder family name for this run."""
    if index < 1:
        raise ValueError("founder index must be 1-based")
    return _pick_unique_name(name_rng, used)


_PARENT_RE = re.compile(r"\bG(\d+)-(\d+)")
_TWO_PI = 2.0 * pi
_MAX_ANGLE_DIFF = pi / 12.0
_RMS_ANGLE_LIMIT_SQ = (pi / 22.5) ** 2


@lru_cache(maxsize=16384)
def _parent_branch(first_parent: str) -> str:
    parent = _PARENT_RE.search(first_parent)
    return f" / P{parent[1]}-{parent[2]}" if parent else ""


def specimen_name(family_name: str, generation: int, candidate: int,
                  parent_codes: tuple[str, ...] = ()) -> str:
    """Name a specimen with a compact primary-parent branch and unique run coordinates."""
    family = str(family_name).strip() or "Unassigned"
    branch = _parent_branch(parent_codes[0]) if parent_codes else ""
    return f"{family} G{max(0, int(generation)):02d}-{max(0, int(candidate)):02d}{branch}"


def _as_sorted(seq):
    n = len(seq)
    for i in range(1, n):
        if seq[i] < seq[i - 1]:
            return sorted(seq)
    return seq


def similar_detectors(angles, reference):
    """Keep a family close to its reference morphology, without angle drift."""
    n = len(angles)
    if n != len(reference):
        return False
    if n == 0:
        return True
    a = _as_sorted(angles)
    b = _as_sorted(reference)
    rms_limit_sq = n * _RMS_ANGLE_LIMIT_SQ
    two_pi = _TWO_PI
    max_diff = _MAX_ANGLE_DIFF
    for offset in range(n):
        sum_sq = 0.0
        ok = True
        for i in range(n):
            d = (a[i] - b[(i + offset) % n] + pi) % two_pi - pi
            if d < 0.0:
                d = -d
            if d > max_diff:
                ok = False
                break
            sum_sq += d * d
            if sum_sq > rms_limit_sq:
                ok = False
                break
        if ok:
            return True
    return False


def branch_family(
    family: str,
    generation: int,
    candidate: int,
    *,
    name_rng: random.Random | None = None,
    used: set[str] | Iterable[str] | None = None,
) -> str:
    """Coin a distinct binomial family name when a lineage diverges morphologically."""
    if name_rng is None:
        seed_bytes = hashlib.blake2b(
            f"{family}|{generation}|{candidate}".encode("utf-8"),
            digest_size=8,
        ).digest()
        name_rng = random.Random(int.from_bytes(seed_bytes, "big"))
    base = str(family).partition(" / ")[0].strip()
    parts = base.split()
    avoid_word = parts[0] if parts else None
    avoid_insect = parts[1] if len(parts) >= 2 else None
    return _pick_unique_name(name_rng, used, avoid_word=avoid_word, avoid_insect=avoid_insect)


def short_family_name(family: str) -> str:
    text = str(family).strip()
    base, separator, branch = text.partition(" / ")
    words = base.split()
    if separator:
        return f"{''.join(w[0] for w in words[:-1])}{words[-1]}/{branch}" if len(words) >= 2 else f"{base}/{branch}"
    if len(words) > 2 and words[-1].isdigit():
        return f"{words[0][0]}. {words[-2]} {words[-1]}"
    if len(text) <= 14 or len(words) < 2:
        return text
    if len(words) >= 3:
        return f"{words[0][0]}. {' '.join(words[1:])}"
    return f"{words[0][0]}. {words[1]}"


@lru_cache(maxsize=16384)
def _family_color_cached(palette_name: str, text: str) -> tuple[int, int, int]:
    founder = re.search(r" (\d+)$", text)
    if founder:
        # Low-discrepancy golden-ratio sampling spreads every family across the
        # full gradient range without ever repeating colors.
        t = (int(founder[1]) * _GOLDEN_RATIO) % 1.0
    else:
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
        t = int.from_bytes(digest[:4], "big") / (2**32 - 1)
    return sample_palette_gradient(palette_name, t)


def family_color(family_name: str) -> tuple[int, int, int]:
    """Return a unique, deterministic RGB color sampled from the active theme gradient."""
    return _family_color_cached(_ACTIVE_PALETTE, str(family_name))
