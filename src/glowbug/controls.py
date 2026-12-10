"""Customizable keyboard control definitions, key formatting, and conflict-safe bindings."""
from __future__ import annotations

from dataclasses import dataclass
import pygame


@dataclass(frozen=True)
class ControlSpec:
    action_id: str
    category: str
    label: str
    description: str
    default_key: str


CONTROL_CATEGORIES: tuple[str, ...] = ("Population Map", "Course & Drive")

CONTROL_SPECS: tuple[ControlSpec, ...] = (
    # Population Map & Training shortcuts
    ControlSpec("pop_play_pause", "Population Map", "Play / Pause", "Toggle population playback", "space"),
    ControlSpec("pop_restart", "Population Map", "Restart generation", "Rewind current generation playback to step 0", "r"),
    ControlSpec("pop_gen_earliest", "Population Map", "Earliest generation", "Skip to the earliest available generation", "home"),
    ControlSpec("pop_gen_prev", "Population Map", "Previous generation", "Step back one generation", "left"),
    ControlSpec("pop_gen_next", "Population Map", "Next generation", "Step forward one generation", "right"),
    ControlSpec("pop_gen_latest", "Population Map", "Latest generation", "Skip to the latest generation and auto-advance", "end"),
    ControlSpec("pop_follow", "Population Map", "Auto-advance", "Toggle following new generations automatically", "f"),
    ControlSpec("pop_agent_prev", "Population Map", "Previous specimen", "Focus the previous specimen in the roster", "up"),
    ControlSpec("pop_agent_next", "Population Map", "Next specimen", "Focus the next specimen in the roster", "down"),
    ControlSpec("pop_slower", "Population Map", "Slower playback", "Decrease population playback speed", "["),
    ControlSpec("pop_faster", "Population Map", "Faster playback", "Increase population playback speed", "]"),
    ControlSpec("pop_all_specimens", "Population Map", "All specimens", "Toggle between all specimens and focused specimen", "a"),
    ControlSpec("pop_family_tree", "Population Map", "Family tree", "Open the phylogenetic Family Tree view", "t"),
    ControlSpec("pop_review_gen", "Population Map", "Review generation", "Open the Generation Review gallery", "g"),
    ControlSpec("pop_inspect", "Population Map", "Inspect specimen", "Open the Brain & Specimen Inspector", "i"),
    ControlSpec("pop_filter_all", "Population Map", "Trail filter: All", "Show trails for all specimens", "1"),
    ControlSpec("pop_filter_parents", "Population Map", "Trail filter: Parents", "Show trails only for retained parents", "2"),
    ControlSpec("pop_filter_successes", "Population Map", "Trail filter: Wins", "Show trails only for successful specimens", "3"),
    ControlSpec("pop_filter_family", "Population Map", "Trail filter: Family", "Show trails only for the focused family", "4"),
    ControlSpec("pop_overlay_zones", "Population Map", "Zones overlay", "Toggle charging zones & food pickup radii", "z"),
    ControlSpec("pop_overlay_deaths", "Population Map", "Deaths overlay", "Toggle collision & fuel-out death heatmap", "d"),
    ControlSpec("pop_overlay_corridor", "Population Map", "Corridor overlay", "Toggle geodesic corridor-shaping gradient", "c"),
    # Course & Manual Drive shortcuts
    ControlSpec("course_play_pause", "Course & Drive", "Play / Pause", "Toggle course playback", "space"),
    ControlSpec("course_step", "Course & Drive", "Step forward", "Advance course simulation by one frame", "n"),
    ControlSpec("course_restart", "Course & Drive", "Restart course", "Restart the current course episode", "r"),
    ControlSpec("course_slower", "Course & Drive", "Slower playback", "Decrease course playback speed", "["),
    ControlSpec("course_faster", "Course & Drive", "Faster playback", "Increase course playback speed", "]"),
    ControlSpec("course_steer_left", "Course & Drive", "Steer left", "Manual drive: turn counterclockwise", "a"),
    ControlSpec("course_steer_right", "Course & Drive", "Steer right", "Manual drive: turn clockwise", "d"),
    ControlSpec("course_throttle_up", "Course & Drive", "Accelerate", "Manual drive: increase forward speed", "w"),
    ControlSpec("course_throttle_down", "Course & Drive", "Slow down", "Manual drive: decrease forward speed", "s"),
)

CONTROL_SPEC_BY_ID: dict[str, ControlSpec] = {spec.action_id: spec for spec in CONTROL_SPECS}

_RESERVED_KEYS: frozenset[int] = frozenset(
    {
        pygame.K_ESCAPE,
        pygame.K_TAB,
        pygame.K_RETURN,
        pygame.K_KP_ENTER,
        pygame.K_LSHIFT,
        pygame.K_RSHIFT,
        pygame.K_LCTRL,
        pygame.K_RCTRL,
        pygame.K_LALT,
        pygame.K_RALT,
        pygame.K_LMETA,
        pygame.K_RMETA,
        pygame.K_CAPSLOCK,
        pygame.K_NUMLOCK,
        pygame.K_SCROLLOCK,
        pygame.K_UNKNOWN,
    }
)

_DISPLAY_LABELS: dict[str, str] = {
    "space": "Space",
    "left": "Left",
    "right": "Right",
    "up": "Up",
    "down": "Down",
    "home": "Home",
    "end": "End",
    "page up": "PgUp",
    "page down": "PgDn",
    "backspace": "Bksp",
    "delete": "Del",
    "insert": "Ins",
    "minus": "-",
    "equals": "=",
    "left bracket": "[",
    "right bracket": "]",
}


def is_bindable_key(key: int) -> bool:
    """Return True if a pygame key code can safely be bound to a user action."""
    if not isinstance(key, int) or key in _RESERVED_KEYS:
        return False
    name = pygame.key.name(key).strip().lower()
    return bool(name and name != "unknown key")


def key_name_from_code(key: int) -> str | None:
    if not is_bindable_key(key):
        return None
    return pygame.key.name(key).strip().lower()


def key_code_for_name(name: str) -> int | None:
    if not isinstance(name, str):
        return None
    cleaned = name.strip().lower()
    if not cleaned:
        return None
    try:
        code = pygame.key.key_code(cleaned)
    except (ValueError, pygame.error):
        return None
    return code if is_bindable_key(code) else None


def display_key_name(name: str) -> str:
    cleaned = (name or "").strip().lower()
    if not cleaned:
        return "Unbound"
    if cleaned in _DISPLAY_LABELS:
        return _DISPLAY_LABELS[cleaned]
    if len(cleaned) == 1:
        return cleaned.upper()
    return cleaned.title()


def normalize_keybindings(raw: object) -> tuple[tuple[str, str], ...]:
    """Validate persisted overrides and return sorted (action_id, key_name) tuples."""
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, (list, tuple)):
        items = (item for item in raw if isinstance(item, (list, tuple)) and len(item) == 2)
    else:
        return ()
    overrides: dict[str, str] = {}
    for action_id, key_name in items:
        if not isinstance(action_id, str) or action_id not in CONTROL_SPEC_BY_ID:
            continue
        if not isinstance(key_name, str):
            continue
        cleaned = key_name.strip().lower()
        if cleaned == CONTROL_SPEC_BY_ID[action_id].default_key:
            continue
        if key_code_for_name(cleaned) is not None:
            overrides[action_id] = cleaned
    return tuple(sorted(overrides.items()))


class KeyBindings:
    """Active keybinding lookup table merged from defaults + user overrides."""

    def __init__(self, overrides: tuple[tuple[str, str], ...] | dict[str, str] = ()) -> None:
        self._overrides: dict[str, str] = dict(normalize_keybindings(overrides))
        self._codes: dict[str, int] = {}
        self._rebuild_codes()

    def _rebuild_codes(self) -> None:
        self._codes.clear()
        for spec in CONTROL_SPECS:
            name = self._overrides.get(spec.action_id, spec.default_key)
            code = key_code_for_name(name)
            if code is None:
                code = key_code_for_name(spec.default_key)
            if code is not None:
                self._codes[spec.action_id] = code

    def key_name_for(self, action_id: str) -> str:
        spec = CONTROL_SPEC_BY_ID[action_id]
        return self._overrides.get(action_id, spec.default_key)

    def key_for(self, action_id: str) -> int:
        return self._codes[action_id]

    def label_for(self, action_id: str) -> str:
        return display_key_name(self.key_name_for(action_id))

    def matches(self, action_id: str, event_key: int) -> bool:
        return self._codes.get(action_id) == event_key

    def is_custom(self, action_id: str) -> bool:
        return action_id in self._overrides

    def has_any_custom(self) -> bool:
        return bool(self._overrides)

    def overrides_tuple(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._overrides.items()))

    def set_binding(self, action_id: str, key_name: str) -> str | None:
        """Bind `action_id` to `key_name`, swapping any same-category conflict.

        Returns the label of a swapped action if a conflict was resolved, else None.
        """
        spec = CONTROL_SPEC_BY_ID.get(action_id)
        if spec is None:
            return None
        cleaned = key_name.strip().lower()
        if key_code_for_name(cleaned) is None:
            return None
        old_key = self.key_name_for(action_id)
        swapped_label: str | None = None
        if cleaned != old_key:
            for other in CONTROL_SPECS:
                if other.action_id != action_id and other.category == spec.category:
                    if self.key_name_for(other.action_id) == cleaned:
                        if old_key == other.default_key:
                            self._overrides.pop(other.action_id, None)
                        else:
                            self._overrides[other.action_id] = old_key
                        swapped_label = other.label
                        break
        if cleaned == spec.default_key:
            self._overrides.pop(action_id, None)
        else:
            self._overrides[action_id] = cleaned
        self._rebuild_codes()
        return swapped_label

    def reset_action(self, action_id: str) -> None:
        spec = CONTROL_SPEC_BY_ID.get(action_id)
        if spec is None:
            return
        self.set_binding(action_id, spec.default_key)

    def reset_all(self) -> None:
        self._overrides.clear()
        self._rebuild_codes()
