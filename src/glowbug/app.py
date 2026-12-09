"""Pygame UI for the current course demo and future Glowbug views."""

from __future__ import annotations

from dataclasses import dataclass, replace, field
from datetime import date
from bisect import bisect_right
from functools import lru_cache
from math import ceil, cos, hypot, isfinite, floor, log10, pi, sin
import sys

import pygame
import pygame.freetype
import pygame.gfxdraw

from .geometry import Vec2, Circle, shape_vertices, shape_clearance
from .maps import MapDefinition, default_map
from .editor import MapEditor
from .seeds import SavedSeed, default_seed_path, load_seeds, save_seed, random_seed
from .specimen_inspector import SpecimenInspector
from .presets import RunPreset, builtin_presets, default_preset_path, load_presets, save_preset
from .simulation import (
    AGENT_RADIUS,
    ARENA_HEIGHT,
    ARENA_WIDTH,
    CHARGE_RANGE,
    FIXED_STEP,
    FuelConfig,
    MAX_CHARGE_PER_SECOND,
    MAX_FUEL,
    SENSOR_COUNT,
    SENSOR_RANGE,
    SensorConfig,
    Episode,
    Outcome,
    Scenario,
)
from .training import (
    DEFAULT_MUTATION_PERCENTAGE,
    FITNESS_VERSION,
    EpisodeResult,
    GenerationSummary,
    TrainingConfig,
    TrainingRun,
    policy_for_result,
    ReactivePolicy,
    result_from_episode,
)
from .comparison_ui import CompareViewState
from .families import (
    active_family_palette,
    family_color,
    family_palette_description,
    family_palette_names,
    family_palette_swatches,
    set_family_palette,
    short_family_name,
)
from .run_records_ui import RunRecordsView
from .generation_review import GenerationReviewView
from .generation_library_ui import draw_library_controls, handle_library_event, activate_library_action
from .goal import GOAL_LABEL, PLATFORM_RADIUS, sensed_ray
from .goal_drawing import draw_goal_platform
from .family_history import FamilyHistory
from .outcome_chart import OutcomeChart
from .training_dashboard import (
    GraphExplorer,
    control_rects as _dashboard_control_rects,
    draw_dashboard,
    graph_at as _dashboard_graph_at,
)
from .user_settings import DEFAULT_GRAPH_MAX_GENERATIONS, UserSettings, load_user_settings, save_user_settings

INITIAL_SIZE = (1440, 900)
HEADER_HEIGHT = 72

# Laboratory slate-graphite ramp. Warm amber marks the agent, primary actions,
# and active focus; sage green and restrained coral mark outcomes and alerts.
BG = (14, 16, 19)
SURFACE = (21, 24, 29)
RAISED = (29, 33, 40)
HOVER = (38, 43, 52)
EDGE = (45, 51, 61)
EDGE_LIGHT = (68, 76, 90)
HIGHLIGHT = (56, 63, 75)
TEXT = (240, 242, 245)
SECONDARY = (172, 180, 192)
MUTED = (122, 131, 145)
QUIET = (96, 104, 118)
AMBER = (245, 185, 66)
AMBER_DARK = (54, 43, 24)
GREEN = (76, 195, 138)
CORAL = (229, 91, 91)
CORAL_DARK = (62, 31, 34)
RAY_MISS = (118, 127, 140)
COURSE = (24, 28, 34)
OBSTACLE = (78, 85, 98)
PLAYBACK_SPEEDS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
FUEL_FIELDS = {
    "start_amount": ("Starting fuel", "Fuel available when each specimen spawns"),
    "capacity": ("Fuel capacity", "Maximum fuel a specimen can hold"),
    "movement_cost": ("Movement cost / px", "Fuel spent per pixel travelled"),
    "recharge_multiplier": ("Recharge multiplier", "1× = up to 30 fuel per second near an obstacle"),
    "charge_range": ("Charging range / px", "Clearance from the specimen edge to an obstacle"),
}

FUEL_TOGGLES = {
    "recharge_at_walls": ("Recharge at border walls", "Charging distance is measured from the specimen edge"),
}
DETECTOR_FIELDS = {
    "ray_length": ("Ray length / px", "Maximum distance each detector can sense"),
    "min_rays": ("Minimum detectors", "Smallest allowed layout (1-32)"),
    "max_rays": ("Maximum detectors", "Largest allowed layout (1-32)"),
    "fuel_per_ray_second": ("Fuel / detector / second", "Extra sensing cost, even when stationary"),
}
SETTINGS_SECTIONS = {
    "Evolution": {
        "kill_percentage": ("Purge %", "Weighted random purge: lower fitness has a higher eviction chance (0-100%)"),
        "protect_top": ("Protect top X contenders", "Keep the highest-fitness contenders out of the purge draw"),
        "mutation_percentage": ("Mutation %", "Chance each evolvable trait mutates (0-100%)"),
        "step_limit": ("Step limit", "Maximum simulation steps per specimen"),
    },
    "Fuel": {**FUEL_FIELDS, **FUEL_TOGGLES},
    "Detectors": DETECTOR_FIELDS,
    "Themes": {},
    "Presets": {},
}
RUN_FIELDS = {
    "kill_percentage": ("Purge %", "Weighted random purge: lower fitness has a higher eviction chance (0-100%)"),
    "protect_top": ("Protect top X contenders", "Highest-fitness contenders excluded from the purge draw (0 = none)"),
    "mutation_percentage": ("Mutation %", "Chance each evolvable trait mutates (0-100%)"),
    "step_limit": ("Step limit", "Maximum simulation steps per specimen"),
    **FUEL_FIELDS, **DETECTOR_FIELDS,
}


def _fuel_settings_rects(layout, state=None):
    panel = pygame.Rect(0, 0, 680, 624)
    panel.center = layout.content_rect.center
    rects = {"panel": panel, "fuel_close": pygame.Rect(panel.right - 128, panel.bottom - 52, 104, 34)}
    section = state.settings_section if state is not None else "Evolution"
    tab_gap = 8
    tab_w = (panel.width - 48 - tab_gap * (len(SETTINGS_SECTIONS) - 1)) // len(SETTINGS_SECTIONS)
    for index, label in enumerate(SETTINGS_SECTIONS):
        rects["section_" + label] = pygame.Rect(panel.x + 24 + index * (tab_w + tab_gap), panel.y + 84, tab_w, 34)
    if section == "Evolution":
        pitch, row_h, top_y = 50, 32, panel.y + 134
        for index, key in enumerate(SETTINGS_SECTIONS[section]):
            rects[key] = pygame.Rect(panel.right - 168, top_y + index * pitch, 144, row_h)
        base_idx = len(SETTINGS_SECTIONS[section])
        for offset, extra_key in enumerate(("evaluation_backend", "brain_type", "geodesic_shaping", "adaptive_mutation")):
            rects[extra_key] = pygame.Rect(panel.right - 168, top_y + (base_idx + offset) * pitch, 144, row_h)
    else:
        for index, key in enumerate(SETTINGS_SECTIONS[section]):
            rects[key] = pygame.Rect(panel.right - 168, panel.y + 140 + index * 62, 144, 36)
    if section == "Themes":
        names = family_palette_names()
        scroll = max(0, min(getattr(state, "theme_scroll", 0), max(0, len(names) - 6))) if state is not None else 0
        for row, name in enumerate(names[scroll:scroll + 6]):
            rects[f"theme_{name}"] = pygame.Rect(panel.x + 24, panel.y + 140 + row * 54, panel.width - 56, 48)
        rects["graph_max_generations"] = pygame.Rect(panel.right - 168, panel.y + 480, 144, 36)
    if section == "Presets":
        rects["preset_name"] = pygame.Rect(panel.x + 24, panel.y + 156, 444, 36)
        rects["preset_save"] = pygame.Rect(panel.right - 196, panel.y + 156, 172, 36)
        rects["preset_list"] = pygame.Rect(panel.x + 24, panel.y + 226, panel.width - 48, 130)
        rects["builtin_preset_list"] = pygame.Rect(panel.x + 24, panel.y + 370, panel.width - 48, 164)
    return rects

NAV_ITEMS = (
    ("course", "Course"),
    ("training", "Training"),
    ("maps", "Maps"),
    ("compare", "Compare"),
    ("runs", "Runs"),
)
FUTURE_COPY = {
    "training": (
        "Training",
        "Track how policies perform across generations and episodes",
        "Training is not available in this build",
    ),
    "compare": (
        "Compare",
        "Compare evolved agents with random movement under equal limits",
        "Configure a batch in Training, then start it in Compare",
    ),
    "runs": (
        "Run records",
        "Reopen a run with its course, settings, and results intact",
        "Saving and loading are not available in this build",
    ),
}


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    margin: int
    gap: int
    content_top: int
    content_bottom: int
    inspector_width: int
    course_rect: pygame.Rect
    inspector_rect: pygame.Rect
    content_rect: pygame.Rect
    world_rect: pygame.Rect
    world_scale: float

    @classmethod
    def for_size(cls, width: int, height: int) -> Layout:
        margin = 24 if width >= 1280 else 16
        gap = 16
        content_top = HEADER_HEIGHT + 16
        content_bottom = 16
        inspector_width = min(392, max(340, round(width * 0.29)))
        content_height = max(420, height - content_top - content_bottom)
        course_width = width - margin * 2 - gap - inspector_width
        course_rect = pygame.Rect(margin, content_top, course_width, content_height)
        inspector_rect = pygame.Rect(
            course_rect.right + gap,
            content_top,
            inspector_width,
            content_height,
        )
        content_rect = pygame.Rect(
            margin,
            content_top,
            width - margin * 2,
            content_height,
        )

        title_height = 48
        legend_height = 24
        world_scale = min(
            1.0,
            (course_width - margin) / ARENA_WIDTH,
            (content_height - title_height - legend_height - 24) / ARENA_HEIGHT,
        )
        world_width = round(ARENA_WIDTH * world_scale)
        world_height = round(ARENA_HEIGHT * world_scale)
        world_x = course_rect.x + (course_width - world_width) // 2
        usable_top = course_rect.y + title_height
        usable_height = content_height - title_height - legend_height
        world_y = usable_top + (usable_height - world_height) // 2
        world_rect = pygame.Rect(world_x, world_y, world_width, world_height)

        return cls(
            width=width,
            height=height,
            margin=margin,
            gap=gap,
            content_top=content_top,
            content_bottom=content_bottom,
            inspector_width=inspector_width,
            course_rect=course_rect,
            inspector_rect=inspector_rect,
            content_rect=content_rect,
            world_rect=world_rect,
            world_scale=world_scale,
        )

    def point(self, point: Vec2) -> tuple[int, int]:
        return (
            round(self.world_rect.x + point[0] * self.world_scale),
            round(self.world_rect.y + point[1] * self.world_scale),
        )

    def rect(self, x: float, y: float, width: float, height: float) -> pygame.Rect:
        return pygame.Rect(
            round(self.world_rect.x + x * self.world_scale),
            round(self.world_rect.y + y * self.world_scale),
            round(width * self.world_scale),
            round(height * self.world_scale),
        )


@dataclass
class TrainingViewState:
    seed: int = field(default_factory=random_seed)
    seed_text: str = ""
    seed_mode: str = "random"
    seed_label: str = "Random each run"
    seed_used: bool = False
    saved_seeds: list[SavedSeed] = field(default_factory=list)
    seed_dropdown_open: bool = False
    seed_dropdown_scroll: int = 0
    seed_dropdown_cursor: int = 0
    seed_save_open: bool = False
    seed_name: str = ""
    seed_name_replace: bool = False
    seed_message: str = ""
    editing_seed: bool = False
    editing_field: str | None = None
    field_text: str = ""
    population_size: int = 16
    generation_limit: int = 8
    extension_amount: int = 1
    extension_text: str = "1"
    god_mode: bool = False
    budget_complete: bool = False
    generation_waiting: bool = False
    library_open: bool = False
    library_candidate: int = 1
    library_message: str = ""
    library_focus: str = "close"
    library_keyboard_focus: bool = False
    library_import_blocked: bool = False
    library_open: bool = False
    library_message: str = ""
    library_candidate: int = 1
    run: TrainingRun | None = None
    status: str = "ready"
    status_detail: str = "Choose run settings, then start training with a fresh random seed."
    current_generation: int = 0
    current_candidate: int = 0
    episodes_completed: int = 0
    generations_completed: int = 0
    summaries: list[GenerationSummary] | None = None
    best_episode: EpisodeResult | None = None
    error: str | None = None
    population_view: bool = False
    population_results: dict[int, list[EpisodeResult]] | None = None
    view_generation: int = 1
    selected_candidate: int = 1
    all_specimens: bool = True
    fuel_settings_open: bool = False
    fuel_config: FuelConfig = FuelConfig()
    map_definition: MapDefinition = field(default_factory=default_map)
    kill_percentage: float = 95.0
    protect_top: int = 0
    mutation_percentage: float = DEFAULT_MUTATION_PERCENTAGE
    step_limit: int = 900
    sensor_config: SensorConfig = SensorConfig()
    settings_section: str = "Evolution"
    fuel_input_error: str | None = None
    field_replace: bool = False
    population_scroll: int = 0
    family_scroll: int = 0
    playback_position: float = 0.0
    playback_rate: float = 1.0
    playback_playing: bool = False
    follow_generations: bool = True
    inspector: SpecimenInspector | None = None
    generation_review: GenerationReviewView | None = None
    saved_presets: list[RunPreset] = field(default_factory=list)
    preset_name: str = ""
    editing_preset_name: bool = False
    preset_name_replace: bool = False
    preset_scroll: int = 0
    builtin_preset_scroll: int = 0
    theme_scroll: int = 0
    preset_message: str = ""
    evaluation_backend: str = "cpu"
    brain_type: str = "mlp"
    geodesic_shaping: bool = True
    adaptive_mutation: bool = True
    backend_status: str = ""
    family_history: FamilyHistory = field(default_factory=FamilyHistory)
    summary_revision: int = 0
    outcome_chart: OutcomeChart = field(default_factory=OutcomeChart)
    graph_max_generations: int = DEFAULT_GRAPH_MAX_GENERATIONS
    dashboard_visibility: dict[str, bool] = field(default_factory=lambda: {
        "fitness": True, "outcomes": True, "families": True, "progress": True,
    })
    graph_explorer: GraphExplorer | None = None

    def __post_init__(self) -> None:
        if not self.seed_text:
            self.seed_text = str(self.seed)
        if self.summaries is None:
            self.summaries = []
        if self.population_results is None:
            self.population_results = {}
        prefs = load_user_settings()
        self.graph_max_generations = prefs.graph_max_generations
        set_family_palette(prefs.family_palette)


class _SmoothFont:
    """Drop-in pygame.font.Font adapter backed by pygame.freetype for crisp,
    unpixelated antialiased text without SDL_ttf's harsh hinting or faux bold."""

    def __init__(self, path: str | None, size: float) -> None:
        if not pygame.freetype.get_init():
            pygame.freetype.init()
        self._ft = pygame.freetype.Font(path, size)
        self._ft.antialiased = True
        self._ft.kerning = True
        self._ft.pad = True
        self._height = max(1, int(round(self._ft.get_sized_height())))
        self._render_cached = lru_cache(maxsize=2048)(self._render_uncached)
        self._size_cached = lru_cache(maxsize=4096)(self._size_uncached)

    def _render_uncached(self, text: str, color: tuple[int, int, int]) -> pygame.Surface:
        surface, _ = self._ft.render(text, fgcolor=color)
        return surface

    def _size_uncached(self, text: str) -> tuple[int, int]:
        rect = self._ft.get_rect(text)
        return (int(rect.width), self._height)

    def render(self, text: str, antialias: bool, color: tuple[int, int, int]) -> pygame.Surface:
        return self._render_cached(str(text), tuple(color[:3]))

    def size(self, text: str) -> tuple[int, int]:
        return self._size_cached(str(text))

    def get_height(self) -> int:
        return self._height

    def get_ascent(self) -> int:
        return int(round(self._ft.get_sized_ascender()))


_scrim_cache: dict[tuple[tuple[int, int], int], pygame.Surface] = {}


def _get_scrim(size: tuple[int, int], alpha: int = 175) -> pygame.Surface:
    key = (size, alpha)
    surf = _scrim_cache.get(key)
    if surf is None:
        if len(_scrim_cache) > 6:
            _scrim_cache.clear()
        surf = pygame.Surface(size, pygame.SRCALPHA)
        surf.fill((0, 0, 0, alpha))
        _scrim_cache[key] = surf
    return surf


@lru_cache(maxsize=16)
def _match_font_path(candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        path = pygame.font.match_font(name)
        if path:
            return path
    return None


_SANS_SEMIBOLD = ("segoeuisemibold", "bahnschrift", "inter", "sfprodisplay", "dejavusans", "arial")
_SANS_REGULAR = ("bahnschrift", "segoeui", "inter", "helvetica", "dejavusans", "arial")
_MONO_MEDIUM = ("jetbrainsmonomedium", "jetbrainsmonoregular", "cascadiamonoregular", "consolas", "dejavusansmono")


@lru_cache(maxsize=64)
def _font(size: float, *, mono: bool = False, bold: bool = False) -> _SmoothFont:
    candidates = _MONO_MEDIUM if mono else (_SANS_SEMIBOLD if bold else _SANS_REGULAR)
    return _SmoothFont(_match_font_path(candidates), size)


def _make_fonts() -> dict[str, _SmoothFont]:
    return {
        "brand": _font(20, bold=True),
        "title": _font(22, bold=True),
        "section": _font(15.5, bold=True),
        "metric": _font(22, mono=True),
        "body": _font(14),
        "small": _font(12.5),
        "micro": _font(11.5, bold=True),
        "number": _font(14, mono=True),
        "number_sm": _font(12, mono=True),
    }


def _aa_circle(
    surface: pygame.Surface,
    color: tuple[int, int, int],
    center: tuple[int, int],
    radius: int,
    *,
    width: int = 0,
) -> None:
    x, y = int(round(center[0])), int(round(center[1]))
    r = max(1, int(round(radius)))
    if width == 0:
        pygame.gfxdraw.filled_circle(surface, x, y, r, color)
        pygame.gfxdraw.aacircle(surface, x, y, r, color)
    elif width == 1:
        pygame.gfxdraw.aacircle(surface, x, y, r, color)
    else:
        pygame.draw.circle(surface, color, (x, y), r, width)


def _aa_line(
    surface: pygame.Surface,
    color: tuple[int, int, int],
    start: tuple[int, int],
    end: tuple[int, int],
) -> None:
    pygame.draw.aaline(surface, color, start, end)


def _aa_poly(
    surface: pygame.Surface,
    color: tuple[int, int, int],
    points: list[tuple[int, int]],
) -> None:
    pygame.gfxdraw.filled_polygon(surface, points, color)
    pygame.gfxdraw.aapolygon(surface, points, color)


def _draw_icon(
    surface: pygame.Surface,
    name: str,
    center: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    cx, cy = int(round(center[0])), int(round(center[1]))
    if name == "dice":
        box = pygame.Rect(cx - 6, cy - 6, 13, 13)
        pygame.draw.rect(surface, color, box, width=1, border_radius=3)
        for dx, dy in ((-3, -3), (0, 0), (3, 3)):
            _aa_circle(surface, color, (cx + dx, cy + dy), 1)
    elif name == "save":
        box = pygame.Rect(cx - 6, cy - 6, 13, 13)
        pygame.draw.rect(surface, color, box, width=1, border_radius=2)
        pygame.draw.rect(surface, color, pygame.Rect(cx - 3, cy - 6, 7, 5), width=1)
        pygame.draw.rect(surface, color, pygame.Rect(cx - 3, cy + 2, 7, 5), width=1)
    elif name == "chevron_left":
        _aa_line(surface, color, (cx + 2, cy - 4), (cx - 2, cy))
        _aa_line(surface, color, (cx - 2, cy), (cx + 2, cy + 4))
        _aa_line(surface, color, (cx + 3, cy - 4), (cx - 1, cy))
        _aa_line(surface, color, (cx - 1, cy), (cx + 3, cy + 4))
    elif name == "chevron_right":
        _aa_line(surface, color, (cx - 2, cy - 4), (cx + 2, cy))
        _aa_line(surface, color, (cx + 2, cy), (cx - 2, cy + 4))
        _aa_line(surface, color, (cx - 3, cy - 4), (cx + 1, cy))
        _aa_line(surface, color, (cx + 1, cy), (cx - 3, cy + 4))
    elif name == "latest":
        _aa_poly(surface, color, [(cx - 5, cy - 5), (cx + 2, cy), (cx - 5, cy + 5)])
        pygame.draw.rect(surface, color, pygame.Rect(cx + 3, cy - 5, 2, 11), border_radius=1)
    elif name == "follow":
        # Continuous auto-advance loop icon (two opposing rounded flow arrows)
        _aa_line(surface, color, (cx - 5, cy - 3), (cx + 4, cy - 3))
        _aa_line(surface, color, (cx - 5, cy - 2), (cx + 4, cy - 2))
        _aa_poly(surface, color, [(cx + 2, cy - 6), (cx + 6, cy - 3), (cx + 2, cy)])
        _aa_line(surface, color, (cx - 4, cy + 3), (cx + 5, cy + 3))
        _aa_line(surface, color, (cx - 4, cy + 2), (cx + 5, cy + 2))
        _aa_poly(surface, color, [(cx - 2, cy), (cx - 6, cy + 3), (cx - 2, cy + 6)])
    elif name in ("eye", "eye_off"):
        pygame.draw.ellipse(surface, color, pygame.Rect(cx - 7, cy - 4, 14, 9), 1)
        _aa_circle(surface, color, (cx, cy), 2)
        if name == "eye_off":
            _aa_line(surface, color, (cx - 7, cy + 6), (cx + 7, cy - 6))
    elif name == "play":
        _aa_poly(surface, color, [(cx - 4, cy - 5), (cx + 5, cy), (cx - 4, cy + 5)])
    elif name == "pause":
        pygame.draw.rect(surface, color, pygame.Rect(cx - 5, cy - 5, 3, 11), border_radius=1)
        pygame.draw.rect(surface, color, pygame.Rect(cx + 2, cy - 5, 3, 11), border_radius=1)
    elif name == "step_back":
        pygame.draw.rect(surface, color, pygame.Rect(cx - 5, cy - 5, 2, 11), border_radius=1)
        _aa_poly(surface, color, [(cx + 5, cy - 5), (cx - 2, cy), (cx + 5, cy + 5)])
    elif name == "step_forward":
        _aa_poly(surface, color, [(cx - 5, cy - 5), (cx + 2, cy), (cx - 5, cy + 5)])
        pygame.draw.rect(surface, color, pygame.Rect(cx + 3, cy - 5, 2, 11), border_radius=1)
    elif name == "slower":
        _aa_poly(surface, color, [(cx, cy - 4), (cx - 6, cy), (cx, cy + 4)])
        _aa_poly(surface, color, [(cx + 6, cy - 4), (cx, cy), (cx + 6, cy + 4)])
    elif name == "faster":
        _aa_poly(surface, color, [(cx - 6, cy - 4), (cx, cy), (cx - 6, cy + 4)])
        _aa_poly(surface, color, [(cx, cy - 4), (cx + 6, cy), (cx, cy + 4)])
    elif name == "restart":
        arc_rect = pygame.Rect(cx - 5, cy - 5, 11, 11)
        pygame.draw.arc(surface, color, arc_rect, 0.5, 5.4, 2)
        _aa_poly(surface, color, [(cx + 2, cy - 7), (cx + 6, cy - 3), (cx + 1, cy - 2)])
    elif name == "settings":
        for dy, kx in ((-4, -2), (0, 3), (4, -1)):
            pygame.draw.line(surface, color, (cx - 6, cy + dy), (cx + 6, cy + dy), 1)
            _aa_circle(surface, color, (cx + kx, cy + dy), 2)
    elif name == "grid":
        for dx in (-5, 1):
            for dy in (-5, 1):
                pygame.draw.rect(surface, color, pygame.Rect(cx + dx, cy + dy, 4, 4), border_radius=1)
    elif name == "stop":
        pygame.draw.rect(surface, color, pygame.Rect(cx - 4, cy - 4, 9, 9), border_radius=2)


_tooltip_requests: list | None = None


def _discard_tooltips() -> None:
    """A newly opened modal hides tooltip requests from the layer below it."""
    if _tooltip_requests is not None:
        _tooltip_requests.clear()


def _draw_tooltip(surface, text, anchor, fonts) -> None:
    if _tooltip_requests is not None:
        _tooltip_requests.append((surface, text, anchor.copy(), fonts))
    else:
        _paint_tooltip(surface, text, anchor, fonts)


def _paint_tooltip(
    surface: pygame.Surface,
    text: str,
    anchor: pygame.Rect,
    fonts: dict[str, _SmoothFont],
) -> None:
    if not text:
        return
    img = fonts["small"].render(text, True, TEXT)
    tip = pygame.Rect(0, 0, img.get_width() + 16, img.get_height() + 10)
    tip.midtop = (anchor.centerx, anchor.bottom + 6)
    if tip.bottom > surface.get_height() - 8:
        tip.midbottom = (anchor.centerx, anchor.top - 6)
    tip.clamp_ip(surface.get_rect().inflate(-12, -12))
    old_clip = surface.get_clip()
    surface.set_clip(None)
    pygame.draw.rect(surface, RAISED, tip, border_radius=6)
    pygame.draw.rect(surface, EDGE_LIGHT, tip, width=1, border_radius=6)
    surface.blit(img, (tip.x + 8, tip.y + 5))
    surface.set_clip(old_clip)


def _text(
    surface: pygame.Surface,
    value: str,
    position: tuple[int, int],
    font: pygame.font.Font,
    color: tuple[int, int, int] = TEXT,
    max_width: int | None = None,
) -> pygame.Rect:
    if max_width is not None:
        value = _fitted_text(value, font, max_width)
    return surface.blit(font.render(value, True, color), position)


def _center_text(
    surface: pygame.Surface,
    value: str,
    rect: pygame.Rect,
    font: pygame.font.Font,
    color: tuple[int, int, int] = TEXT,
) -> None:
    image = font.render(value, True, color)
    surface.blit(image, image.get_rect(center=rect.center))


def _panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fill: tuple[int, int, int] = SURFACE,
    radius: int = 12,
    *,
    border: tuple[int, int, int] = EDGE,
) -> None:
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)
    # Subtle top edge highlight for dark-surface depth without glow.
    if rect.width > radius * 2 + 8:
        pygame.draw.line(
            surface,
            HIGHLIGHT,
            (rect.x + radius, rect.y + 1),
            (rect.right - radius, rect.y + 1),
            1,
        )


def _nav_rects(layout: Layout) -> dict[str, pygame.Rect]:
    item_width = 112
    item_gap = 4
    total = len(NAV_ITEMS) * item_width + (len(NAV_ITEMS) - 1) * item_gap
    start_x = layout.width - layout.margin - total
    tab_height = 44
    return {
        key: pygame.Rect(start_x + index * (item_width + item_gap), HEADER_HEIGHT - tab_height, item_width, tab_height)
        for index, (key, _) in enumerate(NAV_ITEMS)
    }


def _mode_rects(layout: Layout) -> dict[Scenario, pygame.Rect]:
    panel = layout.inspector_rect
    x = panel.x + 16
    width = panel.width - 32
    gap = 8
    button_width = (width - gap * 2) // 3
    y = panel.y + 168
    height = 40
    return {
        scenario: pygame.Rect(x + index * (button_width + gap), y, button_width, height)
        for index, scenario in enumerate(Scenario)
    }


def _restart_rect(layout: Layout) -> pygame.Rect:
    panel = layout.inspector_rect
    return pygame.Rect(panel.right - 112, panel.y + 12, 96, 32)


def _playback_rects(layout: Layout) -> dict[str, pygame.Rect]:
    panel = layout.inspector_rect
    left = panel.x + 16
    width = panel.width - 32
    gap = 8
    button_width = (width - gap * 2) // 3
    y = panel.y + 306
    height = 34
    return {
        "pause": pygame.Rect(left, y, button_width, height),
        "step": pygame.Rect(left + button_width + gap, y, button_width, height),
        "speed": pygame.Rect(left + 2 * (button_width + gap), y, width - 2 * (button_width + gap), height),
    }


def _focus_items(page: str, training_state: TrainingViewState | None = None) -> tuple[tuple[str, str], ...]:
    if page == "training" and training_state is not None and training_state.fuel_settings_open:
        if training_state.settings_section == "Themes":
            return tuple(("training", key) for key in (*("section_" + name for name in SETTINGS_SECTIONS), *(f"theme_{name}" for name in family_palette_names()), "graph_max_generations", "fuel_close"))
        if training_state.settings_section == "Presets":
            return tuple(("training", key) for key in (*("section_" + name for name in SETTINGS_SECTIONS), "preset_name", "preset_save", *(f"preset_load_{index}" for index in range(training_state.preset_scroll, min(len(training_state.saved_presets), training_state.preset_scroll + 5))), "fuel_close"))
        extra = ("evaluation_backend", "brain_type", "geodesic_shaping", "adaptive_mutation") if training_state.settings_section == "Evolution" else ()
        return tuple(("training", key) for key in (*("section_" + name for name in SETTINGS_SECTIONS), *SETTINGS_SECTIONS[training_state.settings_section], *extra, "fuel_close"))
    items = [("nav", key) for key, _ in NAV_ITEMS]
    if page == "course":
        items.extend(("scenario", scenario.value) for scenario in Scenario)
        items.extend(("playback", key) for key in ("pause", "step", "speed"))
        items.append(("restart", "restart"))
    elif page == "training" and training_state is not None:
        if _training_active(training_state):
            items.append(("training", "stop"))
        else:
            items.extend(
                ("training", key)
                for key in (
                    "seed",
                    "seed_random",
                    "saved_seeds",
                    "population",
                    "generations",
                    "start",
                    "fuel_settings",
                )
            )
        if training_state.best_episode is not None:
            items.append(("training", "replay"))
        items.append(("training", "seed_save"))
        items.append(("training", "view"))
        if training_state.status in ("ready", "completed", "stopped", "error", "budget_complete"):
            items.append(("training", "import_generation"))
        items.append(("training", "god_mode"))
        if training_state.budget_complete:
            items.extend(("training", key) for key in ("extension", "extend"))
        if training_state.god_mode and training_state.run and training_state.run.running:
            items.extend(("training", key) for key in ("manual_toggle", "manual_step"))
        if training_state.population_view:
            items.extend(("training", key) for key in ("generation_previous", "generation_next", "generation_latest", "follow_generations", "agent_previous", "playback", "agent_next", "slower", "faster", "all_specimens", "review_generation"))
        else:
            items.extend(("training", f"graph_{name}") for name in ("fitness", "outcomes", "families", "progress"))
    elif page == "compare":
        items.extend(("compare", key) for key in ("start", "stop", "evolved", "random", "replay"))
    elif page == "runs":
        items.extend(("runs", key) for key in RunRecordsView.ACTIONS)
    return tuple(items)


def _dashboard_rect(layout: Layout) -> pygame.Rect:
    content = layout.content_rect
    return pygame.Rect(content.x + 16, content.y + 328, content.width - 32, content.height - 344)


def _training_rects(layout: Layout) -> dict[str, pygame.Rect]:
    content = layout.content_rect
    left = content.x + 28
    y = content.y + 162
    body_left = content.x + 16
    chart_width = (content.width - 32 - 12) // 2
    chart_right = body_left + chart_width
    return {
        "seed": pygame.Rect(left, y, 136, 34),
        "seed_random": pygame.Rect(left + 142, y, 34, 34),
        "seed_save": pygame.Rect(left + 182, y, 34, 34),
        "saved_seeds": pygame.Rect(left + 228, y, 162, 34),
        "population": pygame.Rect(left + 406, y, 112, 34),
        "generations": pygame.Rect(left + 530, y, 112, 34),
        "start": pygame.Rect(left + 662, y, 34, 34),
        "stop": pygame.Rect(left + 662, y, 34, 34),
        "replay": pygame.Rect(left + 706, y, 34, 34),
        "fuel_settings": pygame.Rect(left + 750, y, 34, 34),
        "extension": pygame.Rect(left + 88, y + 44, 88, 30),
        "extend": pygame.Rect(left + 184, y + 44, 120, 30),
        "god_mode": pygame.Rect(left + 328, y + 44, 116, 30),
        "manual_toggle": pygame.Rect(left + 456, y + 44, 34, 30),
        "manual_step": pygame.Rect(left + 502, y + 44, 120, 30),
        "view": pygame.Rect(max(left + 640, content.right - 180), y + 44, 152, 30),
    }


def _seed_save_rects(layout):
    panel = pygame.Rect(0, 0, 560, 252)
    panel.center = layout.content_rect.center
    return {
        "panel": panel,
        "name": pygame.Rect(panel.x + 24, panel.y + 84, panel.width - 48, 36),
        "seed_save_confirm": pygame.Rect(panel.right - 128, panel.bottom - 56, 104, 32),
        "seed_save_cancel": pygame.Rect(panel.right - 244, panel.bottom - 56, 104, 32),
    }


def _seed_dropdown_rows(layout, state):
    anchor = _training_rects(layout)["saved_seeds"]
    width = 360
    return [
        (index, pygame.Rect(anchor.x, anchor.bottom + 4 + row * 32, width, 32))
        for row, index in enumerate(range(state.seed_dropdown_scroll, min(len(state.saved_seeds) + 1, state.seed_dropdown_scroll + 8)))
    ]


def _reload_seeds(state):
    try:
        state.saved_seeds = load_seeds()
        state.seed_message = ""
    except (OSError, ValueError) as error:
        state.seed_message = f"Could not read seeds: {error}"


def _select_saved_seed(state, index):
    if index == 0:
        previous = state.seed
        while state.seed == previous:
            state.seed = random_seed()
        state.seed_mode = "random"
        state.seed_label = "Random each run"
    else:
        state.seed = state.saved_seeds[index - 1].seed
        state.seed_mode = "saved"
        state.seed_label = state.saved_seeds[index - 1].name
    state.seed_text = str(state.seed)
    state.seed_used = False
    state.seed_dropdown_open = False


def _save_named_seed(state):
    try:
        save_seed(state.seed_name, state.seed)
        _reload_seeds(state)
    except (OSError, ValueError) as error:
        state.seed_message = f"Could not save seed: {error}"
        return
    state.seed_save_open = False
    state.seed_message = f"Saved {state.seed_name.strip()}"
    pygame.key.stop_text_input()


def _fitted_text(value, font, width):
    text = str(value)
    if width <= 0:
        return ""
    if font.size(text)[0] <= width:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if font.size(text[:mid] + "...")[0] <= width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + "..." if lo > 0 else "..."


def _draw_seed_overlay(surface, layout, fonts, mouse, focus, state):
    if state.seed_dropdown_open:
        for index, rect in _seed_dropdown_rows(layout, state):
            hovering = rect.collidepoint(mouse) or state.seed_dropdown_cursor == index
            pygame.draw.rect(surface, HOVER if hovering else RAISED, rect)
            pygame.draw.rect(surface, EDGE_LIGHT, rect, 1)
            label = "Random each run" if index == 0 else f"{state.saved_seeds[index - 1].name}  |  {state.saved_seeds[index - 1].seed}"
            _text(surface, _fitted_text(label, fonts["small"], rect.width - 24), (rect.x + 12, rect.y + 8), fonts["small"])
        if state.seed_message:
            rows = _seed_dropdown_rows(layout, state)
            if rows:
                rect = pygame.Rect(rows[-1][1].x, rows[-1][1].bottom, rows[-1][1].width, 32)
                pygame.draw.rect(surface, RAISED, rect)
                _text(surface, _fitted_text(state.seed_message, fonts["small"], rect.width - 24), (rect.x + 12, rect.y + 8), fonts["small"], CORAL)
    if not state.seed_save_open:
        return
    overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 170))
    surface.blit(overlay, (0, 0))
    rects = _seed_save_rects(layout)
    panel = rects["panel"]
    _panel(surface, panel, fill=SURFACE, radius=14, border=EDGE_LIGHT)
    _text(surface, "Save seed", (panel.x + 24, panel.y + 18), fonts["title"])
    _text(surface, f"Seed {state.seed}", (panel.x + 24, panel.y + 50), fonts["number_sm"], SECONDARY)
    pygame.draw.rect(surface, BG, rects["name"], border_radius=8)
    pygame.draw.rect(surface, AMBER, rects["name"], 1, border_radius=8)
    display = state.seed_name + "|"
    while fonts["body"].size(display)[0] > rects["name"].width - 24:
        display = display[1:]
    _text(surface, display, (rects["name"].x + 12, rects["name"].y + 9), fonts["body"])
    _text(surface, _fitted_text(str(default_seed_path()), fonts["small"], panel.width - 48), (panel.x + 24, panel.y + 132), fonts["small"], MUTED)
    if state.seed_message:
        _text(surface, _fitted_text(state.seed_message, fonts["small"], panel.width - 48), (panel.x + 24, panel.y + 158), fonts["small"], CORAL)
    _draw_control_button(surface, rects["seed_save_cancel"], "Cancel", fonts, mouse, focus, "seed_save_cancel")
    _draw_control_button(surface, rects["seed_save_confirm"], "Save", fonts, mouse, focus, "seed_save_confirm", primary=True)


def _handle_seed_overlay_event(event, layout, state):
    if event.type in (pygame.QUIT, pygame.VIDEORESIZE):
        return False
    if state.seed_save_open:
        if event.type == pygame.TEXTINPUT:
            text = event.text.replace("\n", "").replace("\r", "")
            state.seed_name = ("" if state.seed_name_replace else state.seed_name) + text
            state.seed_name_replace = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_BACKSPACE:
                state.seed_name = "" if state.seed_name_replace else state.seed_name[:-1]
                state.seed_name_replace = False
            elif event.key == pygame.K_a and event.mod & pygame.KMOD_CTRL:
                state.seed_name_replace = True
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                _save_named_seed(state)
            elif event.key == pygame.K_ESCAPE:
                state.seed_save_open = False
                pygame.key.stop_text_input()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            rects = _seed_save_rects(layout)
            if rects["seed_save_confirm"].collidepoint(event.pos):
                _save_named_seed(state)
            elif rects["seed_save_cancel"].collidepoint(event.pos):
                state.seed_save_open = False
                pygame.key.stop_text_input()
        return True
    if not state.seed_dropdown_open:
        return False
    if event.type == pygame.KEYDOWN:
        if event.key in (pygame.K_DOWN, pygame.K_UP):
            delta = 1 if event.key == pygame.K_DOWN else -1
            state.seed_dropdown_cursor = max(0, min(len(state.saved_seeds), state.seed_dropdown_cursor + delta))
            state.seed_dropdown_scroll = max(0, min(state.seed_dropdown_scroll, state.seed_dropdown_cursor))
            if state.seed_dropdown_cursor >= state.seed_dropdown_scroll + 8:
                state.seed_dropdown_scroll = state.seed_dropdown_cursor - 7
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            _select_saved_seed(state, state.seed_dropdown_cursor)
        elif event.key in (pygame.K_ESCAPE, pygame.K_TAB):
            state.seed_dropdown_open = False
        return True
    if event.type == pygame.MOUSEWHEEL:
        state.seed_dropdown_scroll = max(0, min(max(0, len(state.saved_seeds) - 7), state.seed_dropdown_scroll - event.y))
        return True
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        for index, rect in _seed_dropdown_rows(layout, state):
            if rect.collidepoint(event.pos):
                _select_saved_seed(state, index)
                return True
        state.seed_dropdown_open = False
        return _training_rects(layout)["saved_seeds"].collidepoint(event.pos)
    return False


def _population_view_rects(layout: Layout) -> dict[str, pygame.Rect]:
    content = layout.content_rect
    body_y = content.y + 328
    body_height = content.bottom - 16 - body_y
    body_left = content.x + 16
    body_width = content.width - 32
    gap = 16
    map_width = int((body_width - gap) * 0.68)
    map_panel = pygame.Rect(body_left, body_y, map_width, body_height)
    roster = pygame.Rect(map_panel.right + gap, body_y, body_width - map_width - gap, body_height)
    # Generation controls beside "Population path" title
    gen_x = map_panel.x + 152
    gen_y = map_panel.y + 12
    counter_width = min(224, max(156, map_panel.width // 4))
    next_x = gen_x + 36 + counter_width + 8
    # Playback icon toolbar grouped cleanly: [prev | play | next]  [slower | speed | faster]  [all]
    tb_y = map_panel.y + 50
    tb_x = map_panel.x + 16
    return {
        "map": map_panel,
        "roster": roster,
        "generation_previous": pygame.Rect(gen_x, gen_y, 30, 28),
        "generation_label": pygame.Rect(gen_x + 36, gen_y, counter_width, 28),
        "generation_next": pygame.Rect(next_x, gen_y, 30, 28),
        "generation_latest": pygame.Rect(next_x + 36, gen_y, 30, 28),
        "follow_generations": pygame.Rect(next_x + 72, gen_y, 30, 28),
        "agent_previous": pygame.Rect(tb_x, tb_y, 34, 30),
        "playback": pygame.Rect(tb_x + 40, tb_y, 40, 30),
        "agent_next": pygame.Rect(tb_x + 86, tb_y, 34, 30),
        "slower": pygame.Rect(tb_x + 136, tb_y, 34, 30),
        "faster": pygame.Rect(tb_x + 228, tb_y, 34, 30),
        "all_specimens": pygame.Rect(tb_x + 278, tb_y, 108, 30),
        "review_generation": pygame.Rect(roster.right - 128, roster.y + 72, 112, 26),
        "family_bar": pygame.Rect(roster.x + 16, roster.y + 104, roster.width - 32, 14),
        "view": _training_rects(layout)["view"],
        "roster_list": pygame.Rect(roster.x + 16, roster.y + 126, roster.width - 32, max(80, roster.height - 156)),
    }


def _visible_training_control_rects(layout: Layout, state: TrainingViewState):
    """Use the same visible view's controls for mouse hit testing."""
    controls = _training_rects(layout)
    if state.population_view:
        controls.pop("view")
        containers = {"map", "roster", "roster_list", "family_bar", "generation_label"}
        controls.update((key, rect) for key, rect in _population_view_rects(layout).items() if key not in containers)
    else:
        controls.update((f"graph_{key}", rect) for key, rect in _dashboard_control_rects(_dashboard_rect(layout)).items())
    return controls


def _navigate_generation(state: TrainingViewState, target: str) -> None:
    """Change the viewed generation without changing the playback run state."""
    maximum = max(state.current_generation, max((state.population_results or {}).keys(), default=1))
    if target in ("generation_previous", "generation_next"):
        state.follow_generations = False
        delta = -1 if target == "generation_previous" else 1
        state.view_generation = max(1, min(maximum, state.view_generation + delta))
    elif target == "generation_latest":
        state.view_generation = max(1, maximum)
        state.follow_generations = True
    else:
        return
    state.selected_candidate = 1
    state.population_scroll = 0
    state.family_scroll = 0
    state.playback_position = 0.0


def _draw_header(
    surface: pygame.Surface,
    layout: Layout,
    page: str,
    fonts: dict[str, pygame.font.Font],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
) -> None:
    pygame.draw.rect(surface, SURFACE, pygame.Rect(0, 0, layout.width, HEADER_HEIGHT))
    pygame.draw.line(surface, EDGE, (0, HEADER_HEIGHT - 1), (layout.width, HEADER_HEIGHT - 1), 1)

    # Minimal geometric glowbug mark: amber core with 3 antialiased sensor ticks.
    mark_x, mark_y = layout.margin + 12, HEADER_HEIGHT // 2
    for angle in (-0.65, 0.0, 0.65):
        end = (round(mark_x + cos(angle) * 14), round(mark_y + sin(angle) * 14))
        _aa_line(surface, AMBER, (mark_x, mark_y), end)
    _aa_circle(surface, BG, (mark_x, mark_y), 7)
    _aa_circle(surface, AMBER, (mark_x, mark_y), 5)

    _text(surface, "Glowbug", (layout.margin + 32, 14), fonts["brand"])
    _text(surface, "Ray-sensing navigation laboratory", (layout.margin + 32, 41), fonts["small"], MUTED)

    for key, label in NAV_ITEMS:
        rect = _nav_rects(layout)[key]
        selected = page == key
        hovering = rect.collidepoint(mouse)
        if selected:
            # Connected bottom tab: fills with workspace BG and breaks the header bottom border.
            pygame.draw.rect(
                surface,
                BG,
                pygame.Rect(rect.x, rect.y, rect.width, rect.height + 1),
                border_top_left_radius=8,
                border_top_right_radius=8,
            )
            pygame.draw.rect(
                surface,
                EDGE,
                pygame.Rect(rect.x, rect.y, rect.width, rect.height + 1),
                width=1,
                border_top_left_radius=8,
                border_top_right_radius=8,
            )
            # Erase bottom hairline so the tab connects seamlessly into the workspace below.
            pygame.draw.line(surface, BG, (rect.x + 1, HEADER_HEIGHT - 1), (rect.right - 2, HEADER_HEIGHT - 1), 2)
            # Crisp amber top indicator bar.
            pygame.draw.line(surface, AMBER, (rect.x + 12, rect.y + 1), (rect.right - 13, rect.y + 1), 2)
        elif hovering:
            pygame.draw.rect(
                surface,
                RAISED,
                pygame.Rect(rect.x, rect.y + 2, rect.width, rect.height - 3),
                border_top_left_radius=8,
                border_top_right_radius=8,
            )
        label_font = fonts["section"] if selected else fonts["body"]
        _center_text(surface, label, pygame.Rect(rect.x, rect.y + 2, rect.width, rect.height - 2), label_font, TEXT if selected or hovering else MUTED)


def _draw_map_shape(surface, shape, point, scale, color=OBSTACLE):
    if isinstance(shape, Circle):
        pygame.draw.circle(surface, color, point((shape.cx, shape.cy)), max(1, round(shape.radius * scale)))
    else:
        pygame.draw.polygon(surface, color, [point(vertex) for vertex in shape_vertices(shape)])


def _draw_course(
    surface: pygame.Surface,
    episode: Episode,
    fonts: dict[str, pygame.font.Font],
    layout: Layout,
) -> None:
    _panel(surface, layout.course_rect)
    _text(surface, episode.map_definition.name[:60], (layout.course_rect.x + 16, layout.course_rect.y + 12), fonts["section"])
    _text(surface, "900 × 650 px", (layout.course_rect.right - 112, layout.course_rect.y + 14), fonts["small"], SECONDARY)

    world = layout.world_rect
    pygame.draw.rect(surface, COURSE, world, border_radius=8)

    # The course and the agent's traveled path carry the visual detail;
    # there is no decorative grid competing with either one.
    bounds = episode.course.bounds
    pygame.draw.rect(surface, EDGE_LIGHT, layout.rect(bounds.x, bounds.y, bounds.width, bounds.height), width=2)
    if episode.goal_platform_enabled:
        draw_goal_platform(surface, layout.point(episode.map_definition.waypoints[-1]), layout.world_scale)

    for index, (_, obstacle) in enumerate(episode.course.obstacles):
        colors = episode.map_definition.obstacle_colors
        color = colors[index] if index < len(colors) and colors[index] else OBSTACLE
        _draw_map_shape(surface, obstacle, layout.point, layout.world_scale, color)

    start_point = layout.point(episode.path[0])
    goal_point = layout.point(episode.waypoints[-1] if episode.waypoints else episode.map_definition.waypoints[-1])
    pygame.draw.circle(surface, SECONDARY, start_point, max(4, round(6 * layout.world_scale)), 2)
    if not episode.goal_platform_enabled:
        pygame.draw.circle(surface, AMBER, goal_point, max(8, round(10 * layout.world_scale)), 2)
    _text(surface, "Start", (start_point[0] - 18, start_point[1] + 12), fonts["small"], SECONDARY)
    _text(surface, "Goal", (goal_point[0] - 16, goal_point[1] + 12), fonts["small"], AMBER)

    agent_color = family_color(getattr(episode, "family_name", "")) if getattr(episode, "family_name", "") else AMBER
    if len(episode.path) > 1:
        points = [layout.point(point) for point in episode.path]
        pygame.draw.lines(surface, agent_color, False, points, max(2, round(3 * layout.world_scale)))

    position = layout.point(episode.position)
    for reading in episode.sensors():
        end = layout.point(reading.result.end)
        ray_color = GREEN if reading.result.hit_label == GOAL_LABEL else AMBER if reading.result.hit else RAY_MISS
        if reading.result.hit:
            pygame.draw.line(surface, ray_color, position, end, 2)
            _aa_circle(surface, ray_color, end, max(2, round(3 * layout.world_scale)))
        else:
            _aa_line(surface, ray_color, position, end)

    radius = max(7, round(AGENT_RADIUS * layout.world_scale))
    _aa_circle(surface, BG, position, radius + 2)
    _aa_circle(surface, agent_color, position, radius)
    eye = layout.point(
        (
            episode.position[0] + 5 * cos(episode.heading),
            episode.position[1] + 5 * sin(episode.heading),
        )
    )
    _aa_circle(surface, BG, eye, max(2, round(2 * layout.world_scale)))

    legend_y = layout.course_rect.bottom - 24
    x = layout.course_rect.x + 16
    pygame.draw.line(surface, agent_color, (x, legend_y + 7), (x + 20, legend_y + 7), 2)
    _text(surface, "Agent path", (x + 28, legend_y), fonts["small"], SECONDARY)
    pygame.draw.line(surface, RAY_MISS, (x + 190, legend_y + 7), (x + 210, legend_y + 7), 1)
    _text(surface, "No hit", (x + 218, legend_y), fonts["small"], SECONDARY)


def _outcome(outcome: Outcome) -> tuple[str, tuple[int, int, int]]:
    if outcome is Outcome.RUNNING:
        return "In progress", AMBER
    if outcome is Outcome.SUCCESS:
        return "Goal reached", GREEN
    return outcome.value.title(), CORAL


def _draw_mode_buttons(
    surface: pygame.Surface,
    layout: Layout,
    selected: Scenario | None,
    fonts: dict[str, pygame.font.Font],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
) -> None:
    labels = {
        Scenario.SCRIPTED: ("Route", "1"),
        Scenario.COLLISION: ("Collision", "2"),
        Scenario.TIMEOUT: ("Timeout", "3"),
    }
    for scenario, rect in _mode_rects(layout).items():
        active = selected is not None and scenario is selected
        hovering = rect.collidepoint(mouse)
        fill = AMBER_DARK if active else HOVER if hovering else RAISED
        pygame.draw.rect(surface, fill, rect, border_radius=8)
        pygame.draw.rect(surface, AMBER if active else EDGE, rect, width=1, border_radius=8)
        label, shortcut = labels[scenario]
        _center_text(surface, label, pygame.Rect(rect.x, rect.y + 4, rect.width, 20), fonts["body"], TEXT if active else SECONDARY)
        _center_text(surface, shortcut, pygame.Rect(rect.x, rect.y + 22, rect.width, 14), fonts["small"], AMBER if active else MUTED)


def _draw_playback_controls(
    surface: pygame.Surface,
    layout: Layout,
    fonts: dict[str, _SmoothFont],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    paused: bool,
    speed: float,
    terminal: bool,
) -> None:
    rects = _playback_rects(layout)
    pause_label = "Ended" if terminal else "Resume" if paused else "Pause"
    items = (
        ("pause", pause_label, None if terminal else ("play" if paused else "pause")),
        ("step", "Step", "step_forward"),
        ("speed", f"{speed:g}×", None),
    )
    for key, label, icon_name in items:
        rect = rects[key]
        hovering = rect.collidepoint(mouse)
        active = key == "pause" and not paused and not terminal
        fill = AMBER_DARK if active else (HOVER if hovering else RAISED)
        border = AMBER if active else (EDGE_LIGHT if hovering else EDGE)
        ink = TEXT if (active or hovering) else SECONDARY
        pygame.draw.rect(surface, fill, rect, border_radius=8)
        pygame.draw.rect(surface, border, rect, width=1, border_radius=8)
        if icon_name:
            img = fonts["small"].render(label, True, ink)
            total_w = 14 + 6 + img.get_width()
            sx = rect.centerx - total_w // 2
            _draw_icon(surface, icon_name, (sx + 7, rect.centery), ink)
            surface.blit(img, (sx + 20, rect.centery - img.get_height() // 2))
        else:
            _center_text(surface, label, rect, fonts["number_sm"], ink)


def _draw_inspector(
    surface: pygame.Surface,
    episode: Episode,
    fonts: dict[str, pygame.font.Font],
    layout: Layout,
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    paused: bool,
    playback_speed: float,
) -> None:
    panel = layout.inspector_rect
    _panel(surface, panel)
    left = panel.x + 16
    right = panel.right - 16
    restart = _restart_rect(layout)
    hovering = restart.collidepoint(mouse)
    pygame.draw.rect(surface, HOVER if hovering else RAISED, restart, border_radius=8)
    pygame.draw.rect(surface, EDGE_LIGHT if hovering else EDGE, restart, width=1, border_radius=8)
    r_ink = TEXT if hovering else SECONDARY
    r_img = fonts["small"].render("Restart", True, r_ink)
    r_sx = restart.centerx - (14 + 6 + r_img.get_width()) // 2
    _draw_icon(surface, "restart", (r_sx + 7, restart.centery), r_ink)
    surface.blit(r_img, (r_sx + 20, restart.centery - r_img.get_height() // 2))

    is_training_replay = episode.policy is not None
    is_random_baseline = is_training_replay and (
        getattr(episode.policy, "baseline_action_seed", None) is not None
        or type(episode.policy).__name__ == "RandomMovementPolicy"
    )
    title = ("Random baseline" if is_random_baseline else "Evolved policy") if is_training_replay else "Episode"
    subtitle = (
        f"Generation {episode.policy_generation} · Seed {episode.policy_seed}"
        if is_training_replay
        else episode.scenario.value.replace("_", " ").title()
    )
    _text(surface, title, (left, panel.y + 12), fonts["title"])
    _text(surface, subtitle, (left, panel.y + 42), fonts["small"], SECONDARY)

    status, status_color = _outcome(episode.outcome)
    row_y = panel.y + 76
    _text(surface, "Outcome", (left, row_y), fonts["small"], SECONDARY)
    _text(surface, status, (left + 88, row_y), fonts["body"], status_color)
    _text(surface, "Step", (left, row_y + 24), fonts["small"], SECONDARY)
    _text(surface, f"{episode.steps} / {episode.step_limit}", (left + 88, row_y + 24), fonts["number"], TEXT)
    _text(surface, "Score", (left + 204, row_y + 24), fonts["small"], SECONDARY)
    _text(surface, f"{episode.score:4d}", (left + 252, row_y + 24), fonts["number"], TEXT)

    divider_y = panel.y + 132
    pygame.draw.line(surface, EDGE, (left, divider_y), (right, divider_y), 1)
    _text(surface, "Scenario", (left, divider_y + 12), fonts["section"])
    _draw_mode_buttons(surface, layout, None if is_training_replay else episode.scenario, fonts, mouse, focus)

    note_y = panel.y + 220
    if is_random_baseline:
        _text(surface, "Random actions; rays do not steer movement.", (left, note_y), fonts["small"], TEXT)
        _text(surface, "Score is route progress, not training fitness.", (left, note_y + 18), fonts["small"], SECONDARY)
    elif is_training_replay:
        _text(surface, "Policy movement uses ray readings only.", (left, note_y), fonts["small"], TEXT)
        _text(surface, "Score is route progress, not training fitness.", (left, note_y + 18), fonts["small"], SECONDARY)
    elif episode.scenario is Scenario.SCRIPTED:
        _text(surface, "Fixed waypoints; rays do not drive movement.", (left, note_y), fonts["small"], TEXT)
        _text(surface, "Score is route progress, not training fitness.", (left, note_y + 18), fonts["small"], SECONDARY)
    elif episode.scenario is Scenario.COLLISION:
        _text(surface, "Collision demo stops at a barrier.", (left, note_y), fonts["small"], TEXT)
        _text(surface, "Score is route progress, not training fitness.", (left, note_y + 18), fonts["small"], SECONDARY)
    else:
        _text(surface, "Stationary demo waits until its step limit.", (left, note_y), fonts["small"], TEXT)
        _text(surface, "Score stays at zero; it is not training fitness.", (left, note_y + 18), fonts["small"], SECONDARY)
    if is_training_replay and episode.goal_platform_enabled:
        pygame.draw.rect(surface, SURFACE, (left, note_y + 16, right - left, 20))
        _text(surface, f"Goal coverage {episode.goal_overlap:.0%} | Best {episode.peak_goal_overlap:.0%}", (left, note_y + 18), fonts["small"], GREEN)
    fuel_y = note_y + 46
    fuel_label = f"Fuel · charging +{episode.charge_rate:.0f}/s" if episode.charge_rate > 0 else "Fuel"
    _text(surface, fuel_label, (left, fuel_y), fonts["small"], GREEN if episode.charge_rate > 0 else SECONDARY)
    fuel_value = f"{episode.fuel:.1f}/{episode.fuel_config.capacity:g}"
    _text(surface, fuel_value, (right - fonts["number_sm"].size(fuel_value)[0], fuel_y), fonts["number_sm"], TEXT)
    fuel_bar = pygame.Rect(left, fuel_y + 20, right - left, 8)
    pygame.draw.rect(surface, BG, fuel_bar, border_radius=4)
    fill_width = round(fuel_bar.width * max(0.0, min(1.0, episode.fuel / episode.fuel_config.capacity)))
    if fill_width:
        pygame.draw.rect(surface, GREEN if episode.fuel > 30 else CORAL, pygame.Rect(fuel_bar.x, fuel_bar.y, fill_width, fuel_bar.height), border_radius=4)

    _draw_playback_controls(
        surface,
        layout,
        fonts,
        mouse,
        focus,
        paused,
        playback_speed,
        episode.terminal,
    )

    readings_y = panel.y + 354
    pygame.draw.line(surface, EDGE, (left, readings_y), (right, readings_y), 1)
    _text(surface, "Sensor readings", (left, readings_y + 12), fonts["section"])
    _text(surface, f"{episode.sensor_config.ray_length:g} px · {len(episode.sensor_angles)} detectors (first 12)", (left, readings_y + 36), fonts["small"], MUTED)

    readings = episode.sensors()
    sensor_top = readings_y + 60
    cell_width = (right - left - 16) // 2
    for index, reading in enumerate(readings[:12]):
        column = index % 2
        row = index // 2
        x = left + column * (cell_width + 16)
        y = sensor_top + row * 22
        _text(surface, f"R{index + 1:02d}", (x, y), fonts["number_sm"], MUTED)
        if reading.result.hit:
            value = f"{reading.result.distance:4.0f} px"
            state = "hit"
            state_color = AMBER
        else:
            value = "—"
            state = "clear"
            state_color = MUTED
        _text(surface, value, (x + 34, y), fonts["number_sm"], TEXT)
        _text(surface, state, (x + 98, y), fonts["small"], state_color)

    state_y = panel.y + 558
    pygame.draw.line(surface, EDGE, (left, state_y), (right, state_y), 1)
    _text(surface, "Agent state", (left, state_y + 12), fonts["section"])
    _text(surface, "Position", (left, state_y + 38), fonts["small"], SECONDARY)
    _text(
        surface,
        f"{episode.position[0]:.1f}, {episode.position[1]:.1f} px",
        (left + 72, state_y + 38),
        fonts["number_sm"],
    )
    action = episode.action
    if action.target is None:
        action_value = action.label if action.speed == 0 else f"{action.label} · {action.speed:g} px/s"
    elif is_training_replay:
        action_value = (
            f"{action.label} · WP {episode.waypoint_index + 1} "
            f"({action.target[0]:.0f}, {action.target[1]:.0f}) · "
            f"{action.speed:.0f} px/s"
        )
    else:
        action_value = (
            f"WP {episode.waypoint_index + 1} · "
            f"({action.target[0]:.0f}, {action.target[1]:.0f}) · {action.speed:g} px/s"
        )
    _text(surface, "Action", (left, state_y + 62), fonts["small"], SECONDARY)
    _text(surface, _fitted_text(action_value, fonts["small"], right - left - 72), (left + 72, state_y + 62), fonts["small"], TEXT)

    footer_y = panel.bottom - 28
    _text(surface, "Space pause · N step · R restart", (left, footer_y), fonts["small"], MUTED)


def _future_header(surface: pygame.Surface, layout: Layout, page: str, fonts: dict[str, pygame.font.Font]) -> tuple[int, int, int, int]:
    title, description, availability = FUTURE_COPY[page]
    rect = layout.content_rect
    _panel(surface, rect)
    left = rect.x + 24
    _text(surface, title, (left, rect.y + 20), fonts["title"])
    _text(surface, description, (left, rect.y + 52), fonts["body"], SECONDARY)
    _text(surface, availability, (left, rect.y + 80), fonts["small"], MUTED)
    pygame.draw.line(surface, EDGE, (left, rect.y + 108), (rect.right - 24, rect.y + 108), 1)
    return left, rect.y + 124, rect.right - 24, rect.bottom - 20


def _draw_training_preview(surface: pygame.Surface, layout: Layout, fonts: dict[str, pygame.font.Font]) -> None:
    left, top, right, bottom = _future_header(surface, layout, "training", fonts)
    width = right - left
    summary_height = 76
    summary = pygame.Rect(left, top, width, summary_height)
    _panel(surface, summary, fill=RAISED, radius=8)
    metrics = ("Generations", "Success rate", "Median fitness", "Episodes")
    cell_width = width // len(metrics)
    for index, label in enumerate(metrics):
        x = left + index * cell_width + 16
        if index:
            pygame.draw.line(surface, EDGE, (left + index * cell_width, top + 12), (left + index * cell_width, top + summary_height - 12), 1)
        _text(surface, label, (x, top + 12), fonts["small"], SECONDARY)
        _text(surface, "—", (x, top + 36), fonts["section"], MUTED)

    body_y = top + summary_height + 16
    body_height = bottom - body_y
    settings_width = max(300, width // 3)
    chart = pygame.Rect(left, body_y, width - settings_width - 16, body_height)
    settings = pygame.Rect(chart.right + 16, body_y, settings_width, body_height)
    _panel(surface, chart, fill=RAISED, radius=8)
    _text(surface, "Fitness by generation", (chart.x + 16, chart.y + 16), fonts["section"])
    pygame.draw.line(surface, EDGE, (chart.x + 16, chart.y + 44), (chart.right - 16, chart.y + 44), 1)
    _center_text(surface, "Training data will appear here", pygame.Rect(chart.x + 16, chart.y + 72, chart.width - 32, max(80, body_height - 96)), fonts["body"], MUTED)

    _panel(surface, settings, fill=RAISED, radius=8)
    _text(surface, "Run settings", (settings.x + 16, settings.y + 16), fonts["section"])
    pygame.draw.line(surface, EDGE, (settings.x + 16, settings.y + 44), (settings.right - 16, settings.y + 44), 1)
    for index, label in enumerate(("Seed", "Population", "Generation limit")):
        y = settings.y + 64 + index * 56
        _text(surface, label, (settings.x + 16, y), fonts["small"], SECONDARY)
        _text(surface, "Not available", (settings.x + 16, y + 20), fonts["body"], MUTED)


def _training_active(state: TrainingViewState) -> bool:
    return state.status in ("running", "stopping", "budget_complete")


def _can_explore_graphs(state: TrainingViewState) -> bool:
    if not state.summaries:
        return False
    if state.status in ("completed", "stopped", "error", "idle", "budget_complete"):
        return True
    if state.generation_waiting:
        return True
    return not _training_active(state)


def _toggle_manual_generations(state: TrainingViewState) -> None:
    run = state.run
    if not state.god_mode or run is None or not run.running or state.budget_complete:
        return
    if getattr(run, "_automatic", False):
        run.stop_generations()
    else:
        run.start_generations()


def _refresh_summary_views(state, summary):
    review = state.generation_review
    if review and review.generation == summary.generation:
        review.summary = summary
    for inspector in (state.inspector, review.inspector if review else None):
        if inspector:
            inspector._summary_by_gen[summary.generation] = summary
            inspector.summaries = list(state.summaries)
            if inspector.result.generation == summary.generation:
                inspector.selection_status = inspector._selection_for(inspector.result)
                inspector._static_rows = inspector._build_static_rows(inspector.result, inspector.selection_status)


def _update_training_state(state: TrainingViewState) -> None:
    if state.run is None:
        return
    touched_generations: set[int] = set()
    for kind, payload in state.run.drain_events():
        if kind == "candidate":
            generation, candidate = payload
            state.current_generation, state.current_candidate = generation, candidate
            state.status = "running"
            state.generation_waiting = False
            if state.god_mode and candidate == 1:
                state.view_generation = generation
                state.playback_position = 0.0
        elif kind == "generation_ready":
            state.current_generation = payload
            state.generation_waiting = True
            state.status_detail = f"God mode paused at generation {payload}; edit specimens or advance one generation."
        elif kind == "population_edited":
            state._preview_cache = None
            results = _view_results(state)
            review = state.generation_review
            for inspector in (state.inspector, review.inspector if review else None):
                if inspector and inspector.result.generation == payload:
                    result = next((r for r in results if r.candidate == inspector.result.candidate), None)
                    if result:
                        inspector._load_specimen(result, 0.0, inspector.selection_status)
            if review and review.generation == payload:
                review.all_results = review.results = tuple(sorted(results, key=lambda r: (-r.fitness, r.candidate)))
        elif kind == "budget_complete":
            state.episodes_completed, state.generations_completed = payload
            state.budget_complete = True
            state.status = "budget_complete"
            state.status_detail = f"Generation {state.generation_limit} complete. Extend by an amount to continue."
        elif kind == "budget_extended":
            state.budget_complete = False
            state.status = "running"
        elif kind == "episode_updated":
            entries = state.population_results.setdefault(payload.generation, [])
            entries[:] = [payload if r.candidate == payload.candidate else r for r in entries]
            state.best_episode = max((r for values in state.population_results.values() for r in values), key=lambda r: r.fitness, default=None)
            _population_trail_cache.clear()
            _chart_surface_cache.clear()
            review = state.generation_review
            inspectors = [state.inspector, review.inspector if review else None]
            for inspector in inspectors:
                if inspector and (inspector.result.generation, inspector.result.candidate) == (payload.generation, payload.candidate):
                    inspector._load_specimen(payload, 0.0, inspector.selection_status)
            if review and review.generation == payload.generation:
                review.all_results = tuple(sorted(entries, key=lambda r: (-r.fitness, r.candidate)))
                review.results = review.all_results
                review._ranks = {r.candidate: i + 1 for i, r in enumerate(review.results)}
        elif kind == "episode":
            result, completed = payload
            state.current_generation = result.generation
            state.current_candidate = result.candidate
            state.episodes_completed = completed
            generation_results = state.population_results.setdefault(result.generation, [])
            generation_results.append(result)
            touched_generations.add(result.generation)
            if state.best_episode is None or result.fitness > state.best_episode.fitness:
                state.best_episode = result
        elif kind == "episodes_batch":
            batch, completed = payload
            if batch:
                gen = batch[0].generation
                state.current_generation = gen
                state.current_candidate = batch[-1].candidate
                state.episodes_completed = completed
                generation_results = state.population_results.setdefault(gen, [])
                if not generation_results:
                    generation_results.extend(batch)
                else:
                    generation_results.extend(batch)
                    touched_generations.add(gen)
                batch_best = max(batch, key=lambda r: r.fitness)
                if state.best_episode is None or batch_best.fitness > state.best_episode.fitness:
                    state.best_episode = batch_best
        elif kind == "generation":
            state.summary_revision += 1
            state.population_results[payload.generation].sort(key=lambda item: item.candidate)
            state.summaries.append(payload)
            state.generations_completed = payload.generation
            state.current_generation = payload.generation
            _compact_old_generations(state, payload.generation)
            _refresh_summary_views(state, payload)
        elif kind == "generation_selection":
            state.summary_revision += 1
            existing = (len(state.summaries) - 1 if state.summaries and state.summaries[-1].generation == payload.generation
                        else next((i for i, item in enumerate(state.summaries) if item.generation == payload.generation), None))
            if existing is None:
                state.summaries.append(payload)
            else:
                state.summaries[existing] = payload
            _refresh_summary_views(state, payload)
        elif kind == "finished":
            status, episodes_completed, generations_completed = payload
            state.status = status
            state.episodes_completed = episodes_completed
            state.generations_completed = generations_completed
            if status == "completed":
                state.status_detail = (
                    f"Run complete · {episodes_completed} episodes · "
                    f"{generations_completed} complete generations."
                )
            else:
                state.status_detail = (
                    f"Stopped · {episodes_completed} completed episodes and "
                    f"{generations_completed} complete generations retained."
                )
            if state.backend_status:
                state.status_detail += f" · {state.backend_status}"
        elif kind == "backend":
            requested, actual, message = payload
            state.backend_status = f"Evaluation backend: {actual}" + (f" · {message}" if message else "")
            if state.status not in ("completed", "stopped", "error"):
                state.status_detail = state.backend_status
        elif kind == "error":
            state.status = "error"
            state.error = str(payload)
            state.status_detail = f"Training failed: {state.error}"

    for gen in touched_generations:
        entries = state.population_results.get(gen)
        if state.population_view and gen == state.view_generation and entries and len(entries) > 1:
            entries.sort(key=lambda item: item.candidate)

    if state.status in ("running", "stopping", "budget_complete") and not state.run.running:
        state.status = "stopped"
        state.status_detail = "Training worker stopped; completed results are retained."


def _start_training(state: TrainingViewState) -> None:
    if _training_active(state):
        return
    try:
        if state.seed_mode == "random" and state.seed_used:
            previous = state.seed
            while state.seed == previous:
                state.seed = random_seed()
            state.seed_text = str(state.seed)
        seed = int(state.seed_text or "0")
        if seed < 0:
            raise ValueError("Seed must be nonnegative")
    except ValueError:
        state.status = "error"
        state.status_detail = "Enter a numeric seed before starting."
        return
    state.seed = seed
    state.seed_text = str(seed)
    state.seed_used = True
    state.error = None
    state.backend_status = ""
    state.budget_complete = False
    state.generation_waiting = False
    state.current_generation = 0
    state.current_candidate = 0
    state.episodes_completed = 0
    state.generations_completed = 0
    state.summaries.clear()
    state.population_results.clear()
    _population_trail_cache.clear()
    _chart_surface_cache.clear()
    state.view_generation = 1
    state.selected_candidate = 1
    state.population_scroll = 0
    state.family_scroll = 0
    state.generation_review = None
    state.family_history = FamilyHistory()
    state.playback_position = 0
    state.playback_playing = not state.god_mode
    state.population_view = True
    state.all_specimens = True
    state.follow_generations = not state.god_mode
    state.best_episode = None
    state.graph_explorer = None
    state.status = "running"
    state.status_detail = (
        f"Running seed {seed} · population {state.population_size} · "
        f"{state.generation_limit} generations."
    )
    state.run = TrainingRun(
        TrainingConfig(
            seed, state.population_size, state.generation_limit,
            fuel_config=state.fuel_config, map_definition=state.map_definition,
            kill_percentage=state.kill_percentage, protect_top=state.protect_top,
            sensor_config=state.sensor_config, step_limit=state.step_limit,
            mutation_percentage=state.mutation_percentage,
            evaluation_backend=state.evaluation_backend,
            brain_type=state.brain_type,
            geodesic_shaping=state.geodesic_shaping,
            adaptive_mutation=state.adaptive_mutation,
        )
    )
    state.run.set_god_mode(state.god_mode)
    state.run.start()


def _finish_seed_edit(state: TrainingViewState, *, commit: bool) -> None:
    if commit and state.seed_text.strip():
        try:
            state.seed = int(state.seed_text or "0")
            if state.seed < 0:
                raise ValueError("Seed must be nonnegative")
            state.seed_mode = "manual"
            state.seed_label = "Custom seed"
            state.seed_used = False
        except ValueError:
            state.seed_text = str(state.seed)
        else:
            state.seed_text = str(state.seed)
    else:
        state.seed_text = str(state.seed)
    state.editing_seed = False
    pygame.key.stop_text_input()


def _finish_training_field(state: TrainingViewState, *, commit: bool) -> None:
    field = state.editing_field
    if field is None:
        return
    if commit and state.field_text.strip():
        try:
            if field == "step_limit":
                value = int(state.field_text)
                if value < 1:
                    raise ValueError("Step limit must be a positive whole number")
                state.step_limit = value
                state.fuel_input_error = None
            elif field == "kill_percentage":
                value = float(state.field_text)
                if not 0 <= value <= 100:
                    raise ValueError("Purge must be between 0 and 100 percent")
                state.kill_percentage = value
                state.fuel_input_error = None
            elif field == "protect_top":
                value = int(state.field_text)
                if value < 0:
                    raise ValueError("Protect top must be a nonnegative whole number")
                state.protect_top = value
                state.fuel_input_error = None
            elif field == "mutation_percentage":
                value = float(state.field_text)
                if not 0 <= value <= 100:
                    raise ValueError("Mutation must be between 0 and 100 percent")
                state.mutation_percentage = value
                state.fuel_input_error = None
            elif field in DETECTOR_FIELDS:
                value = int(state.field_text) if field in ("min_rays", "max_rays") else float(state.field_text)
                changes = {field: value}
                if field == "min_rays" and value > state.sensor_config.max_rays:
                    changes["max_rays"] = value
                elif field == "max_rays" and value < state.sensor_config.min_rays:
                    changes["min_rays"] = value
                state.sensor_config = replace(state.sensor_config, **changes)
                state.fuel_input_error = None
            elif field in FUEL_FIELDS:
                value = float(state.field_text)
                if field == "capacity" and 0 < value < state.fuel_config.start_amount:
                    state.fuel_config = replace(state.fuel_config, capacity=value, start_amount=value)
                else:
                    state.fuel_config = replace(state.fuel_config, **{field: value})
                state.fuel_input_error = None
            elif field == "graph_max_generations":
                value = int(state.field_text)
                if value < 0:
                    raise ValueError("Graph max generations must be 0 (unlimited) or a positive whole number")
                state.graph_max_generations = value
                state.fuel_input_error = None
                _chart_surface_cache.clear()
                state.family_history._cache_key = None
                try:
                    save_user_settings(UserSettings(family_palette=active_family_palette(), graph_max_generations=value))
                except OSError:
                    pass
            elif field == "population":
                value = int(state.field_text)
                if value < 1:
                    raise ValueError("Population must be a positive whole number")
                state.population_size = value
            elif field == "extension":
                value = int(state.field_text)
                if value < 1:
                    raise ValueError("Extension must be a positive whole number")
                state.extension_amount = value
                state.extension_text = str(value)
            else:
                value = int(state.field_text)
                if value < 1:
                    raise ValueError("Generation limit must be a positive whole number")
                state.generation_limit = value
        except (ValueError, OverflowError) as error:
            state.fuel_input_error = str(error) if field in RUN_FIELDS else None
            if field not in RUN_FIELDS:
                state.status_detail = str(error)
                if field != "extension":
                    state.status = "error"
    state.field_text = ""
    state.editing_field = None
    state.field_replace = False
    pygame.key.stop_text_input()


def _begin_training_field(state: TrainingViewState, field: str) -> None:
    if field == "extension" and not state.budget_complete:
        return
    if _training_active(state) and field not in ("graph_max_generations", "extension"):
        return
    if field == "extension":
        value = state.extension_amount
    elif field == "graph_max_generations":
        value = state.graph_max_generations
    elif field == "step_limit":
        value = state.step_limit
    elif field == "kill_percentage":
        value = state.kill_percentage
    elif field == "protect_top":
        value = state.protect_top
    elif field == "mutation_percentage":
        value = state.mutation_percentage
    elif field in DETECTOR_FIELDS:
        value = getattr(state.sensor_config, field)
    elif field in FUEL_FIELDS:
        value = getattr(state.fuel_config, field)
    else:
        value = state.population_size if field == "population" else state.generation_limit
    state.editing_field = field
    state.field_text = str(value) if field in ("population", "generations", "extension", "step_limit", "protect_top", "graph_max_generations") else f"{value:g}"
    state.field_replace = True
    pygame.key.start_text_input()


def _draw_fuel_settings(surface, layout, fonts, mouse, focus, state):
    surface.blit(_get_scrim(surface.get_size(), 185), (0, 0))
    rects = _fuel_settings_rects(layout, state)
    panel = rects["panel"]
    # Subtle drop shadow behind modal
    shadow = pygame.Surface((panel.width + 24, panel.height + 24), pygame.SRCALPHA)
    pygame.draw.rect(shadow, (0, 0, 0, 95), shadow.get_rect(), border_radius=18)
    surface.blit(shadow, (panel.x - 12, panel.y - 6))
    _panel(surface, panel, fill=SURFACE, radius=14, border=EDGE_LIGHT)
    _text(surface, "Run settings", (panel.x + 24, panel.y + 20), fonts["title"])
    _text(surface, "Applies to the next training run", (panel.x + 24, panel.y + 50), fonts["small"], SECONDARY)
    for label in SETTINGS_SECTIONS:
        key = "section_" + label
        is_current = state.settings_section == label
        _draw_control_button(surface, rects[key], label, fonts, mouse, focus, key, active=is_current)
        if is_current:
            pygame.draw.line(surface, AMBER, (rects[key].x + 16, rects[key].bottom - 2), (rects[key].right - 16, rects[key].bottom - 2), 2)
    pygame.draw.line(surface, EDGE, (panel.x + 24, panel.y + 128), (panel.right - 24, panel.y + 128), 1)
    if state.settings_section == "Themes":
        _draw_theme_settings(surface, layout, fonts, mouse, focus, state)
        _draw_control_button(surface, rects["fuel_close"], "Done", fonts, mouse, focus, "fuel_close", primary=True)
        return
    if state.settings_section == "Presets":
        _draw_run_presets(surface, layout, fonts, mouse, focus, state)
        _draw_control_button(surface, rects["fuel_close"], "Done", fonts, mouse, focus, "fuel_close", primary=True)
        return
    for key, (label, help_text) in SETTINGS_SECTIONS[state.settings_section].items():
        rect = rects[key]
        _text(surface, label, (panel.x + 24, rect.y + 1), fonts["body"])
        _text(surface, _fitted_text(help_text, fonts["small"], rect.x - panel.x - 40), (panel.x + 24, rect.y + 22), fonts["small"], MUTED)
        if key == "recharge_at_walls":
            enabled = state.fuel_config.recharge_at_walls
            _draw_control_button(surface, rect, "On" if enabled else "Off", fonts, mouse, focus, key, active=enabled)
            continue
        editing = state.editing_field == key
        pygame.draw.rect(surface, BG, rect, border_radius=8)
        pygame.draw.rect(surface, AMBER if editing or focus == ("training", key) else EDGE_LIGHT if rect.collidepoint(mouse) else EDGE, rect, 1, border_radius=8)
        current = (
            state.step_limit if key == "step_limit" else
            state.kill_percentage if key == "kill_percentage" else
            state.protect_top if key == "protect_top" else
            state.mutation_percentage if key == "mutation_percentage" else
            getattr(state.sensor_config, key) if key in DETECTOR_FIELDS else
            getattr(state.fuel_config, key)
        )
        value = state.field_text + "|" if editing else str(current) if key in ("step_limit", "protect_top") else f"{current:g}"
        _text(surface, _fitted_text(value, fonts["number"], rect.width - 24), (rect.x + 12, rect.y + 9), fonts["number"])
    if state.settings_section == "Evolution":
        brain_labels = {"linear": "Linear", "mlp": "MLP (8)", "recurrent": "Recurrent (6)"}
        extra_rows = (
            ("evaluation_backend", "Evaluation backend", "GPU uses OpenCL when available; otherwise falls back to CPU",
             state.evaluation_backend.upper(), state.evaluation_backend == "gpu"),
            ("brain_type", "Brain architecture", "MLP adds fuel-aware hidden layer; Recurrent adds corridor memory",
             brain_labels.get(state.brain_type, state.brain_type), state.brain_type != "linear"),
            ("geodesic_shaping", "Corridor shaping", "Smooth obstacle-aware progress gradient toward the goal",
             "On" if state.geodesic_shaping else "Off", state.geodesic_shaping),
            ("adaptive_mutation", "Adaptive mutation", "Boosts mutation + immigrants when stagnant; anneals on wins",
             "On" if state.adaptive_mutation else "Off", state.adaptive_mutation),
        )
        for key, label, help_text, btn_label, is_active in extra_rows:
            rect = rects[key]
            _text(surface, label, (panel.x + 24, rect.y), fonts["body"])
            _text(surface, _fitted_text(help_text, fonts["small"], rect.x - panel.x - 40), (panel.x + 24, rect.y + 19), fonts["small"], MUTED)
            _draw_control_button(surface, rect, btn_label, fonts, mouse, focus, key, active=is_active)
    pygame.draw.line(surface, EDGE, (panel.x + 24, panel.bottom - 72), (panel.right - 24, panel.bottom - 72), 1)
    if state.fuel_input_error:
        _text(surface, _fitted_text(state.fuel_input_error, fonts["small"], panel.width - 170), (panel.x + 24, panel.bottom - 44), fonts["small"], CORAL)
    else:
        hint = (
            "Detector counts and angles evolve; ray length is a run setting" if state.settings_section == "Detectors"
            else "Protection is based on fitness; parent selection stays weighted-random" if state.settings_section == "Evolution"
            else "Lowering capacity also caps starting fuel"
        )
        _text(surface, _fitted_text(hint, fonts["small"], panel.width - 170), (panel.x + 24, panel.bottom - 44), fonts["small"], MUTED)
    _draw_control_button(surface, rects["fuel_close"], "Done", fonts, mouse, focus, "fuel_close", primary=True)


def _reload_run_presets(state):
    try:
        state.saved_presets = list(reversed(load_presets()))
        state.preset_message = ""
    except (OSError, ValueError) as error:
        state.saved_presets = []
        state.preset_message = f"Could not read presets: {error}"


def _save_run_preset(state):
    try:
        preset = RunPreset(
            name=state.preset_name, population_size=state.population_size,
            generation_limit=state.generation_limit, step_limit=state.step_limit,
            kill_percentage=state.kill_percentage, protect_top=state.protect_top, mutation_percentage=state.mutation_percentage,
            fuel_config=state.fuel_config,
            sensor_config=state.sensor_config, seed_mode=state.seed_mode, seed=state.seed,
            evaluation_backend=state.evaluation_backend,
            brain_type=state.brain_type,
            geodesic_shaping=state.geodesic_shaping,
            adaptive_mutation=state.adaptive_mutation,
            saved_at=date.today().isoformat(),
        )
        save_preset(preset)
        _reload_run_presets(state)
        state.preset_message = f"Saved {state.preset_name.strip()}"
    except (OSError, ValueError) as error:
        state.preset_message = f"Could not save preset: {error}"
    state.editing_preset_name = False
    pygame.key.stop_text_input()


def _apply_run_preset(state, preset):
    if _training_active(state):
        return
    for name in ("population_size", "generation_limit", "step_limit", "kill_percentage", "protect_top", "mutation_percentage", "fuel_config", "sensor_config", "evaluation_backend", "brain_type", "geodesic_shaping", "adaptive_mutation"):
        setattr(state, name, getattr(preset, name))
    state.seed_mode = "random" if preset.seed_mode == "random" else "manual"
    state.seed = random_seed() if state.seed_mode == "random" else preset.seed
    state.seed_text = str(state.seed)
    state.seed_used = False
    state.seed_label = "Random each run" if state.seed_mode == "random" else f"Preset: {preset.name}"
    state.preset_name = preset.name
    state.preset_message = f"Loaded {preset.name}"


def _load_run_preset(state, index):
    if not 0 <= index < len(state.saved_presets):
        return
    _apply_run_preset(state, state.saved_presets[index])


def _load_builtin_preset(state, index):
    built_ins = builtin_presets()
    if not 0 <= index < len(built_ins):
        return
    _apply_run_preset(state, built_ins[index])


def _run_preset_rows(layout, state):
    visible_count = 3
    state.preset_scroll = max(0, min(state.preset_scroll, max(0, len(state.saved_presets) - visible_count)))
    area = _fuel_settings_rects(layout, state)["preset_list"]
    header_height = 28
    return [
        (index, pygame.Rect(area.x + 6, area.y + header_height + 4 + row * 32, area.width - 16, 30))
        for row, index in enumerate(range(state.preset_scroll, min(len(state.saved_presets), state.preset_scroll + visible_count)))
    ]


def _builtin_preset_rows(layout, state):
    built_ins = builtin_presets()
    visible_count = 4
    state.builtin_preset_scroll = max(0, min(state.builtin_preset_scroll, max(0, len(built_ins) - visible_count)))
    area = _fuel_settings_rects(layout, state)["builtin_preset_list"]
    header_height = 28
    return [
        (index, pygame.Rect(area.x + 6, area.y + header_height + 4 + row * 32, area.width - 16, 30))
        for row, index in enumerate(range(state.builtin_preset_scroll, min(len(built_ins), state.builtin_preset_scroll + visible_count)))
    ]


def _handle_run_preset_event(event, layout, state):
    if not state.fuel_settings_open or state.settings_section != "Presets":
        return False
    if event.type == pygame.TEXTINPUT and state.editing_preset_name:
        text = event.text.replace("\r", "").replace("\n", "")
        state.preset_name = ("" if state.preset_name_replace else state.preset_name) + text
        state.preset_name_replace = False
        return True
    if event.type == pygame.KEYDOWN and state.editing_preset_name:
        if event.key == pygame.K_BACKSPACE:
            state.preset_name = "" if state.preset_name_replace else state.preset_name[:-1]
            state.preset_name_replace = False
        elif event.key == pygame.K_a and event.mod & pygame.KMOD_CTRL:
            state.preset_name_replace = True
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            _save_run_preset(state)
        elif event.key in (pygame.K_ESCAPE, pygame.K_TAB):
            state.editing_preset_name = False
            pygame.key.stop_text_input()
        return True
    if event.type == pygame.MOUSEWHEEL:
        rects = _fuel_settings_rects(layout, state)
        if rects["builtin_preset_list"].collidepoint(pygame.mouse.get_pos()):
            max_b = max(0, len(builtin_presets()) - 4)
            state.builtin_preset_scroll = max(0, min(max_b, state.builtin_preset_scroll - event.y))
        else:
            max_u = max(0, len(state.saved_presets) - 3)
            state.preset_scroll = max(0, min(max_u, state.preset_scroll - event.y))
        return True
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        state.editing_preset_name = False
        pygame.key.stop_text_input()
        for index, rect in _run_preset_rows(layout, state):
            if rect.collidepoint(event.pos):
                _load_run_preset(state, index)
                return True
        for index, rect in _builtin_preset_rows(layout, state):
            if rect.collidepoint(event.pos):
                _load_builtin_preset(state, index)
                return True
    return False


def _draw_run_presets(surface, layout, fonts, mouse, focus, state):
    rects = _fuel_settings_rects(layout, state)
    panel, name_rect = rects["panel"], rects["preset_name"]
    _text(surface, "Preset name", (name_rect.x, name_rect.y - 20), fonts["small"], SECONDARY)
    pygame.draw.rect(surface, BG, name_rect, border_radius=8)
    pygame.draw.rect(surface, AMBER if state.editing_preset_name or focus == ("training", "preset_name") else EDGE_LIGHT if name_rect.collidepoint(mouse) else EDGE, name_rect, 1, border_radius=8)
    label = state.preset_name + ("|" if state.editing_preset_name else "")
    if label:
        _text(surface, _fitted_text(label, fonts["body"], name_rect.width - 24), (name_rect.x + 12, name_rect.y + 9), fonts["body"])
    else:
        _text(surface, "Enter a preset name", (name_rect.x + 12, name_rect.y + 9), fonts["body"], MUTED)
    _draw_control_button(surface, rects["preset_save"], "Save current settings", fonts, mouse, focus, "preset_save", primary=True)
    _text(surface, "Includes population, generations, seed mode, evolution, fuel, and detectors", (panel.x + 24, panel.y + 200), fonts["small"], MUTED)

    # Top scrollable box: user-saved presets
    area = rects["preset_list"]
    pygame.draw.rect(surface, BG, area, border_radius=10)
    pygame.draw.rect(surface, EDGE, area, width=1, border_radius=10)
    header_rect = pygame.Rect(area.x + 1, area.y + 1, area.width - 2, 27)
    pygame.draw.rect(surface, RAISED, header_rect, border_top_left_radius=9, border_top_right_radius=9)
    pygame.draw.line(surface, EDGE, (area.x + 1, area.y + 28), (area.right - 1, area.y + 28), 1)
    date_col_x = area.right - 226
    action_col_x = area.right - 96
    _text(surface, "Saved presets", (area.x + 16, area.y + 6), fonts["micro"], MUTED)
    _text(surface, "Saved", (date_col_x, area.y + 6), fonts["micro"], MUTED)
    _text(surface, "Action", (action_col_x, area.y + 6), fonts["micro"], MUTED)
    for index, rect in _run_preset_rows(layout, state):
        preset = state.saved_presets[index]
        hovered = rect.collidepoint(mouse) or focus == ("training", f"preset_load_{index}")
        if hovered:
            pygame.draw.rect(surface, HOVER, rect, border_radius=6)
        name_max_w = max(80, date_col_x - (rect.x + 10) - 16)
        _text(surface, _fitted_text(preset.name, fonts["body"], name_max_w), (rect.x + 10, rect.y + 6), fonts["body"], TEXT)
        saved_label = preset.saved_at or "—"
        _text(surface, _fitted_text(saved_label, fonts["number_sm"], action_col_x - date_col_x - 12), (date_col_x, rect.y + 8), fonts["number_sm"], SECONDARY)
        _text(surface, "Load", (action_col_x, rect.y + 7), fonts["small"], AMBER if hovered else SECONDARY)
    if len(state.saved_presets) > 3:
        max_scroll = len(state.saved_presets) - 3
        track = pygame.Rect(area.right - 6, area.y + 32, 3, area.height - 38)
        pygame.draw.rect(surface, SURFACE, track, border_radius=2)
        thumb_h = max(18, round(track.height * 3 / len(state.saved_presets)))
        thumb_y = track.y + round((track.height - thumb_h) * state.preset_scroll / max_scroll)
        pygame.draw.rect(surface, EDGE_LIGHT, pygame.Rect(track.x, thumb_y, track.width, thumb_h), border_radius=2)
    if not state.saved_presets:
        empty_area = pygame.Rect(area.x, area.y + 28, area.width, area.height - 28)
        _center_text(surface, "No saved presets yet — save current settings above", empty_area, fonts["small"], MUTED)

    # Bottom scrollable box: built-in presets
    b_area = rects["builtin_preset_list"]
    pygame.draw.rect(surface, BG, b_area, border_radius=10)
    pygame.draw.rect(surface, EDGE, b_area, width=1, border_radius=10)
    b_header = pygame.Rect(b_area.x + 1, b_area.y + 1, b_area.width - 2, 27)
    pygame.draw.rect(surface, RAISED, b_header, border_top_left_radius=9, border_top_right_radius=9)
    pygame.draw.line(surface, EDGE, (b_area.x + 1, b_area.y + 28), (b_area.right - 1, b_area.y + 28), 1)
    built_ins = builtin_presets()
    profile_col_x = b_area.right - 266
    _text(surface, f"Built-in presets ({len(built_ins)})", (b_area.x + 16, b_area.y + 6), fonts["micro"], AMBER)
    _text(surface, "Profile", (profile_col_x, b_area.y + 6), fonts["micro"], MUTED)
    _text(surface, "Action", (action_col_x, b_area.y + 6), fonts["micro"], MUTED)
    brain_short = {"linear": "Lin", "mlp": "MLP", "recurrent": "Rec"}
    hovered_builtin_desc = ""
    for index, rect in _builtin_preset_rows(layout, state):
        preset = built_ins[index]
        hovered = rect.collidepoint(mouse)
        if hovered:
            pygame.draw.rect(surface, HOVER, rect, border_radius=6)
            if preset.description:
                hovered_builtin_desc = preset.description
        name_max_w = max(80, profile_col_x - (rect.x + 10) - 16)
        _text(surface, _fitted_text(preset.name, fonts["body"], name_max_w), (rect.x + 10, rect.y + 6), fonts["body"], TEXT)
        profile = f"{brain_short.get(preset.brain_type, preset.brain_type)} · P{preset.population_size} · G{preset.generation_limit} · {preset.evaluation_backend.upper()}"
        _text(surface, _fitted_text(profile, fonts["number_sm"], action_col_x - profile_col_x - 12), (profile_col_x, rect.y + 8), fonts["number_sm"], SECONDARY)
        _text(surface, "Load", (action_col_x, rect.y + 7), fonts["small"], AMBER if hovered else SECONDARY)
    if len(built_ins) > 4:
        max_scroll = len(built_ins) - 4
        track = pygame.Rect(b_area.right - 6, b_area.y + 32, 3, b_area.height - 38)
        pygame.draw.rect(surface, SURFACE, track, border_radius=2)
        thumb_h = max(18, round(track.height * 4 / len(built_ins)))
        thumb_y = track.y + round((track.height - thumb_h) * state.builtin_preset_scroll / max_scroll)
        pygame.draw.rect(surface, EDGE_LIGHT, pygame.Rect(track.x, thumb_y, track.width, thumb_h), border_radius=2)

    pygame.draw.line(surface, EDGE, (panel.x + 24, panel.bottom - 72), (panel.right - 24, panel.bottom - 72), 1)
    status_text = hovered_builtin_desc or state.preset_message or "Hover a built-in preset to inspect · click to load · scroll lists for more"
    status_color = TEXT if hovered_builtin_desc else SECONDARY
    _text(surface, _fitted_text(status_text, fonts["small"], panel.width - 170), (panel.x + 24, panel.bottom - 44), fonts["small"], status_color)


_theme_swatch_cache: dict[str, pygame.Surface] = {}


def _draw_theme_settings(surface, layout, fonts, mouse, focus, state):
    names = family_palette_names()
    max_scroll = max(0, len(names) - 6)
    state.theme_scroll = max(0, min(state.theme_scroll, max_scroll))
    rects = _fuel_settings_rects(layout, state)
    panel = rects["panel"]
    current = active_family_palette()
    visible_names = names[state.theme_scroll:state.theme_scroll + 6]
    for name in visible_names:
        rect = rects[f"theme_{name}"]
        selected = name == current
        hovering = rect.collidepoint(mouse)
        fill = AMBER_DARK if selected else (HOVER if hovering else RAISED)
        border = AMBER if selected else (EDGE_LIGHT if hovering else EDGE)
        pygame.draw.rect(surface, fill, rect, border_radius=8)
        pygame.draw.rect(surface, border, rect, width=1, border_radius=8)
        _text(surface, name, (rect.x + 14, rect.y + 6), fonts["section"], TEXT)
        _text(
            surface,
            _fitted_text(family_palette_description(name), fonts["small"], rect.width - 230),
            (rect.x + 14, rect.y + 26),
            fonts["small"],
            SECONDARY if selected else MUTED,
        )
        bar_w, bar_h = 180, 14
        bar_rect = pygame.Rect(rect.right - 14 - bar_w, rect.centery - bar_h // 2, bar_w, bar_h)
        grad_surf = _theme_swatch_cache.get(name)
        if grad_surf is None:
            swatches = family_palette_swatches(name, steps=bar_w)
            grad_surf = pygame.Surface((bar_w, bar_h), pygame.SRCALPHA)
            for px, color in enumerate(swatches):
                pygame.draw.line(grad_surf, color, (px, 0), (px, bar_h - 1))
            mask = pygame.Surface((bar_w, bar_h), pygame.SRCALPHA)
            pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=4)
            grad_surf.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
            _theme_swatch_cache[name] = grad_surf
        surface.blit(grad_surf, bar_rect.topleft)
        pygame.draw.rect(surface, EDGE_LIGHT if selected else EDGE, bar_rect, width=1, border_radius=4)
        if selected:
            badge_w = fonts["micro"].size("Active")[0] + 12
            badge = pygame.Rect(rect.x + 14 + fonts["section"].size(name)[0] + 10, rect.y + 6, badge_w, 18)
            pygame.draw.rect(surface, AMBER, badge, border_radius=4)
            _center_text(surface, "Active", badge, fonts["micro"], BG)
    if max_scroll > 0:
        track = pygame.Rect(panel.right - 22, panel.y + 140, 4, 6 * 54 - 6)
        pygame.draw.rect(surface, BG, track, border_radius=2)
        thumb_h = max(24, round(track.height * 6 / len(names)))
        thumb_y = track.y + round((track.height - thumb_h) * state.theme_scroll / max_scroll)
        pygame.draw.rect(surface, EDGE_LIGHT, pygame.Rect(track.x, thumb_y, track.width, thumb_h), border_radius=2)

    # User-level sliding graph window setting (stored in user-settings.json, not run presets)
    gw_rect = rects["graph_max_generations"]
    pygame.draw.line(surface, EDGE, (panel.x + 24, gw_rect.y - 10), (panel.right - 24, gw_rect.y - 10), 1)
    _text(surface, "Graph max generations", (panel.x + 24, gw_rect.y + 1), fonts["body"], TEXT)
    _text(surface, "Sliding window for fitness, fuel, and family charts (0 = show all)", (panel.x + 24, gw_rect.y + 21), fonts["small"], MUTED)
    editing = state.editing_field == "graph_max_generations"
    pygame.draw.rect(surface, BG, gw_rect, border_radius=8)
    pygame.draw.rect(surface, AMBER if editing else (EDGE_LIGHT if gw_rect.collidepoint(mouse) else EDGE), gw_rect, 1, border_radius=8)
    gw_value = state.field_text + "|" if editing else (str(state.graph_max_generations) if state.graph_max_generations > 0 else "0 (all)")
    _text(surface, _fitted_text(gw_value, fonts["number"], gw_rect.width - 24), (gw_rect.x + 12, gw_rect.y + 9), fonts["number"], TEXT)

    pygame.draw.line(surface, EDGE, (panel.x + 24, panel.bottom - 72), (panel.right - 24, panel.bottom - 72), 1)
    if state.fuel_input_error:
        _text(surface, _fitted_text(state.fuel_input_error, fonts["small"], panel.width - 170), (panel.x + 24, panel.bottom - 44), fonts["small"], CORAL)
    else:
        _text(surface, "Saved in user settings (independent of run presets)", (panel.x + 24, panel.bottom - 44), fonts["small"], MUTED)


def _draw_control_button(
    surface: pygame.Surface,
    rect: pygame.Rect,
    label: str,
    fonts: dict[str, _SmoothFont],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    key: str,
    *,
    enabled: bool = True,
    primary: bool = False,
    danger: bool = False,
    active: bool = False,
    icon: str | None = None,
) -> None:
    focused = focus == ("training", key)
    hovering = enabled and rect.collidepoint(mouse)
    if not enabled:
        fill, border, color = SURFACE, EDGE, QUIET
    elif primary:
        fill = (255, 200, 92) if hovering else AMBER
        border = fill
        color = BG
    elif danger:
        fill = (82, 38, 42) if hovering else CORAL_DARK
        border = CORAL
        color = TEXT
    elif active:
        fill = (68, 54, 30) if hovering else AMBER_DARK
        border = AMBER
        color = AMBER if (icon and not label) else TEXT
    else:
        fill = HOVER if hovering else RAISED
        border = EDGE_LIGHT if hovering else EDGE
        color = TEXT if hovering else SECONDARY
    pygame.draw.rect(surface, fill, rect, border_radius=8)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=8)
    if focused and enabled:
        pygame.draw.rect(surface, AMBER, rect.inflate(4, 4), width=1, border_radius=10)
    if enabled and not primary and rect.width > 20:
        pygame.draw.line(surface, HIGHLIGHT, (rect.x + 8, rect.y + 1), (rect.right - 8, rect.y + 1), 1)
    if icon and label:
        btn_font = fonts["micro"] if primary else fonts["small"]
        img = btn_font.render(label, True, color)
        icon_w = 14
        gap = 6
        total_w = icon_w + gap + img.get_width()
        start_x = rect.centerx - total_w // 2
        _draw_icon(surface, icon, (start_x + icon_w // 2, rect.centery), color)
        surface.blit(img, (start_x + icon_w + gap, rect.centery - img.get_height() // 2))
    elif icon:
        _draw_icon(surface, icon, rect.center, color)
    elif label:
        btn_font = fonts["micro"] if primary else fonts["small"]
        _center_text(surface, label, rect, btn_font, color)
    if icon and not label and enabled:
        tips = {
            "start": "Start run", "stop": "Stop run", "replay": "Replay best",
            "fuel_settings": "Run settings", "manual_step": "Advance one generation",
            "seed_random": "Randomize seed", "seed_save": "Save current seed",
        }
        tip = tips.get(key)
        if tip and (hovering or focus == ("training", key)):
            _draw_tooltip(surface, tip, rect, fonts)


_population_trail_cache = {}
_population_map_bg_cache = {}
_focused_rays_cache = {}
_gen_meta_cache: dict[int, tuple[tuple, int, dict[str, int]]] = {}
_FULL_TRACE_WINDOW = 20
_FULL_PATH_WINDOW = 60


def _downsample_indices(length: int, max_points: int = 32) -> tuple[int, ...]:
    if length <= max_points:
        return tuple(range(length))
    step = (length - 1) / (max_points - 1)
    indices = [round(i * step) for i in range(max_points - 1)]
    indices.append(length - 1)
    return tuple(dict.fromkeys(indices))


def _compact_old_generations(state: TrainingViewState, latest_generation: int) -> None:
    """Bound RAM over long runs without ever breaking playback of upcoming generations."""
    pop_results = state.population_results
    if not pop_results:
        return
    keep_trace_min = latest_generation - _FULL_TRACE_WINDOW
    view_gen = state.view_generation
    # Never strip path points for the currently viewed or any upcoming generation (>= view_gen).
    keep_path_min = min(latest_generation - _FULL_PATH_WINDOW, view_gen - 5)
    best = state.best_episode
    for gen in list(pop_results.keys()):
        if gen == view_gen or gen >= keep_trace_min:
            continue
        entries = pop_results[gen]
        if not entries:
            continue
        if gen < keep_path_min:
            # Downsample already-watched archived generations to ~32 points so replay still animates smoothly.
            if any(len(r.path) > 32 or r.action_trace for r in entries[:3]):
                compacted = []
                for r in entries:
                    if r is best:
                        compacted.append(r)
                    elif len(r.path) > 32:
                        idx = _downsample_indices(len(r.path), 32)
                        compacted.append(replace(
                            r,
                            action_trace=(),
                            path=tuple(r.path[i] for i in idx),
                            path_steps=tuple(r.path_steps[i] for i in idx),
                            path_headings=tuple(r.path_headings[i] for i in idx),
                            path_fuel=tuple(r.path_fuel[i] for i in idx),
                        ))
                    elif r.action_trace:
                        compacted.append(replace(r, action_trace=()))
                    else:
                        compacted.append(r)
                pop_results[gen] = compacted
        else:
            if any(r.action_trace for r in entries[:3]):
                pop_results[gen] = [r if r is best or not r.action_trace else replace(r, action_trace=()) for r in entries]


def _summary_for_generation(state: TrainingViewState, generation: int):
    summaries = state.summaries
    if not summaries:
        return None
    if 1 <= generation <= len(summaries) and summaries[generation - 1].generation == generation:
        return summaries[generation - 1]
    return next((item for item in summaries if item.generation == generation), None)


def _draw_population_trails(surface, rect, population, selected, step, ox, oy, scale):
    """Extend the viewed trails on a rect-sized surface without reallocating as specimens stream in."""
    cache = _population_trail_cache
    generation_id = population[0].generation if population else None
    key = (rect.size, generation_id, selected.candidate if selected else None, active_family_palette())
    if cache.get("key") != key or step < cache.get("step", 0):
        layer = cache.get("layer")
        if layer is None or layer.get_size() != rect.size:
            layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        else:
            layer.fill((0, 0, 0, 0))
        cache.clear()
        cache.update(key=key, step=step, layer=layer, points={}, indices={})
    lx = ox - rect.x
    ly = oy - rect.y
    layer = cache["layer"]
    points_map = cache["points"]
    indices_map = cache["indices"]
    for specimen in population:
        if not specimen.path:
            continue
        identity = id(specimen)
        last = _population_path_index(specimen, step)
        points = points_map.get(identity)
        if points is None:
            points = []
            points_map[identity] = points
        if len(points) <= last:
            points.extend((round(lx + pos[0] * scale), round(ly + pos[1] * scale))
                          for pos in specimen.path[len(points):last + 1])
        previous = indices_map.get(identity, 0)
        if last > previous:
            focused = selected is not None and selected.candidate == specimen.candidate
            color = family_color(specimen.family_name)
            if selected is not None and not focused:
                color = tuple(round(COURSE[i] + (color[i] - COURSE[i]) * .12) for i in range(3))
            pygame.draw.lines(layer, color, False, points[previous:last + 1], 3 if focused else 1)
        indices_map[identity] = last
    cache["step"] = step
    surface.blit(layer, rect.topleft)


def _draw_population_map(
    surface: pygame.Surface,
    rect: pygame.Rect,
    result: EpisodeResult | None,
    population: list[EpisodeResult],
    playback_position: float,
) -> None:
    scale = min((rect.width - 20) / ARENA_WIDTH, (rect.height - 20) / ARENA_HEIGHT)
    width, height = round(ARENA_WIDTH * scale), round(ARENA_HEIGHT * scale)
    ox, oy = rect.x + (rect.width - width) // 2, rect.y + (rect.height - height) // 2
    def point(pos):
        return round(ox + pos[0] * scale), round(oy + pos[1] * scale)
    definition = population[0].map_definition if population else default_map()
    goal_enabled = (not population) or population[0].goal_platform_enabled
    bg_key = (id(definition), rect.size, goal_enabled)
    bg_entry = _population_map_bg_cache.get(bg_key)
    bg_surf = bg_entry[1] if (bg_entry is not None and bg_entry[0] == definition) else None
    if bg_surf is None:
        if len(_population_map_bg_cache) > 4:
            _population_map_bg_cache.clear()
        bg_surf = pygame.Surface(rect.size)
        local_rect = pygame.Rect(0, 0, rect.width, rect.height)
        pygame.draw.rect(bg_surf, COURSE, local_rect, border_radius=6)
        lox, loy = (rect.width - width) // 2, (rect.height - height) // 2
        def local_point(pos):
            return round(lox + pos[0] * scale), round(loy + pos[1] * scale)
        course = definition.course
        bounds = course.bounds
        pygame.draw.rect(bg_surf, EDGE_LIGHT, pygame.Rect(round(lox + bounds.x * scale), round(loy + bounds.y * scale), round(bounds.width * scale), round(bounds.height * scale)), 1)
        if goal_enabled:
            draw_goal_platform(bg_surf, local_point(definition.waypoints[-1]), scale)
        for index, (_, obstacle) in enumerate(course.obstacles):
            color = definition.obstacle_colors[index] if index < len(definition.obstacle_colors) and definition.obstacle_colors[index] else OBSTACLE
            _draw_map_shape(bg_surf, obstacle, local_point, scale, color)
        pygame.draw.circle(bg_surf, SECONDARY, local_point(definition.start), 4, 1)
        pygame.draw.circle(bg_surf, AMBER, local_point(definition.waypoints[-1]), 5, 1)
        _population_map_bg_cache[bg_key] = (definition, bg_surf)
    surface.blit(bg_surf, rect.topleft)
    if not population:
        _center_text(surface, "Evaluated specimens appear here", rect, _font(13), MUTED)
        return
    _draw_population_trails(surface, rect, population, result, playback_position, ox, oy, scale)
    radius = max(3, round(AGENT_RADIUS * scale))
    selected_candidate = result.candidate if result is not None else None
    focused_specimen = None
    for specimen in population:
        if not specimen.path:
            continue
        if selected_candidate is not None and specimen.candidate == selected_candidate:
            focused_specimen = specimen
            continue
        dimmed = selected_candidate is not None
        color = family_color(specimen.family_name)
        if dimmed:
            color = tuple(round(COURSE[i] + (color[i] - COURSE[i]) * 0.12) for i in range(3))
        last_index = _population_path_index(specimen, playback_position)
        position = specimen.path[last_index]
        dead = playback_position >= specimen.steps and specimen.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL)
        center = point(position)
        pygame.draw.circle(surface, BG, center, radius + 2)
        pygame.draw.circle(surface, color, center, radius)
        if dead and not dimmed:
            pygame.draw.circle(surface, CORAL, center, radius + 2, 2)
            pygame.draw.line(surface, BG, (center[0]-3, center[1]-3), (center[0]+3, center[1]+3), 2)
            pygame.draw.line(surface, BG, (center[0]-3, center[1]+3), (center[0]+3, center[1]-3), 2)
    if focused_specimen is not None:
        specimen = focused_specimen
        color = family_color(specimen.family_name)
        last_index = _population_path_index(specimen, playback_position)
        position = specimen.path[last_index]
        dead = playback_position >= specimen.steps and specimen.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL)
        ray_key = (id(specimen), last_index)
        rays = _focused_rays_cache.get(ray_key)
        if rays is None:
            if len(_focused_rays_cache) > 8:
                _focused_rays_cache.clear()
            heading = specimen.path_headings[last_index]
            goal_pt = specimen.map_definition.waypoints[-1] if specimen.goal_platform_enabled else None
            rays = tuple(
                sensed_ray(specimen.map_definition.course, position, heading + ray_index,
                           specimen.sensor_config.ray_length, goal_pt)
                for ray_index in specimen.genome.ray_angles
            )
            _focused_rays_cache[ray_key] = rays
        center = point(position)
        for ray in rays:
            end_pt = point(ray.end)
            ray_col = GREEN if ray.hit_label == GOAL_LABEL else AMBER if ray.hit else RAY_MISS
            pygame.draw.line(surface, ray_col, center, end_pt, 2 if ray.hit else 1)
            if ray.hit:
                pygame.draw.circle(surface, GREEN if ray.hit_label == GOAL_LABEL else AMBER, end_pt, 2)
        pygame.draw.circle(surface, BG, center, radius + 2)
        pygame.draw.circle(surface, color, center, radius)
        if dead:
            pygame.draw.circle(surface, CORAL, center, radius + 2, 2)
            pygame.draw.line(surface, BG, (center[0]-3, center[1]-3), (center[0]+3, center[1]+3), 2)
            pygame.draw.line(surface, BG, (center[0]-3, center[1]+3), (center[0]+3, center[1]-3), 2)
        fuel = specimen.path_fuel[last_index]
        _text(surface, f"#{specimen.candidate} Fuel {fuel:.1f}/{specimen.fuel_config.capacity:g}", (center[0] + 10, center[1] - 20), _font(12), TEXT)


def _population_path_index(result: EpisodeResult, step: float) -> int:
    return max(0, min(len(result.path) - 1, bisect_right(result.path_steps, step) - 1))


def _chart_maximum(values):
    peak = max((float(value) for value in values if isfinite(value) and value > 0), default=0.0)
    if peak == 0:
        return 1.0
    # Readable ticks with a little space above the highest observed value.
    padded = peak * 1.1
    scale = 10.0 ** floor(log10(padded))
    return ceil(padded / scale * 2.0) / 2.0 * scale


_chart_surface_cache: dict[str, tuple[tuple, pygame.Surface]] = {}


def _sampled_indices(total: int, max_points: int) -> list[int]:
    if total <= max_points or max_points < 2:
        return list(range(total))
    step = (total - 1) / (max_points - 1)
    return [round(i * step) for i in range(max_points)]


def _draw_generation_fuel(surface, rect, fonts, summaries, *, revision=0) -> None:
    _text(surface, "Generation fuel · per specimen average", (rect.x + 20, rect.y + 10), fonts["section"])
    series = (
        ("Spent", "mean_fuel_consumed", AMBER),
        ("Regained", "mean_fuel_recharged", GREEN),
        ("Remaining", "mean_fuel_remaining", SECONDARY),
        ("Detector use", "mean_detector_fuel_consumed", CORAL),
    )
    for index, (label, _, color) in enumerate(series):
        _aa_circle(surface, color, (rect.x + 24 + index * 108, rect.y + 42), 3)
        _text(surface, label, (rect.x + 32 + index * 108, rect.y + 35), fonts["small"], SECONDARY)
    plot = pygame.Rect(rect.x + 52, rect.y + 62, rect.width - 72, max(30, rect.height - 86))
    if not summaries:
        for fraction in (0, 0.5, 1):
            y = round(plot.bottom - plot.height * fraction)
            pygame.draw.line(surface, EDGE, (plot.x, y), (plot.right, y), 1)
        _center_text(surface, "Fuel data appears after a complete generation", plot, fonts["small"], MUTED)
        return
    first_gen = summaries[0].generation
    last_gen = summaries[-1].generation
    key = (plot.size, len(summaries), first_gen, last_gen, id(summaries[-1]), revision)
    cached = _chart_surface_cache.get("fuel")
    if cached is None or cached[0] != key:
        layer = pygame.Surface(plot.size, pygame.SRCALPHA)
        maximum = _chart_maximum(getattr(summary, field) for summary in summaries for _, field, _ in series)
        for fraction in (0, 0.5, 1):
            y = round((plot.height - 1) * (1.0 - fraction))
            pygame.draw.line(layer, EDGE, (0, y), (plot.width - 1, y), 1)
        indices = _sampled_indices(len(summaries), max(2, plot.width))
        show_dots = len(summaries) <= 60
        denom = max(1, len(summaries) - 1)
        for _, field, color in series:
            points = [
                (round((idx / denom if len(summaries) > 1 else 0.5) * (plot.width - 1)),
                 round((plot.height - 1) * (1.0 - getattr(summaries[idx], field) / maximum)))
                for idx in indices
            ]
            if len(points) > 1:
                pygame.draw.lines(layer, color, False, points, 2)
            if show_dots:
                for position in points:
                    pygame.draw.circle(layer, color, position, 3)
        _chart_surface_cache["fuel"] = (key, (layer, maximum))
    layer, maximum = _chart_surface_cache["fuel"][1]
    surface.blit(layer, plot.topleft)
    for fraction in (0, 0.5, 1):
        y = round(plot.bottom - plot.height * fraction)
        _text(surface, f"{maximum * fraction:.3g}", (rect.x + 8, y - 7), fonts["number_sm"], MUTED)
    _text(surface, str(summaries[0].generation), (plot.x, plot.bottom + 4), fonts["number_sm"], MUTED)
    end_label = str(summaries[-1].generation)
    _text(surface, end_label, (plot.right - fonts["number_sm"].size(end_label)[0], plot.bottom + 4), fonts["number_sm"], MUTED)


def _view_results(state):
    """Include unscored spawn previews for a paused God mode population."""
    results = list((state.population_results or {}).get(state.view_generation, ()))
    if not state.god_mode or state.run is None:
        return results
    generation, specimens = state.run.current_population_snapshot()
    if generation != state.view_generation:
        return results
    key = (state.run.config, generation, specimens)
    cached = getattr(state, "_preview_cache", None)
    if cached is None or cached[0] != key:
        previews = []
        config = state.run.config
        for item in specimens:
            episode = Episode(Scenario.SCRIPTED, policy=ReactivePolicy(item.genome, config.sensor_config),
                              fuel_config=config.fuel_config, sensor_config=config.sensor_config,
                              map_definition=config.map_definition, step_limit=config.step_limit,
                              goal_platform_enabled=config.goal_platform_enabled)
            previews.append(result_from_episode(config, episode, item.genome, generation, item.candidate,
                                                item.family_name, item.codename, item.parent_codes))
        state._preview_cache = (key, previews)
    existing = {r.candidate: r for r in results}
    return [existing.get(item.candidate, item) for item in state._preview_cache[1]]


def _population_candidate_at(layout: Layout, position: tuple[int, int], state: TrainingViewState) -> int | None:
    rects = _population_view_rects(layout)
    roster = _view_results(state)
    area = rects["roster_list"]
    if not area.collidepoint(position):
        return None
    col_width = (area.width - 8) // 2
    row_height = 78
    row_gap = 6
    col = min(1, max(0, (position[0] - (area.x + 4)) // (col_width + 6)))
    row = state.population_scroll + (position[1] - (area.y + 4)) // (row_height + row_gap)
    result_index = row * 2 + col
    if 0 <= result_index < len(roster):
        cell_y = area.y + 4 + (row - state.population_scroll) * (row_height + row_gap)
        cell_x = area.x + 4 + col * (col_width + 6)
        if pygame.Rect(cell_x, cell_y, col_width - 4, row_height).collidepoint(position):
            return roster[result_index].candidate
    return None


def _population_more_rects(layout, state):
    area = _population_view_rects(layout)["roster_list"]
    results = _view_results(state)
    width = (area.width - 8) // 2
    pitch = 84
    visible_rows = max(1, (area.height + 6) // pitch)
    return {
        item.candidate: pygame.Rect(area.x + 4 + (index % 2) * (width + 6) + width - 34,
                                    area.y + 4 + (index // 2 - state.population_scroll) * pitch + 6, 24, 20)
        for index, item in enumerate(results)
        if state.population_scroll <= index // 2 < state.population_scroll + visible_rows
    }


def _open_specimen_inspector(state, candidate):
    result = next((item for item in _view_results(state) if item.candidate == candidate), None)
    if result is None:
        return
    summary = next((item for item in state.summaries or [] if item.generation == state.view_generation), None)
    protected = set(getattr(summary, "protected_candidates", ())) if summary else set()
    selection = "Not selected yet" if summary is None else "Protected" if candidate in protected else "Selected as parent" if candidate in summary.survivor_candidates else "Purged from parent pool"
    state.inspector = SpecimenInspector(
        result, state.playback_position, selection,
        population_results=state.population_results,
        summaries=state.summaries,
        training_run=state.run,
    )


def _draw_population_workspace(
    surface: pygame.Surface,
    rects: dict[str, pygame.Rect],
    fonts: dict[str, pygame.font.Font],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    state: TrainingViewState,
) -> None:
    map_panel, roster_panel = rects["map"], rects["roster"]
    _panel(surface, map_panel, fill=RAISED, radius=8)
    _panel(surface, roster_panel, fill=RAISED, radius=8)
    generation_count = max(1, state.current_generation, max(state.population_results or (), default=1))
    state.view_generation = max(1, min(generation_count, state.view_generation))
    results = _view_results(state)
    state.selected_candidate = max(1, min(max(1, len(results)), state.selected_candidate))
    selected = None if state.all_specimens else next((item for item in results if item.candidate == state.selected_candidate), None)

    _text(surface, "Population path", (map_panel.x + 16, map_panel.y + 15), fonts["section"])
    _draw_control_button(surface, rects["generation_previous"], "", fonts, mouse, focus, "generation_previous", enabled=state.view_generation > 1, icon="chevron_left")
    gen_label_rect = rects["generation_label"]
    generation_label = f"Gen {state.view_generation} / {state.generation_limit}"
    displayed_label = _fitted_text(generation_label, fonts["number_sm"], gen_label_rect.width - 8)
    _center_text(surface, displayed_label, gen_label_rect, fonts["number_sm"], TEXT)
    if displayed_label != generation_label and gen_label_rect.collidepoint(mouse):
        _draw_tooltip(surface, _fitted_text(generation_label, fonts["small"], surface.get_width() - 40), gen_label_rect, fonts)
    _draw_control_button(surface, rects["generation_next"], "", fonts, mouse, focus, "generation_next", enabled=state.view_generation < generation_count, icon="chevron_right")
    _draw_control_button(surface, rects["generation_latest"], "", fonts, mouse, focus, "generation_latest", enabled=state.view_generation < generation_count, icon="latest")
    _draw_control_button(surface, rects["follow_generations"], "", fonts, mouse, focus, "follow_generations", enabled=bool(results) or _training_active(state), active=state.follow_generations, icon="follow")
    if selected:
        at = _population_path_index(selected, state.playback_position)
        fuel = selected.path_fuel[at] if selected.path_fuel else selected.fuel_remaining
        status = "Dead" if state.playback_position >= selected.steps and selected.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL) else "Alive"
        position = selected.path[min(at, len(selected.path) - 1)]
        config = selected.fuel_config
        course = selected.map_definition.course
        clearance = min((shape_clearance(position, obstacle) - AGENT_RADIUS for _, obstacle in course.obstacles), default=float("inf"))
        if config.recharge_at_walls:
            bounds = course.bounds
            wall_clearance = min(
                position[0] - bounds.left,
                bounds.right - position[0],
                position[1] - bounds.top,
                bounds.bottom - position[1],
            ) - AGENT_RADIUS
            clearance = min(clearance, wall_clearance)
        charge_rate = MAX_CHARGE_PER_SECOND * config.recharge_multiplier * (1.0 - clearance / config.charge_range) if 0.0 < clearance < config.charge_range else 0.0
        status_width = max(0, map_panel.right - 16 - (rects["follow_generations"].right + 12))
        codename_img = fonts["small"].render(_fitted_text(selected.codename, fonts["small"], min(240, status_width)), True, CORAL if status == "Dead" else SECONDARY)
        surface.blit(codename_img, (map_panel.right - 16 - codename_img.get_width(), map_panel.y + 17))
    else:
        evaluated = sum(item.outcome is not Outcome.RUNNING for item in results)
        summary_tag = f"All specimens · {evaluated}/{len(results)} evaluated"
        status_width = max(0, map_panel.right - 16 - (rects["follow_generations"].right + 12))
        tag_img = fonts["small"].render(_fitted_text(summary_tag, fonts["small"], status_width), True, MUTED)
        surface.blit(tag_img, (map_panel.right - 16 - tag_img.get_width(), map_panel.y + 17))

    _draw_control_button(surface, rects["agent_previous"], "", fonts, mouse, focus, "agent_previous", enabled=state.selected_candidate > 1, icon="step_back")
    _draw_control_button(surface, rects["playback"], "", fonts, mouse, focus, "playback", enabled=bool(results), active=state.playback_playing, icon="pause" if state.playback_playing else "play")
    _draw_control_button(surface, rects["agent_next"], "", fonts, mouse, focus, "agent_next", enabled=state.selected_candidate < len(results), icon="step_forward")
    _draw_control_button(surface, rects["slower"], "", fonts, mouse, focus, "slower", enabled=state.playback_rate > 0.125, icon="slower")
    speed_rect = pygame.Rect(rects["slower"].right + 2, rects["slower"].y, rects["faster"].x - rects["slower"].right - 4, rects["slower"].height)
    _center_text(surface, f"{state.playback_rate:.3g}×", speed_rect, fonts["number_sm"], SECONDARY)
    _draw_control_button(surface, rects["faster"], "", fonts, mouse, focus, "faster", enabled=state.playback_rate < PLAYBACK_SPEEDS[-1], icon="faster")
    _draw_control_button(surface, rects["all_specimens"], "All" if state.all_specimens else "All agents", fonts, mouse, focus, "all_specimens", active=state.all_specimens, icon="grid")
    map_rect = pygame.Rect(map_panel.x + 16, map_panel.y + 130, map_panel.width - 32, map_panel.height - 146)
    _draw_population_map(surface, map_rect, selected, results, state.playback_position)
    fuel_strip = pygame.Rect(map_panel.x + 16, map_panel.y + 90, map_panel.width - 32, 32)
    pygame.draw.rect(surface, BG, fuel_strip, border_radius=8)
    pygame.draw.rect(surface, EDGE, fuel_strip, 1, border_radius=8)
    if selected:
        percent = fuel / config.capacity * 100.0
        _text(surface, f"Fuel {fuel:.1f}/{config.capacity:g} ({percent:.0f}%) · Rays {len(selected.genome.ray_angles)}", (fuel_strip.x + 12, fuel_strip.y + 8), fonts["number_sm"], TEXT)
        gauge = pygame.Rect(fuel_strip.x + 324, fuel_strip.y + 12, max(40, fuel_strip.width - 514), 8)
        pygame.draw.rect(surface, SURFACE, gauge, border_radius=4)
        fill = round(gauge.width * max(0.0, min(1.0, percent / 100.0)))
        if fill:
            pygame.draw.rect(surface, GREEN if percent > 25 else CORAL, (gauge.x, gauge.y, fill, gauge.height), border_radius=4)
        charging = f"Recharge +{charge_rate:.1f}/s" if charge_rate and status != "Dead" else "No recharge"
        _text(surface, charging, (fuel_strip.right - 168, fuel_strip.y + 8), fonts["small"], GREEN if charge_rate and status != "Dead" else MUTED)
    else:
        _text(surface, "Select a specimen in the grid to inspect its fuel and sensors", (fuel_strip.x + 12, fuel_strip.y + 8), fonts["small"], MUTED)


    meta_key = (state.view_generation, len(results), id(results[0]) if results else 0, id(results[-1]) if results else 0)
    cached_meta = _gen_meta_cache.get(state.view_generation)
    if cached_meta is not None and cached_meta[0] == meta_key:
        max_steps, family_counts = cached_meta[1], cached_meta[2]
    else:
        max_steps = 0
        family_counts = {}
        for item in results:
            if item.steps > max_steps:
                max_steps = item.steps
            family_counts[item.family_name] = family_counts.get(item.family_name, 0) + 1
        if len(_gen_meta_cache) > 8:
            _gen_meta_cache.clear()
        _gen_meta_cache[state.view_generation] = (meta_key, max_steps, family_counts)
    playback_pos = state.playback_position
    dead_count = sum(1 for item in results if playback_pos >= item.steps and item.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL))
    living_count = len(results) - dead_count
    _text(surface, f"Population · {state.population_size}", (roster_panel.x + 16, roster_panel.y + 16), fonts["section"])
    summary = _summary_for_generation(state, state.view_generation)
    survivors = set(summary.survivor_candidates) if summary else set()
    protected_set = set(getattr(summary, "protected_candidates", ())) if summary else set()
    show_selection_badges = bool(summary and playback_pos >= max_steps)
    _text(surface, f"Alive {living_count} | Dead {dead_count} | Parents {len(survivors)}", (roster_panel.x + 16, roster_panel.y + 50), fonts["small"], SECONDARY)

    review_rect = rects["review_generation"]
    _draw_control_button(surface, review_rect, "Review gen", fonts, mouse, focus, "review_generation")
    bar = rects["family_bar"]
    family_range = f"{state.family_scroll + 1}-{min(len(family_counts), state.family_scroll + bar.width)}/{len(family_counts)}" if len(family_counts) > bar.width else f"{len(family_counts)} families"
    family_title = f"G{state.view_generation} · {family_range}"
    title_width = max(0, review_rect.x - bar.x - 8)
    _text(surface, _fitted_text(family_title, fonts["small"], title_width), (bar.x, bar.y - 24), fonts["small"], MUTED)
    if family_counts:
        from .family_bar import draw_family_bar
        max_scroll = max(0, len(family_counts) - bar.width)
        state.family_scroll = max(0, min(max_scroll, state.family_scroll))
        draw_family_bar(surface, bar, family_counts, scroll=state.family_scroll, mouse=mouse)

    area = rects["roster_list"]
    pygame.draw.rect(surface, BG, area, border_radius=8)
    pygame.draw.rect(surface, EDGE, area, 1, border_radius=8)
    cell_width = (area.width - 8) // 2
    row_height, row_gap = 78, 6
    pitch = row_height + row_gap
    total_rows = (len(results) + 1) // 2
    visible_rows = max(1, (area.height + row_gap) // pitch)
    state.population_scroll = max(0, min(state.population_scroll, max(0, total_rows - visible_rows)))
    clip = surface.get_clip()
    surface.set_clip(area.inflate(-4, -4))
    start_idx = state.population_scroll * 2
    end_idx = min(len(results), (state.population_scroll + visible_rows) * 2)
    for index in range(start_idx, end_idx):
        item = results[index]
        row, col = divmod(index, 2)
        card_x = area.x + 4 + col * (cell_width + 6)
        card_y = area.y + 4 + (row - state.population_scroll) * pitch
        card = pygame.Rect(card_x, card_y, cell_width - 4, row_height)
        is_selected = not state.all_specimens and item.candidate == state.selected_candidate
        is_hovered = card.collidepoint(mouse)
        identity = family_color(item.family_name)
        card_color = HOVER if (is_selected or is_hovered) else RAISED
        border_color = AMBER if is_selected else (EDGE_LIGHT if is_hovered else EDGE)
        pygame.draw.rect(surface, card_color, card, border_radius=8)
        pygame.draw.rect(surface, border_color, card, width=1, border_radius=8)
        ended = playback_pos >= item.steps
        dead = ended and item.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL)
        outcome_color = CORAL if dead else GREEN if ended and item.outcome is Outcome.SUCCESS else SECONDARY
        codename = short_family_name(item.family_name)
        codename = _fitted_text(codename, fonts["small"], card.width - 54)
        _aa_circle(surface, identity, (card.x + 14, card.y + 14), 4)
        _text(surface, codename, (card.x + 24, card.y + 7), fonts["small"], TEXT)
        _text(surface, _fitted_text(f"G{item.generation:02d}-{item.candidate:02d} · {len(item.genome.ray_angles)} rays", fonts["number_sm"], card.width - 20), (card.x + 10, card.y + 26), fonts["number_sm"], MUTED)
        life_state = f"Dead: {item.outcome.value}" if dead else item.outcome.value.title() if ended else "Alive · moving"
        _text(surface, _fitted_text(life_state, fonts["small"], card.width - 20), (card.x + 10, card.y + 43), fonts["small"], outcome_color)
        _text(surface, f"{item.fitness:.1f} fit", (card.x + 10, card.y + 59), fonts["number_sm"], SECONDARY)
        if show_selection_badges:
            retained = item.candidate in survivors
            protected = item.candidate in protected_set
            status_label = "Protected" if protected else "Parent" if retained else "Purged"
            status_color = GREEN if protected else AMBER if retained else CORAL
            _text(surface, status_label, (card.right - fonts["micro"].size(status_label)[0] - 10, card.y + 59), fonts["micro"], status_color)
        more_rect = pygame.Rect(card_x + cell_width - 34, card_y + 6, 24, 20)
        hover = more_rect.collidepoint(mouse)
        pygame.draw.rect(surface, EDGE_LIGHT if hover else SURFACE, more_rect, border_radius=4)
        for offset in (-5, 0, 5):
            pygame.draw.circle(surface, TEXT if hover else SECONDARY, (more_rect.centerx + offset, more_rect.centery), 1)
    surface.set_clip(clip)
    if total_rows > visible_rows:
        track = pygame.Rect(area.right - 5, area.y + 4, 3, area.height - 8)
        thumb_height = max(18, round(track.height * visible_rows / total_rows))
        thumb_y = track.y + round((track.height - thumb_height) * state.population_scroll / max(1, total_rows - visible_rows))
        pygame.draw.rect(surface, EDGE_LIGHT, pygame.Rect(track.x, thumb_y, track.width, thumb_height), border_radius=2)
    _text(surface, "Wheel to scroll · click a specimen to inspect", (area.x + 2, area.bottom + 8), fonts["small"], MUTED)

    # Labels for icon-only controls in the population map panel.
    tooltips = (
        ("generation_previous", "Previous generation"),
        ("generation_next", "Next generation"),
        ("generation_latest", "Skip to latest generation"),
        ("follow_generations", "Auto-advance generations: On" if state.follow_generations else "Auto-advance generations: Off"),
        ("agent_previous", "Previous specimen"),
        ("playback", "Pause playback" if state.playback_playing else "Play playback"),
        ("agent_next", "Next specimen"),
        ("slower", "Slower playback"),
        ("faster", "Faster playback"),
    )
    for key, tip in tooltips:
        if rects[key].collidepoint(mouse) or focus == ("training", key):
            _draw_tooltip(surface, tip, rects[key], fonts)
            break


def _advance_population_playback(state: TrainingViewState, elapsed: float) -> None:
    if not state.playback_playing:
        return
    results = (state.population_results or {}).get(state.view_generation, [])
    if not results:
        # The worker can still be evaluating this generation; keep playback queued.
        return
    generation_complete = _summary_for_generation(state, state.view_generation) is not None
    if not generation_complete and _training_active(state):
        return
    selected = next((item for item in results if item.candidate == state.selected_candidate), results[0])
    end_step = max(item.steps for item in results) if state.all_specimens else selected.steps
    state.playback_position += elapsed / FIXED_STEP * state.playback_rate
    if state.playback_position < end_step:
        return
    if not state.all_specimens and state.selected_candidate < len(results):
        state.selected_candidate += 1
        state.playback_position = 0.0
        return
    # Leave the final paths visible for a beat before moving to the next generation.
    hold_steps = 60.0 * state.playback_rate
    if state.follow_generations and not state.god_mode and state.playback_position < end_step + hold_steps:
        return
    next_generation = state.view_generation + 1
    if state.follow_generations and not state.god_mode and next_generation in (state.population_results or {}):
        state.view_generation = next_generation
        state.selected_candidate = 1
        state.population_scroll = 0
        state.family_scroll = 0
        state.playback_position = 0.0
    elif not _training_active(state) or not state.follow_generations or state.god_mode:
        state.playback_position = float(end_step)
        state.playback_playing = False


def _draw_training_page(
    surface: pygame.Surface,
    layout: Layout,
    fonts: dict[str, pygame.font.Font],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    state: TrainingViewState,
) -> None:
    rect = layout.content_rect
    _panel(surface, rect)
    left = rect.x + 24
    _text(surface, "Training", (left, rect.y + 20), fonts["title"])
    _text(
        surface,
        f"Seeded ray-policy evolution · fitness {FITNESS_VERSION} · replay the best evaluated policy.",
        (left, rect.y + 52),
        fonts["body"],
        SECONDARY,
    )
    if state.status == "running":
        detail = (
            f"Generation {state.current_generation or 1}/{state.generation_limit} · "
            f"episode {state.current_candidate}/{state.population_size} · "
            f"{state.episodes_completed} episodes complete"
        )
        status_color = AMBER
    elif state.status == "stopping":
        detail = "Stopping after the current episode; completed results are being kept."
        status_color = AMBER
    elif state.status in ("completed", "stopped", "error"):
        detail = state.status_detail
        status_color = CORAL if state.status == "error" else SECONDARY
    else:
        detail = state.status_detail
        status_color = SECONDARY
    if state.population_view and state.run is not None:
        detail = f"Viewing generation {state.view_generation}/{state.generation_limit} | Evaluation: {state.generations_completed}/{state.generation_limit} complete | Purge {state.kill_percentage:g}% | Protect top {state.protect_top} | Mut {state.mutation_percentage:g}%"
        if state.playback_playing and not any(item.generation == state.view_generation for item in state.summaries or []) and _training_active(state):
            detail += " | Preparing this generation"
    if state.budget_complete or getattr(state, "generation_waiting", False):
        detail = state.status_detail
    if state.seed_message and not state.seed_save_open and not state.seed_dropdown_open:
        detail += " | " + state.seed_message
    _text(surface, _fitted_text(detail, fonts["small"], rect.width - 48), (left, rect.y + 80), fonts["small"], status_color)
    pygame.draw.line(surface, EDGE, (left, rect.y + 108), (rect.right - 24, rect.y + 108), 1)

    controls = pygame.Rect(rect.x + 16, rect.y + 124, rect.width - 32, 116)
    _panel(surface, controls, fill=RAISED, radius=10)
    control_rects = _training_rects(layout)
    active = _training_active(state)
    label_y = controls.y + 12
    _text(surface, "Seed", (control_rects["seed"].x, label_y), fonts["small"], MUTED)
    _text(surface, "Population", (control_rects["population"].x, label_y), fonts["small"], MUTED)
    _text(surface, "Generation limit", (control_rects["generations"].x, label_y), fonts["small"], MUTED)
    _text(surface, "Run", (control_rects["start"].x, label_y), fonts["small"], MUTED)

    seed_rect = control_rects["seed"]
    seed_hover = seed_rect.collidepoint(mouse) and not active
    pygame.draw.rect(surface, BG, seed_rect, border_radius=8)
    pygame.draw.rect(
        surface,
        AMBER if state.editing_seed or focus == ("training", "seed") else EDGE_LIGHT if seed_hover else EDGE,
        seed_rect,
        width=1,
        border_radius=8,
    )
    seed_display = _fitted_text(state.seed_text + ("|" if state.editing_seed else ""), fonts["number"], seed_rect.width - 20)
    _text(surface, seed_display, (seed_rect.x + 10, seed_rect.y + 8), fonts["number"], TEXT if not active else MUTED)

    _text(surface, "Saved seeds", (control_rects["saved_seeds"].x, label_y), fonts["small"], MUTED)
    rand_rect = control_rects["seed_random"]
    _draw_control_button(surface, rand_rect, "", fonts, mouse, focus, "seed_random", enabled=not active, icon="dice")
    save_rect = control_rects["seed_save"]
    _draw_control_button(surface, save_rect, "", fonts, mouse, focus, "seed_save", icon="save")
    dropdown_label = _fitted_text(state.seed_label, fonts["small"], control_rects["saved_seeds"].width - 30)
    _draw_control_button(surface, control_rects["saved_seeds"], dropdown_label, fonts, mouse, focus, "saved_seeds", enabled=not active)
    arrow = control_rects["saved_seeds"]
    pygame.draw.polygon(surface, SECONDARY if not active else MUTED, [(arrow.right - 14, arrow.y + 15), (arrow.right - 6, arrow.y + 15), (arrow.right - 10, arrow.y + 19)])
    for field, key, value in (
        ("population", "population", state.population_size),
        ("generations", "generations", state.generation_limit),
    ):
        field_rect = control_rects[key]
        hover = field_rect.collidepoint(mouse) and not active
        pygame.draw.rect(surface, BG, field_rect, border_radius=8)
        pygame.draw.rect(
            surface,
            AMBER if state.editing_field == field or focus == ("training", field) else EDGE_LIGHT if hover else EDGE,
            field_rect,
            width=1,
            border_radius=8,
        )
        display = state.field_text if state.editing_field == field else str(value)
        _text(surface, _fitted_text(display + ("|" if state.editing_field == field else ""), fonts["number"], field_rect.width - 20), (field_rect.x + 10, field_rect.y + 8), fonts["number"], TEXT if not active else MUTED)

    if active:
        _draw_control_button(surface, control_rects["stop"], "", fonts, mouse, focus, "stop", danger=True, icon="stop")
    else:
        _draw_control_button(surface, control_rects["start"], "", fonts, mouse, focus, "start", primary=True, icon="play")
    _draw_control_button(
        surface,
        control_rects["replay"],
        "",
        fonts,
        mouse,
        focus,
        "replay",
        enabled=state.best_episode is not None,
        icon="restart",
    )

    _draw_control_button(surface, control_rects["fuel_settings"], "", fonts, mouse, focus, "fuel_settings", enabled=not active, icon="settings")
    ext = control_rects["extension"]
    _text(surface, "Extend by", (control_rects["seed"].x, ext.y + 8), fonts["small"], SECONDARY if state.budget_complete else MUTED)
    pygame.draw.rect(surface, BG, ext, border_radius=6)
    pygame.draw.rect(surface, EDGE_LIGHT if state.budget_complete else EDGE, ext, 1, border_radius=6)
    extension_text = state.field_text if state.editing_field == "extension" else state.extension_text
    _text(surface, _fitted_text(extension_text + ("|" if state.editing_field == "extension" else ""), fonts["number_sm"], ext.width - 16), (ext.x + 8, ext.y + 7), fonts["number_sm"], TEXT if state.budget_complete else MUTED)
    _draw_control_button(surface, control_rects["extend"], "Add + Resume", fonts, mouse, focus, "extend", enabled=state.budget_complete)
    _draw_control_button(surface, control_rects["god_mode"], "God mode", fonts, mouse, focus, "god_mode", active=state.god_mode)
    manual_enabled = state.god_mode and state.run is not None and state.run.running and not state.budget_complete
    auto_generations = bool(manual_enabled and getattr(state.run, "_automatic", False))
    pending_pause = manual_enabled and not auto_generations and not state.generation_waiting
    generation_in_progress = auto_generations or pending_pause
    toggle_tip = (
        "Pause requested; the current generation will finish first"
        if pending_pause
        else "Pause after the current generation completes"
        if auto_generations
        else "Resume automatic generations"
    )
    _draw_control_button(surface, control_rects["manual_toggle"], "", fonts, mouse, focus, "manual_toggle", enabled=manual_enabled, active=generation_in_progress, icon="pause" if generation_in_progress else "play")
    show_toggle_tip = manual_enabled and (control_rects["manual_toggle"].collidepoint(mouse) or focus == ("training", "manual_toggle"))
    _draw_control_button(surface, control_rects["manual_step"], "Next generation", fonts, mouse, focus, "manual_step", enabled=manual_enabled)

    metric_rect = pygame.Rect(rect.x + 16, rect.y + 248, rect.width - 32, 68)
    _panel(surface, metric_rect, fill=RAISED, radius=10)
    last_summary = state.summaries[-1] if state.summaries else None
    metric_values = (
        ("Completed episodes", str(state.episodes_completed) if state.run else "—", TEXT),
        ("Generations complete", str(state.generations_completed) if state.run else "—", TEXT),
        ("Best fitness", f"{state.best_episode.fitness:.1f}" if state.best_episode else "—", AMBER if state.best_episode else MUTED),
        ("Mean detectors", f"{last_summary.mean_ray_count:.1f}" if last_summary else "—", TEXT),
    )
    cell_width = metric_rect.width // len(metric_values)
    for index, (label, value, value_color) in enumerate(metric_values):
        x = metric_rect.x + index * cell_width + 20
        if index:
            pygame.draw.line(
                surface,
                EDGE,
                (metric_rect.x + index * cell_width, metric_rect.y + 14),
                (metric_rect.x + index * cell_width, metric_rect.bottom - 14),
                1,
            )
        _text(surface, label, (x, metric_rect.y + 12), fonts["small"], MUTED)
        _text(surface, value, (x, metric_rect.y + 34), fonts["metric"], value_color)

    if state.population_view:
        _draw_population_workspace(surface, _population_view_rects(layout), fonts, mouse, focus, state)
        _draw_control_button(
            surface, _population_view_rects(layout)["view"], "Fitness trends", fonts, mouse, focus, "view"
        )
        if show_toggle_tip:
            _draw_tooltip(surface, toggle_tip, control_rects["manual_toggle"], fonts)
        return
    dashboard_rect = _dashboard_rect(layout)
    draw_dashboard(surface, dashboard_rect, fonts, mouse, state, focus)
    _draw_control_button(surface, control_rects["view"], "Population map", fonts, mouse, focus, "view")
    if show_toggle_tip:
        _draw_tooltip(surface, toggle_tip, control_rects["manual_toggle"], fonts)


def _draw_runs_preview(surface: pygame.Surface, layout: Layout, fonts: dict[str, pygame.font.Font]) -> None:
    left, top, right, bottom = _future_header(surface, layout, "runs", fonts)
    table = pygame.Rect(left, top, right - left, bottom - top)
    _panel(surface, table, fill=RAISED, radius=8)
    headers = (
        (table.x + 20, "Run"),
        (table.x + table.width * 0.25, "Course / version"),
        (table.x + table.width * 0.48, "Seed"),
        (table.x + table.width * 0.64, "Outcome"),
        (table.x + table.width * 0.82, "Date"),
    )
    for x, label in headers:
        _text(surface, label, (int(x), table.y + 20), fonts["small"], SECONDARY)
    pygame.draw.line(surface, EDGE, (table.x + 16, table.y + 48), (table.right - 16, table.y + 48), 1)
    empty = pygame.Rect(table.x + 16, table.y + 68, table.width - 32, max(80, table.height - 84))
    _center_text(surface, "No saved runs", empty, fonts["section"], SECONDARY)


def _draw(surface, episode, page, fonts, mouse, focus, paused, playback_speed,
          training_state, map_editor=None, comparison_state=None, runs_view=None) -> None:
    """Composite tooltips last, after every button, chart, and active modal."""
    global _tooltip_requests
    previous = _tooltip_requests
    _tooltip_requests = []
    try:
        _draw_frame(surface, episode, page, fonts, mouse, focus, paused, playback_speed,
                    training_state, map_editor, comparison_state, runs_view)
        requests = _tooltip_requests
    finally:
        _tooltip_requests = previous
    if previous is not None:
        previous.extend(requests)
    elif requests:
        hovered = [request for request in requests if request[2].collidepoint(mouse)]
        _paint_tooltip(*(hovered or requests)[-1])


def _draw_frame(
    surface: pygame.Surface,
    episode: Episode,
    page: str,
    fonts: dict[str, pygame.font.Font],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    paused: bool,
    playback_speed: float,
    training_state: TrainingViewState,
    map_editor: MapEditor | None = None,
    comparison_state: CompareViewState | None = None,
    runs_view: RunRecordsView | None = None,
) -> None:
    width, height = surface.get_size()
    layout = Layout.for_size(width, height)
    surface.fill(BG)
    _draw_header(surface, layout, page, fonts, mouse, focus)

    if page == "course":
        _draw_course(surface, episode, fonts, layout)
        _draw_inspector(surface, episode, fonts, layout, mouse, focus, paused, playback_speed)
    elif page == "training":
        _draw_training_page(surface, layout, fonts, mouse, focus, training_state)
        if training_state.fuel_settings_open:
            _discard_tooltips()
            _draw_fuel_settings(surface, layout, fonts, mouse, focus, training_state)
        if training_state.seed_save_open or training_state.seed_dropdown_open:
            _discard_tooltips()
        _draw_seed_overlay(surface, layout, fonts, mouse, focus, training_state)
        if training_state.inspector is not None:
            _discard_tooltips()
            training_state.inspector.draw(surface, fonts, mouse)
        if training_state.generation_review is not None:
            _discard_tooltips()
            training_state.generation_review.draw(surface, layout, fonts, mouse, focus)
        draw_library_controls(surface, layout, fonts, mouse, training_state, focus=focus)
        if training_state.graph_explorer is not None:
            _discard_tooltips()
            training_state.graph_explorer.draw(surface, layout.content_rect, fonts, mouse, training_state)
    elif page == "maps" and map_editor is not None:
        map_editor.draw(surface, layout.content_rect, fonts, mouse)
    elif page == "compare":
        if comparison_state is not None:
            comparison_state.draw(surface, layout, fonts, mouse, focus)
    elif page == "runs" and runs_view is not None:
        runs_view.draw(surface, layout, fonts, mouse, focus)
    else:
        _draw_runs_preview(surface, layout, fonts)


def _mode_at(point: tuple[int, int], layout: Layout) -> Scenario | None:
    for scenario, rect in _mode_rects(layout).items():
        if rect.collidepoint(point):
            return scenario
    return None


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _quit_confirm_rects(size: tuple[int, int]) -> dict[str, pygame.Rect]:
    panel = pygame.Rect(0, 0, 380, 168)
    panel.center = (size[0] // 2, size[1] // 2)
    return {
        "panel": panel,
        "cancel": pygame.Rect(panel.right - 224, panel.bottom - 52, 98, 34),
        "confirm": pygame.Rect(panel.right - 116, panel.bottom - 52, 96, 34),
    }


def _draw_quit_confirm(surface: pygame.Surface, fonts: dict, mouse: tuple[int, int], training_active: bool) -> None:
    surface.blit(_get_scrim(surface.get_size(), 185), (0, 0))
    rects = _quit_confirm_rects(surface.get_size())
    panel = rects["panel"]
    _panel(surface, panel, fill=SURFACE, radius=12)
    pygame.draw.rect(surface, EDGE_LIGHT, panel, 1, border_radius=12)
    _text(surface, "Exit Glowbug?", (panel.x + 22, panel.y + 20), fonts["title"], TEXT)
    body = "Active training will be stopped and unsaved progress lost." if training_active else "Are you sure you want to close Glowbug?"
    _text(surface, _fitted_text(body, fonts["small"], panel.width - 44), (panel.x + 22, panel.y + 58), fonts["small"], SECONDARY)
    _text(surface, "Press Enter to exit · Esc to cancel", (panel.x + 22, panel.y + 84), fonts["small"], MUTED)
    _draw_control_button(surface, rects["cancel"], "Cancel", fonts, mouse, None, "quit_cancel")
    _draw_control_button(surface, rects["confirm"], "Exit", fonts, mouse, None, "quit_confirm", primary=True)


def _run_app() -> None:
    _enable_dpi_awareness()
    pygame.init()
    pygame.display.set_caption("Glowbug - Course")
    screen = pygame.display.set_mode(INITIAL_SIZE, pygame.RESIZABLE)
    clock = pygame.time.Clock()
    fonts = _make_fonts()
    episode = Episode()
    training_state = TrainingViewState()
    comparison_state = CompareViewState()
    runs_view = RunRecordsView()
    map_editor = MapEditor(training_state.map_definition)
    page = "course"
    focus: tuple[str, str] | None = ("nav", "course")
    keyboard_navigation = False
    accumulator = 0.0
    paused = False
    speed_index = PLAYBACK_SPEEDS.index(1.0)
    running = True
    quit_confirm_open = False

    def open_comparison_result(result: EpisodeResult) -> None:
        nonlocal episode, page, paused, accumulator, focus
        episode = Episode(
            Scenario.SCRIPTED,
            policy=policy_for_result(result),
            policy_generation=result.generation,
            policy_seed=result.seed,
            fuel_config=result.fuel_config,
            map_definition=result.map_definition,
            sensor_config=result.sensor_config,
            step_limit=result.step_limit,
        )
        episode.family_name = result.family_name if result.baseline_action_seed is None else ""
        page = "course"
        paused = True
        accumulator = 0.0
        focus = ("nav", "course")

    def activate_runs_control(target: str):
        if target == "export":
            selected = runs_view.selected()
            if selected is None or not any(selected[0].results.values()):
                runs_view.message = "This record has no completed outcomes to export."
                return None
        return runs_view.activate(target, training_state, comparison_state)

    def activate_training_control(target: str) -> None:
        nonlocal episode, page, paused, accumulator, focus
        if target == "import_generation":
            training_state.library_import_blocked = comparison_state.active
            activate_library_action("import_generation_current_map", training_state)
            return
        if target == "seed_random" and not _training_active(training_state):
            previous = training_state.seed
            while training_state.seed == previous:
                training_state.seed = random_seed()
            training_state.seed_text = str(training_state.seed)
            training_state.seed_mode = "random"
            training_state.seed_label = "Random each run"
            training_state.seed_used = False
            training_state.seed_dropdown_open = False
            focus = ("training", "seed_random")
        elif target == "seed_save":
            training_state.seed_save_open = True
            training_state.seed_dropdown_open = False
            training_state.seed_name = ""
            training_state.seed_message = ""
            pygame.key.start_text_input()
            focus = ("training", "seed_save_confirm")
        elif target == "saved_seeds" and not _training_active(training_state):
            _reload_seeds(training_state)
            training_state.seed_dropdown_open = not training_state.seed_dropdown_open
            training_state.seed_dropdown_scroll = 0
            training_state.seed_dropdown_cursor = 0
            focus = ("training", "saved_seeds")
        elif target == "seed":
            if _training_active(training_state):
                return
            if not training_state.editing_seed:
                training_state.seed_text = ""
                training_state.editing_seed = True
                pygame.key.start_text_input()
            focus = ("training", "seed")
        elif target == "fuel_settings" and not _training_active(training_state):
            training_state.fuel_settings_open = True
            training_state.fuel_input_error = None
            focus = ("training", "kill_percentage")
        elif target == "review_generation":
            generation = training_state.view_generation
            results = _view_results(training_state)
            summary = next((item for item in training_state.summaries or () if item.generation == generation), None)
            training_state.generation_review = GenerationReviewView(
                results, summary=summary, generation=generation,
                population_results=training_state.population_results,
                summaries=training_state.summaries,
                training_run=training_state.run,
            )
            focus = ("training", target)
        elif target == "preset_name":
            training_state.editing_preset_name = True
            training_state.preset_name_replace = True
            pygame.key.start_text_input()
            focus = ("training", target)
        elif target == "preset_save":
            _save_run_preset(training_state)
            focus = ("training", target)
        elif target.startswith("preset_load_"):
            _load_run_preset(training_state, int(target.removeprefix("preset_load_")))
        elif target.startswith("theme_"):
            chosen = target.removeprefix("theme_")
            set_family_palette(chosen)
            _population_trail_cache.clear()
            training_state.family_history._cache_key = None
            try:
                save_user_settings(UserSettings(family_palette=chosen, graph_max_generations=training_state.graph_max_generations))
            except OSError:
                pass
            focus = ("training", target)
        elif target.startswith("section_"):
            training_state.settings_section = target.removeprefix("section_")
            training_state.editing_preset_name = False
            pygame.key.stop_text_input()
            if training_state.settings_section == "Presets":
                _reload_run_presets(training_state)
                training_state.preset_scroll = 0
            training_state.fuel_input_error = None
            focus = ("training", target)
        elif target == "fuel_close":
            training_state.fuel_settings_open = False
            training_state.editing_preset_name = False
            pygame.key.stop_text_input()
            focus = ("training", "fuel_settings")
        elif target == "recharge_at_walls" and not _training_active(training_state):
            training_state.fuel_config = replace(
                training_state.fuel_config,
                recharge_at_walls=not training_state.fuel_config.recharge_at_walls,
            )
            training_state.fuel_input_error = None
            focus = ("training", target)
        elif target == "evaluation_backend" and not _training_active(training_state):
            training_state.evaluation_backend = "gpu" if training_state.evaluation_backend == "cpu" else "cpu"
            focus = ("training", target)
        elif target == "brain_type" and not _training_active(training_state):
            order = ("linear", "mlp", "recurrent")
            training_state.brain_type = order[(order.index(training_state.brain_type) + 1) % len(order)] if training_state.brain_type in order else "mlp"
            focus = ("training", target)
        elif target == "geodesic_shaping" and not _training_active(training_state):
            training_state.geodesic_shaping = not training_state.geodesic_shaping
            focus = ("training", target)
        elif target == "adaptive_mutation" and not _training_active(training_state):
            training_state.adaptive_mutation = not training_state.adaptive_mutation
            focus = ("training", target)
        elif target in ("population", "generations", "graph_max_generations", *RUN_FIELDS):
            _begin_training_field(training_state, target)
            focus = ("training", target)
        elif target == "start" and not _training_active(training_state):
            if comparison_state.active:
                training_state.status = "error"
                training_state.status_detail = "Stop the comparison before starting training."
            else:
                if training_state.editing_seed:
                    _finish_seed_edit(training_state, commit=True)
                if training_state.editing_field:
                    _finish_training_field(training_state, commit=True)
                _start_training(training_state)
                focus = ("training", "stop")
        elif target == "extension":
            _begin_training_field(training_state, "extension")
            focus = ("training", "extension")
        elif target == "extend" and training_state.budget_complete and training_state.run is not None:
            _finish_training_field(training_state, commit=True) if training_state.editing_field == "extension" else None
            try:
                amount = int(training_state.extension_text)
                training_state.generation_limit = training_state.run.extend_generation_budget(amount)
                training_state.budget_complete = False
                training_state.status = "running"
                training_state.status_detail = f"Extended generation budget to {training_state.generation_limit}."
            except (ValueError, RuntimeError) as error:
                training_state.status_detail = str(error)
        elif target == "god_mode":
            training_state.god_mode = not training_state.god_mode
            training_state.follow_generations = not training_state.god_mode
            training_state.playback_playing = not training_state.god_mode
            if training_state.run is not None:
                training_state.run.set_god_mode(training_state.god_mode)
            focus = ("training", target)
        elif target == "manual_toggle" and training_state.god_mode and training_state.run is not None:
            _toggle_manual_generations(training_state)
            focus = ("training", target)
        elif target == "manual_step" and training_state.god_mode and training_state.run is not None:
            training_state.run.step_generation()
        elif target == "stop" and _training_active(training_state):
            training_state.status = "stopping"
            training_state.status_detail = "Stopping now; completed episodes and generations will be kept."
            if training_state.run is not None:
                training_state.run.stop()
            focus = ("training", "stop")
        elif target == "replay" and training_state.best_episode is not None:
            best = training_state.best_episode
            episode = Episode(
                Scenario.SCRIPTED,
                policy=policy_for_result(best),
                policy_generation=best.generation,
                policy_seed=best.seed,
                fuel_config=best.fuel_config,
                map_definition=best.map_definition,
                sensor_config=best.sensor_config,
                step_limit=best.step_limit,
            )
            episode.family_name = best.family_name
            page = "course"
            paused = True
            accumulator = 0.0
            focus = ("nav", "course")
        elif target in ("generation_previous", "generation_next"):
            _navigate_generation(training_state, target)
            focus = ("training", target)
        elif target == "generation_latest":
            _navigate_generation(training_state, target)
            focus = ("training", target)
        elif target == "follow_generations":
            training_state.follow_generations = not training_state.follow_generations
            if training_state.follow_generations:
                training_state.all_specimens = True
            focus = ("training", target)
        elif target in ("agent_previous", "agent_next"):
            results = (training_state.population_results or {}).get(training_state.view_generation, [])
            delta = -1 if target == "agent_previous" else 1
            training_state.selected_candidate = max(1, min(max(1, len(results)), training_state.selected_candidate + delta))
            selected = next((item for item in results if item.candidate == training_state.selected_candidate), None)
            training_state.playback_position = 0.0
            training_state.all_specimens = False
            focus = ("training", target)
        elif target == "all_specimens":
            training_state.all_specimens = True
            training_state.playback_position = 0.0
        elif target == "playback":
            results = (training_state.population_results or {}).get(training_state.view_generation, [])
            if results:
                selected = next((item for item in results if item.candidate == training_state.selected_candidate), None)
                end_step = max((item.steps for item in results), default=0) if training_state.all_specimens else selected.steps if selected else 0
                if not training_state.playback_playing and training_state.playback_position >= end_step:
                    if training_state.selected_candidate >= len(results):
                        training_state.selected_candidate = 1
                    training_state.playback_position = 0.0
                training_state.playback_playing = not training_state.playback_playing
            focus = ("training", "playback")
        elif target in ("slower", "faster"):
            rates = PLAYBACK_SPEEDS
            index = min(range(len(rates)), key=lambda i: abs(rates[i] - training_state.playback_rate))
            index += -1 if target == "slower" else 1
            training_state.playback_rate = rates[max(0, min(len(rates) - 1, index))]
            focus = ("training", target)
        elif target == "view":
            training_state.population_view = not training_state.population_view
        elif target.startswith("graph_"):
            graph = target.removeprefix("graph_")
            if graph in training_state.dashboard_visibility:
                training_state.dashboard_visibility[graph] = not training_state.dashboard_visibility[graph]

    while running:
        target_fps = 30 if (page == "training" and _training_active(training_state) and not training_state.population_view) else 60
        elapsed = clock.tick(target_fps) / 1000.0
        _update_training_state(training_state)
        comparison_state.update()
        runs_view.update()
        if training_state.generation_review is not None:
            training_state.generation_review.update(elapsed)
        if comparison_state.start_requested:
            comparison_state.start_requested = False
            if _training_active(training_state):
                comparison_state.status = "error"
                comparison_state.detail = "Stop training before starting a comparison."
            else:
                try:
                    seed = random_seed() if training_state.seed_mode == "random" else int(training_state.seed_text or training_state.seed)
                    config = TrainingConfig(
                        seed=seed,
                        population_size=training_state.population_size,
                        generation_limit=training_state.generation_limit,
                        fuel_config=training_state.fuel_config,
                        map_definition=training_state.map_definition,
                        kill_percentage=training_state.kill_percentage,
                        protect_top=training_state.protect_top,
                        sensor_config=training_state.sensor_config,
                        step_limit=training_state.step_limit,
                        mutation_percentage=training_state.mutation_percentage,
                        evaluation_backend=training_state.evaluation_backend,
                    )
                    comparison_state.start(config)
                except (TypeError, ValueError) as error:
                    comparison_state.status = "error"
                    comparison_state.detail = str(error)
        if page == "training" and training_state.population_view:
            if training_state.inspector is not None:
                training_state.inspector.update(elapsed)
            elif training_state.generation_review is None:
                _advance_population_playback(training_state, elapsed)
        layout = Layout.for_size(*screen.get_size())

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue
            if quit_confirm_open:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        quit_confirm_open = False
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    qrects = _quit_confirm_rects(screen.get_size())
                    if qrects["confirm"].collidepoint(event.pos):
                        running = False
                    elif qrects["cancel"].collidepoint(event.pos) or not qrects["panel"].collidepoint(event.pos):
                        quit_confirm_open = False
                continue
            if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL,
                              pygame.WINDOWLEAVE, pygame.WINDOWFOCUSLOST):
                keyboard_navigation = False
                if event.type in (pygame.MOUSEBUTTONDOWN, pygame.WINDOWFOCUSLOST):
                    focus = None
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
                keyboard_navigation = True
            if page == "training" and training_state.graph_explorer is not None and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                if not training_state.graph_explorer.handle_event(event, len(training_state.summaries or ())):
                    training_state.graph_explorer = None
                continue
            if page == "compare" and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                header_click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and event.pos[1] < HEADER_HEIGHT
                global_key = event.type == pygame.KEYDOWN and event.key in (pygame.K_TAB, pygame.K_ESCAPE)
                if not header_click and not global_key and not (event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)):
                    result = comparison_state.handle_event(event, layout)
                    if result is not None:
                        open_comparison_result(result)
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        action = next((key for key, rect in comparison_state._rects(layout).items() if rect.collidepoint(event.pos)), None)
                        if action in ("start", "stop", "evolved", "random", "replay"):
                            focus = ("compare", action)
                    continue
            if page == "runs" and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                header_click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and event.pos[1] < HEADER_HEIGHT
                global_key = event.type == pygame.KEYDOWN and event.key in (pygame.K_TAB, pygame.K_ESCAPE)
                activation_key = event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)
                if not header_click and not global_key and not activation_key:
                    action = runs_view.handle_event(event, layout)
                    if action:
                        focus = ("runs", action)
                        result = activate_runs_control(action)
                        if result is not None:
                            open_comparison_result(result)
                    continue
            if page == "training" and handle_library_event(event, layout, training_state, comparison_active=comparison_state.active):
                continue
            if page == "training" and training_state.inspector is not None and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                if training_state.inspector.handle_event(event):
                    training_state.inspector = None
                continue
            if page == "training" and training_state.generation_review is not None and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                if training_state.generation_review.handle_event(event, layout):
                    training_state.generation_review = None
                continue
            if page == "training" and _handle_seed_overlay_event(event, layout, training_state):
                continue
            if page == "training" and _handle_run_preset_event(event, layout, training_state):
                continue
            if page == "maps" and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                header_click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and event.pos[1] < HEADER_HEIGHT
                if not header_click:
                    action = map_editor.handle_event(event, layout.content_rect)
                    if action == "apply":
                        if _training_active(training_state) or comparison_state.active:
                            map_editor.status = "Stop the active run before applying a different map"
                        else:
                            training_state.map_definition = map_editor.draft
                            episode = Episode(map_definition=map_editor.draft, fuel_config=training_state.fuel_config)
                            page = "course"
                            paused = True
                            accumulator = 0.0
                            focus = ("nav", "course")
                    continue
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                size = (max(1120, event.w), max(720, event.h))
                screen = pygame.display.set_mode(size, pygame.RESIZABLE)
            elif event.type == pygame.TEXTINPUT:
                if page == "training" and training_state.editing_seed:
                    digits = "".join(character for character in event.text if character.isdigit())
                    if digits:
                        training_state.seed_text = training_state.seed_text + digits
                elif page == "training" and training_state.editing_field:
                    allowed = "0123456789." if training_state.editing_field in RUN_FIELDS and training_state.editing_field != "protect_top" else "0123456789"
                    digits = "".join(character for character in event.text if character in allowed)
                    if digits:
                        if training_state.field_replace:
                            training_state.field_text = ""
                            training_state.field_replace = False
                        proposed = training_state.field_text + digits
                        if proposed.count(".") <= 1:
                            training_state.field_text = proposed if training_state.editing_field in ("population", "generations", "step_limit", "protect_top") else proposed[:12]
            elif event.type == pygame.KEYDOWN:
                if page == "training" and training_state.editing_seed:
                    if event.key == pygame.K_BACKSPACE:
                        training_state.seed_text = training_state.seed_text[:-1]
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        _finish_seed_edit(training_state, commit=True)
                    elif event.key == pygame.K_ESCAPE:
                        _finish_seed_edit(training_state, commit=False)
                    elif event.key == pygame.K_TAB:
                        _finish_seed_edit(training_state, commit=True)
                        items = _focus_items(page, training_state)
                        index = items.index(("training", "seed")) if ("training", "seed") in items else -1
                        step = -1 if event.mod & pygame.KMOD_SHIFT else 1
                        focus = items[(index + step) % len(items)]
                    continue
                if page == "training" and training_state.editing_field:
                    if event.key == pygame.K_BACKSPACE:
                        training_state.field_text = "" if training_state.field_replace else training_state.field_text[:-1]
                        training_state.field_replace = False
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                        edited = training_state.editing_field
                        _finish_training_field(training_state, commit=True)
                        if event.key == pygame.K_TAB:
                            items = _focus_items(page, training_state)
                            index = items.index(("training", edited)) if ("training", edited) in items else -1
                            direction = -1 if event.mod & pygame.KMOD_SHIFT else 1
                            focus = items[(index + direction) % len(items)]
                    elif event.key == pygame.K_ESCAPE:
                        _finish_training_field(training_state, commit=False)
                    continue

                if page == "training" and training_state.fuel_settings_open and event.key == pygame.K_ESCAPE:
                    training_state.fuel_settings_open = False
                    continue
                if event.key == pygame.K_ESCAPE:
                    quit_confirm_open = True
                elif event.key == pygame.K_TAB:
                    items = _focus_items(page, training_state)
                    index = items.index(focus) if focus in items else -1
                    step = -1 if event.mod & pygame.KMOD_SHIFT else 1
                    focus = items[(index + step) % len(items)]
                elif (event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) or
                      (event.key == pygame.K_SPACE and focus is not None and
                       (focus[0] in ("compare", "runs") or (focus[0] == "training" and focus[1].startswith("graph_"))))) and focus is not None:
                    kind, target = focus
                    if kind == "nav":
                        page = target
                        if page != "course":
                            paused = True
                        accumulator = 0.0
                    elif kind == "scenario":
                        episode = Episode(Scenario(target), map_definition=training_state.map_definition if Scenario(target) is Scenario.SCRIPTED else None)
                        page = "course"
                        paused = False
                        accumulator = 0.0
                    elif kind == "playback":
                        if target == "pause":
                            if not episode.terminal:
                                paused = not paused
                        elif target == "step":
                            paused = True
                            episode.step()
                        else:
                            speed_index = (speed_index + 1) % len(PLAYBACK_SPEEDS)
                        accumulator = 0.0
                    elif kind == "restart":
                        episode.restart()
                        page = "course"
                        paused = False
                        accumulator = 0.0
                    elif kind == "training":
                        activate_training_control(target)
                    elif kind == "compare":
                        result = comparison_state._activate(target)
                        if result is not None:
                            open_comparison_result(result)
                    elif kind == "runs":
                        result = activate_runs_control(target)
                        if result is not None:
                            open_comparison_result(result)
                elif event.key == pygame.K_SPACE and page == "course":
                    if not episode.terminal:
                        paused = not paused
                    accumulator = 0.0
                    focus = ("playback", "pause")
                elif event.key == pygame.K_n and page == "course":
                    paused = True
                    episode.step()
                    accumulator = 0.0
                    focus = ("playback", "step")
                elif event.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET) and page == "course":
                    delta = -1 if event.key == pygame.K_LEFTBRACKET else 1
                    speed_index = max(0, min(len(PLAYBACK_SPEEDS) - 1, speed_index + delta))
                    accumulator = 0.0
                    focus = ("playback", "speed")
                elif page == "course" and event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    selected = {
                        pygame.K_1: Scenario.SCRIPTED,
                        pygame.K_2: Scenario.COLLISION,
                        pygame.K_3: Scenario.TIMEOUT,
                    }[event.key]
                    episode = Episode(selected, map_definition=training_state.map_definition if selected is Scenario.SCRIPTED else None)
                    paused = False
                    accumulator = 0.0
                elif page == "course" and event.key == pygame.K_r:
                    episode.restart()
                    paused = False
                    accumulator = 0.0
            elif event.type == pygame.MOUSEWHEEL:
                if page == "training" and training_state.fuel_settings_open and training_state.settings_section == "Themes":
                    max_t_scroll = max(0, len(family_palette_names()) - 6)
                    training_state.theme_scroll = max(0, min(max_t_scroll, training_state.theme_scroll - event.y))
                elif page == "training" and training_state.population_view:
                    pop_rects = _population_view_rects(layout)
                    list_rect = pop_rects["roster_list"]
                    if list_rect.collidepoint(pygame.mouse.get_pos()):
                        training_state.population_scroll = max(0, training_state.population_scroll - event.y)
                    elif pop_rects["family_bar"].collidepoint(pygame.mouse.get_pos()):
                        entries = (training_state.population_results or {}).get(training_state.view_generation, ())
                        family_count = len({item.family_name for item in entries})
                        max_scroll = max(0, family_count - pop_rects["family_bar"].width)
                        step = max(1, pop_rects["family_bar"].width // 2)
                        training_state.family_scroll = max(0, min(max_scroll, training_state.family_scroll - event.y * step))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if page == "training" and training_state.editing_seed:
                    _finish_seed_edit(training_state, commit=True)
                if page == "training" and training_state.editing_field:
                    _finish_training_field(training_state, commit=True)
                if page == "training" and training_state.fuel_settings_open:
                    rects = _fuel_settings_rects(layout, training_state)
                    target = next((key for key, rect in rects.items() if key != "panel" and rect.collidepoint(event.pos)), None)
                    if target:
                        activate_training_control(target)
                    continue
                selected_page = next(
                    (key for key, rect in _nav_rects(layout).items() if rect.collidepoint(event.pos)),
                    None,
                )
                if selected_page is not None:
                    page = selected_page
                    if page != "course":
                        paused = True
                    focus = ("nav", selected_page)
                    accumulator = 0.0
                elif page == "course":
                    selected_scenario = _mode_at(event.pos, layout)
                    if selected_scenario is not None:
                        episode = Episode(selected_scenario, map_definition=training_state.map_definition if selected_scenario is Scenario.SCRIPTED else None)
                        paused = False
                        focus = ("scenario", selected_scenario.value)
                        accumulator = 0.0
                    elif _restart_rect(layout).collidepoint(event.pos):
                        episode.restart()
                        paused = False
                        focus = ("restart", "restart")
                        accumulator = 0.0
                    else:
                        control = next(
                            (key for key, rect in _playback_rects(layout).items() if rect.collidepoint(event.pos)),
                            None,
                        )
                        if control == "pause":
                            if not episode.terminal:
                                paused = not paused
                            focus = ("playback", "pause")
                            accumulator = 0.0
                        elif control == "step":
                            paused = True
                            episode.step()
                            focus = ("playback", "step")
                            accumulator = 0.0
                        elif control == "speed":
                            speed_index = (speed_index + 1) % len(PLAYBACK_SPEEDS)
                            focus = ("playback", "speed")
                            accumulator = 0.0
                elif page == "training":
                    inspect_candidate = next((candidate for candidate, rect in _population_more_rects(layout, training_state).items() if rect.collidepoint(event.pos)), None) if training_state.population_view else None
                    if inspect_candidate is not None:
                        _open_specimen_inspector(training_state, inspect_candidate)
                        continue
                    candidate = _population_candidate_at(layout, event.pos, training_state) if training_state.population_view else None
                    if candidate is not None:
                        training_state.selected_candidate = candidate
                        selected = next((item for item in (training_state.population_results or {}).get(training_state.view_generation, []) if item.candidate == candidate), None)
                        training_state.all_specimens = False
                        focus = ("training", "playback")
                    else:
                        selected_control = next(
                            (key for key, rect in _visible_training_control_rects(layout, training_state).items() if rect.collidepoint(event.pos)),
                            None,
                        )
                        if selected_control == "start" and _training_active(training_state):
                            selected_control = "stop"
                        if selected_control is not None:
                            activate_training_control(selected_control)
                        elif not training_state.population_view and _can_explore_graphs(training_state):
                            hit_graph = _dashboard_graph_at(_dashboard_rect(layout), event.pos)
                            if hit_graph is not None:
                                training_state.graph_explorer = GraphExplorer(hit_graph)

        if page == "course" and not paused and not episode.terminal:
            accumulator += elapsed * PLAYBACK_SPEEDS[speed_index]
            while accumulator >= FIXED_STEP and not episode.terminal:
                episode.step()
                accumulator -= FIXED_STEP
        else:
            accumulator = 0.0

        if episode.terminal:
            paused = True
            accumulator = 0.0

        mouse = pygame.mouse.get_pos() if pygame.mouse.get_focused() else (-1, -1)
        _draw(
            screen,
            episode,
            page,
            fonts,
            mouse,
            focus if keyboard_navigation else None,
            paused,
            PLAYBACK_SPEEDS[speed_index],
            training_state,
            map_editor,
            comparison_state,
            runs_view,
        )
        if quit_confirm_open:
            _draw_quit_confirm(screen, fonts, mouse, _training_active(training_state))
        pygame.display.flip()

    if training_state.run is not None and training_state.run.running:
        training_state.run.stop()
    if comparison_state.run is not None and comparison_state.run.running:
        comparison_state.run.stop()
    pygame.quit()


def main() -> None:
    try:
        _run_app()
    except KeyboardInterrupt:
        pygame.quit()
