"""Pygame UI for the current course demo and future Glowbug views."""

from __future__ import annotations

from dataclasses import dataclass, replace, field
from datetime import date
from bisect import bisect_right
from functools import lru_cache
from math import ceil, cos, hypot, isfinite, floor, log10, pi, sin
from pathlib import Path
import sys

import pygame
import pygame.freetype
import pygame.gfxdraw

from .geometry import Vec2, Circle, RayResult, _ray_shape_distance, shape_vertices, shape_clearance
from .maps import MapDefinition, default_map, geodesic_field
from .editor import MapEditor
from .seeds import SavedSeed, default_seed_path, load_seeds, save_seed, random_seed
from .specimen_inspector import SpecimenInspector
from .presets import RunPreset, builtin_presets, default_preset_path, load_presets, save_preset
from .simulation import (
    AGENT_RADIUS,
    AGENT_SPEED,
    ARENA_HEIGHT,
    ARENA_WIDTH,
    CHARGE_RANGE,
    FIXED_STEP,
    FOOD_LABEL,
    FuelConfig,
    MAX_CHARGE_PER_SECOND,
    MAX_FUEL,
    MIN_AGENT_SPEED,
    SENSOR_COUNT,
    SENSOR_RANGE,
    SensorConfig,
    Episode,
    Outcome,
    Scenario,
)
from .training import (
    AutoStopConfig,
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
from .analytics_export import (
    export_lineage_csv,
    export_run_analytics_json,
    export_run_metrics_csv,
    timestamped_export_path,
)
from .cryo_vault import CryoSpecimen, CryoVault
from .museum_view import MuseumView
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
from .app_settings_view import AppSettingsView
from .controls import KeyBindings
from .user_settings import (
    DEFAULT_GRAPH_MAX_GENERATIONS,
    UserSettings,
    load_user_settings,
    save_user_settings,
    toggle_favorite_preset,
)
from .theme import (
    ACTIVE,
    AMBER,
    AMBER_DARK,
    AMBER_DARK_HOVER,
    AMBER_HOVER,
    BG,
    BLUE,
    BLUE_DARK,
    CONTROL_HEIGHT,
    CORAL,
    CORAL_DARK,
    CORAL_DARK_HOVER,
    COURSE,
    EDGE,
    EDGE_LIGHT,
    GREEN,
    GREEN_DARK,
    HEADER_HEIGHT,
    sensitivity_ray_color,
    HIGHLIGHT,
    HOVER,
    ICON_BTN_SIZE,
    MUTED,
    OBSTACLE,
    QUIET,
    RADIUS_BADGE,
    RADIUS_CARD,
    RADIUS_CONTROL,
    RADIUS_PANEL,
    RAISED,
    RAY_MISS,
    SECONDARY,
    SURFACE,
    TEXT,
    aa_circle as _aa_circle,
    aa_line as _aa_line,
    aa_poly as _aa_poly,
    blend as _blend,
    draw_badge,
    draw_button,
    draw_focus_ring,
    draw_icon_button,
    draw_input,
    draw_panel,
    draw_scrollbar,
    draw_segmented_item,
    draw_segmented_track,
)
from .icons import draw_icon as _draw_icon
from .branding import apply_window_icon, draw_logo_mark

INITIAL_SIZE = (1440, 900)
PLAYBACK_SPEEDS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
FOOD_COLOR = (64, 212, 168)
SPAWN_JITTER_STEPS = (0.0, 15.0, 30.0, 45.0)
TRAIL_FILTERS = (
    ("all", "All"),
    ("parents", "Parents"),
    ("successes", "Successes"),
    ("family", "Family"),
)


class ManualPolicy:
    """Lightweight keyboard-driven policy for test-driving physics in the Course tab."""

    goal_platform_enabled = True

    def __init__(self, sensor_config: SensorConfig | None = None) -> None:
        self.steering = 0.0
        self.speed = 100.0
        self.sensor_config = sensor_config if sensor_config is not None else SensorConfig()

    def update_keys(self, keys, keybindings: KeyBindings | None = None) -> None:
        left_key = keybindings.key_for("course_steer_left") if keybindings is not None else pygame.K_a
        right_key = keybindings.key_for("course_steer_right") if keybindings is not None else pygame.K_d
        up_key = keybindings.key_for("course_throttle_up") if keybindings is not None else pygame.K_w
        down_key = keybindings.key_for("course_throttle_down") if keybindings is not None else pygame.K_s
        steer = 0.0
        if keys[left_key] or keys[pygame.K_LEFT]:
            steer -= 1.0
        if keys[right_key] or keys[pygame.K_RIGHT]:
            steer += 1.0
        self.steering = steer
        if keys[up_key] or keys[pygame.K_UP]:
            self.speed = min(AGENT_SPEED, self.speed + 8.0)
        elif keys[down_key] or keys[pygame.K_DOWN]:
            self.speed = max(MIN_AGENT_SPEED, self.speed - 8.0)
        else:
            cruise = 100.0
            if abs(self.speed - cruise) <= 4.0:
                self.speed = cruise
            elif self.speed > cruise:
                self.speed -= 4.0
            else:
                self.speed += 4.0

    def act(self, readings) -> tuple[float, float]:
        return (self.steering, self.speed)

    def reset(self) -> None:
        self.steering = 0.0
        self.speed = 100.0


FUEL_FIELDS = {
    "start_amount": ("Starting fuel", "Fuel available when each specimen spawns"),
    "capacity": ("Fuel capacity", "Maximum fuel a specimen can hold"),
    "movement_cost": ("Movement cost / px", "Fuel spent per pixel travelled"),
    "recharge_multiplier": ("Recharge multiplier", f"1× = up to {MAX_CHARGE_PER_SECOND:g} fuel per second near an obstacle"),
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
    "ray_length_jitter_pct": ("Ray length ±%", "Per-ray length variation when randomized (0-80%)"),
}
DETECTOR_TOGGLES = {
    "randomize_ray_lengths": ("Randomize ray lengths", "Give each detector its own evolvable length around base range"),
}
GOAL_FIELDS = {
    "target_success_rate": ("Target success rate %", "Pause when generation goal rate reaches this % (blank = off)"),
    "target_best_fitness": ("Target best fitness", "Pause when best fitness reaches this score (blank = off)"),
    "max_stagnant_generations": ("Max stagnant gens", "Pause after N generations with no improvement (blank = off)"),
}
GOAL_TOGGLES = {
    "auto_stop_enabled": ("Enable Auto-Stop triggers", "Check goal conditions once per generation (zero eval overhead)"),
    "stop_on_first_success": ("Stop on first goal", "Pause as soon as any specimen reaches the goal platform"),
    "auto_cryofreeze_champion": ("Auto-cryofreeze champion", "Automatically freeze the triggering generation's champion into Cryo Vault"),
}
SETTINGS_SECTIONS = {
    "Evolution": {
        "kill_percentage": ("Purge %", "Weighted random purge: lower fitness has a higher eviction chance (0-100%)"),
        "protect_top": ("Protect top X contenders", "Keep the highest-fitness contenders out of the purge draw"),
        "mutation_percentage": ("Mutation %", "Chance each evolvable trait mutates (0-100%)"),
        "step_limit": ("Step limit", "Maximum simulation steps per specimen"),
    },
    "Fuel": {**FUEL_FIELDS, **FUEL_TOGGLES},
    "Detectors": {
        "ray_length": DETECTOR_FIELDS["ray_length"],
        "min_rays": DETECTOR_FIELDS["min_rays"],
        "max_rays": DETECTOR_FIELDS["max_rays"],
        "fuel_per_ray_second": DETECTOR_FIELDS["fuel_per_ray_second"],
        "randomize_ray_lengths": DETECTOR_TOGGLES["randomize_ray_lengths"],
        "ray_length_jitter_pct": DETECTOR_FIELDS["ray_length_jitter_pct"],
    },
    "Goals": {
        "auto_stop_enabled": GOAL_TOGGLES["auto_stop_enabled"],
        "stop_on_first_success": GOAL_TOGGLES["stop_on_first_success"],
        "target_success_rate": GOAL_FIELDS["target_success_rate"],
        "target_best_fitness": GOAL_FIELDS["target_best_fitness"],
        "max_stagnant_generations": GOAL_FIELDS["max_stagnant_generations"],
        "auto_cryofreeze_champion": GOAL_TOGGLES["auto_cryofreeze_champion"],
    },
    "Themes": {},
    "Presets": {},
}
RUN_FIELDS = {
    "kill_percentage": ("Purge %", "Weighted random purge: lower fitness has a higher eviction chance (0-100%)"),
    "protect_top": ("Protect top X contenders", "Highest-fitness contenders excluded from the purge draw (0 = none)"),
    "mutation_percentage": ("Mutation %", "Chance each evolvable trait mutates (0-100%)"),
    "step_limit": ("Step limit", "Maximum simulation steps per specimen"),
    **FUEL_FIELDS, **DETECTOR_FIELDS, **GOAL_FIELDS,
}


def _fuel_settings_rects(layout, state=None):
    panel_h = min(656, max(610, layout.content_rect.height - 10))
    panel = pygame.Rect(0, 0, 700, panel_h)
    panel.center = layout.content_rect.center
    rects = {"panel": panel, "fuel_close": pygame.Rect(panel.right - 128, panel.bottom - 50, 104, 34)}
    section = state.settings_section if state is not None else "Evolution"
    track = pygame.Rect(panel.x + 24, panel.y + 80, panel.width - 48, 36)
    rects["section_track"] = track
    pad = 3
    inner_w = track.width - pad * 2
    n_tabs = len(SETTINGS_SECTIONS)
    tab_w = inner_w // n_tabs
    for index, label in enumerate(SETTINGS_SECTIONS):
        x = track.x + pad + index * tab_w
        w = (track.right - pad - x) if index == n_tabs - 1 else tab_w
        rects["section_" + label] = pygame.Rect(x, track.y + pad, w, track.height - pad * 2)
    if section == "Evolution":
        pitch, row_h, top_y = 42, 30, panel.y + 132
        for index, key in enumerate(SETTINGS_SECTIONS[section]):
            rects[key] = pygame.Rect(panel.right - 168, top_y + index * pitch, 144, row_h)
        base_idx = len(SETTINGS_SECTIONS[section])
        for offset, extra_key in enumerate(("evaluation_backend", "brain_type", "geodesic_shaping", "adaptive_mutation", "spawn_jitter_deg")):
            rects[extra_key] = pygame.Rect(panel.right - 168, top_y + (base_idx + offset) * pitch, 144, row_h)
    elif section in ("Fuel", "Detectors", "Goals"):
        pitch = 52
        for index, key in enumerate(SETTINGS_SECTIONS[section]):
            rects[key] = pygame.Rect(panel.right - 168, panel.y + 136 + index * pitch, 144, CONTROL_HEIGHT)
    if section in ("Evolution", "Fuel", "Detectors"):
        rects["derived_readout"] = pygame.Rect(panel.x + 24, panel.bottom - 130, panel.width - 48, 52)
    if section == "Themes":
        names = family_palette_names()
        scroll = max(0, min(getattr(state, "theme_scroll", 0), max(0, len(names) - 6))) if state is not None else 0
        for row, name in enumerate(names[scroll:scroll + 6]):
            rects[f"theme_{name}"] = pygame.Rect(panel.x + 24, panel.y + 136 + row * 54, panel.width - 56, 48)
        rects["graph_max_generations"] = pygame.Rect(panel.right - 168, panel.y + 478, 144, CONTROL_HEIGHT)
    if section == "Presets":
        rects["preset_name"] = pygame.Rect(panel.x + 24, panel.y + 154, 464, CONTROL_HEIGHT)
        rects["preset_save"] = pygame.Rect(panel.right - 196, panel.y + 154, 172, CONTROL_HEIGHT)
        rects["preset_list"] = pygame.Rect(panel.x + 24, panel.y + 222, panel.width - 48, 130)
        rects["builtin_preset_list"] = pygame.Rect(panel.x + 24, panel.y + 366, panel.width - 48, max(140, panel.bottom - 76 - (panel.y + 366)))
    return rects

NAV_ITEMS = (
    ("course", "Course"),
    ("training", "Training"),
    ("maps", "Maps"),
    ("compare", "Compare"),
    ("runs", "Runs"),
    ("museum", "Museum"),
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
    population_size: int = 48
    generation_limit: int = 25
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
    fuel_config: FuelConfig = field(default_factory=FuelConfig)
    map_definition: MapDefinition = field(default_factory=default_map)
    kill_percentage: float = 80.0
    protect_top: int = 4
    mutation_percentage: float = DEFAULT_MUTATION_PERCENTAGE
    step_limit: int = 900
    sensor_config: SensorConfig = field(default_factory=SensorConfig)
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
    family_tree: object | None = None
    _compacted_generations: set[int] = field(default_factory=set)
    _trace_stripped_generations: set[int] = field(default_factory=set)
    saved_presets: list[RunPreset] = field(default_factory=list)
    preset_name: str = ""
    editing_preset_name: bool = False
    preset_name_replace: bool = False
    preset_scroll: int = 0
    builtin_preset_scroll: int = 0
    preset_dropdown_open: bool = False
    preset_dropdown_scroll: int = 0
    preset_dropdown_cursor: int = 0
    active_preset_name: str = ""
    theme_scroll: int = 0
    preset_message: str = ""
    evaluation_backend: str = "cpu"
    brain_type: str = "mlp"
    geodesic_shaping: bool = True
    adaptive_mutation: bool = True
    spawn_jitter_deg: float = 0.0
    trail_filter: str = "all"
    overlay_zones: bool = False
    overlay_deaths: bool = False
    overlay_corridor: bool = False
    backend_status: str = ""
    family_history: FamilyHistory = field(default_factory=FamilyHistory)
    summary_revision: int = 0
    outcome_chart: OutcomeChart = field(default_factory=OutcomeChart)
    graph_max_generations: int = DEFAULT_GRAPH_MAX_GENERATIONS
    favorite_presets: tuple[str, ...] = ()
    keybindings: KeyBindings = field(default_factory=KeyBindings)
    app_settings: AppSettingsView | None = None
    dashboard_visibility: dict[str, bool] = field(default_factory=lambda: {
        "fitness": True, "outcomes": True, "families": True, "progress": True,
    })
    graph_explorer: GraphExplorer | None = None
    cryo_vault: CryoVault = field(default_factory=CryoVault)
    staged_cryo: tuple[CryoSpecimen, ...] = ()
    staged_cryo_fill_mode: str = "exact_plus_random"
    auto_stop: AutoStopConfig = field(default_factory=AutoStopConfig)
    last_trigger_reason: str = ""
    toasts: list[tuple[str, str, int]] = field(default_factory=list)

    @property
    def focused_candidate_id(self) -> int | None:
        return None if self.all_specimens else self.selected_candidate

    @focused_candidate_id.setter
    def focused_candidate_id(self, value: int | None) -> None:
        if value is None:
            self.all_specimens = True
        else:
            self.selected_candidate = int(value)
            self.all_specimens = False

    def __post_init__(self) -> None:
        if not self.seed_text:
            self.seed_text = str(self.seed)
        if self.summaries is None:
            self.summaries = []
        if self.population_results is None:
            self.population_results = {}
        prefs = load_user_settings()
        self.graph_max_generations = prefs.graph_max_generations
        self.favorite_presets = prefs.favorite_presets
        self.keybindings = KeyBindings(prefs.keybindings)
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
    pygame.draw.rect(surface, RAISED, tip, border_radius=RADIUS_CONTROL)
    pygame.draw.rect(surface, EDGE_LIGHT, tip, width=1, border_radius=RADIUS_CONTROL)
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
    radius: int = RADIUS_PANEL,
    *,
    border: tuple[int, int, int] | None = EDGE,
) -> None:
    draw_panel(surface, rect, fill=fill, radius=radius, border=border)


def _nav_rects(layout: Layout) -> dict[str, pygame.Rect]:
    item_width = 96
    item_gap = 4
    start_x = layout.margin + 152
    item_h = 38
    item_y = (HEADER_HEIGHT - item_h) // 2
    return {
        key: pygame.Rect(start_x + index * (item_width + item_gap), item_y, item_width, item_h)
        for index, (key, _) in enumerate(NAV_ITEMS)
    }


def _mode_track_rect(layout: Layout) -> pygame.Rect:
    panel = layout.inspector_rect
    return pygame.Rect(panel.x + 16, panel.y + 148, panel.width - 32, 36)


def _mode_rects(layout: Layout) -> dict[Scenario | str, pygame.Rect]:
    track = _mode_track_rect(layout)
    pad = 3
    inner_w = track.width - pad * 2
    modes: tuple[Scenario | str, ...] = (*Scenario, "manual")
    count = len(modes)
    item_w = inner_w // count
    rects: dict[Scenario | str, pygame.Rect] = {}
    for index, mode in enumerate(modes):
        x = track.x + pad + index * item_w
        w = (track.right - pad - x) if index == count - 1 else item_w
        rects[mode] = pygame.Rect(x, track.y + pad, w, track.height - pad * 2)
    return rects


def _playback_strip_rect(layout: Layout) -> pygame.Rect:
    panel = layout.inspector_rect
    return pygame.Rect(panel.x + 16, panel.y + 266, panel.width - 32, 40)


def _restart_rect(layout: Layout) -> pygame.Rect:
    strip = _playback_strip_rect(layout)
    return pygame.Rect(strip.x + 6 + 72, strip.y + 4, ICON_BTN_SIZE, ICON_BTN_SIZE)


def _playback_rects(layout: Layout) -> dict[str, pygame.Rect]:
    strip = _playback_strip_rect(layout)
    btn_y = strip.y + 4
    sx = strip.x + 6
    rx = strip.right - 6
    speed_w = 52
    return {
        "pause": pygame.Rect(sx, btn_y, ICON_BTN_SIZE, ICON_BTN_SIZE),
        "step": pygame.Rect(sx + 36, btn_y, ICON_BTN_SIZE, ICON_BTN_SIZE),
        "slower": pygame.Rect(rx - ICON_BTN_SIZE * 2 - speed_w - 8, btn_y, ICON_BTN_SIZE, ICON_BTN_SIZE),
        "speed": pygame.Rect(rx - ICON_BTN_SIZE - speed_w - 4, btn_y, speed_w, ICON_BTN_SIZE),
        "faster": pygame.Rect(rx - ICON_BTN_SIZE, btn_y, ICON_BTN_SIZE, ICON_BTN_SIZE),
    }


def _focus_items(page: str, training_state: TrainingViewState | None = None) -> tuple[tuple[str, str], ...]:
    if page == "training" and training_state is not None and training_state.fuel_settings_open:
        active = _training_active(training_state)
        sections = tuple("section_" + name for name in SETTINGS_SECTIONS)
        if training_state.settings_section == "Themes":
            return tuple(("training", key) for key in (*sections, *(f"theme_{name}" for name in family_palette_names()), "graph_max_generations", "fuel_close"))
        if training_state.settings_section == "Presets":
            load_keys = () if active else tuple(
                f"preset_load_{index}"
                for index in range(training_state.preset_scroll, min(len(training_state.saved_presets), training_state.preset_scroll + 5))
            )
            return tuple(("training", key) for key in (*sections, "preset_name", "preset_save", *load_keys, "fuel_close"))
        extra = ("evaluation_backend", "brain_type", "geodesic_shaping", "adaptive_mutation", "spawn_jitter_deg") if training_state.settings_section == "Evolution" else ()
        section_keys = tuple(
            key
            for key in (*SETTINGS_SECTIONS[training_state.settings_section], *extra)
            if not active or key in _LIVE_SETTINGS_KEYS
        )
        return tuple(("training", key) for key in (*sections, *section_keys, "fuel_close"))
    items = [("nav", key) for key, _ in NAV_ITEMS]
    if page == "course":
        items.extend(("scenario", scenario.value) for scenario in Scenario)
        items.append(("scenario", "manual"))
        items.extend(("playback", key) for key in ("pause", "step"))
        items.append(("restart", "restart"))
        items.extend(("playback", key) for key in ("slower", "speed", "faster"))
    elif page == "training" and training_state is not None:
        if _training_active(training_state):
            items.extend(("training", key) for key in ("stop", "fuel_settings"))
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
                    "quick_preset",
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
            items.extend(("training", key) for key in ("generation_earliest", "generation_previous", "generation_next", "generation_latest", "follow_generations", "agent_previous", "playback", "playback_restart", "agent_next", "slower", "faster", "all_specimens", "family_tree", "review_generation"))
        else:
            items.extend(("training", f"graph_{name}") for name in ("fitness", "outcomes", "families", "progress"))
    elif page == "compare":
        items.extend(("compare", key) for key in ("start", "stop", "evolved", "random", "replay"))
    elif page == "runs":
        items.extend(("runs", key) for key in RunRecordsView.ACTIONS)
    return tuple(items)


_TRAINING_WORKSPACE_Y = 288


def _best_identity_labels(result, *, replay=False):
    if result is None:
        return {}
    return {"name": ("Name: " if replay else "Best specimen: ") + result.codename,
            "family": "Family: " + result.family_name}


def _best_identity_rects(layout, result, fonts, *, replay=False):
    labels = _best_identity_labels(result, replay=replay)
    if replay:
        panel = layout.inspector_rect
        x, y = panel.x + 16, panel.y + 10
        max_width = min(300, panel.width - 48)
    else:
        content = layout.content_rect
        x, y = content.x + 32, content.y + 224
        max_width = min(360, (content.width - 72) // 2)
    rects = {}
    for key, label in labels.items():
        width = min(max_width, max(80, ceil((fonts["small"].size(label)[0] + 52) / 4) * 4))
        rects[key] = pygame.Rect(x, y, width, 24)
        if replay:
            y += 28
        else:
            x += width + 8
    return rects


def _draw_best_identity(surface, layout, fonts, mouse, result, *, replay=False):
    labels = _best_identity_labels(result, replay=replay)
    for key, box in _best_identity_rects(layout, result, fonts, replay=replay).items():
        label = labels[key]
        hovered = box.collidepoint(mouse)
        draw_button(surface, box, "", fonts["small"], hover=hovered)
        _aa_circle(surface, family_color(result.family_name), (box.x + 12, box.centery), 3)
        text = _fitted_text(label, fonts["small"], box.width - 52)
        image = fonts["small"].render(text, True, TEXT if hovered else SECONDARY)
        surface.blit(image, (box.x + 24, box.centery - image.get_height() // 2))
        _draw_icon(surface, "chevron_right", (box.right - 12, box.centery), SECONDARY if hovered else MUTED)
        if box.collidepoint(mouse):
            _draw_tooltip(surface, label + (" · Inspect specimen" if key == "name" else " · View family"), box, fonts)


def _open_result_identity(state, result, key):
    summary = next((s for s in state.summaries if s.generation == result.generation), None)
    selection = ("Not selected yet" if summary is None else "Protected"
                 if result.candidate in getattr(summary, "protected_candidates", ()) else "Selected as parent"
                 if result.candidate in summary.survivor_candidates else "Purged from parent pool")
    state.inspector = SpecimenInspector(
        result, 0.0, selection,
        population_results=state.population_results,
        summaries=state.summaries,
        training_run=state.run,
        on_cryofreeze=lambda r: _cryofreeze_result(state, r),
        on_cryofreeze_group=lambda rs, grp: _cryofreeze_group(state, rs, grp),
    )
    if key == "family":
        from .family_view import FamilyView
        state.inspector.family_view = FamilyView(
            result.family_name,
            state.population_results,
            state.summaries,
            on_cryofreeze_group=lambda rs, grp: _cryofreeze_group(state, rs, grp),
            on_cryofreeze_specimen=lambda r: _cryofreeze_result(state, r),
        )


def _dashboard_rect(layout: Layout) -> pygame.Rect:
    content = layout.content_rect
    return pygame.Rect(content.x + 16, content.y + _TRAINING_WORKSPACE_Y, content.width - 32, content.height - _TRAINING_WORKSPACE_Y - 16)


def _training_rects(layout: Layout) -> dict[str, pygame.Rect]:
    content = layout.content_rect
    left = content.x + 28
    y1 = content.y + 84
    y2 = content.y + 122
    h = CONTROL_HEIGHT
    seg_w = 276
    seg_x = max(left + 556, content.right - 28 - seg_w)
    seg_track = pygame.Rect(seg_x, y2, seg_w, h)
    pad = 2
    half_w = (seg_w - pad * 2) // 2
    preset_x = left + 862
    preset_w = min(220, max(136, content.right - 28 - preset_x))
    return {
        "seed": pygame.Rect(left, y1, 128, h),
        "seed_random": pygame.Rect(left + 132, y1, ICON_BTN_SIZE, h),
        "seed_save": pygame.Rect(left + 168, y1, ICON_BTN_SIZE, h),
        "saved_seeds": pygame.Rect(left + 208, y1, 156, h),
        "population": pygame.Rect(left + 376, y1, 96, h),
        "generations": pygame.Rect(left + 482, y1, 96, h),
        "start": pygame.Rect(left + 592, y1, 96, h),
        "stop": pygame.Rect(left + 592, y1, 96, h),
        "replay": pygame.Rect(left + 696, y1, 116, h),
        "fuel_settings": pygame.Rect(left + 820, y1, ICON_BTN_SIZE, h),
        "cryo_best": pygame.Rect(content.x + 310, content.y + 14, 114, 24),
        "clear_cryo": pygame.Rect(content.x + 432, content.y + 14, 162, 24),
        "quick_preset": pygame.Rect(preset_x, y1, preset_w, h),
        "extension": pygame.Rect(left + 54, y2, 64, h),
        "extend": pygame.Rect(left + 124, y2, 112, h),
        "god_mode": pygame.Rect(left + 260, y2, 112, h),
        "manual_toggle": pygame.Rect(left + 378, y2, ICON_BTN_SIZE, h),
        "manual_step": pygame.Rect(left + 416, y2, 124, h),
        "view": seg_track,
        "view_trends": pygame.Rect(seg_track.x + pad, seg_track.y + pad, half_w, seg_track.height - pad * 2),
        "view_population": pygame.Rect(seg_track.x + pad + half_w, seg_track.y + pad, seg_track.width - pad * 2 - half_w, seg_track.height - pad * 2),
    }


def _seed_save_rects(layout):
    panel = pygame.Rect(0, 0, 560, 248)
    panel.center = layout.content_rect.center
    return {
        "panel": panel,
        "name": pygame.Rect(panel.x + 24, panel.y + 84, panel.width - 48, CONTROL_HEIGHT),
        "seed_save_confirm": pygame.Rect(panel.right - 128, panel.bottom - 52, 104, 34),
        "seed_save_cancel": pygame.Rect(panel.right - 244, panel.bottom - 52, 104, 34),
    }


def _seed_dropdown_rows(layout, state):
    anchor = _training_rects(layout)["saved_seeds"]
    width = 360
    return [
        (index, pygame.Rect(anchor.x + 4, anchor.bottom + 8 + row * 32, width - 8, 30))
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
        rows = _seed_dropdown_rows(layout, state)
        if rows:
            anchor = _training_rects(layout)["saved_seeds"]
            extra_h = 30 if state.seed_message else 0
            container = pygame.Rect(
                anchor.x,
                anchor.bottom + 4,
                360,
                len(rows) * 32 + 8 + extra_h,
            )
            _panel(surface, container, fill=SURFACE, radius=RADIUS_CARD, border=EDGE_LIGHT)
            for index, rect in rows:
                hovering = rect.collidepoint(mouse) or state.seed_dropdown_cursor == index
                if hovering:
                    pygame.draw.rect(surface, HOVER, rect, border_radius=RADIUS_BADGE)
                label = "Random each run" if index == 0 else f"{state.saved_seeds[index - 1].name}  |  {state.saved_seeds[index - 1].seed}"
                _text(
                    surface,
                    _fitted_text(label, fonts["small"], rect.width - 20),
                    (rect.x + 10, rect.centery - fonts["small"].get_height() // 2),
                    fonts["small"],
                    TEXT if hovering else SECONDARY,
                )
            if state.seed_message:
                msg_y = rows[-1][1].bottom + 6
                _text(
                    surface,
                    _fitted_text(state.seed_message, fonts["small"], container.width - 20),
                    (container.x + 10, msg_y),
                    fonts["small"],
                    CORAL,
                )
    if not state.seed_save_open:
        return
    surface.blit(_get_scrim(surface.get_size(), 185), (0, 0))
    rects = _seed_save_rects(layout)
    panel = rects["panel"]
    _panel(surface, panel, fill=SURFACE, radius=RADIUS_PANEL, border=EDGE_LIGHT)
    _text(surface, "Save seed", (panel.x + 24, panel.y + 18), fonts["title"])
    _text(surface, f"Seed {state.seed}", (panel.x + 24, panel.y + 50), fonts["number_sm"], SECONDARY)
    draw_input(
        surface,
        rects["name"],
        state.seed_name,
        fonts["body"],
        editing=True,
        hover=rects["name"].collidepoint(mouse),
        placeholder="Enter a name for this seed",
    )
    _text(surface, _fitted_text(str(default_seed_path()), fonts["small"], panel.width - 48), (panel.x + 24, panel.y + 128), fonts["small"], MUTED)
    if state.seed_message:
        _text(surface, _fitted_text(state.seed_message, fonts["small"], panel.width - 48), (panel.x + 24, panel.y + 154), fonts["small"], CORAL)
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


def _is_favorite_preset(state: TrainingViewState, name: str) -> bool:
    target = name.strip().casefold()
    return bool(target) and any(item.casefold() == target for item in state.favorite_presets)


def _persist_user_settings(state: TrainingViewState) -> None:
    try:
        save_user_settings(
            UserSettings(
                family_palette=active_family_palette(),
                graph_max_generations=state.graph_max_generations,
                favorite_presets=state.favorite_presets,
                keybindings=state.keybindings.overrides_tuple(),
            )
        )
    except OSError:
        pass


def _toggle_favorite_preset(state: TrainingViewState, name: str) -> None:
    current = UserSettings(
        family_palette=active_family_palette(),
        graph_max_generations=state.graph_max_generations,
        favorite_presets=state.favorite_presets,
        keybindings=state.keybindings.overrides_tuple(),
    )
    updated = toggle_favorite_preset(current, name)
    state.favorite_presets = updated.favorite_presets
    _persist_user_settings(state)


def _preset_star_rect(row_rect: pygame.Rect) -> pygame.Rect:
    return pygame.Rect(row_rect.right - 28, row_rect.centery - 13, 26, 26)


def _draw_preset_star(surface: pygame.Surface, star_rect: pygame.Rect, fonts, favorited: bool, hovered: bool) -> None:
    if hovered:
        pygame.draw.rect(surface, RAISED, star_rect, border_radius=RADIUS_BADGE)
    color = AMBER if favorited else (SECONDARY if hovered else MUTED)
    _draw_icon(surface, "star" if favorited else "star_outline", star_rect.center, color)


def _quick_preset_items(state: TrainingViewState) -> list[tuple[str, RunPreset]]:
    items: list[tuple[str, RunPreset]] = [("Saved", preset) for preset in state.saved_presets]
    items.extend(("Built-in", preset) for preset in builtin_presets())
    items.sort(key=lambda item: (0 if _is_favorite_preset(state, item[1].name) else 1))
    return items


def _preset_dropdown_rows(layout: Layout, state: TrainingViewState) -> list[tuple[int, pygame.Rect]]:
    items = _quick_preset_items(state)
    visible = 10
    state.preset_dropdown_scroll = max(0, min(state.preset_dropdown_scroll, max(0, len(items) - visible)))
    anchor = _training_rects(layout)["quick_preset"]
    width = 376
    drop_x = min(anchor.x, layout.content_rect.right - 20 - width)
    return [
        (index, pygame.Rect(drop_x + 4, anchor.bottom + 8 + row * 32, width - 8, 30))
        for row, index in enumerate(range(state.preset_dropdown_scroll, min(len(items), state.preset_dropdown_scroll + visible)))
    ]


def _draw_preset_dropdown(surface, layout, fonts, mouse, state: TrainingViewState) -> None:
    if not state.preset_dropdown_open:
        return
    items = _quick_preset_items(state)
    rows = _preset_dropdown_rows(layout, state)
    if not rows:
        return
    anchor = _training_rects(layout)["quick_preset"]
    width = 376
    drop_x = min(anchor.x, layout.content_rect.right - 20 - width)
    container = pygame.Rect(drop_x, anchor.bottom + 4, width, len(rows) * 32 + 12)
    _panel(surface, container, fill=SURFACE, radius=RADIUS_CARD, border=EDGE_LIGHT)
    brain_short = {"linear": "Lin", "mlp": "MLP", "recurrent": "Rec"}
    for index, rect in rows:
        kind, preset = items[index]
        star_rect = _preset_star_rect(rect)
        star_hover = star_rect.collidepoint(mouse)
        hovering = rect.collidepoint(mouse) or state.preset_dropdown_cursor == index
        is_active = state.active_preset_name == preset.name
        is_fav = _is_favorite_preset(state, preset.name)
        if hovering:
            pygame.draw.rect(surface, HOVER, rect, border_radius=RADIUS_BADGE)
        elif is_active:
            pygame.draw.rect(surface, RAISED, rect, border_radius=RADIUS_BADGE)
        tag = f"{brain_short.get(preset.brain_type, preset.brain_type)} · P{preset.population_size}"
        if preset.spawn_jitter_deg > 0:
            tag += f" · ±{preset.spawn_jitter_deg:g}°"
        tag_w = fonts["number_sm"].size(tag)[0]
        tag_x = star_rect.x - tag_w - 8
        prefix = "• " if kind == "Saved" else ""
        name_max_w = max(80, tag_x - (rect.x + 10) - 8)
        _text(
            surface,
            _fitted_text(prefix + preset.name, fonts["small"], name_max_w),
            (rect.x + 10, rect.centery - fonts["small"].get_height() // 2),
            fonts["small"],
            AMBER if is_active else (TEXT if hovering else SECONDARY),
        )
        _text(
            surface,
            tag,
            (tag_x, rect.centery - fonts["number_sm"].get_height() // 2),
            fonts["number_sm"],
            MUTED,
        )
        _draw_preset_star(surface, star_rect, fonts, is_fav, star_hover)
    if len(items) > 10:
        draw_scrollbar(surface, pygame.Rect(container.right - 6, container.y + 6, 4, container.height - 12), state.preset_dropdown_scroll, 10, len(items))


def _handle_preset_dropdown_event(event, layout, state: TrainingViewState) -> bool:
    if event.type in (pygame.QUIT, pygame.VIDEORESIZE) or not state.preset_dropdown_open:
        return False
    items = _quick_preset_items(state)
    if event.type == pygame.KEYDOWN:
        if event.key in (pygame.K_DOWN, pygame.K_UP) and items:
            delta = 1 if event.key == pygame.K_DOWN else -1
            state.preset_dropdown_cursor = max(0, min(len(items) - 1, state.preset_dropdown_cursor + delta))
            state.preset_dropdown_scroll = max(0, min(state.preset_dropdown_scroll, state.preset_dropdown_cursor))
            if state.preset_dropdown_cursor >= state.preset_dropdown_scroll + 10:
                state.preset_dropdown_scroll = state.preset_dropdown_cursor - 9
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and items:
            _apply_run_preset(state, items[state.preset_dropdown_cursor][1])
            state.preset_dropdown_open = False
        elif event.key in (pygame.K_ESCAPE, pygame.K_TAB):
            state.preset_dropdown_open = False
        return True
    if event.type == pygame.MOUSEWHEEL:
        state.preset_dropdown_scroll = max(0, min(max(0, len(items) - 10), state.preset_dropdown_scroll - event.y))
        return True
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        for index, rect in _preset_dropdown_rows(layout, state):
            if _preset_star_rect(rect).collidepoint(event.pos):
                _toggle_favorite_preset(state, items[index][1].name)
                return True
            if rect.collidepoint(event.pos):
                _apply_run_preset(state, items[index][1])
                state.preset_dropdown_open = False
                return True
        state.preset_dropdown_open = False
        return _training_rects(layout)["quick_preset"].collidepoint(event.pos)
    return False


def _population_view_rects(layout: Layout) -> dict[str, pygame.Rect]:
    content = layout.content_rect
    body_y = content.y + _TRAINING_WORKSPACE_Y
    body_height = content.bottom - 16 - body_y
    body_left = content.x + 16
    body_width = content.width - 32
    gap = 16
    map_width = int((body_width - gap) * 0.68)
    map_panel = pygame.Rect(body_left, body_y, map_width, body_height)
    roster = pygame.Rect(map_panel.right + gap, body_y, body_width - map_width - gap, body_height)
    # Generation controls beside "Population path" title
    gen_x = map_panel.x + 148
    gen_y = map_panel.y + 10
    btn = ICON_BTN_SIZE
    counter_width = min(196, max(132, map_panel.width // 4))
    prev_x = gen_x + btn + 4
    label_x = prev_x + btn + 4
    next_x = label_x + counter_width + 4
    # Playback icon toolbar grouped cleanly: [prev | play | restart | next]  [slower | speed | faster]  [all]
    tb_y = map_panel.y + 46
    tb_x = map_panel.x + 16
    # Trail filter & diagnostic overlay pill strip
    strip_y = map_panel.y + 82
    pill_h = 24
    fx = map_panel.x + 64
    filter_widths = (("filter_all", 36), ("filter_parents", 62), ("filter_successes", 74), ("filter_family", 54))
    filter_rects: dict[str, pygame.Rect] = {}
    for key, pw in filter_widths:
        filter_rects[key] = pygame.Rect(fx, strip_y, pw, pill_h)
        fx += pw + 4
    # Right-aligned overlay toggles: Zones | Deaths | Corridor
    overlay_widths = (("overlay_corridor", 68), ("overlay_deaths", 58), ("overlay_zones", 54))
    ox = map_panel.right - 16
    overlay_rects: dict[str, pygame.Rect] = {}
    for key, pw in overlay_widths:
        ox -= pw
        overlay_rects[key] = pygame.Rect(ox, strip_y, pw, pill_h)
        ox -= 4
    return {
        "map": map_panel,
        "roster": roster,
        "generation_earliest": pygame.Rect(gen_x, gen_y, btn, btn),
        "generation_previous": pygame.Rect(prev_x, gen_y, btn, btn),
        "generation_label": pygame.Rect(label_x, gen_y, counter_width, btn),
        "generation_next": pygame.Rect(next_x, gen_y, btn, btn),
        "generation_latest": pygame.Rect(next_x + btn + 4, gen_y, btn, btn),
        "follow_generations": pygame.Rect(next_x + (btn + 4) * 2, gen_y, btn, btn),
        "agent_previous": pygame.Rect(tb_x, tb_y, btn, btn),
        "playback": pygame.Rect(tb_x + btn + 4, tb_y, btn, btn),
        "playback_restart": pygame.Rect(tb_x + (btn + 4) * 2, tb_y, btn, btn),
        "agent_next": pygame.Rect(tb_x + (btn + 4) * 3, tb_y, btn, btn),
        "slower": pygame.Rect(tb_x + (btn + 4) * 4 + 12, tb_y, btn, btn),
        "faster": pygame.Rect(tb_x + (btn + 4) * 5 + 64, tb_y, btn, btn),
        "all_specimens": pygame.Rect(tb_x + (btn + 4) * 6 + 76, tb_y, 96, btn),
        **filter_rects,
        **overlay_rects,
        "family_tree": pygame.Rect(roster.right - 204, roster.y + 68, 78, 28),
        "review_generation": pygame.Rect(roster.right - 120, roster.y + 68, 104, 28),
        "family_bar": pygame.Rect(roster.x + 16, roster.y + 102, roster.width - 32, 12),
        "view": _training_rects(layout)["view"],
        "roster_list": pygame.Rect(roster.x + 16, roster.y + 122, roster.width - 32, max(80, roster.height - 150)),
    }


def _visible_training_control_rects(layout: Layout, state: TrainingViewState):
    """Use the same visible view's controls for mouse hit testing."""
    controls = _training_rects(layout)
    controls.pop("view", None)
    if state.population_view:
        containers = {"map", "roster", "roster_list", "family_bar", "generation_label", "view"}
        controls.update((key, rect) for key, rect in _population_view_rects(layout).items() if key not in containers)
    else:
        controls.update((f"graph_{key}", rect) for key, rect in _dashboard_control_rects(_dashboard_rect(layout)).items())
    return controls


def _generation_bounds(state: TrainingViewState) -> tuple[int, int]:
    pop_results = state.population_results
    earliest = next(iter(pop_results)) if pop_results else 1
    maximum = max(1, state.current_generation, state.generations_completed, earliest)
    earliest = max(1, min(earliest, maximum))
    return earliest, maximum


def _navigate_generation(state: TrainingViewState, target: str) -> None:
    """Change the viewed generation without changing the playback run state."""
    earliest, maximum = _generation_bounds(state)
    if target == "generation_earliest":
        state.view_generation = earliest
        state.follow_generations = False
    elif target in ("generation_previous", "generation_next"):
        state.follow_generations = False
        delta = -1 if target == "generation_previous" else 1
        state.view_generation = max(earliest, min(maximum, state.view_generation + delta))
    elif target == "generation_latest":
        state.view_generation = maximum
        state.follow_generations = True
    else:
        return
    state.selected_candidate = 1
    state.population_scroll = 0
    state.family_scroll = 0
    state.playback_position = 0.0


def _app_settings_rect(layout: Layout) -> pygame.Rect:
    return pygame.Rect(
        layout.width - layout.margin - ICON_BTN_SIZE,
        (HEADER_HEIGHT - ICON_BTN_SIZE) // 2,
        ICON_BTN_SIZE,
        ICON_BTN_SIZE,
    )


def _draw_header(
    surface: pygame.Surface,
    layout: Layout,
    page: str,
    fonts: dict[str, pygame.font.Font],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    training_state: TrainingViewState | None = None,
) -> None:
    pygame.draw.rect(surface, SURFACE, pygame.Rect(0, 0, layout.width, HEADER_HEIGHT))
    pygame.draw.line(surface, EDGE, (0, HEADER_HEIGHT - 1), (layout.width, HEADER_HEIGHT - 1), 1)

    # Left: Flat Glowbug emblem + brand wordmark
    logo_rect = pygame.Rect(layout.margin, (HEADER_HEIGHT - 32) // 2, 32, 32)
    draw_logo_mark(surface, logo_rect, framed=True, bg_color=SURFACE)
    brand_y = (HEADER_HEIGHT - fonts["brand"].get_height()) // 2
    _text(surface, "Glowbug", (logo_rect.right + 10, brand_y), fonts["brand"], TEXT)

    # Center-left: Flat navigation items with icons + active 2px AMBER bottom indicator
    nav_rects = _nav_rects(layout)
    nav_right = 0
    for key, label in NAV_ITEMS:
        rect = nav_rects[key]
        nav_right = max(nav_right, rect.right)
        selected = page == key
        hovering = rect.collidepoint(mouse)
        focused = focus == ("nav", key)
        if hovering and not selected:
            pygame.draw.rect(surface, RAISED, rect, border_radius=RADIUS_CONTROL)
        if focused:
            draw_focus_ring(surface, rect, radius=RADIUS_CONTROL)
        ink = TEXT if (selected or hovering) else SECONDARY
        icon_ink = AMBER if selected else (TEXT if hovering else SECONDARY)
        label_font = fonts["section"] if selected else fonts["body"]
        img = label_font.render(label, True, ink)
        icon_w = 16
        gap = 7
        total_w = icon_w + gap + img.get_width()
        start_x = rect.centerx - total_w // 2
        _draw_icon(surface, key, (start_x + icon_w // 2, rect.centery), icon_ink)
        surface.blit(img, (start_x + icon_w + gap, rect.centery - img.get_height() // 2))
        if selected:
            pygame.draw.rect(
                surface,
                AMBER,
                pygame.Rect(rect.x + 12, HEADER_HEIGHT - 3, rect.width - 24, 2),
            )

    # Far right: Overall App Settings button (accessible from every page)
    settings_rect = _app_settings_rect(layout)
    settings_hover = settings_rect.collidepoint(mouse)
    settings_active = training_state is not None and training_state.app_settings is not None
    draw_icon_button(
        surface,
        settings_rect,
        "settings",
        hover=settings_hover,
        active=settings_active,
        draw_icon_fn=_draw_icon,
    )
    if settings_hover:
        _draw_tooltip(surface, "App settings & controls", settings_rect, fonts)

    # Right (left of settings button): Quiet context pill showing active map name + live status dot
    if training_state is not None:
        pill_right = settings_rect.x - 8
        max_pill_w = pill_right - (nav_right + 16)
        if max_pill_w >= 120:
            map_name = training_state.map_definition.name
            if _training_active(training_state):
                dot_color = AMBER
            elif training_state.status == "completed":
                dot_color = GREEN
            elif training_state.status == "error":
                dot_color = CORAL
            else:
                dot_color = QUIET
            fitted_name = _fitted_text(map_name, fonts["small"], min(220, max_pill_w - 36))
            text_w = fonts["small"].size(fitted_name)[0]
            pill_w = min(max_pill_w, text_w + 34)
            pill_h = 30
            pill = pygame.Rect(
                pill_right - pill_w,
                (HEADER_HEIGHT - pill_h) // 2,
                pill_w,
                pill_h,
            )
            pygame.draw.rect(surface, BG, pill, border_radius=RADIUS_CONTROL)
            pygame.draw.rect(surface, EDGE, pill, width=1, border_radius=RADIUS_CONTROL)
            _aa_circle(surface, dot_color, (pill.x + 13, pill.centery), 4)
            _text(
                surface,
                fitted_name,
                (pill.x + 24, pill.centery - fonts["small"].get_height() // 2),
                fonts["small"],
                SECONDARY,
            )


def _draw_map_shape(surface, shape, point, scale, color=OBSTACLE):
    if isinstance(shape, Circle):
        pygame.draw.circle(surface, color, point((shape.cx, shape.cy)), max(1, round(shape.radius * scale)))
    else:
        pygame.draw.polygon(surface, color, [point(vertex) for vertex in shape_vertices(shape)])


def _draw_food_nodes(
    surface: pygame.Surface,
    food_nodes,
    point,
    scale: float,
    active_mask: tuple[bool, ...] | None = None,
) -> None:
    if not food_nodes:
        return
    for idx, node in enumerate(food_nodes):
        center = point((node.x, node.y))
        r = max(4, round(node.radius * scale))
        is_active = True if active_mask is None or idx >= len(active_mask) else active_mask[idx]
        if is_active:
            aura_r = r + max(3, round(5 * scale))
            aura = pygame.Surface((aura_r * 2 + 2, aura_r * 2 + 2), pygame.SRCALPHA)
            pygame.draw.circle(aura, (*FOOD_COLOR, 42), (aura_r + 1, aura_r + 1), aura_r)
            surface.blit(aura, (center[0] - aura_r - 1, center[1] - aura_r - 1))
            _aa_circle(surface, _blend(COURSE, FOOD_COLOR, 0.45), center, r)
            pygame.draw.circle(surface, FOOD_COLOR, center, r, max(1, round(2 * scale)))
            core_r = max(2, round(r * 0.48))
            _aa_circle(surface, FOOD_COLOR, center, core_r)
            _aa_circle(surface, _blend(FOOD_COLOR, TEXT, 0.55), center, max(1, core_r - 1))
        else:
            dim = _blend(COURSE, FOOD_COLOR, 0.30)
            pygame.draw.circle(surface, dim, center, r, 1)
            pygame.draw.circle(surface, dim, center, max(1, round(2 * scale)))


def _draw_course(
    surface: pygame.Surface,
    episode: Episode,
    fonts: dict[str, pygame.font.Font],
    layout: Layout,
) -> None:
    _panel(surface, layout.course_rect)
    _text(surface, episode.map_definition.name[:60], (layout.course_rect.x + 16, layout.course_rect.y + 12), fonts["section"])
    replay_result = getattr(episode, "replay_result", None)
    if replay_result is not None:
        replay_meta = f"Best replay / Fitness {replay_result.fitness:.2f} / G{replay_result.generation} / Seed {replay_result.seed}"
        _text(surface, _fitted_text(replay_meta, fonts["small"], layout.course_rect.width - 32),
              (layout.course_rect.x + 16, layout.course_rect.y + 34), fonts["small"], AMBER)
    dim_label = f"{ARENA_WIDTH} × {ARENA_HEIGHT} px"
    dim_w = fonts["small"].size(dim_label)[0]
    _text(surface, dim_label, (layout.course_rect.right - 16 - dim_w, layout.course_rect.y + 14), fonts["small"], SECONDARY)

    world = layout.world_rect
    pygame.draw.rect(surface, COURSE, world, border_radius=RADIUS_CARD)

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

    _draw_food_nodes(surface, episode.map_definition.food_nodes, layout.point, layout.world_scale, episode.food_active_mask)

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
        if reading.hit_kind == "food" or reading.result.hit_label == FOOD_LABEL:
            ray_color = FOOD_COLOR
        elif reading.result.hit_label == GOAL_LABEL:
            ray_color = GREEN
        elif reading.result.hit:
            ray_color = AMBER
        else:
            ray_color = RAY_MISS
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
    mid_y = legend_y + fonts["small"].get_height() // 2
    # Agent path
    pygame.draw.line(surface, agent_color, (x, mid_y), (x + 18, mid_y), 2)
    x += 24
    x += _text(surface, "Agent path", (x, legend_y), fonts["small"], SECONDARY).width + 20
    # Ray hit
    pygame.draw.line(surface, AMBER, (x, mid_y), (x + 16, mid_y), 2)
    _aa_circle(surface, AMBER, (x + 16, mid_y), 3)
    x += 24
    x += _text(surface, "Ray hit", (x, legend_y), fonts["small"], SECONDARY).width + 20
    # Ray miss
    pygame.draw.line(surface, RAY_MISS, (x, mid_y), (x + 18, mid_y), 1)
    x += 24
    x += _text(surface, "Ray miss", (x, legend_y), fonts["small"], SECONDARY).width + 20
    # Goal
    _aa_circle(surface, GREEN, (x + 5, mid_y), 4)
    x += 14
    x += _text(surface, "Goal", (x, legend_y), fonts["small"], SECONDARY).width + 20
    if episode.map_definition.food_nodes:
        _aa_circle(surface, FOOD_COLOR, (x + 5, mid_y), 4)
        x += 14
        _text(surface, "Energy", (x, legend_y), fonts["small"], SECONDARY)


def _outcome(outcome: Outcome) -> tuple[str, tuple[int, int, int]]:
    if outcome is Outcome.RUNNING:
        return "In progress", AMBER
    if outcome is Outcome.SUCCESS:
        return "Goal reached", GREEN
    return outcome.value.title(), CORAL


def _draw_mode_buttons(
    surface: pygame.Surface,
    layout: Layout,
    selected: Scenario | str | None,
    fonts: dict[str, pygame.font.Font],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
) -> None:
    track = _mode_track_rect(layout)
    draw_segmented_track(surface, track, radius=RADIUS_CARD)
    dimmed = selected is None
    labels: dict[Scenario | str, tuple[str, str]] = {
        Scenario.SCRIPTED: ("Route", "1"),
        Scenario.COLLISION: ("Hit", "2"),
        Scenario.TIMEOUT: ("Wait", "3"),
        "manual": ("Drive", "4"),
    }
    for mode, rect in _mode_rects(layout).items():
        active = selected is not None and mode == selected
        hovering = rect.collidepoint(mouse)
        mode_key = mode.value if isinstance(mode, Scenario) else mode
        focused = focus == ("scenario", mode_key)
        label, shortcut = labels[mode]
        if active:
            pygame.draw.rect(surface, RAISED, rect, border_radius=RADIUS_CONTROL)
            pygame.draw.rect(surface, EDGE_LIGHT, rect, width=1, border_radius=RADIUS_CONTROL)
        elif hovering:
            pygame.draw.rect(surface, SURFACE, rect, border_radius=RADIUS_CONTROL)
        if focused:
            draw_focus_ring(surface, rect, radius=RADIUS_CONTROL)
        text_ink = TEXT if active else (SECONDARY if hovering else (QUIET if dimmed else MUTED))
        key_ink = AMBER if active else (SECONDARY if hovering else QUIET)
        lbl_img = fonts["small"].render(label, True, text_ink)
        key_img = fonts["micro"].render(shortcut, True, key_ink)
        key_box_w = key_img.get_width() + 6
        total_w = lbl_img.get_width() + 4 + key_box_w
        sx = rect.centerx - total_w // 2
        surface.blit(lbl_img, (sx, rect.centery - lbl_img.get_height() // 2))
        key_rect = pygame.Rect(sx + lbl_img.get_width() + 4, rect.centery - 8, key_box_w, 16)
        pygame.draw.rect(surface, BG if active else SURFACE, key_rect, border_radius=RADIUS_BADGE)
        pygame.draw.rect(surface, EDGE_LIGHT if active else EDGE, key_rect, width=1, border_radius=RADIUS_BADGE)
        surface.blit(key_img, key_img.get_rect(center=key_rect.center))


def _draw_playback_controls(
    surface: pygame.Surface,
    layout: Layout,
    fonts: dict[str, _SmoothFont],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    paused: bool,
    speed: float,
    terminal: bool,
    keybindings: KeyBindings | None = None,
) -> None:
    kb = keybindings if keybindings is not None else KeyBindings()
    strip = _playback_strip_rect(layout)
    pygame.draw.rect(surface, BG, strip, border_radius=RADIUS_CARD)
    pygame.draw.rect(surface, EDGE, strip, width=1, border_radius=RADIUS_CARD)

    rects = _playback_rects(layout)
    restart_rect = _restart_rect(layout)

    # Play / Pause
    pause_rect = rects["pause"]
    pause_hover = pause_rect.collidepoint(mouse) and not terminal
    pause_focus = focus == ("playback", "pause")
    pause_active = not paused and not terminal
    draw_icon_button(
        surface,
        pause_rect,
        "pause" if pause_active else "play",
        hover=pause_hover,
        active=pause_active,
        enabled=not terminal,
        focus=pause_focus,
        draw_icon_fn=_draw_icon,
    )
    if (pause_hover or pause_focus) and not terminal:
        k_pp = kb.label_for("course_play_pause")
        _draw_tooltip(surface, f"Pause ({k_pp})" if pause_active else f"Play ({k_pp})", pause_rect, fonts)

    # Step forward
    step_rect = rects["step"]
    step_hover = step_rect.collidepoint(mouse) and not terminal
    step_focus = focus == ("playback", "step")
    draw_icon_button(
        surface,
        step_rect,
        "step_forward",
        hover=step_hover,
        enabled=not terminal,
        focus=step_focus,
        draw_icon_fn=_draw_icon,
    )
    if (step_hover or step_focus) and not terminal:
        _draw_tooltip(surface, f"Step forward ({kb.label_for('course_step')})", step_rect, fonts)

    # Restart
    r_hover = restart_rect.collidepoint(mouse)
    r_focus = focus == ("restart", "restart")
    draw_icon_button(
        surface,
        restart_rect,
        "restart",
        hover=r_hover,
        focus=r_focus,
        draw_icon_fn=_draw_icon,
    )
    if r_hover or r_focus:
        _draw_tooltip(surface, f"Restart ({kb.label_for('course_restart')})", restart_rect, fonts)

    # Slower
    slower_rect = rects["slower"]
    can_slower = speed > PLAYBACK_SPEEDS[0]
    slower_hover = slower_rect.collidepoint(mouse) and can_slower
    slower_focus = focus == ("playback", "slower")
    draw_icon_button(
        surface,
        slower_rect,
        "slower",
        hover=slower_hover,
        enabled=can_slower,
        focus=slower_focus,
        draw_icon_fn=_draw_icon,
    )
    if (slower_hover or slower_focus) and can_slower:
        _draw_tooltip(surface, f"Slower ({kb.label_for('course_slower')})", slower_rect, fonts)

    # Speed readout (clickable to cycle speed)
    speed_rect = rects["speed"]
    speed_hover = speed_rect.collidepoint(mouse)
    speed_focus = focus == ("playback", "speed")
    if speed_hover:
        pygame.draw.rect(surface, HOVER, speed_rect, border_radius=RADIUS_CONTROL)
    if speed_focus:
        draw_focus_ring(surface, speed_rect, radius=RADIUS_CONTROL)
    _center_text(surface, f"{speed:g}×", speed_rect, fonts["number_sm"], TEXT if speed_hover else SECONDARY)
    if speed_hover or speed_focus:
        _draw_tooltip(surface, "Cycle playback speed", speed_rect, fonts)

    # Faster
    faster_rect = rects["faster"]
    can_faster = speed < PLAYBACK_SPEEDS[-1]
    faster_hover = faster_rect.collidepoint(mouse) and can_faster
    faster_focus = focus == ("playback", "faster")
    draw_icon_button(
        surface,
        faster_rect,
        "faster",
        hover=faster_hover,
        enabled=can_faster,
        focus=faster_focus,
        draw_icon_fn=_draw_icon,
    )
    if (faster_hover or faster_focus) and can_faster:
        _draw_tooltip(surface, f"Faster ({kb.label_for('course_faster')})", faster_rect, fonts)


def _draw_inspector(
    surface: pygame.Surface,
    episode: Episode,
    fonts: dict[str, pygame.font.Font],
    layout: Layout,
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    paused: bool,
    playback_speed: float,
    keybindings: KeyBindings | None = None,
) -> None:
    panel = layout.inspector_rect
    _panel(surface, panel)
    left = panel.x + 16
    right = panel.right - 16
    inner_w = right - left

    is_manual_drive = isinstance(episode.policy, ManualPolicy)
    is_training_replay = episode.policy is not None and not is_manual_drive
    is_random_baseline = is_training_replay and (
        getattr(episode.policy, "baseline_action_seed", None) is not None
        or type(episode.policy).__name__ == "RandomMovementPolicy"
    )
    title = (
        "Manual Drive"
        if is_manual_drive
        else ("Random baseline" if is_random_baseline else "Evolved policy")
        if is_training_replay
        else "Episode"
    )
    subtitle = (
        "Interactive physics sandbox"
        if is_manual_drive
        else f"Generation {episode.policy_generation} · Seed {episode.policy_seed}"
        if is_training_replay
        else episode.scenario.value.replace("_", " ").title()
    )
    y = panel.y + 14
    if getattr(episode, "replay_result", None) is None:
        _text(surface, title, (left, y), fonts["title"], max_width=inner_w)
    y += 28
    if getattr(episode, "replay_result", None) is None:
        _text(surface, subtitle, (left, y), fonts["small"], SECONDARY, max_width=inner_w)

    status, status_color = _outcome(episode.outcome)
    y += 24
    _text(surface, "Outcome", (left, y), fonts["small"], SECONDARY)
    _text(surface, status, (left + 76, y), fonts["body"], status_color)
    y += 22
    _text(surface, "Step", (left, y), fonts["small"], SECONDARY)
    _text(surface, f"{episode.steps} / {episode.step_limit}", (left + 76, y), fonts["number"], TEXT)
    score_x = max(left + 190, right - 108)
    _text(surface, "Score", (score_x, y), fonts["small"], SECONDARY)
    _text(surface, f"{episode.score:4d}", (score_x + 48, y), fonts["number"], TEXT)

    y = panel.y + 114
    pygame.draw.line(surface, EDGE, (left, y), (right, y), 1)
    y += 10
    _text(surface, "Scenario", (left, y), fonts["section"])
    selected_mode: Scenario | str | None = "manual" if is_manual_drive else (None if is_training_replay else episode.scenario)
    _draw_mode_buttons(surface, layout, selected_mode, fonts, mouse, focus)

    y = _mode_track_rect(layout).bottom + 8
    note1_color = TEXT
    if is_manual_drive:
        note1 = "WASD / Arrows to steer & throttle · R to restart"
        note1_color = AMBER
        note2 = f"Speed {episode.current_speed:.0f} px/s · Food collected {episode.food_collected_count}"
        note2_color = FOOD_COLOR if episode.food_collected_count > 0 else SECONDARY
    elif is_random_baseline:
        note1 = "Random actions; rays do not steer movement."
        note2 = "Score is route progress, not training fitness."
        note2_color = SECONDARY
    elif is_training_replay:
        note1 = "Policy movement uses ray readings only."
        if episode.goal_platform_enabled:
            note2 = f"Goal coverage {episode.goal_overlap:.0%} · Best {episode.peak_goal_overlap:.0%}"
            note2_color = GREEN
        else:
            note2 = "Score is route progress, not training fitness."
            note2_color = SECONDARY
    elif episode.scenario is Scenario.SCRIPTED:
        note1 = "Fixed waypoints; rays do not drive movement."
        note2 = "Score is route progress, not training fitness."
        note2_color = SECONDARY
    elif episode.scenario is Scenario.COLLISION:
        note1 = "Collision demo stops at a barrier."
        note2 = "Score is route progress, not training fitness."
        note2_color = SECONDARY
    else:
        note1 = "Stationary demo waits until its step limit."
        note2 = "Score stays at zero; it is not training fitness."
        note2_color = SECONDARY
    _text(surface, note1, (left, y), fonts["small"], note1_color, max_width=inner_w)
    y += 17
    _text(surface, note2, (left, y), fonts["small"], note2_color, max_width=inner_w)

    y += 23
    fuel_label = f"Fuel · charging +{episode.charge_rate:.0f}/s" if episode.charge_rate > 0 else "Fuel"
    _text(surface, fuel_label, (left, y), fonts["small"], GREEN if episode.charge_rate > 0 else SECONDARY)
    fuel_value = f"{episode.fuel:.1f}/{episode.fuel_config.capacity:g}"
    _text(surface, fuel_value, (right - fonts["number_sm"].size(fuel_value)[0], y), fonts["number_sm"], TEXT)
    y += 18
    fuel_bar = pygame.Rect(left, y, inner_w, 6)
    pygame.draw.rect(surface, BG, fuel_bar, border_radius=3)
    fill_width = round(fuel_bar.width * max(0.0, min(1.0, episode.fuel / episode.fuel_config.capacity)))
    if fill_width:
        pygame.draw.rect(surface, GREEN if episode.fuel > 30 else CORAL, pygame.Rect(fuel_bar.x, fuel_bar.y, fill_width, fuel_bar.height), border_radius=3)

    _draw_playback_controls(
        surface,
        layout,
        fonts,
        mouse,
        focus,
        paused,
        playback_speed,
        episode.terminal,
        keybindings,
    )

    y = _playback_strip_rect(layout).bottom + 12
    pygame.draw.line(surface, EDGE, (left, y), (right, y), 1)
    y += 10
    _text(surface, "Sensor readings", (left, y), fonts["section"])
    meta = f"{episode.sensor_config.ray_length:g} px · {len(episode.sensor_angles)} rays"
    meta_w = fonts["small"].size(meta)[0]
    _text(surface, meta, (right - meta_w, y + 2), fonts["small"], MUTED)

    readings = episode.sensors()
    y += 26
    cell_width = (inner_w - 16) // 2
    row_pitch = 20
    for index, reading in enumerate(readings[:12]):
        column = index % 2
        row = index // 2
        x = left + column * (cell_width + 16)
        ry = y + row * row_pitch
        _text(surface, f"R{index + 1:02d}", (x, ry), fonts["number_sm"], MUTED)
        if reading.result.hit:
            value = f"{reading.result.distance:4.0f} px"
            if reading.hit_kind == "food" or reading.result.hit_label == FOOD_LABEL:
                state_lbl = "food"
                state_color = FOOD_COLOR
            elif reading.result.hit_label == GOAL_LABEL:
                state_lbl = "goal"
                state_color = GREEN
            else:
                state_lbl = "hit"
                state_color = AMBER
        else:
            value = "—"
            state_lbl = "clear"
            state_color = MUTED
        _text(surface, value, (x + 32, ry), fonts["number_sm"], TEXT)
        _text(surface, state_lbl, (x + 92, ry), fonts["small"], state_color)

    y += 6 * row_pitch + 8
    footer_y = panel.bottom - 26
    if y + 72 <= footer_y:
        pygame.draw.line(surface, EDGE, (left, y), (right, y), 1)
        y += 10
        _text(surface, "Agent state", (left, y), fonts["section"])
        y += 24
        _text(surface, "Position", (left, y), fonts["small"], SECONDARY)
        _text(
            surface,
            f"{episode.position[0]:.1f}, {episode.position[1]:.1f} px",
            (left + 68, y),
            fonts["number_sm"],
        )
        y += 22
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
        _text(surface, "Action", (left, y), fonts["small"], SECONDARY)
        _text(surface, _fitted_text(action_value, fonts["small"], inner_w - 68), (left + 68, y), fonts["small"], TEXT)

    _text(surface, "Space pause · N step · R restart · [ ] speed", (left, footer_y), fonts["small"], MUTED, max_width=inner_w)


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
    latest_completed_gen: int | None = None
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
            if not state.last_trigger_reason:
                state.status_detail = f"Generation {state.generation_limit} complete. Extend by an amount to continue."
        elif kind == "goal_triggered":
            reason = str(payload.get("reason", "Goal trigger fired"))
            state.last_trigger_reason = reason
            state.budget_complete = True
            state.status = "budget_complete"
            state.status_detail = f"Auto-Stop: {reason}. Inspect or click Add + Resume to continue."
            _push_toast(state, f"Auto-Stop: {reason}", "success")
            if payload.get("auto_cryofreeze"):
                trig_summary = payload.get("summary")
                best_ep = getattr(trig_summary, "best_episode", None) if trig_summary is not None else None
                if best_ep is not None:
                    _cryofreeze_result(state, best_ep, tags=("auto-stop", "champion"))
        elif kind == "budget_extended":
            state.budget_complete = False
            state.last_trigger_reason = ""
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
            latest_completed_gen = payload.generation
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
    if latest_completed_gen is not None:
        _compact_old_generations(state, latest_completed_gen)
        if state.family_tree is not None:
            state.family_tree.refresh(state.population_results, state.summaries)

    if state.status in ("running", "stopping", "budget_complete") and not state.run.running:
        state.status = "stopped"
        state.status_detail = "Training worker stopped; completed results are retained."


def _push_toast(state: TrainingViewState, message: str, kind: str = "info", duration_ms: int = 3800) -> None:
    now = pygame.time.get_ticks() if pygame.get_init() else 0
    state.toasts = [t for t in state.toasts if t[2] > now][-3:]
    state.toasts.append((str(message), kind, now + duration_ms))


def _draw_toasts(surface: pygame.Surface, fonts: dict[str, pygame.font.Font], state: TrainingViewState) -> None:
    if not state.toasts:
        return
    now = pygame.time.get_ticks()
    state.toasts = [t for t in state.toasts if t[2] > now]
    if not state.toasts:
        return
    w = surface.get_width()
    y = HEADER_HEIGHT + 14
    for message, kind, _ in state.toasts[-4:]:
        accent = GREEN if kind == "success" else (CORAL if kind == "warning" else BLUE)
        text = _fitted_text(message, fonts["small"], min(440, w - 80))
        tw, th = fonts["small"].size(text)
        box = pygame.Rect(w - tw - 48, y, tw + 32, th + 16)
        draw_panel(surface, box, fill=RAISED, border=accent, radius=RADIUS_CARD)
        pygame.draw.rect(surface, accent, pygame.Rect(box.x, box.y + 4, 4, box.h - 8), border_radius=2)
        _text(surface, text, (box.x + 14, box.y + 8), fonts["small"], TEXT)
        y += box.h + 8


def _cryofreeze_result(state: TrainingViewState, result: EpisodeResult, *, tags=(), trophies=()) -> None:
    try:
        entry = state.cryo_vault.freeze_result(result, tags=tags, trophies=trophies)
        _push_toast(state, f"Cryofrozen {entry.label} into Cryo Vault!", "success")
    except Exception as exc:
        _push_toast(state, f"Cryofreeze failed: {exc}", "warning")


def _cryofreeze_group(state: TrainingViewState, results, group_name: str) -> None:
    try:
        frozen = state.cryo_vault.freeze_group(results, group_name, tags=("family",))
        if frozen:
            _push_toast(state, f"Cryofrozen {len(frozen)} specimen(s) as squad '{group_name}'!", "success")
        else:
            _push_toast(state, "No specimens available to cryofreeze.", "warning")
    except Exception as exc:
        _push_toast(state, f"Cryofreeze squad failed: {exc}", "warning")


def _ask_export_path(title: str, default_name: str, ext: str) -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        chosen = filedialog.asksaveasfilename(
            title=title,
            initialfile=default_name,
            defaultextension=ext,
            filetypes=[(f"{ext.upper().lstrip('.')} Files", f"*{ext}"), ("All files", "*.*")],
        )
        root.destroy()
        return Path(chosen) if chosen else None
    except Exception:
        return timestamped_export_path(Path(default_name).stem, ext)


def _export_training_analytics(state: TrainingViewState, fmt: str) -> None:
    summaries = state.summaries or []
    if not summaries:
        _push_toast(state, "No generations evaluated yet to export.", "warning")
        return
    ext = ".csv" if fmt == "csv" else ".json"
    dest = _ask_export_path(f"Export Run Analytics ({fmt.upper()})", f"glowbug-run-seed{state.seed}{ext}", ext)
    if dest is None:
        return
    try:
        cfg = state.run.config if state.run is not None else None
        if fmt == "csv":
            saved = export_run_metrics_csv(dest, summaries, state.population_results)
        else:
            saved = export_run_analytics_json(
                dest, cfg, summaries, state.population_results, trigger_reason=state.last_trigger_reason
            )
        _push_toast(state, f"Exported analytics to {saved.name}", "success")
    except Exception as exc:
        _push_toast(state, f"Analytics export failed: {exc}", "warning")


def _export_lineage(state: TrainingViewState, fmt: str) -> None:
    if not state.population_results:
        _push_toast(state, "No lineage history yet to export.", "warning")
        return
    dest = _ask_export_path("Export Lineage Analytics (CSV)", f"glowbug-lineage-seed{state.seed}.csv", ".csv")
    if dest is None:
        return
    try:
        saved = export_lineage_csv(dest, state.population_results, state.summaries or ())
        _push_toast(state, f"Exported lineage CSV to {saved.name}", "success")
    except Exception as exc:
        _push_toast(state, f"Lineage export failed: {exc}", "warning")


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
    state.family_tree = None
    state._compacted_generations.clear()
    state._trace_stripped_generations.clear()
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
            spawn_jitter_deg=state.spawn_jitter_deg,
        )
    )
    state.run.set_god_mode(state.god_mode)
    state.last_trigger_reason = ""
    state.run.set_auto_stop(state.auto_stop)
    if state.staged_cryo:
        state.run.install_cryo_lineup(
            [c.specimen for c in state.staged_cryo],
            fill_mode=state.staged_cryo_fill_mode,
        )
        _push_toast(
            state,
            f"Thawed {len(state.staged_cryo)} Cryo specimen(s) into Generation 1!",
            "info",
        )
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
    if commit and field in GOAL_FIELDS:
        raw = state.field_text.strip()
        try:
            if not raw:
                state.auto_stop = replace(state.auto_stop, **{field: None})
            elif field == "target_success_rate":
                val = float(raw)
                if not 0.0 < val <= 100.0:
                    raise ValueError("Target success rate must be between 0 and 100%")
                state.auto_stop = replace(state.auto_stop, target_success_rate=val, enabled=True)
            elif field == "target_best_fitness":
                val = float(raw)
                if not isfinite(val):
                    raise ValueError("Target fitness must be a finite number")
                state.auto_stop = replace(state.auto_stop, target_best_fitness=val, enabled=True)
            elif field == "max_stagnant_generations":
                val = int(raw)
                if val < 1:
                    raise ValueError("Max stagnant generations must be >= 1")
                state.auto_stop = replace(state.auto_stop, max_stagnant_generations=val, enabled=True)
            state.fuel_input_error = None
            _sync_live_training_settings(state)
        except (ValueError, OverflowError) as error:
            state.fuel_input_error = str(error)
        state.field_text = ""
        state.editing_field = None
        state.field_replace = False
        pygame.key.stop_text_input()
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
                _sync_live_training_settings(state)
            elif field == "protect_top":
                value = int(state.field_text)
                if value < 0:
                    raise ValueError("Protect top must be a nonnegative whole number")
                state.protect_top = value
                state.fuel_input_error = None
                _sync_live_training_settings(state)
            elif field == "mutation_percentage":
                value = float(state.field_text)
                if not 0 <= value <= 100:
                    raise ValueError("Mutation must be between 0 and 100 percent")
                state.mutation_percentage = value
                state.fuel_input_error = None
                _sync_live_training_settings(state)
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
                _persist_user_settings(state)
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


_LIVE_SETTINGS_KEYS = frozenset(
    {
        "kill_percentage",
        "protect_top",
        "mutation_percentage",
        "adaptive_mutation",
        "graph_max_generations",
        "auto_stop_enabled",
        "stop_on_first_success",
        "target_success_rate",
        "target_best_fitness",
        "max_stagnant_generations",
        "auto_cryofreeze_champion",
    }
)


def _sync_live_training_settings(state: TrainingViewState) -> None:
    if state.run is not None and _training_active(state):
        state.run.update_live_config(
            kill_percentage=state.kill_percentage,
            protect_top=state.protect_top,
            mutation_percentage=state.mutation_percentage,
            adaptive_mutation=state.adaptive_mutation,
        )
        state.run.set_auto_stop(state.auto_stop)


def _begin_training_field(state: TrainingViewState, field: str) -> None:
    if field == "extension" and not state.budget_complete:
        return
    if _training_active(state) and field not in (*_LIVE_SETTINGS_KEYS, "extension"):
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
    elif field in GOAL_FIELDS:
        cur = getattr(state.auto_stop, field)
        state.editing_field = field
        state.field_text = "" if cur is None else (str(cur) if field == "max_stagnant_generations" else f"{cur:g}")
        state.field_replace = True
        pygame.key.start_text_input()
        return
    elif field in FUEL_FIELDS:
        value = getattr(state.fuel_config, field)
    else:
        value = state.population_size if field == "population" else state.generation_limit
    state.editing_field = field
    state.field_text = str(value) if field in ("population", "generations", "extension", "step_limit", "protect_top", "graph_max_generations") else f"{value:g}"
    state.field_replace = True
    pygame.key.start_text_input()


def _live_numeric(state: TrainingViewState, key: str, default: float) -> float:
    if state.editing_field == key and state.field_text.strip():
        try:
            val = float(state.field_text)
            if isfinite(val) and val >= 0.0:
                return val
        except ValueError:
            pass
    return float(default)


def _draw_derived_settings_readout(surface, rect: pygame.Rect, fonts, state: TrainingViewState) -> None:
    pygame.draw.rect(surface, BG, rect, border_radius=RADIUS_CONTROL)
    pygame.draw.rect(surface, EDGE, rect, width=1, border_radius=RADIUS_CONTROL)
    max_w = rect.width - 24
    line1_y = rect.y + 8
    line2_y = rect.y + 28
    section = state.settings_section
    if section == "Evolution":
        pop = max(1, int(round(_live_numeric(state, "population", state.population_size))))
        kill_pct = max(0.0, min(100.0, _live_numeric(state, "kill_percentage", state.kill_percentage)))
        protect = max(0, int(round(_live_numeric(state, "protect_top", state.protect_top))))
        steps = max(1, int(round(_live_numeric(state, "step_limit", state.step_limit))))
        purge = min(max(0, pop - 1), round(pop * kill_pct / 100.0))
        survivors = max(1, pop - purge)
        elites = min(protect, survivors)
        weighted = max(0, survivors - elites)
        trials = 3 if state.spawn_jitter_deg > 0 else 1
        dur_s = steps * FIXED_STEP
        max_dist = steps * AGENT_SPEED * FIXED_STEP
        line1 = f"Selection: {survivors} survivors ({elites} elite + {weighted} weighted) · {trials}× trials ({pop * trials} ep/gen)"
        line2 = f"Episode horizon: {dur_s:.1f} s ({steps} steps) · Max travel {max_dist:.0f} px @ {AGENT_SPEED:g} px/s"
    elif section == "Fuel":
        fc = state.fuel_config
        start = _live_numeric(state, "start_amount", fc.start_amount)
        move_cost = _live_numeric(state, "movement_cost", fc.movement_cost)
        rech_mult = _live_numeric(state, "recharge_multiplier", fc.recharge_multiplier)
        charge_rng = max(0.1, _live_numeric(state, "charge_range", fc.charge_range))
        basal = fc.basal_cost_per_second
        drag_exp = fc.speed_drag_exponent

        def _range_label(speed: float) -> str:
            drag = 1.0 if drag_exp == 0.0 else (0.55 + 0.85 * ((speed / AGENT_SPEED) ** drag_exp))
            burn_s = speed * move_cost * drag + basal
            if burn_s <= 1e-9:
                return "∞ px"
            return f"{start / burn_s * speed:.0f} px"

        cruise_lbl = _range_label(90.0)
        sprint_lbl = _range_label(AGENT_SPEED)
        max_charge = MAX_CHARGE_PER_SECOND * rech_mult
        skim_src = "obstacles + walls" if fc.recharge_at_walls else "obstacles only"
        line1 = f"Unassisted range: Cruise (90 px/s) {cruise_lbl} · Sprint ({AGENT_SPEED:g} px/s) {sprint_lbl}"
        line2 = f"Max skim recharge: +{max_charge:.1f} fuel/s within {charge_rng:g} px ({skim_src}) · Basal {basal:g}/s"
    else:
        sc = state.sensor_config
        ray_len = max(1.0, _live_numeric(state, "ray_length", sc.ray_length))
        min_r = max(1, int(round(_live_numeric(state, "min_rays", sc.min_rays))))
        max_r = max(min_r, int(round(_live_numeric(state, "max_rays", sc.max_rays))))
        cost_r = _live_numeric(state, "fuel_per_ray_second", sc.fuel_per_ray_second)
        jitter_pct = max(0.0, min(80.0, _live_numeric(state, "ray_length_jitter_pct", sc.ray_length_jitter_pct)))
        dur_s = max(1, state.step_limit) * FIXED_STEP
        min_drain = min_r * cost_r
        max_drain = max_r * cost_r
        min_ep = min_drain * dur_s
        max_ep = max_drain * dur_s
        cap = max(1e-6, state.fuel_config.capacity)
        if sc.randomize_ray_lengths:
            frac = jitter_pct / 100.0
            lo_len = max(12.0, ray_len * (1.0 - frac))
            hi_len = max(lo_len, ray_len * (1.0 + frac))
            line1 = f"Idle drain: {min_drain:.2f}–{max_drain:.2f} fuel/s ({min_r}–{max_r} rays) · Length: {lo_len:.0f}–{hi_len:.0f} px"
        else:
            line1 = f"Idle detector drain: {min_drain:.2f}–{max_drain:.2f} fuel/s ({min_r}–{max_r} rays @ {cost_r:g}/s)"
        line2 = f"Episode sensor cost ({dur_s:.1f} s): {min_ep:.1f}–{max_ep:.1f} fuel ({min_ep / cap:.0%}–{max_ep / cap:.0%} of tank)"

    _text(surface, _fitted_text(line1, fonts["number_sm"], max_w), (rect.x + 12, line1_y), fonts["number_sm"], AMBER)
    _text(surface, _fitted_text(line2, fonts["small"], max_w), (rect.x + 12, line2_y), fonts["small"], SECONDARY)


def _draw_fuel_settings(surface, layout, fonts, mouse, focus, state):
    surface.blit(_get_scrim(surface.get_size(), 185), (0, 0))
    rects = _fuel_settings_rects(layout, state)
    panel = rects["panel"]
    active = _training_active(state)
    _panel(surface, panel, fill=SURFACE, radius=RADIUS_PANEL, border=EDGE_LIGHT)
    _text(surface, "Run settings", (panel.x + 24, panel.y + 18), fonts["title"])
    subtitle = "Live edits apply next generation; locked settings require Stop" if active else "Applies to the next training run"
    _text(surface, subtitle, (panel.x + 24, panel.y + 48), fonts["small"], AMBER if active else SECONDARY)

    # Clean flat segmented control for section tabs
    draw_segmented_track(surface, rects["section_track"], radius=RADIUS_CARD)
    for label in SETTINGS_SECTIONS:
        key = "section_" + label
        is_current = state.settings_section == label
        tab_rect = rects[key]
        draw_segmented_item(
            surface,
            tab_rect,
            label,
            fonts["small"],
            active=is_current,
            hover=tab_rect.collidepoint(mouse),
            focus=focus == ("training", key),
            radius=RADIUS_CONTROL,
            draw_icon_fn=_draw_icon,
        )

    pygame.draw.line(surface, EDGE, (panel.x + 24, panel.y + 124), (panel.right - 24, panel.y + 124), 1)
    if state.settings_section == "Themes":
        _draw_theme_settings(surface, layout, fonts, mouse, focus, state)
        _draw_control_button(surface, rects["fuel_close"], "Done", fonts, mouse, focus, "fuel_close", primary=True)
        return
    if state.settings_section == "Presets":
        _draw_run_presets(surface, layout, fonts, mouse, focus, state)
        _draw_control_button(surface, rects["fuel_close"], "Done", fonts, mouse, focus, "fuel_close", primary=True)
        return
    help_dy = 17 if state.settings_section == "Evolution" else 20
    for key, (label, help_text) in SETTINGS_SECTIONS[state.settings_section].items():
        rect = rects[key]
        editable = (not active) or (key in _LIVE_SETTINGS_KEYS)
        _text(surface, label, (panel.x + 24, rect.y - 1), fonts["body"], TEXT if editable else QUIET)
        _text(surface, _fitted_text(help_text, fonts["small"], rect.x - panel.x - 40), (panel.x + 24, rect.y + help_dy), fonts["small"], MUTED if editable else QUIET)
        if key == "recharge_at_walls":
            enabled = state.fuel_config.recharge_at_walls
            _draw_control_button(surface, rect, "On" if enabled else "Off", fonts, mouse, focus, key, enabled=editable, active=enabled)
            continue
        if key == "randomize_ray_lengths":
            enabled = state.sensor_config.randomize_ray_lengths
            _draw_control_button(surface, rect, "On" if enabled else "Off", fonts, mouse, focus, key, enabled=editable, active=enabled)
            continue
        if key in GOAL_TOGGLES:
            attr = "enabled" if key == "auto_stop_enabled" else key
            enabled = bool(getattr(state.auto_stop, attr))
            _draw_control_button(surface, rect, "On" if enabled else "Off", fonts, mouse, focus, key, enabled=True, active=enabled)
            continue
        editing = editable and state.editing_field == key
        if key in GOAL_FIELDS:
            cur_goal = getattr(state.auto_stop, key)
            value = state.field_text if editing else ("" if cur_goal is None else (str(cur_goal) if key == "max_stagnant_generations" else f"{cur_goal:g}"))
            draw_input(
                surface,
                rect,
                value,
                fonts["number"],
                editing=editing,
                hover=rect.collidepoint(mouse),
                focus=focus == ("training", key),
                placeholder="Off",
                error=bool(state.fuel_input_error and state.editing_field == key),
            )
            continue
        current = (
            state.step_limit if key == "step_limit" else
            state.kill_percentage if key == "kill_percentage" else
            state.protect_top if key == "protect_top" else
            state.mutation_percentage if key == "mutation_percentage" else
            getattr(state.sensor_config, key) if key in DETECTOR_FIELDS else
            getattr(state.fuel_config, key)
        )
        value = state.field_text if editing else (str(current) if key in ("step_limit", "protect_top") else f"{current:g}")
        draw_input(
            surface,
            rect,
            value,
            fonts["number"],
            editing=editing,
            hover=editable and rect.collidepoint(mouse),
            focus=editable and focus == ("training", key),
            enabled=editable,
        )
    if state.settings_section == "Evolution":
        brain_labels = {"linear": "Linear", "mlp": "MLP (8)", "recurrent": "Recurrent (6)"}
        jitter_label = "Off (0°)" if state.spawn_jitter_deg <= 0 else f"±{state.spawn_jitter_deg:g}° (3×)"
        extra_rows = (
            ("evaluation_backend", "Evaluation backend", "GPU uses OpenCL when available; otherwise falls back to CPU",
             state.evaluation_backend.upper(), state.evaluation_backend == "gpu"),
            ("brain_type", "Brain architecture", "MLP adds fuel-aware hidden layer; Recurrent adds corridor memory",
             brain_labels.get(state.brain_type, state.brain_type), state.brain_type != "linear"),
            ("geodesic_shaping", "Corridor shaping", "Smooth obstacle-aware progress gradient toward the goal",
             "On" if state.geodesic_shaping else "Off", state.geodesic_shaping),
            ("adaptive_mutation", "Adaptive mutation", "Boosts mutation + immigrants when stagnant; anneals on wins",
             "On" if state.adaptive_mutation else "Off", state.adaptive_mutation),
            ("spawn_jitter_deg", "Spawn jitter (°)", "Evaluates 3 heading offsets (0°, ±θ) to prevent open-loop memorization",
             jitter_label, state.spawn_jitter_deg > 0),
        )
        for key, label, help_text, btn_label, is_active in extra_rows:
            rect = rects[key]
            editable = (not active) or (key in _LIVE_SETTINGS_KEYS)
            _text(surface, label, (panel.x + 24, rect.y - 1), fonts["body"], TEXT if editable else QUIET)
            _text(surface, _fitted_text(help_text, fonts["small"], rect.x - panel.x - 40), (panel.x + 24, rect.y + 17), fonts["small"], MUTED if editable else QUIET)
            _draw_control_button(surface, rect, btn_label, fonts, mouse, focus, key, enabled=editable, active=is_active)
    if "derived_readout" in rects:
        _draw_derived_settings_readout(surface, rects["derived_readout"], fonts, state)
    pygame.draw.line(surface, EDGE, (panel.x + 24, panel.bottom - 68), (panel.right - 24, panel.bottom - 68), 1)
    if state.fuel_input_error:
        _text(surface, _fitted_text(state.fuel_input_error, fonts["small"], panel.width - 170), (panel.x + 24, panel.bottom - 42), fonts["small"], CORAL)
    else:
        hint = (
            "Detector counts, angles, and per-ray lengths evolve"
            if (state.settings_section == "Detectors" and state.sensor_config.randomize_ray_lengths)
            else "Detector counts and angles evolve; enable randomization for per-ray lengths"
            if state.settings_section == "Detectors"
            else "Protection is based on fitness; parent selection stays weighted-random" if state.settings_section == "Evolution"
            else "Lowering capacity also caps starting fuel"
        )
        _text(surface, _fitted_text(hint, fonts["small"], panel.width - 170), (panel.x + 24, panel.bottom - 42), fonts["small"], MUTED)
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
            spawn_jitter_deg=state.spawn_jitter_deg,
            saved_at=date.today().isoformat(),
        )
        save_preset(preset)
        _reload_run_presets(state)
        state.active_preset_name = state.preset_name.strip()
        state.preset_message = f"Saved {state.preset_name.strip()}"
    except (OSError, ValueError) as error:
        state.preset_message = f"Could not save preset: {error}"
    state.editing_preset_name = False
    pygame.key.stop_text_input()


def _apply_run_preset(state, preset):
    if _training_active(state):
        return
    for name in ("population_size", "generation_limit", "step_limit", "kill_percentage", "protect_top", "mutation_percentage", "fuel_config", "sensor_config", "evaluation_backend", "brain_type", "geodesic_shaping", "adaptive_mutation", "spawn_jitter_deg"):
        setattr(state, name, getattr(preset, name))
    state.seed_mode = "random" if preset.seed_mode == "random" else "manual"
    state.seed = random_seed() if state.seed_mode == "random" else preset.seed
    state.seed_text = str(state.seed)
    state.seed_used = False
    state.seed_label = "Random each run" if state.seed_mode == "random" else f"Preset: {preset.name}"
    state.preset_name = preset.name
    state.active_preset_name = preset.name
    state.preset_message = f"Loaded {preset.name}"


def _ordered_saved_presets(state: TrainingViewState) -> list[RunPreset]:
    return sorted(state.saved_presets, key=lambda preset: (0 if _is_favorite_preset(state, preset.name) else 1))


def _ordered_builtin_presets(state: TrainingViewState) -> list[RunPreset]:
    return sorted(builtin_presets(), key=lambda preset: (0 if _is_favorite_preset(state, preset.name) else 1))


def _load_run_preset(state, index):
    ordered = _ordered_saved_presets(state)
    if not 0 <= index < len(ordered):
        return
    _apply_run_preset(state, ordered[index])


def _load_builtin_preset(state, index):
    built_ins = _ordered_builtin_presets(state)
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
    built_ins = _ordered_builtin_presets(state)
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
        saved_ordered = _ordered_saved_presets(state)
        for index, rect in _run_preset_rows(layout, state):
            if _preset_star_rect(rect).collidepoint(event.pos):
                _toggle_favorite_preset(state, saved_ordered[index].name)
                return True
            if rect.collidepoint(event.pos):
                _load_run_preset(state, index)
                return True
        builtin_ordered = _ordered_builtin_presets(state)
        for index, rect in _builtin_preset_rows(layout, state):
            if _preset_star_rect(rect).collidepoint(event.pos):
                _toggle_favorite_preset(state, builtin_ordered[index].name)
                return True
            if rect.collidepoint(event.pos):
                _load_builtin_preset(state, index)
                return True
    return False


def _draw_run_presets(surface, layout, fonts, mouse, focus, state):
    rects = _fuel_settings_rects(layout, state)
    panel, name_rect = rects["panel"], rects["preset_name"]
    _text(surface, "Preset name", (name_rect.x, name_rect.y - 20), fonts["small"], SECONDARY)
    draw_input(
        surface,
        name_rect,
        state.preset_name,
        fonts["body"],
        editing=state.editing_preset_name,
        hover=name_rect.collidepoint(mouse),
        focus=focus == ("training", "preset_name"),
        placeholder="Enter a preset name",
    )
    _draw_control_button(surface, rects["preset_save"], "Save current settings", fonts, mouse, focus, "preset_save", primary=True)
    _text(surface, "Includes population, generations, seed mode, evolution, fuel, and detectors", (panel.x + 24, panel.y + 196), fonts["small"], MUTED)

    # Top scrollable box: user-saved presets
    area = rects["preset_list"]
    pygame.draw.rect(surface, BG, area, border_radius=RADIUS_CARD)
    pygame.draw.rect(surface, EDGE, area, width=1, border_radius=RADIUS_CARD)
    header_rect = pygame.Rect(area.x + 1, area.y + 1, area.width - 2, 27)
    pygame.draw.rect(surface, RAISED, header_rect, border_top_left_radius=RADIUS_CARD - 1, border_top_right_radius=RADIUS_CARD - 1)
    pygame.draw.line(surface, EDGE, (area.x + 1, area.y + 28), (area.right - 1, area.y + 28), 1)
    date_col_x = area.right - 252
    action_col_x = area.right - 118
    _text(surface, "Saved presets", (area.x + 16, area.y + 6), fonts["micro"], MUTED)
    _text(surface, "Saved", (date_col_x, area.y + 6), fonts["micro"], MUTED)
    _text(surface, "Action", (action_col_x, area.y + 6), fonts["micro"], MUTED)
    active = _training_active(state)
    saved_ordered = _ordered_saved_presets(state)
    for index, rect in _run_preset_rows(layout, state):
        preset = saved_ordered[index]
        star_rect = _preset_star_rect(rect)
        star_hover = star_rect.collidepoint(mouse)
        hovered = (not active) and (rect.collidepoint(mouse) or focus == ("training", f"preset_load_{index}"))
        if hovered:
            pygame.draw.rect(surface, HOVER, rect, border_radius=RADIUS_CONTROL)
        name_max_w = max(80, date_col_x - (rect.x + 10) - 16)
        _text(surface, _fitted_text(preset.name, fonts["body"], name_max_w), (rect.x + 10, rect.y + 6), fonts["body"], QUIET if active else TEXT)
        saved_label = preset.saved_at or "—"
        _text(surface, _fitted_text(saved_label, fonts["number_sm"], action_col_x - date_col_x - 12), (date_col_x, rect.y + 8), fonts["number_sm"], QUIET if active else SECONDARY)
        action_text = "Locked" if active else "Load"
        action_color = QUIET if active else (AMBER if (hovered and not star_hover) else SECONDARY)
        _text(surface, action_text, (action_col_x, rect.y + 7), fonts["small"], action_color)
        _draw_preset_star(surface, star_rect, fonts, _is_favorite_preset(state, preset.name), star_hover)
    draw_scrollbar(surface, pygame.Rect(area.right - 7, area.y + 32, 4, area.height - 38), state.preset_scroll, 3, len(saved_ordered))
    if not saved_ordered:
        empty_area = pygame.Rect(area.x, area.y + 28, area.width, area.height - 28)
        _center_text(surface, "No saved presets yet — save current settings above", empty_area, fonts["small"], MUTED)

    # Bottom scrollable box: built-in presets
    b_area = rects["builtin_preset_list"]
    pygame.draw.rect(surface, BG, b_area, border_radius=RADIUS_CARD)
    pygame.draw.rect(surface, EDGE, b_area, width=1, border_radius=RADIUS_CARD)
    b_header = pygame.Rect(b_area.x + 1, b_area.y + 1, b_area.width - 2, 27)
    pygame.draw.rect(surface, RAISED, b_header, border_top_left_radius=RADIUS_CARD - 1, border_top_right_radius=RADIUS_CARD - 1)
    pygame.draw.line(surface, EDGE, (b_area.x + 1, b_area.y + 28), (b_area.right - 1, b_area.y + 28), 1)
    built_ins = _ordered_builtin_presets(state)
    profile_col_x = b_area.right - 292
    _text(surface, f"Built-in presets ({len(built_ins)})", (b_area.x + 16, b_area.y + 6), fonts["micro"], AMBER)
    _text(surface, "Profile", (profile_col_x, b_area.y + 6), fonts["micro"], MUTED)
    _text(surface, "Action", (action_col_x, b_area.y + 6), fonts["micro"], MUTED)
    brain_short = {"linear": "Lin", "mlp": "MLP", "recurrent": "Rec"}
    hovered_builtin_desc = ""
    for index, rect in _builtin_preset_rows(layout, state):
        preset = built_ins[index]
        star_rect = _preset_star_rect(rect)
        star_hover = star_rect.collidepoint(mouse)
        row_hover = rect.collidepoint(mouse)
        hovered = (not active) and row_hover
        if hovered:
            pygame.draw.rect(surface, HOVER, rect, border_radius=RADIUS_CONTROL)
        if row_hover and preset.description:
            hovered_builtin_desc = preset.description
        name_max_w = max(80, profile_col_x - (rect.x + 10) - 16)
        _text(surface, _fitted_text(preset.name, fonts["body"], name_max_w), (rect.x + 10, rect.y + 6), fonts["body"], QUIET if active else TEXT)
        profile = f"{brain_short.get(preset.brain_type, preset.brain_type)} · P{preset.population_size} · G{preset.generation_limit} · {preset.evaluation_backend.upper()}"
        _text(surface, _fitted_text(profile, fonts["number_sm"], action_col_x - profile_col_x - 12), (profile_col_x, rect.y + 8), fonts["number_sm"], QUIET if active else SECONDARY)
        action_text = "Locked" if active else "Load"
        action_color = QUIET if active else (AMBER if (hovered and not star_hover) else SECONDARY)
        _text(surface, action_text, (action_col_x, rect.y + 7), fonts["small"], action_color)
        _draw_preset_star(surface, star_rect, fonts, _is_favorite_preset(state, preset.name), star_hover)
    draw_scrollbar(surface, pygame.Rect(b_area.right - 7, b_area.y + 32, 4, b_area.height - 38), state.builtin_preset_scroll, 4, len(built_ins))

    pygame.draw.line(surface, EDGE, (panel.x + 24, panel.bottom - 72), (panel.right - 24, panel.bottom - 72), 1)
    status_text = hovered_builtin_desc or state.preset_message or "Hover a built-in preset to inspect · click to load · star to pin favorites"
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
        focused = focus == ("training", f"theme_{name}")
        fill = HOVER if (hovering and not selected) else RAISED
        border = AMBER if selected else (EDGE_LIGHT if hovering else EDGE)
        pygame.draw.rect(surface, fill, rect, border_radius=RADIUS_CARD)
        pygame.draw.rect(surface, border, rect, width=1, border_radius=RADIUS_CARD)
        if focused:
            draw_focus_ring(surface, rect, radius=RADIUS_CARD)
        text_x = rect.x + 14
        if selected:
            _draw_icon(surface, "check", (rect.x + 20, rect.y + 15), AMBER)
            text_x = rect.x + 34
        _text(surface, name, (text_x, rect.y + 6), fonts["section"], TEXT)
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
            pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=RADIUS_BADGE)
            grad_surf.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
            _theme_swatch_cache[name] = grad_surf
        surface.blit(grad_surf, bar_rect.topleft)
        pygame.draw.rect(surface, EDGE_LIGHT if selected else EDGE, bar_rect, width=1, border_radius=RADIUS_BADGE)
    draw_scrollbar(surface, pygame.Rect(panel.right - 20, panel.y + 138, 4, 6 * 54 - 6), state.theme_scroll, 6, len(names))

    # User-level sliding graph window setting (stored in user-settings.json, not run presets)
    gw_rect = rects["graph_max_generations"]
    pygame.draw.line(surface, EDGE, (panel.x + 24, gw_rect.y - 12), (panel.right - 24, gw_rect.y - 12), 1)
    _text(surface, "Graph max generations", (panel.x + 24, gw_rect.y), fonts["body"], TEXT)
    _text(surface, "Sliding window for fitness, fuel, and family charts (0 = show all)", (panel.x + 24, gw_rect.y + 20), fonts["small"], MUTED)
    editing = state.editing_field == "graph_max_generations"
    gw_value = state.field_text if editing else (str(state.graph_max_generations) if state.graph_max_generations > 0 else "0 (all)")
    draw_input(
        surface,
        gw_rect,
        gw_value,
        fonts["number"],
        editing=editing,
        hover=gw_rect.collidepoint(mouse),
        focus=focus == ("training", "graph_max_generations"),
    )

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
    ghost: bool = False,
    tooltip: str | None = None,
) -> None:
    focused = focus == ("training", key)
    hovering = enabled and rect.collidepoint(mouse)
    draw_button(
        surface,
        rect,
        label,
        fonts["small"],
        icon=icon,
        primary=primary,
        danger=danger,
        active=active,
        ghost=ghost,
        hover=hovering,
        enabled=enabled,
        focus=focused,
        radius=RADIUS_CONTROL,
        draw_icon_fn=_draw_icon,
    )
    if enabled and (hovering or focused):
        tip = tooltip
        if tip is None and icon and not label:
            tips = {
                "start": "Start run",
                "stop": "Stop run",
                "replay": "Replay best",
                "fuel_settings": "Run settings",
                "seed_random": "Randomize seed",
                "seed_save": "Save current seed",
            }
            tip = tips.get(key)
        if tip:
            _draw_tooltip(surface, tip, rect, fonts)


_population_trail_cache = {}
_population_map_bg_cache = {}
_corridor_overlay_cache = {}
_zones_overlay_cache = {}
_deaths_overlay_cache = {}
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
    """Bound RAM over long runs in O(1) amortized time per generation."""
    pop_results = state.population_results
    if not pop_results:
        return
    keep_trace_min = latest_generation - _FULL_TRACE_WINDOW
    keep_path_min = latest_generation - _FULL_PATH_WINDOW
    view_gen = state.view_generation
    best = state.best_episode
    compacted_gens = state._compacted_generations
    trace_stripped = state._trace_stripped_generations
    for gen in list(pop_results.keys()):
        if gen in compacted_gens:
            continue
        if gen >= keep_trace_min or abs(gen - view_gen) <= 4:
            continue
        entries = pop_results[gen]
        if not entries:
            compacted_gens.add(gen)
            continue
        if gen < keep_path_min:
            compacted = []
            changed = False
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
                    changed = True
                elif r.action_trace:
                    compacted.append(replace(r, action_trace=()))
                    changed = True
                else:
                    compacted.append(r)
            if changed:
                pop_results[gen] = compacted
            compacted_gens.add(gen)
            trace_stripped.add(gen)
        elif gen not in trace_stripped:
            if any(r.action_trace for r in entries):
                pop_results[gen] = [r if r is best or not r.action_trace else replace(r, action_trace=()) for r in entries]
            trace_stripped.add(gen)


def _summary_for_generation(state: TrainingViewState, generation: int):
    summaries = state.summaries
    if not summaries:
        return None
    if 1 <= generation <= len(summaries) and summaries[generation - 1].generation == generation:
        return summaries[generation - 1]
    return next((item for item in summaries if item.generation == generation), None)


def _get_corridor_overlay(definition: MapDefinition, rect_size: tuple[int, int], lox: int, loy: int, scale: float) -> pygame.Surface:
    key = (id(definition), rect_size)
    cached = _corridor_overlay_cache.get(key)
    if cached is not None and cached[0] == definition:
        return cached[1]
    if len(_corridor_overlay_cache) > 4:
        _corridor_overlay_cache.clear()
    surf = pygame.Surface(rect_size, pygame.SRCALPHA)
    dist, cols, rows, cell_size, start_dist = geodesic_field(definition)
    if cols > 0 and rows > 0 and start_dist > 1e-6:
        grid = pygame.Surface((cols, rows), pygame.SRCALPHA)
        norm = max(start_dist, 1.0)
        for r in range(rows):
            base = r * cols
            for c in range(cols):
                d = dist[base + c]
                if d >= 1e8:
                    continue
                p = max(0.0, min(1.0, 1.0 - d / norm))
                if p < 0.5:
                    t = p * 2.0
                    red = round(42 + (46 - 42) * t)
                    grn = round(84 + (168 - 84) * t)
                    blu = round(148 + (152 - 148) * t)
                    alp = round(50 + 18 * t)
                else:
                    t = (p - 0.5) * 2.0
                    red = round(46 + (120 - 46) * t)
                    grn = round(168 + (226 - 168) * t)
                    blu = round(152 + (116 - 152) * t)
                    alp = round(68 + 24 * t)
                grid.set_at((c, r), (red, grn, blu, alp))
        bounds = definition.course.bounds
        dest = pygame.Rect(
            round(lox + bounds.left * scale),
            round(loy + bounds.top * scale),
            max(1, round(bounds.width * scale)),
            max(1, round(bounds.height * scale)),
        )
        scaled = pygame.transform.smoothscale(grid, dest.size)
        surf.blit(scaled, dest.topleft)
    _corridor_overlay_cache[key] = (definition, surf)
    return surf


def _get_zones_overlay(definition: MapDefinition, fuel_config: FuelConfig, rect_size: tuple[int, int], lox: int, loy: int, scale: float) -> pygame.Surface:
    key = (id(definition), rect_size, fuel_config.charge_range, fuel_config.recharge_at_walls, fuel_config.recharge_multiplier)
    cached = _zones_overlay_cache.get(key)
    if cached is not None and cached[0] == definition:
        return cached[1]
    if len(_zones_overlay_cache) > 4:
        _zones_overlay_cache.clear()
    surf = pygame.Surface(rect_size, pygame.SRCALPHA)
    bounds = definition.course.bounds
    if fuel_config.recharge_multiplier > 0.0 and fuel_config.charge_range > 0.0:
        step_px = 10.0
        cols = max(1, int(ceil(bounds.width / step_px)))
        rows = max(1, int(ceil(bounds.height / step_px)))
        grid = pygame.Surface((cols, rows), pygame.SRCALPHA)
        obstacles = definition.course.obstacles
        charge_range = fuel_config.charge_range
        at_walls = fuel_config.recharge_at_walls
        for r in range(rows):
            py = bounds.top + (r + 0.5) * step_px
            for c in range(cols):
                px = bounds.left + (c + 0.5) * step_px
                gap = min((shape_clearance((px, py), obs) - AGENT_RADIUS for _, obs in obstacles), default=float("inf"))
                if at_walls:
                    wall_gap = min(px - bounds.left, bounds.right - px, py - bounds.top, bounds.bottom - py) - AGENT_RADIUS
                    gap = min(gap, wall_gap)
                if 0.0 < gap < charge_range:
                    intensity = 1.0 - gap / charge_range
                    alpha = max(12, min(78, round(16 + 62 * intensity)))
                    grid.set_at((c, r), (64, 198, 146, alpha))
        dest = pygame.Rect(
            round(lox + bounds.left * scale),
            round(loy + bounds.top * scale),
            max(1, round(bounds.width * scale)),
            max(1, round(bounds.height * scale)),
        )
        surf.blit(pygame.transform.smoothscale(grid, dest.size), dest.topleft)
    for node in definition.food_nodes:
        cx = round(lox + node.x * scale)
        cy = round(loy + node.y * scale)
        pickup_r = max(5, round((node.radius + AGENT_RADIUS) * scale))
        pygame.draw.circle(surf, (*FOOD_COLOR, 48), (cx, cy), pickup_r)
        pygame.draw.circle(surf, (*FOOD_COLOR, 145), (cx, cy), pickup_r, 1)
    _zones_overlay_cache[key] = (definition, surf)
    return surf


def _get_deaths_overlay(definition: MapDefinition, population: list[EpisodeResult], rect_size: tuple[int, int], lox: int, loy: int, scale: float) -> pygame.Surface:
    gen_id = population[0].generation if population else 0
    key = (id(definition), rect_size, gen_id, len(population))
    cached = _deaths_overlay_cache.get(key)
    if cached is not None:
        return cached
    if len(_deaths_overlay_cache) > 4:
        _deaths_overlay_cache.clear()
    surf = pygame.Surface(rect_size, pygame.SRCALPHA)
    outer_r = max(7, round(18 * scale))
    inner_r = max(4, round(8 * scale))
    for specimen in population:
        if not specimen.path or specimen.outcome not in (Outcome.COLLISION, Outcome.OUT_OF_FUEL):
            continue
        px, py = specimen.path[-1]
        cx, cy = round(lox + px * scale), round(loy + py * scale)
        base_col = CORAL if specimen.outcome is Outcome.COLLISION else AMBER
        dot = pygame.Surface((outer_r * 2 + 2, outer_r * 2 + 2), pygame.SRCALPHA)
        pygame.draw.circle(dot, (*base_col, 34), (outer_r + 1, outer_r + 1), outer_r)
        pygame.draw.circle(dot, (*base_col, 68), (outer_r + 1, outer_r + 1), inner_r)
        surf.blit(dot, (cx - outer_r - 1, cy - outer_r - 1))
    _deaths_overlay_cache[key] = surf
    return surf


def _food_active_mask_for_specimen(specimen: EpisodeResult, last_index: int) -> tuple[bool, ...]:
    nodes = specimen.map_definition.food_nodes
    if not nodes:
        return ()
    cooldowns = [0] * len(nodes)
    path = specimen.path
    steps = specimen.path_steps
    prev_step = steps[0] if steps else 0
    limit = min(last_index, len(path) - 1)
    for i in range(limit + 1):
        cur_step = steps[i] if i < len(steps) else prev_step
        dt = max(0, cur_step - prev_step)
        prev_step = cur_step
        if dt > 0:
            for idx, cd in enumerate(cooldowns):
                if cd > 0:
                    cooldowns[idx] = max(0, cd - dt)
        px, py = path[i]
        for idx, node in enumerate(nodes):
            if cooldowns[idx] == 0 and hypot(px - node.x, py - node.y) <= AGENT_RADIUS + node.radius:
                cooldowns[idx] = node.respawn_steps if node.respawn_steps > 0 else -1
    return tuple(cd == 0 for cd in cooldowns)


def _draw_population_trails(surface, rect, population, selected, step, ox, oy, scale, matching_candidates: set[int] | None = None):
    """Extend the viewed trails on a rect-sized surface without reallocating as specimens stream in."""
    cache = _population_trail_cache
    generation_id = population[0].generation if population else None
    filter_key = frozenset(matching_candidates) if matching_candidates is not None else None
    key = (rect.size, generation_id, selected.candidate if selected else None, active_family_palette(), filter_key)
    sources = {specimen.candidate: specimen for specimen in population}
    replaced = any(sources.get(candidate) is not specimen
                   for candidate, specimen in cache.get("sources", {}).items())
    if cache.get("key") != key or step < cache.get("step", 0) or replaced:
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
        focused = selected is not None and selected.candidate == specimen.candidate
        if matching_candidates is not None and not focused and specimen.candidate not in matching_candidates:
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
            color = family_color(specimen.family_name)
            if selected is not None and not focused:
                color = tuple(round(COURSE[i] + (color[i] - COURSE[i]) * .12) for i in range(3))
            pygame.draw.lines(layer, color, False, points[previous:last + 1], 3 if focused else 1)
        indices_map[identity] = last
    cache["step"] = step
    # Retain the source objects as well as their ids: compaction/editing can
    # replace a generation's results while this generation remains selected.
    cache["sources"] = sources
    surface.blit(layer, rect.topleft)
    # Only completed sample segments live in the persistent layer. Draw the
    # fractional head fresh so rewinding never leaves temporary trail marks.
    for specimen in population:
        if not specimen.path:
            continue
        focused = selected is not None and selected.candidate == specimen.candidate
        if matching_candidates is not None and not focused and specimen.candidate not in matching_candidates:
            continue
        last = _population_path_index(specimen, step)
        position, _, _ = _population_replay_state(specimen, step, index=last)
        start = specimen.path[last]
        color = family_color(specimen.family_name)
        if selected is not None and not focused:
            color = tuple(round(COURSE[i] + (color[i] - COURSE[i]) * .12) for i in range(3))
        pygame.draw.line(surface, color,
                         (round(ox + start[0] * scale), round(oy + start[1] * scale)),
                         (round(ox + position[0] * scale), round(oy + position[1] * scale)),
                         3 if focused else 1)


def _population_draw_order(population, selected_candidate=None, matching_candidates=None):
    """Keep overlap order independent of streamed results and roster ordering."""
    return sorted(population, key=lambda specimen: (
        specimen.candidate == selected_candidate,
        matching_candidates is None or specimen.candidate in matching_candidates,
        specimen.candidate,
    ))


def _population_matching_candidates(state, results):
    summary = _summary_for_generation(state, state.view_generation)
    if state.trail_filter == "parents":
        return set(summary.survivor_candidates) if summary else set()
    if state.trail_filter == "successes":
        return {item.candidate for item in results if item.outcome is Outcome.SUCCESS}
    if state.trail_filter == "family" and results:
        anchor = next((item for item in results if item.candidate == state.selected_candidate), results[0])
        return {item.candidate for item in results if item.family_name == anchor.family_name}
    return None


def _draw_population_map(
    surface: pygame.Surface,
    rect: pygame.Rect,
    result: EpisodeResult | None,
    population: list[EpisodeResult],
    playback_position: float,
    fonts: dict[str, _SmoothFont] | None = None,
    *,
    matching_candidates: set[int] | None = None,
    overlay_zones: bool = False,
    overlay_deaths: bool = False,
    overlay_corridor: bool = False,
    fuel_config: FuelConfig | None = None,
) -> None:
    population = _population_draw_order(population, result.candidate if result is not None else None,
                                        matching_candidates)
    scale = min((rect.width - 20) / ARENA_WIDTH, (rect.height - 20) / ARENA_HEIGHT)
    width, height = round(ARENA_WIDTH * scale), round(ARENA_HEIGHT * scale)
    lox, loy = (rect.width - width) // 2, (rect.height - height) // 2
    ox, oy = rect.x + lox, rect.y + loy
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
        pygame.draw.rect(bg_surf, COURSE, local_rect, border_radius=RADIUS_CONTROL)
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

    if overlay_corridor:
        surface.blit(_get_corridor_overlay(definition, rect.size, lox, loy, scale), rect.topleft)
    if overlay_zones:
        active_fc = (population[0].fuel_config if population else (fuel_config or FuelConfig()))
        surface.blit(_get_zones_overlay(definition, active_fc, rect.size, lox, loy, scale), rect.topleft)
    if overlay_deaths and population:
        surface.blit(_get_deaths_overlay(definition, population, rect.size, lox, loy, scale), rect.topleft)

    if not population:
        _draw_food_nodes(surface, definition.food_nodes, point, scale)
        empty_font = fonts["small"] if fonts else _font(12.5)
        _center_text(surface, "Evaluated specimens appear here", rect, empty_font, MUTED)
        return

    focused_specimen = next((s for s in population if result is not None and s.candidate == result.candidate), None)
    food_mask = (
        _food_active_mask_for_specimen(focused_specimen, _population_path_index(focused_specimen, playback_position))
        if focused_specimen is not None
        else None
    )
    _draw_food_nodes(surface, definition.food_nodes, point, scale, food_mask)

    _draw_population_trails(surface, rect, population, result, playback_position, ox, oy, scale, matching_candidates)
    radius = max(3, round(AGENT_RADIUS * scale))
    selected_candidate = result.candidate if result is not None else None
    for specimen in population:
        if not specimen.path:
            continue
        if selected_candidate is not None and specimen.candidate == selected_candidate:
            continue
        filtered_out = matching_candidates is not None and specimen.candidate not in matching_candidates
        dimmed = selected_candidate is not None or filtered_out
        color = family_color(specimen.family_name)
        if dimmed:
            color = tuple(round(COURSE[i] + (color[i] - COURSE[i]) * 0.14) for i in range(3))
        position, _, _ = _population_replay_state(specimen, playback_position)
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
        position, heading, fuel = _population_replay_state(specimen, playback_position, index=last_index)
        dead = playback_position >= specimen.steps and specimen.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL)
        ray_key = (id(specimen), min(max(playback_position, 0.), float(specimen.steps)))
        ray_entry = _focused_rays_cache.get(ray_key)
        rays = ray_entry[1] if ray_entry is not None and ray_entry[0] is specimen else None
        if rays is None:
            if len(_focused_rays_cache) > 8:
                _focused_rays_cache.clear()
            goal_pt = specimen.map_definition.waypoints[-1] if specimen.goal_platform_enabled else None
            active_foods = tuple(
                Circle(node.x, node.y, node.radius)
                for idx, node in enumerate(specimen.map_definition.food_nodes)
                if food_mask is None or idx >= len(food_mask) or food_mask[idx]
            )
            computed_rays = []
            eff_lengths = specimen.genome.effective_ray_lengths(specimen.sensor_config.ray_length)
            for r_idx, ray_angle in enumerate(specimen.genome.ray_angles):
                ray_len = eff_lengths[r_idx]
                world_angle = heading + ray_angle
                ray = sensed_ray(specimen.map_definition.course, position, world_angle, ray_len, goal_pt)
                if active_foods:
                    direction = (cos(world_angle), sin(world_angle))
                    best_d = ray.distance if ray.distance is not None else ray_len
                    food_d = None
                    for fc in active_foods:
                        if hypot(position[0] - fc.cx, position[1] - fc.cy) <= fc.radius:
                            fd = 0.0
                        else:
                            fd = _ray_shape_distance(position, direction, fc)
                        if fd is not None and fd < best_d and (food_d is None or fd < food_d):
                            food_d = fd
                    if food_d is not None:
                        ray = RayResult(
                            (position[0] + direction[0] * food_d, position[1] + direction[1] * food_d),
                            food_d,
                            FOOD_LABEL,
                        )
                computed_rays.append(ray)
            rays = tuple(computed_rays)
            _focused_rays_cache[ray_key] = (specimen, rays)
        center = point(position)
        sensitivities = specimen.genome.ray_sensitivities()
        for r_idx, ray in enumerate(rays):
            end_pt = point(ray.end)
            s = sensitivities[r_idx] if r_idx < len(sensitivities) else 0.5
            beam_col = sensitivity_ray_color(s, hit=ray.hit)
            width = 2 if s >= 0.55 else 1
            if width >= 2:
                pygame.draw.line(surface, beam_col, center, end_pt, width)
            else:
                _aa_line(surface, beam_col, center, end_pt)
            if ray.hit:
                if ray.hit_label == FOOD_LABEL:
                    dot_col = FOOD_COLOR
                elif ray.hit_label == GOAL_LABEL:
                    dot_col = AMBER
                else:
                    dot_col = CORAL
                pygame.draw.circle(surface, BG, end_pt, 4)
                pygame.draw.circle(surface, dot_col, end_pt, 3)
        pygame.draw.circle(surface, BG, center, radius + 2)
        pygame.draw.circle(surface, color, center, radius)
        if dead:
            pygame.draw.circle(surface, CORAL, center, radius + 2, 2)
            pygame.draw.line(surface, BG, (center[0]-3, center[1]-3), (center[0]+3, center[1]+3), 2)
            pygame.draw.line(surface, BG, (center[0]-3, center[1]+3), (center[0]+3, center[1]-3), 2)
        tag_font = fonts["number_sm"] if fonts else _font(12, mono=True)
        _text(surface, f"#{specimen.candidate} Fuel {fuel:.1f}/{specimen.fuel_config.capacity:g}", (center[0] + 10, center[1] - 20), tag_font, TEXT)


def _population_path_index(result: EpisodeResult, step: float) -> int:
    return max(0, min(len(result.path) - 1, bisect_right(result.path_steps, step) - 1))


def _population_replay_state(result: EpisodeResult, step: float, *, index: int | None = None) -> tuple[Vec2, float, float]:
    """Interpolate by saved timestamps, including sparsely archived paths."""
    if not result.path:
        return result.map_definition.start, 0., result.fuel_config.start_amount
    index = _population_path_index(result, step) if index is None else index
    position = result.path[index]
    heading = result.path_headings[index]
    fuel = result.path_fuel[index]
    if index + 1 < len(result.path):
        a, b = result.path_steps[index:index + 2]
        fraction = max(0., min(1., (step - a) / (b - a))) if b > a else 0.
        nxt = result.path[index + 1]
        position = (position[0] + (nxt[0] - position[0]) * fraction,
                    position[1] + (nxt[1] - position[1]) * fraction)
        turn = (result.path_headings[index + 1] - heading + pi) % (2 * pi) - pi
        heading += turn * fraction
        fuel += (result.path_fuel[index + 1] - fuel) * fraction
    return position, heading, fuel


def _chart_maximum(values):
    peak = max((float(value) for value in values if isfinite(value) and value > 0), default=0.0)
    if peak == 0:
        return 1.0
    # Readable ticks with a little space above the highest observed value.
    padded = peak * 1.1
    scale = 10.0 ** floor(log10(padded))
    return ceil(padded / scale * 2.0) / 2.0 * scale


def _format_axis_value(value: float) -> str:
    """Format a chart axis tick value in plain decimal notation (never scientific)."""
    if not isfinite(value) or abs(value) < 1e-9:
        return "0"
    mag = abs(value)
    if mag >= 100.0:
        return f"{round(value)}"
    if mag >= 10.0:
        formatted = f"{value:.1f}"
    elif mag >= 0.01:
        formatted = f"{value:.2f}"
    else:
        formatted = f"{value:.4f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return "0" if formatted in ("", "-0") else formatted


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
        _text(surface, _format_axis_value(maximum * fraction), (rect.x + 8, y - 7), fonts["number_sm"], MUTED)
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


def _population_map_rect(layout: Layout) -> pygame.Rect:
    map_panel = _population_view_rects(layout)["map"]
    return pygame.Rect(map_panel.x + 16, map_panel.y + 144, map_panel.width - 32, map_panel.height - 158)


def _population_map_specimen_at(layout: Layout, position: tuple[int, int], state: TrainingViewState) -> int | None:
    map_rect = _population_map_rect(layout)
    if not map_rect.collidepoint(position):
        return None
    results = _view_results(state)
    if not results:
        return None
    scale = min((map_rect.width - 20) / ARENA_WIDTH, (map_rect.height - 20) / ARENA_HEIGHT)
    width, height = round(ARENA_WIDTH * scale), round(ARENA_HEIGHT * scale)
    ox = map_rect.x + (map_rect.width - width) // 2
    oy = map_rect.y + (map_rect.height - height) // 2
    hit_radius = max(10, round(AGENT_RADIUS * scale) + 6)
    best_cand: int | None = None
    best_dist = float(hit_radius)
    body_hit: int | None = None
    body_radius = max(3, round(AGENT_RADIUS * scale)) + 2
    selected_candidate = None if state.all_specimens else state.selected_candidate
    matching = _population_matching_candidates(state, results)
    for specimen in _population_draw_order(results, selected_candidate, matching):
        if not specimen.path:
            continue
        pos, _, _ = _population_replay_state(specimen, state.playback_position)
        cx = round(ox + pos[0] * scale)
        cy = round(oy + pos[1] * scale)
        dist = hypot(position[0] - cx, position[1] - cy)
        if dist <= body_radius:
            body_hit = specimen.candidate
        if dist <= best_dist:
            best_dist = dist
            best_cand = specimen.candidate
    return body_hit if body_hit is not None else best_cand


def _handle_population_map_click(layout: Layout, position: tuple[int, int], state: TrainingViewState) -> bool:
    if not state.population_view:
        return False
    hit_candidate = _population_map_specimen_at(layout, position, state)
    if hit_candidate is not None:
        state.focused_candidate_id = hit_candidate
        return True
    if state.focused_candidate_id is not None:
        state.focused_candidate_id = None
        return True
    return False


def _population_candidate_at(layout: Layout, position: tuple[int, int], state: TrainingViewState) -> int | None:
    rects = _population_view_rects(layout)
    roster = _view_results(state)
    area = rects["roster_list"]
    if not area.collidepoint(position):
        return None
    col_width = (area.width - 10) // 2
    row_height = 76
    row_gap = 6
    col = min(1, max(0, (position[0] - (area.x + 4)) // (col_width + 4)))
    row = state.population_scroll + (position[1] - (area.y + 4)) // (row_height + row_gap)
    result_index = row * 2 + col
    if 0 <= result_index < len(roster):
        cell_y = area.y + 4 + (row - state.population_scroll) * (row_height + row_gap)
        cell_x = area.x + 4 + col * (col_width + 4)
        if pygame.Rect(cell_x, cell_y, col_width - 2, row_height).collidepoint(position):
            return roster[result_index].candidate
    return None


def _population_more_rects(layout, state):
    area = _population_view_rects(layout)["roster_list"]
    results = _view_results(state)
    col_width = (area.width - 10) // 2
    pitch = 82
    visible_rows = max(1, (area.height + 6) // pitch)
    return {
        item.candidate: pygame.Rect(
            area.x + 4 + (index % 2) * (col_width + 4) + col_width - 28,
            area.y + 4 + (index // 2 - state.population_scroll) * pitch + 5,
            22,
            22,
        )
        for index, item in enumerate(results)
        if state.population_scroll <= index // 2 < state.population_scroll + visible_rows
    }


def _population_cryo_rects(layout, state):
    area = _population_view_rects(layout)["roster_list"]
    results = _view_results(state)
    col_width = (area.width - 10) // 2
    pitch = 82
    visible_rows = max(1, (area.height + 6) // pitch)
    return {
        item.candidate: pygame.Rect(
            area.x + 4 + (index % 2) * (col_width + 4) + col_width - 52,
            area.y + 4 + (index // 2 - state.population_scroll) * pitch + 5,
            22,
            22,
        )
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
        on_cryofreeze=lambda r: _cryofreeze_result(state, r),
        on_cryofreeze_group=lambda rs, grp: _cryofreeze_group(state, rs, grp),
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
    _panel(surface, map_panel, fill=SURFACE, radius=RADIUS_CARD)
    _panel(surface, roster_panel, fill=SURFACE, radius=RADIUS_CARD)
    earliest_generation, generation_count = _generation_bounds(state)
    state.view_generation = max(earliest_generation, min(generation_count, state.view_generation))
    results = _view_results(state)
    state.selected_candidate = max(1, min(max(1, len(results)), state.selected_candidate))
    selected = None if state.all_specimens else next((item for item in results if item.candidate == state.selected_candidate), None)

    kb = state.keybindings
    _text(surface, "Population path", (map_panel.x + 16, map_panel.y + 16), fonts["section"])
    _draw_control_button(surface, rects["generation_earliest"], "", fonts, mouse, focus, "generation_earliest", enabled=state.view_generation > earliest_generation, icon="earliest", tooltip=f"Skip to earliest generation ({kb.label_for('pop_gen_earliest')})")
    _draw_control_button(surface, rects["generation_previous"], "", fonts, mouse, focus, "generation_previous", enabled=state.view_generation > earliest_generation, icon="chevron_left", tooltip=f"Previous generation ({kb.label_for('pop_gen_prev')})")
    gen_label_rect = rects["generation_label"]
    generation_label = f"Gen {state.view_generation} / {state.generation_limit}"
    displayed_label = _fitted_text(generation_label, fonts["number_sm"], gen_label_rect.width - 8)
    _center_text(surface, displayed_label, gen_label_rect, fonts["number_sm"], TEXT)
    if displayed_label != generation_label and gen_label_rect.collidepoint(mouse):
        _draw_tooltip(surface, _fitted_text(generation_label, fonts["small"], surface.get_width() - 40), gen_label_rect, fonts)
    _draw_control_button(surface, rects["generation_next"], "", fonts, mouse, focus, "generation_next", enabled=state.view_generation < generation_count, icon="chevron_right", tooltip=f"Next generation ({kb.label_for('pop_gen_next')})")
    _draw_control_button(surface, rects["generation_latest"], "", fonts, mouse, focus, "generation_latest", enabled=state.view_generation < generation_count, icon="latest", tooltip=f"Skip to latest generation ({kb.label_for('pop_gen_latest')})")
    k_follow = kb.label_for("pop_follow")
    _draw_control_button(
        surface,
        rects["follow_generations"],
        "",
        fonts,
        mouse,
        focus,
        "follow_generations",
        enabled=bool(results) or _training_active(state),
        active=state.follow_generations,
        icon="follow",
        tooltip=f"Auto-advance generations: On ({k_follow})" if state.follow_generations else f"Auto-advance generations: Off ({k_follow})",
    )
    if selected:
        position, _, fuel = _population_replay_state(selected, state.playback_position)
        status = "Dead" if state.playback_position >= selected.steps and selected.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL) else "Alive"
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
        if status_width >= 48:
            codename_img = fonts["small"].render(_fitted_text(selected.codename, fonts["small"], min(240, status_width)), True, CORAL if status == "Dead" else SECONDARY)
            surface.blit(codename_img, (map_panel.right - 16 - codename_img.get_width(), map_panel.y + 18))
    else:
        evaluated = sum(item.outcome is not Outcome.RUNNING for item in results)
        summary_tag = f"All specimens · {evaluated}/{len(results)} evaluated"
        status_width = max(0, map_panel.right - 16 - (rects["follow_generations"].right + 12))
        if status_width >= 48:
            tag_img = fonts["small"].render(_fitted_text(summary_tag, fonts["small"], status_width), True, MUTED)
            surface.blit(tag_img, (map_panel.right - 16 - tag_img.get_width(), map_panel.y + 18))

    k_play = kb.label_for("pop_play_pause")
    _draw_control_button(surface, rects["agent_previous"], "", fonts, mouse, focus, "agent_previous", enabled=state.selected_candidate > 1, icon="step_back", tooltip=f"Previous specimen ({kb.label_for('pop_agent_prev')})")
    _draw_control_button(surface, rects["playback"], "", fonts, mouse, focus, "playback", enabled=bool(results), active=state.playback_playing, icon="pause" if state.playback_playing else "play", tooltip=f"Pause playback ({k_play})" if state.playback_playing else f"Play playback ({k_play})")
    _draw_control_button(surface, rects["playback_restart"], "", fonts, mouse, focus, "playback_restart", enabled=bool(results), icon="restart", tooltip=f"Restart generation playback ({kb.label_for('pop_restart')})")
    _draw_control_button(surface, rects["agent_next"], "", fonts, mouse, focus, "agent_next", enabled=state.selected_candidate < len(results), icon="step_forward", tooltip=f"Next specimen ({kb.label_for('pop_agent_next')})")
    _draw_control_button(surface, rects["slower"], "", fonts, mouse, focus, "slower", enabled=state.playback_rate > 0.125, icon="slower", tooltip=f"Slower playback ({kb.label_for('pop_slower')})")
    speed_rect = pygame.Rect(rects["slower"].right + 2, rects["slower"].y, rects["faster"].x - rects["slower"].right - 4, rects["slower"].height)
    _center_text(surface, f"{state.playback_rate:.3g}×", speed_rect, fonts["number_sm"], SECONDARY)
    _draw_control_button(surface, rects["faster"], "", fonts, mouse, focus, "faster", enabled=state.playback_rate < PLAYBACK_SPEEDS[-1], icon="faster", tooltip=f"Faster playback ({kb.label_for('pop_faster')})")
    _draw_control_button(surface, rects["all_specimens"], "All" if state.all_specimens else "All agents", fonts, mouse, focus, "all_specimens", active=state.all_specimens, icon="grid", tooltip=f"Show all specimens ({kb.label_for('pop_all_specimens')})")

    # Compact Trail Filter & Diagnostic Overlays pill strip
    strip_y = map_panel.y + 82
    _text(surface, "Trails", (map_panel.x + 16, strip_y + 4), fonts["micro"], MUTED)
    filter_action = {"all": "pop_filter_all", "parents": "pop_filter_parents", "successes": "pop_filter_successes", "family": "pop_filter_family"}
    for mode_key, label in TRAIL_FILTERS:
        pill_key = f"filter_{mode_key}"
        pill_rect = rects[pill_key]
        _draw_control_button(
            surface,
            pill_rect,
            label,
            fonts,
            mouse,
            focus,
            pill_key,
            active=state.trail_filter == mode_key,
            ghost=state.trail_filter != mode_key,
            tooltip=f"Trail filter: {label} ({kb.label_for(filter_action[mode_key])})",
        )
    overlay_defs = (
        ("overlay_zones", "Zones", state.overlay_zones, f"Show obstacle/wall charging zones & food pickup radii ({kb.label_for('pop_overlay_zones')})"),
        ("overlay_deaths", "Deaths", state.overlay_deaths, f"Show collision (coral) & fuel-out (amber) death heatmap ({kb.label_for('pop_overlay_deaths')})"),
        ("overlay_corridor", "Corridor", state.overlay_corridor, f"Show geodesic corridor-shaping distance gradient ({kb.label_for('pop_overlay_corridor')})"),
    )
    ov_label_x = rects["overlay_zones"].x - 58
    if ov_label_x > rects["filter_family"].right + 8:
        _text(surface, "Overlays", (ov_label_x, strip_y + 4), fonts["micro"], MUTED)
    for ov_key, ov_label, ov_active, ov_tip in overlay_defs:
        _draw_control_button(
            surface,
            rects[ov_key],
            ov_label,
            fonts,
            mouse,
            focus,
            ov_key,
            active=ov_active,
            ghost=not ov_active,
            tooltip=ov_tip,
        )

    fuel_strip = pygame.Rect(map_panel.x + 16, map_panel.y + 112, map_panel.width - 32, 26)
    pygame.draw.rect(surface, BG, fuel_strip, border_radius=RADIUS_CONTROL)
    pygame.draw.rect(surface, EDGE, fuel_strip, 1, border_radius=RADIUS_CONTROL)
    if selected:
        percent = fuel / config.capacity * 100.0
        left_text = f"Fuel {fuel:.1f}/{config.capacity:g} ({percent:.0f}%) · {len(selected.genome.ray_angles)} rays"
        right_text = f"+{charge_rate:.1f}/s" if charge_rate and status != "Dead" else "No recharge"
        left_w = fonts["number_sm"].size(left_text)[0]
        right_w = fonts["small"].size(right_text)[0]
        _text(surface, left_text, (fuel_strip.x + 10, fuel_strip.centery - fonts["number_sm"].get_height() // 2), fonts["number_sm"], TEXT)
        _text(
            surface,
            right_text,
            (fuel_strip.right - 10 - right_w, fuel_strip.centery - fonts["small"].get_height() // 2),
            fonts["small"],
            GREEN if charge_rate and status != "Dead" else MUTED,
        )
        gauge_x = fuel_strip.x + 10 + left_w + 14
        gauge_w = (fuel_strip.right - 10 - right_w - 14) - gauge_x
        if gauge_w >= 28:
            gauge = pygame.Rect(gauge_x, fuel_strip.centery - 3, gauge_w, 6)
            pygame.draw.rect(surface, SURFACE, gauge, border_radius=3)
            fill = round(gauge.width * max(0.0, min(1.0, percent / 100.0)))
            if fill:
                pygame.draw.rect(surface, GREEN if percent > 25 else CORAL, (gauge.x, gauge.y, fill, gauge.height), border_radius=3)
    else:
        _text(
            surface,
            _fitted_text("Click a specimen card to inspect its fuel and sensors", fonts["small"], fuel_strip.width - 20),
            (fuel_strip.x + 10, fuel_strip.centery - fonts["small"].get_height() // 2),
            fonts["small"],
            MUTED,
        )

    matching_candidates = _population_matching_candidates(state, results)

    map_rect = pygame.Rect(map_panel.x + 16, map_panel.y + 144, map_panel.width - 32, map_panel.height - 158)
    _draw_population_map(
        surface,
        map_rect,
        selected,
        results,
        state.playback_position,
        fonts,
        matching_candidates=matching_candidates,
        overlay_zones=state.overlay_zones,
        overlay_deaths=state.overlay_deaths,
        overlay_corridor=state.overlay_corridor,
        fuel_config=state.fuel_config,
    )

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
    _text(surface, f"Population · {state.population_size}", (roster_panel.x + 16, roster_panel.y + 14), fonts["section"])
    summary = _summary_for_generation(state, state.view_generation)
    survivors = set(summary.survivor_candidates) if summary else set()
    protected_set = set(getattr(summary, "protected_candidates", ())) if summary else set()
    show_selection_badges = bool(summary and playback_pos >= max_steps)
    _text(surface, f"Alive {living_count} · Dead {dead_count} · Parents {len(survivors)}", (roster_panel.x + 16, roster_panel.y + 42), fonts["small"], SECONDARY)

    tree_rect = rects["family_tree"]
    _draw_control_button(surface, tree_rect, "Tree", fonts, mouse, focus, "family_tree", enabled=bool(state.population_results), icon="tree", tooltip=f"Family tree ({kb.label_for('pop_family_tree')})")
    review_rect = rects["review_generation"]
    _draw_control_button(surface, review_rect, "Review gen", fonts, mouse, focus, "review_generation", tooltip=f"Review generation ({kb.label_for('pop_review_gen')})")
    bar = rects["family_bar"]
    family_range = f"{state.family_scroll + 1}-{min(len(family_counts), state.family_scroll + bar.width)}/{len(family_counts)}" if len(family_counts) > bar.width else f"{len(family_counts)} families"
    family_title = f"G{state.view_generation} · {family_range}"
    title_width = max(0, tree_rect.x - bar.x - 8)
    _text(surface, _fitted_text(family_title, fonts["small"], title_width), (bar.x, bar.y - 24), fonts["small"], MUTED)
    if family_counts:
        from .family_bar import draw_family_bar
        max_scroll = max(0, len(family_counts) - bar.width)
        state.family_scroll = max(0, min(max_scroll, state.family_scroll))
        draw_family_bar(surface, bar, family_counts, scroll=state.family_scroll, mouse=mouse)

    area = rects["roster_list"]
    pygame.draw.rect(surface, BG, area, border_radius=RADIUS_CARD)
    pygame.draw.rect(surface, EDGE, area, 1, border_radius=RADIUS_CARD)
    col_width = (area.width - 10) // 2
    row_height, row_gap = 76, 6
    pitch = row_height + row_gap
    total_rows = (len(results) + 1) // 2
    visible_rows = max(1, (area.height + row_gap) // pitch)
    state.population_scroll = max(0, min(state.population_scroll, max(0, total_rows - visible_rows)))
    clip = surface.get_clip()
    surface.set_clip(area.inflate(-4, -4))
    start_idx = state.population_scroll * 2
    end_idx = min(len(results), (state.population_scroll + visible_rows) * 2)
    hovered_more_rect: pygame.Rect | None = None
    hovered_cryo_rect: pygame.Rect | None = None
    for index in range(start_idx, end_idx):
        item = results[index]
        row, col = divmod(index, 2)
        card_x = area.x + 4 + col * (col_width + 4)
        card_y = area.y + 4 + (row - state.population_scroll) * pitch
        card = pygame.Rect(card_x, card_y, col_width - 2, row_height)
        is_selected = not state.all_specimens and item.candidate == state.selected_candidate
        is_hovered = card.collidepoint(mouse)
        identity = family_color(item.family_name)
        card_color = HOVER if is_hovered else RAISED
        border_color = AMBER if is_selected else (EDGE_LIGHT if is_hovered else EDGE)
        pygame.draw.rect(surface, card_color, card, border_radius=RADIUS_CARD)
        pygame.draw.rect(surface, border_color, card, width=1, border_radius=RADIUS_CARD)
        ended = playback_pos >= item.steps
        dead = ended and item.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL)
        outcome_color = CORAL if dead else GREEN if ended and item.outcome is Outcome.SUCCESS else SECONDARY
        # Row 1: Family dot + codename + flat ghost 'cryo' & 'more' buttons
        cryo_rect = pygame.Rect(card_x + col_width - 52, card_y + 5, 22, 22)
        cryo_hover = cryo_rect.collidepoint(mouse)
        if cryo_hover:
            hovered_cryo_rect = cryo_rect
        more_rect = pygame.Rect(card_x + col_width - 28, card_y + 5, 22, 22)
        more_hover = more_rect.collidepoint(mouse)
        if more_hover:
            hovered_more_rect = more_rect
        codename = _fitted_text(short_family_name(item.family_name), fonts["small"], card.width - 72)
        _aa_circle(surface, identity, (card.x + 12, card.y + 15), 4)
        _text(surface, codename, (card.x + 22, card.y + 8), fonts["small"], TEXT)
        draw_icon_button(
            surface,
            cryo_rect,
            "cryo",
            hover=cryo_hover,
            radius=RADIUS_BADGE,
            draw_icon_fn=_draw_icon,
        )
        draw_icon_button(
            surface,
            more_rect,
            "more",
            hover=more_hover,
            radius=RADIUS_BADGE,
            draw_icon_fn=_draw_icon,
        )
        # Row 2: Life state + compact ray count
        rays_label = f"{len(item.genome.ray_angles)}r"
        rays_w = fonts["number_sm"].size(rays_label)[0]
        life_state = f"Dead: {item.outcome.value}" if dead else item.outcome.value.title() if ended else "Alive"
        _text(surface, _fitted_text(life_state, fonts["small"], card.width - rays_w - 22), (card.x + 10, card.y + 31), fonts["small"], outcome_color)
        _text(surface, rays_label, (card.right - rays_w - 8, card.y + 32), fonts["number_sm"], MUTED)
        # Row 3: Fitness + selection status badge
        _text(surface, f"{item.fitness:.1f} fit", (card.x + 10, card.y + 52), fonts["number_sm"], SECONDARY)
        if show_selection_badges:
            retained = item.candidate in survivors
            protected = item.candidate in protected_set
            status_label = "Protected" if protected else "Parent" if retained else "Purged"
            status_color = GREEN if protected else AMBER if retained else CORAL
            _text(surface, status_label, (card.right - fonts["micro"].size(status_label)[0] - 8, card.y + 53), fonts["micro"], status_color)
    surface.set_clip(clip)
    if hovered_cryo_rect is not None:
        _draw_tooltip(surface, "Cryofreeze specimen", hovered_cryo_rect, fonts)
    elif hovered_more_rect is not None:
        _draw_tooltip(surface, "Inspect specimen", hovered_more_rect, fonts)
    draw_scrollbar(surface, pygame.Rect(area.right - 6, area.y + 4, 4, area.height - 8), state.population_scroll, visible_rows, total_rows)
    _text(surface, "Click card to focus · Cryo icon to freeze · ... to inspect", (area.x + 2, area.bottom + 7), fonts["small"], MUTED, max_width=area.width - 4)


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
    title_rect = _text(surface, "Training", (left, rect.y + 12), fonts["title"])
    _text(
        surface,
        f"fitness {FITNESS_VERSION}",
        (title_rect.right + 12, rect.y + 20),
        fonts["small"],
        MUTED,
    )
    hdr_rects = _training_rects(layout)
    if state.best_episode is not None:
        cb_r = hdr_rects["cryo_best"]
        focused_lbl = f"Cryo C{state.selected_candidate:02d}" if (state.population_view and not state.all_specimens) else "Cryo best"
        draw_button(surface, cb_r, focused_lbl, fonts["micro"], icon="cryo", hover=cb_r.collidepoint(mouse))
    if state.staged_cryo and not _training_active(state):
        cc_r = hdr_rects["clear_cryo"]
        draw_button(surface, cc_r, f"Cryo: {len(state.staged_cryo)} ×", fonts["micro"], icon="cryo", active=True, hover=cc_r.collidepoint(mouse))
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
        detail = f"Viewing gen {state.view_generation}/{state.generation_limit} · Eval {state.generations_completed}/{state.generation_limit} · Purge {state.kill_percentage:g}% · Top {state.protect_top} · Mut {state.mutation_percentage:g}%"
        if state.playback_playing and _summary_for_generation(state, state.view_generation) is None and _training_active(state):
            detail += " · Preparing"
    if state.budget_complete or getattr(state, "generation_waiting", False):
        detail = state.status_detail
    if state.seed_message and not state.seed_save_open and not state.seed_dropdown_open:
        detail += " · " + state.seed_message
    if state.staged_cryo and not _training_active(state):
        fill_tag = "+Random" if state.staged_cryo_fill_mode == "exact_plus_random" else "+Mutated"
        detail += f" · Cryo Lineup: {len(state.staged_cryo)} ({fill_tag})"
    if state.auto_stop.enabled and state.auto_stop.active_rules_count() > 0:
        detail += f" · Auto-Stop ({state.auto_stop.active_rules_count()})"
    detail_max_w = max(200, rect.right - 404 - left)
    _text(surface, _fitted_text(detail, fonts["small"], detail_max_w), (left, rect.y + 42), fonts["small"], status_color)

    # Compact flat control deck (two 32px rows)
    controls = pygame.Rect(rect.x + 16, rect.y + 64, rect.width - 32, 98)
    _panel(surface, controls, fill=RAISED, radius=RADIUS_CARD)
    control_rects = _training_rects(layout)
    active = _training_active(state)
    label_y = controls.y + 5
    _text(surface, "Seed", (control_rects["seed"].x, label_y), fonts["micro"], MUTED)
    _text(surface, "Saved seeds", (control_rects["saved_seeds"].x, label_y), fonts["micro"], MUTED)
    _text(surface, "Population", (control_rects["population"].x, label_y), fonts["micro"], MUTED)
    _text(surface, "Generations", (control_rects["generations"].x, label_y), fonts["micro"], MUTED)
    _text(surface, "Preset", (control_rects["quick_preset"].x, label_y), fonts["micro"], MUTED)

    seed_rect = control_rects["seed"]
    draw_input(
        surface,
        seed_rect,
        state.seed_text,
        fonts["number"],
        editing=state.editing_seed,
        hover=seed_rect.collidepoint(mouse) and not active,
        focus=focus == ("training", "seed"),
    )
    if active:
        # Quiet dimmed overlay for disabled input appearance
        pygame.draw.rect(surface, SURFACE, seed_rect.inflate(-2, -2), border_radius=RADIUS_CONTROL - 1)
        _text(
            surface,
            _fitted_text(state.seed_text, fonts["number"], seed_rect.width - 20),
            (seed_rect.x + 10, seed_rect.centery - fonts["number"].get_height() // 2),
            fonts["number"],
            QUIET,
        )

    _draw_control_button(surface, control_rects["seed_random"], "", fonts, mouse, focus, "seed_random", enabled=not active, icon="dice")
    _draw_control_button(surface, control_rects["seed_save"], "", fonts, mouse, focus, "seed_save", icon="save")
    dropdown_rect = control_rects["saved_seeds"]
    dropdown_label = _fitted_text(state.seed_label, fonts["small"], dropdown_rect.width - 28)
    dd_hover = dropdown_rect.collidepoint(mouse) and not active
    dd_focus = focus == ("training", "saved_seeds")
    pygame.draw.rect(surface, SURFACE if active else (HOVER if dd_hover else BG), dropdown_rect, border_radius=RADIUS_CONTROL)
    pygame.draw.rect(surface, EDGE_LIGHT if dd_hover else EDGE, dropdown_rect, width=1, border_radius=RADIUS_CONTROL)
    if dd_focus and not active:
        draw_focus_ring(surface, dropdown_rect, radius=RADIUS_CONTROL)
    _text(
        surface,
        dropdown_label,
        (dropdown_rect.x + 10, dropdown_rect.centery - fonts["small"].get_height() // 2),
        fonts["small"],
        QUIET if active else (TEXT if dd_hover else SECONDARY),
    )
    _draw_icon(surface, "chevron_down", (dropdown_rect.right - 12, dropdown_rect.centery), QUIET if active else SECONDARY)

    for field, key, value in (
        ("population", "population", state.population_size),
        ("generations", "generations", state.generation_limit),
    ):
        field_rect = control_rects[key]
        editing = state.editing_field == field
        display = state.field_text if editing else str(value)
        if active:
            pygame.draw.rect(surface, SURFACE, field_rect, border_radius=RADIUS_CONTROL)
            pygame.draw.rect(surface, EDGE, field_rect, width=1, border_radius=RADIUS_CONTROL)
            _text(
                surface,
                _fitted_text(display, fonts["number"], field_rect.width - 20),
                (field_rect.x + 10, field_rect.centery - fonts["number"].get_height() // 2),
                fonts["number"],
                QUIET,
            )
        else:
            draw_input(
                surface,
                field_rect,
                display,
                fonts["number"],
                editing=editing,
                hover=field_rect.collidepoint(mouse),
                focus=focus == ("training", field),
            )

    if active:
        _draw_control_button(surface, control_rects["stop"], "Stop", fonts, mouse, focus, "stop", danger=True, icon="stop")
    else:
        _draw_control_button(surface, control_rects["start"], "Start", fonts, mouse, focus, "start", primary=True, icon="play")
    _draw_control_button(
        surface,
        control_rects["replay"],
        "Replay best",
        fonts,
        mouse,
        focus,
        "replay",
        enabled=state.best_episode is not None,
        icon="replay",
    )
    _draw_control_button(surface, control_rects["fuel_settings"], "", fonts, mouse, focus, "fuel_settings", enabled=True, icon="settings", tooltip="Run settings")

    preset_rect = control_rects["quick_preset"]
    preset_label = _fitted_text(state.active_preset_name or "Quick preset...", fonts["small"], preset_rect.width - 28)
    pr_hover = preset_rect.collidepoint(mouse) and not active
    pr_focus = focus == ("training", "quick_preset")
    pygame.draw.rect(surface, SURFACE if active else (HOVER if pr_hover else BG), preset_rect, border_radius=RADIUS_CONTROL)
    pygame.draw.rect(surface, AMBER if state.preset_dropdown_open else (EDGE_LIGHT if pr_hover else EDGE), preset_rect, width=1, border_radius=RADIUS_CONTROL)
    if pr_focus and not active:
        draw_focus_ring(surface, preset_rect, radius=RADIUS_CONTROL)
    _text(
        surface,
        preset_label,
        (preset_rect.x + 10, preset_rect.centery - fonts["small"].get_height() // 2),
        fonts["small"],
        QUIET if active else (TEXT if (pr_hover or state.active_preset_name) else SECONDARY),
    )
    _draw_icon(surface, "chevron_down", (preset_rect.right - 12, preset_rect.centery), QUIET if active else SECONDARY)

    # Row 2: Extend | God mode + manual stepping | View segmented switcher
    ext = control_rects["extension"]
    _text(
        surface,
        "Extend",
        (control_rects["seed"].x, ext.centery - fonts["small"].get_height() // 2),
        fonts["small"],
        SECONDARY if state.budget_complete else QUIET,
    )
    ext_editing = state.editing_field == "extension"
    extension_text = state.field_text if ext_editing else state.extension_text
    if state.budget_complete:
        draw_input(
            surface,
            ext,
            extension_text,
            fonts["number_sm"],
            editing=ext_editing,
            hover=ext.collidepoint(mouse),
            focus=focus == ("training", "extension"),
            padding_x=8,
        )
    else:
        pygame.draw.rect(surface, SURFACE, ext, border_radius=RADIUS_CONTROL)
        pygame.draw.rect(surface, EDGE, ext, width=1, border_radius=RADIUS_CONTROL)
        _text(
            surface,
            _fitted_text(extension_text, fonts["number_sm"], ext.width - 16),
            (ext.x + 8, ext.centery - fonts["number_sm"].get_height() // 2),
            fonts["number_sm"],
            QUIET,
        )
    _draw_control_button(surface, control_rects["extend"], "Add + Resume", fonts, mouse, focus, "extend", enabled=state.budget_complete, ghost=not state.budget_complete)
    div_x = control_rects["extend"].right + 12
    pygame.draw.line(surface, EDGE, (div_x, ext.y + 4), (div_x, ext.bottom - 4), 1)

    _draw_control_button(surface, control_rects["god_mode"], "God mode", fonts, mouse, focus, "god_mode", active=state.god_mode, icon="god")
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
    _draw_control_button(
        surface,
        control_rects["manual_toggle"],
        "",
        fonts,
        mouse,
        focus,
        "manual_toggle",
        enabled=manual_enabled,
        active=generation_in_progress,
        icon="pause" if generation_in_progress else "play",
        tooltip=toggle_tip,
    )
    _draw_control_button(surface, control_rects["manual_step"], "Next generation", fonts, mouse, focus, "manual_step", enabled=manual_enabled)

    # Workspace view segmented switcher: Fitness trends | Population map
    seg_track = control_rects["view"]
    draw_segmented_track(surface, seg_track, radius=RADIUS_CONTROL + 2)
    trends_rect = control_rects["view_trends"]
    pop_rect = control_rects["view_population"]
    draw_segmented_item(
        surface,
        trends_rect,
        "Fitness trends",
        fonts["small"],
        icon="chart",
        active=not state.population_view,
        hover=trends_rect.collidepoint(mouse),
        focus=focus == ("training", "view") and not state.population_view,
        radius=RADIUS_CONTROL,
        draw_icon_fn=_draw_icon,
    )
    draw_segmented_item(
        surface,
        pop_rect,
        "Population map",
        fonts["small"],
        icon="population",
        active=state.population_view,
        hover=pop_rect.collidepoint(mouse),
        focus=focus == ("training", "view") and state.population_view,
        radius=RADIUS_CONTROL,
        draw_icon_fn=_draw_icon,
    )

    # Compact KPI strip
    metric_rect = pygame.Rect(rect.x + 16, rect.y + 168, rect.width - 32, 108)
    _panel(surface, metric_rect, fill=RAISED, radius=RADIUS_CARD)
    last_summary = state.summaries[-1] if state.summaries else None
    metric_values = (
        ("Completed episodes", str(state.episodes_completed) if state.run else "—", TEXT),
        ("Generations complete", str(state.generations_completed) if state.run else "—", TEXT),
        ("Best fitness", f"{state.best_episode.fitness:.1f}" if state.best_episode else "—", AMBER if state.best_episode else MUTED),
        ("Mean detectors", f"{last_summary.mean_ray_count:.1f}" if last_summary else "—", TEXT),
    )
    cell_width = metric_rect.width // len(metric_values)
    for index, (label, value, value_color) in enumerate(metric_values):
        x = metric_rect.x + index * cell_width + 18
        if index:
            pygame.draw.line(
                surface,
                EDGE,
                (metric_rect.x + index * cell_width, metric_rect.y + 10),
                (metric_rect.x + index * cell_width, metric_rect.y + 46),
                1,
            )
        _text(surface, label, (x, metric_rect.y + 6), fonts["micro"], MUTED)
        _text(surface, value, (x, metric_rect.y + 22), fonts["metric"], value_color)

    if state.best_episode is not None:
        _draw_best_identity(surface, layout, fonts, mouse, state.best_episode)
    else:
        _text(surface, "Best specimen appears after the first evaluation", (metric_rect.x + 18, metric_rect.y + 60), fonts["small"], MUTED)
    # Cache by the same revision used for edited generation summaries.
    family_key = (state.episodes_completed, state.summary_revision, id(state.population_results))
    if getattr(state, "_family_totals_key", None) != family_key:
        populations = state.population_results or {}
        cached = getattr(state, "_family_names_by_generation", {})
        names_by_gen = {}
        for generation, entries in populations.items():
            entry_key = (id(entries), len(entries), state.summary_revision)
            previous = cached.get(generation)
            names_by_gen[generation] = previous if previous and previous[0] == entry_key else (entry_key, {r.family_name for r in entries})
        state._family_names_by_generation = names_by_gen
        all_names = set().union(*(names for _, names in names_by_gen.values()))
        latest_gen = state.summaries[-1].generation if state.summaries else max(populations, default=0)
        latest_names = names_by_gen.get(latest_gen, (None, set()))[1]
        prior_names = set().union(*(names for gen, (_, names) in names_by_gen.items() if gen <= latest_gen))
        state._family_totals = (len(all_names), len(latest_names), len(prior_names - latest_names))
        state._family_totals_key = family_key
    total, active, extinct = state._family_totals
    latest_label = "Latest complete" if state.summaries else "Latest generation"
    family_text = f"All-time families {total}   /   {latest_label} {active}   /   No longer present {extinct}"
    _text(surface, family_text, (metric_rect.x + 18, metric_rect.y + 88), fonts["small"], SECONDARY)

    if state.population_view:
        _draw_population_workspace(surface, _population_view_rects(layout), fonts, mouse, focus, state)
        return
    dashboard_rect = _dashboard_rect(layout)
    draw_dashboard(surface, dashboard_rect, fonts, mouse, state, focus)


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
          training_state, map_editor=None, comparison_state=None, runs_view=None, museum_view=None) -> None:
    """Composite tooltips last, after every button, chart, and active modal."""
    global _tooltip_requests
    previous = _tooltip_requests
    _tooltip_requests = []
    try:
        _draw_frame(surface, episode, page, fonts, mouse, focus, paused, playback_speed,
                    training_state, map_editor, comparison_state, runs_view, museum_view)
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
    museum_view: MuseumView | None = None,
) -> None:
    width, height = surface.get_size()
    layout = Layout.for_size(width, height)
    surface.fill(BG)
    _draw_header(surface, layout, page, fonts, mouse, focus, training_state)

    if page == "course":
        _draw_course(surface, episode, fonts, layout)
        _draw_inspector(surface, episode, fonts, layout, mouse, focus, paused, playback_speed, training_state.keybindings)
        replay_result = getattr(episode, "replay_result", None)
        if replay_result is not None:
            _draw_best_identity(surface, layout, fonts, mouse, replay_result, replay=True)
        if training_state.inspector is not None:
            _discard_tooltips()
            training_state.inspector.draw(surface, fonts, mouse)
    elif page == "training":
        _draw_training_page(surface, layout, fonts, mouse, focus, training_state)
        # Strict ascending z-axis order matching reverse event capture in _run_app
        if training_state.fuel_settings_open:
            _discard_tooltips()
            _draw_fuel_settings(surface, layout, fonts, mouse, focus, training_state)
        if training_state.seed_save_open or training_state.seed_dropdown_open or training_state.preset_dropdown_open:
            _discard_tooltips()
        _draw_seed_overlay(surface, layout, fonts, mouse, focus, training_state)
        _draw_preset_dropdown(surface, layout, fonts, mouse, training_state)
        if training_state.family_tree is not None:
            _discard_tooltips()
            training_state.family_tree.draw(surface, layout, fonts, mouse, focus)
        if training_state.generation_review is not None:
            _discard_tooltips()
            training_state.generation_review.draw(surface, layout, fonts, mouse, focus)
        if training_state.inspector is not None:
            _discard_tooltips()
            training_state.inspector.draw(surface, fonts, mouse)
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
    elif page == "museum" and museum_view is not None:
        museum_view.draw(surface, fonts, mouse)
    else:
        _draw_runs_preview(surface, layout, fonts)


def _mode_at(point: tuple[int, int], layout: Layout) -> Scenario | str | None:
    for mode, rect in _mode_rects(layout).items():
        if rect.collidepoint(point):
            return mode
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
        "cancel": pygame.Rect(panel.right - 232, panel.bottom - 52, 104, 34),
        "confirm": pygame.Rect(panel.right - 120, panel.bottom - 52, 104, 34),
    }


def _draw_quit_confirm(surface: pygame.Surface, fonts: dict, mouse: tuple[int, int], training_active: bool) -> None:
    surface.blit(_get_scrim(surface.get_size(), 185), (0, 0))
    rects = _quit_confirm_rects(surface.get_size())
    panel = rects["panel"]
    _panel(surface, panel, fill=SURFACE, radius=RADIUS_PANEL, border=EDGE_LIGHT)
    _text(surface, "Exit Glowbug?", (panel.x + 22, panel.y + 20), fonts["title"], TEXT)
    body = "Active training will be stopped and unsaved progress lost." if training_active else "Are you sure you want to close Glowbug?"
    _text(surface, _fitted_text(body, fonts["small"], panel.width - 44), (panel.x + 22, panel.y + 58), fonts["small"], SECONDARY)
    _text(surface, "Press Enter to exit · Esc to cancel", (panel.x + 22, panel.y + 84), fonts["small"], MUTED)
    _draw_control_button(surface, rects["cancel"], "Cancel", fonts, mouse, None, "quit_cancel")
    _draw_control_button(surface, rects["confirm"], "Exit", fonts, mouse, None, "quit_confirm", danger=True)


def _run_app() -> None:
    _enable_dpi_awareness()
    pygame.init()
    pygame.display.set_caption("Glowbug - Course")
    screen = pygame.display.set_mode(INITIAL_SIZE, pygame.RESIZABLE)
    apply_window_icon()
    clock = pygame.time.Clock()
    fonts = _make_fonts()
    episode = Episode()
    training_state = TrainingViewState()
    comparison_state = CompareViewState()
    runs_view = RunRecordsView()
    map_editor = MapEditor(training_state.map_definition)
    page = "course"

    def _stage_cryo_lineup(entries: tuple[CryoSpecimen, ...], fill_mode: str) -> None:
        nonlocal page
        training_state.staged_cryo = tuple(entries)
        training_state.staged_cryo_fill_mode = fill_mode
        page = "training"
        pygame.display.set_caption("Glowbug - Training")
        fill_label = "+Random founders" if fill_mode == "exact_plus_random" else "+Mutated clones"
        _push_toast(
            training_state,
            f"Staged {len(entries)} Cryo specimen(s) ({fill_label}) for next run!",
            "success",
        )

    museum_view = MuseumView(
        training_state.cryo_vault,
        on_stage_lineup=_stage_cryo_lineup,
        on_toast=lambda msg, kind: _push_toast(training_state, msg, kind),
        get_active_map=lambda: training_state.map_definition,
    )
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
            training_state.preset_dropdown_open = False
            training_state.seed_dropdown_open = not training_state.seed_dropdown_open
            training_state.seed_dropdown_scroll = 0
            training_state.seed_dropdown_cursor = 0
            focus = ("training", "saved_seeds")
        elif target == "quick_preset" and not _training_active(training_state):
            _reload_run_presets(training_state)
            training_state.seed_dropdown_open = False
            training_state.preset_dropdown_open = not training_state.preset_dropdown_open
            training_state.preset_dropdown_scroll = 0
            training_state.preset_dropdown_cursor = 0
            focus = ("training", "quick_preset")
        elif target == "seed":
            if _training_active(training_state):
                return
            if not training_state.editing_seed:
                training_state.seed_text = ""
                training_state.editing_seed = True
                pygame.key.start_text_input()
            focus = ("training", "seed")
        elif target == "cryo_best" and training_state.best_episode is not None:
            target_ep = training_state.best_episode
            tags = ("champion",)
            if training_state.population_view and not training_state.all_specimens:
                focused_ep = next((r for r in _view_results(training_state) if r.candidate == training_state.selected_candidate), None)
                if focused_ep is not None:
                    target_ep = focused_ep
                    tags = ()
            _cryofreeze_result(training_state, target_ep, tags=tags)
        elif target == "clear_cryo" and training_state.staged_cryo and not _training_active(training_state):
            training_state.staged_cryo = ()
            _push_toast(training_state, "Cleared staged Cryo Lineup.", "info")
        elif target == "fuel_settings":
            training_state.fuel_settings_open = True
            training_state.fuel_input_error = None
            focus = ("training", "kill_percentage")
        elif target == "family_tree":
            if training_state.population_results:
                from .family_tree_view import FamilyTreeView
                results = _view_results(training_state)
                initial_fam = None
                if not training_state.all_specimens and results:
                    sel = next((r for r in results if r.candidate == training_state.selected_candidate), None)
                    if sel is not None:
                        initial_fam = sel.family_name
                training_state.family_tree = FamilyTreeView(
                    training_state.population_results,
                    summaries=training_state.summaries,
                    training_run=training_state.run,
                    initial_family=initial_fam,
                )
                training_state.family_tree.on_cryofreeze_specimen = lambda r: _cryofreeze_result(training_state, r)
                training_state.family_tree.on_cryofreeze_group = lambda rs, grp: _cryofreeze_group(training_state, rs, grp)
                training_state.family_tree.on_export_lineage = lambda fmt: _export_lineage(training_state, fmt)
            focus = ("training", target)
        elif target == "review_generation":
            generation = training_state.view_generation
            results = _view_results(training_state)
            summary = next((item for item in training_state.summaries or () if item.generation == generation), None)
            training_state.generation_review = GenerationReviewView(
                results, summary=summary, generation=generation,
                population_results=training_state.population_results,
                summaries=training_state.summaries,
                training_run=training_state.run,
                on_cryofreeze=lambda r: _cryofreeze_result(training_state, r),
                on_cryofreeze_group=lambda rs, grp: _cryofreeze_group(training_state, rs, grp),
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
            _persist_user_settings(training_state)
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
        elif target == "randomize_ray_lengths" and not _training_active(training_state):
            training_state.sensor_config = replace(
                training_state.sensor_config,
                randomize_ray_lengths=not training_state.sensor_config.randomize_ray_lengths,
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
        elif target == "adaptive_mutation":
            training_state.adaptive_mutation = not training_state.adaptive_mutation
            _sync_live_training_settings(training_state)
            focus = ("training", target)
        elif target in GOAL_TOGGLES:
            attr = "enabled" if target == "auto_stop_enabled" else target
            new_val = not bool(getattr(training_state.auto_stop, attr))
            if attr != "enabled" and new_val:
                training_state.auto_stop = replace(training_state.auto_stop, **{attr: new_val, "enabled": True})
            else:
                training_state.auto_stop = replace(training_state.auto_stop, **{attr: new_val})
            _sync_live_training_settings(training_state)
            focus = ("training", target)
        elif target == "spawn_jitter_deg" and not _training_active(training_state):
            cur = training_state.spawn_jitter_deg
            next_val = next((v for v in SPAWN_JITTER_STEPS if v > cur + 1e-6), SPAWN_JITTER_STEPS[0])
            training_state.spawn_jitter_deg = next_val
            focus = ("training", target)
        elif target.startswith("filter_"):
            mode = target.removeprefix("filter_")
            if mode in ("all", "parents", "successes", "family"):
                training_state.trail_filter = mode
                _population_trail_cache.clear()
                focus = ("training", target)
        elif target == "overlay_zones":
            training_state.overlay_zones = not training_state.overlay_zones
            focus = ("training", target)
        elif target == "overlay_deaths":
            training_state.overlay_deaths = not training_state.overlay_deaths
            focus = ("training", target)
        elif target == "overlay_corridor":
            training_state.overlay_corridor = not training_state.overlay_corridor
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
            episode.replay_result = best
            page = "course"
            paused = True
            accumulator = 0.0
            focus = ("nav", "course")
        elif target in ("generation_earliest", "generation_previous", "generation_next", "generation_latest"):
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
        elif target == "playback_restart":
            training_state.playback_position = 0.0
            focus = ("training", "playback_restart")
        elif target in ("slower", "faster"):
            rates = PLAYBACK_SPEEDS
            index = min(range(len(rates)), key=lambda i: abs(rates[i] - training_state.playback_rate))
            index += -1 if target == "slower" else 1
            training_state.playback_rate = rates[max(0, min(len(rates) - 1, index))]
            focus = ("training", target)
        elif target == "view_trends":
            training_state.population_view = False
        elif target == "view_population":
            training_state.population_view = True
        elif target == "view":
            training_state.population_view = not training_state.population_view
        elif target.startswith("graph_"):
            graph = target.removeprefix("graph_")
            if graph in training_state.dashboard_visibility:
                training_state.dashboard_visibility[graph] = not training_state.dashboard_visibility[graph]

    while running:
        replay_overlay_open = (training_state.inspector is not None
                               or training_state.generation_review is not None
                               or training_state.family_tree is not None)
        target_fps = 30 if (page == "training" and _training_active(training_state)
                            and not training_state.population_view and not replay_overlay_open) else 60
        elapsed = clock.tick(target_fps) / 1000.0
        _update_training_state(training_state)
        comparison_state.update()
        runs_view.update()
        if training_state.generation_review is not None:
            training_state.generation_review.update(elapsed)
        if training_state.family_tree is not None:
            training_state.family_tree.update(elapsed)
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
                        brain_type=training_state.brain_type,
                        geodesic_shaping=training_state.geodesic_shaping,
                        adaptive_mutation=training_state.adaptive_mutation,
                        spawn_jitter_deg=training_state.spawn_jitter_deg,
                    )
                    comparison_state.start(config)
                except (TypeError, ValueError) as error:
                    comparison_state.status = "error"
                    comparison_state.detail = str(error)
        if page == "museum":
            museum_view.update(elapsed)
        elif page in ("training", "course") and training_state.inspector is not None:
            training_state.inspector.update(elapsed)
        elif page == "training" and training_state.population_view:
            if training_state.generation_review is None and training_state.family_tree is None:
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
            if training_state.app_settings is not None and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                if training_state.app_settings.handle_event(event, screen.get_size()):
                    training_state.app_settings = None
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
                global_key = event.type == pygame.KEYDOWN and (
                    event.key == pygame.K_TAB
                    or (event.key == pygame.K_ESCAPE and not getattr(runs_view, "compare_ab_open", False))
                )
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
            if page in ("training", "course") and training_state.inspector is not None and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                if training_state.inspector.handle_event(event):
                    training_state.inspector = None
                continue
            if page == "training" and training_state.generation_review is not None and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                if training_state.generation_review.handle_event(event, layout):
                    training_state.generation_review = None
                continue
            if page == "training" and training_state.family_tree is not None and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                if training_state.family_tree.handle_event(event, layout):
                    training_state.family_tree = None
                continue
            if page == "training" and _handle_preset_dropdown_event(event, layout, training_state):
                continue
            if page == "training" and _handle_seed_overlay_event(event, layout, training_state):
                continue
            if page == "training" and _handle_run_preset_event(event, layout, training_state):
                continue
            if page == "museum" and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                header_click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and event.pos[1] < HEADER_HEIGHT
                if not header_click:
                    if museum_view.handle_event(event):
                        continue
            if page == "maps" and event.type not in (pygame.QUIT, pygame.VIDEORESIZE):
                header_click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and event.pos[1] < HEADER_HEIGHT
                if not header_click:
                    action = map_editor.handle_event(event, layout.content_rect)
                    if action == "apply":
                        try:
                            if comparison_state.active:
                                raise ValueError("Stop the comparison before applying a different map")
                            if _training_active(training_state):
                                if training_state.run is None:
                                    raise ValueError("Wait for training to stop before applying a map")
                                training_state.run.change_map(map_editor.draft)
                                training_state.status_detail = f"Map changed to {map_editor.draft.name}. Resume to use it for the next generation."
                            training_state.map_definition = map_editor.draft
                            episode = Episode(map_definition=map_editor.draft, fuel_config=training_state.fuel_config)
                            page = "course"
                            paused = True
                            accumulator = 0.0
                            focus = ("nav", "course")
                        except ValueError as error:
                            map_editor.status = str(error)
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
                        if target == "manual":
                            episode = Episode(
                                Scenario.SCRIPTED,
                                policy=ManualPolicy(training_state.sensor_config),
                                fuel_config=training_state.fuel_config,
                                map_definition=training_state.map_definition,
                                sensor_config=training_state.sensor_config,
                                step_limit=training_state.step_limit,
                                goal_platform_enabled=True,
                            )
                        else:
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
                        elif target == "slower":
                            speed_index = max(0, speed_index - 1)
                        elif target == "faster":
                            speed_index = min(len(PLAYBACK_SPEEDS) - 1, speed_index + 1)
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
                elif page == "course" and not (event.mod & (pygame.KMOD_CTRL | pygame.KMOD_ALT | pygame.KMOD_META)):
                    kb = training_state.keybindings
                    if kb.matches("course_play_pause", event.key):
                        if not episode.terminal:
                            paused = not paused
                        accumulator = 0.0
                        focus = ("playback", "pause")
                    elif kb.matches("course_step", event.key):
                        paused = True
                        episode.step()
                        accumulator = 0.0
                        focus = ("playback", "step")
                    elif kb.matches("course_slower", event.key) or kb.matches("course_faster", event.key):
                        delta = -1 if kb.matches("course_slower", event.key) else 1
                        speed_index = max(0, min(len(PLAYBACK_SPEEDS) - 1, speed_index + delta))
                        accumulator = 0.0
                        focus = ("playback", "speed")
                    elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                        if event.key == pygame.K_4:
                            episode = Episode(
                                Scenario.SCRIPTED,
                                policy=ManualPolicy(training_state.sensor_config),
                                fuel_config=training_state.fuel_config,
                                map_definition=training_state.map_definition,
                                sensor_config=training_state.sensor_config,
                                step_limit=training_state.step_limit,
                                goal_platform_enabled=True,
                            )
                        else:
                            selected = {
                                pygame.K_1: Scenario.SCRIPTED,
                                pygame.K_2: Scenario.COLLISION,
                                pygame.K_3: Scenario.TIMEOUT,
                            }[event.key]
                            episode = Episode(selected, map_definition=training_state.map_definition if selected is Scenario.SCRIPTED else None)
                        paused = False
                        accumulator = 0.0
                    elif kb.matches("course_restart", event.key):
                        episode.restart()
                        paused = False
                        accumulator = 0.0
                elif (
                    page == "training"
                    and not training_state.fuel_settings_open
                    and not (event.mod & (pygame.KMOD_CTRL | pygame.KMOD_ALT | pygame.KMOD_META))
                ):
                    kb = training_state.keybindings
                    if kb.matches("pop_family_tree", event.key) and training_state.population_results:
                        activate_training_control("family_tree")
                    elif training_state.population_view:
                        if kb.matches("pop_play_pause", event.key):
                            activate_training_control("playback")
                        elif kb.matches("pop_restart", event.key):
                            activate_training_control("playback_restart")
                        elif kb.matches("pop_gen_prev", event.key):
                            activate_training_control("generation_previous")
                        elif kb.matches("pop_gen_next", event.key):
                            activate_training_control("generation_next")
                        elif kb.matches("pop_gen_earliest", event.key):
                            activate_training_control("generation_earliest")
                        elif kb.matches("pop_gen_latest", event.key):
                            activate_training_control("generation_latest")
                        elif kb.matches("pop_agent_prev", event.key):
                            activate_training_control("agent_previous")
                        elif kb.matches("pop_agent_next", event.key):
                            activate_training_control("agent_next")
                        elif kb.matches("pop_slower", event.key):
                            activate_training_control("slower")
                        elif kb.matches("pop_faster", event.key):
                            activate_training_control("faster")
                        elif kb.matches("pop_all_specimens", event.key):
                            activate_training_control("all_specimens")
                        elif kb.matches("pop_follow", event.key):
                            activate_training_control("follow_generations")
                        elif kb.matches("pop_review_gen", event.key):
                            activate_training_control("review_generation")
                        elif kb.matches("pop_inspect", event.key):
                            results = _view_results(training_state)
                            if results:
                                cand = training_state.selected_candidate if not training_state.all_specimens else results[0].candidate
                                _open_specimen_inspector(training_state, cand)
                        elif kb.matches("pop_filter_all", event.key):
                            activate_training_control("filter_all")
                        elif kb.matches("pop_filter_parents", event.key):
                            activate_training_control("filter_parents")
                        elif kb.matches("pop_filter_successes", event.key):
                            activate_training_control("filter_successes")
                        elif kb.matches("pop_filter_family", event.key):
                            activate_training_control("filter_family")
                        elif kb.matches("pop_overlay_zones", event.key):
                            activate_training_control("overlay_zones")
                        elif kb.matches("pop_overlay_deaths", event.key):
                            activate_training_control("overlay_deaths")
                        elif kb.matches("pop_overlay_corridor", event.key):
                            activate_training_control("overlay_corridor")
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
                    target = next((key for key, rect in rects.items() if key not in ("panel", "section_track", "derived_readout") and rect.collidepoint(event.pos)), None)
                    if target:
                        activate_training_control(target)
                    continue
                if _app_settings_rect(layout).collidepoint(event.pos):
                    def _on_app_settings_save(max_gens: int) -> None:
                        if max_gens != training_state.graph_max_generations:
                            training_state.graph_max_generations = max_gens
                            _chart_surface_cache.clear()
                            training_state.family_history._cache_key = None
                        _persist_user_settings(training_state)

                    def _on_app_palette_changed(_palette: str) -> None:
                        _population_trail_cache.clear()
                        training_state.family_history._cache_key = None

                    training_state.app_settings = AppSettingsView(
                        training_state.keybindings,
                        training_state.graph_max_generations,
                        on_save=_on_app_settings_save,
                        on_palette_changed=_on_app_palette_changed,
                    )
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
                    replay_result = getattr(episode, "replay_result", None)
                    identity = next((key for key, box in _best_identity_rects(layout, replay_result, fonts, replay=True).items() if box.collidepoint(event.pos)), None)
                    if replay_result is not None and identity is not None:
                        _open_result_identity(training_state, replay_result, identity)
                        paused = True
                        continue
                    selected_scenario = _mode_at(event.pos, layout)
                    if selected_scenario is not None:
                        if selected_scenario == "manual":
                            episode = Episode(
                                Scenario.SCRIPTED,
                                policy=ManualPolicy(training_state.sensor_config),
                                fuel_config=training_state.fuel_config,
                                map_definition=training_state.map_definition,
                                sensor_config=training_state.sensor_config,
                                step_limit=training_state.step_limit,
                                goal_platform_enabled=True,
                            )
                            focus = ("scenario", "manual")
                        else:
                            episode = Episode(selected_scenario, map_definition=training_state.map_definition if selected_scenario is Scenario.SCRIPTED else None)
                            focus = ("scenario", selected_scenario.value)
                        paused = False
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
                        elif control == "slower":
                            speed_index = max(0, speed_index - 1)
                            focus = ("playback", "slower")
                            accumulator = 0.0
                        elif control == "faster":
                            speed_index = min(len(PLAYBACK_SPEEDS) - 1, speed_index + 1)
                            focus = ("playback", "faster")
                            accumulator = 0.0
                        elif control == "speed":
                            speed_index = (speed_index + 1) % len(PLAYBACK_SPEEDS)
                            focus = ("playback", "speed")
                            accumulator = 0.0
                elif page == "training":
                    identity = next((key for key, box in _best_identity_rects(layout, training_state.best_episode, fonts).items() if box.collidepoint(event.pos)), None)
                    if training_state.best_episode is not None and identity is not None:
                        _open_result_identity(training_state, training_state.best_episode, identity)
                        continue
                    cryo_candidate = next((candidate for candidate, rect in _population_cryo_rects(layout, training_state).items() if rect.collidepoint(event.pos)), None) if training_state.population_view else None
                    if cryo_candidate is not None:
                        chosen_ep = next((item for item in _view_results(training_state) if item.candidate == cryo_candidate), None)
                        if chosen_ep is not None:
                            _cryofreeze_result(training_state, chosen_ep)
                        continue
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
                        elif training_state.population_view and _population_view_rects(layout)["family_bar"].collidepoint(event.pos):
                            activate_training_control("family_tree")
                        elif training_state.population_view:
                            _handle_population_map_click(layout, event.pos, training_state)
                        elif not training_state.population_view and _can_explore_graphs(training_state):
                            hit_graph = _dashboard_graph_at(_dashboard_rect(layout), event.pos)
                            if hit_graph is not None:
                                training_state.graph_explorer = GraphExplorer(
                                    hit_graph,
                                    on_export_analytics=lambda fmt: _export_training_analytics(training_state, fmt),
                                )

        if page == "course" and not paused and not episode.terminal:
            accumulator += elapsed * PLAYBACK_SPEEDS[speed_index]
            while accumulator >= FIXED_STEP and not episode.terminal:
                if isinstance(episode.policy, ManualPolicy):
                    episode.policy.update_keys(pygame.key.get_pressed(), training_state.keybindings)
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
            museum_view,
        )
        if training_state.app_settings is not None:
            _discard_tooltips()
            training_state.app_settings.draw(screen, fonts, mouse)
        if quit_confirm_open:
            _draw_quit_confirm(screen, fonts, mouse, _training_active(training_state))
        _draw_toasts(screen, fonts, training_state)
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
