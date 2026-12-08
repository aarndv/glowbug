"""Pygame UI for the current course demo and future Glowbug views."""

from __future__ import annotations

from dataclasses import dataclass, replace, field
from bisect import bisect_right
from math import ceil, cos, hypot, isfinite, floor, log10, pi, sin

import pygame

from .geometry import Vec2, Circle, shape_vertices, shape_clearance
from .maps import MapDefinition, default_map
from .editor import MapEditor
from .seeds import SavedSeed, default_seed_path, load_seeds, save_seed, random_seed
from .specimen_inspector import SpecimenInspector
from .presets import RunPreset, default_preset_path, load_presets, save_preset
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
)
from .comparison_ui import CompareViewState
from .families import family_color, short_family_name
from .run_records_ui import RunRecordsView
from .generation_review import GenerationReviewView
from .goal import GOAL_LABEL, PLATFORM_RADIUS, sensed_ray
from .goal_drawing import draw_goal_platform
from .family_history import FamilyHistory

INITIAL_SIZE = (1440, 900)
HEADER_HEIGHT = 72

# Neutral graphite ramp. Amber marks the agent, its route, and sensor hits;
# green and coral are reserved for terminal outcomes.
BG = (20, 20, 21)
SURFACE = (27, 27, 29)
RAISED = (37, 37, 40)
HOVER = (46, 46, 49)
EDGE = (58, 58, 61)
EDGE_LIGHT = (78, 78, 82)
TEXT = (237, 237, 237)
SECONDARY = (190, 190, 193)
MUTED = (160, 160, 164)
QUIET = (148, 148, 152)
AMBER = (255, 195, 84)
AMBER_DARK = (72, 56, 31)
GREEN = (115, 194, 145)
CORAL = (211, 111, 105)
RAY_MISS = (151, 157, 161)
COURSE = (35, 35, 37)
OBSTACLE = (86, 86, 90)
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
    panel = pygame.Rect(0, 0, 640, 600)
    panel.center = layout.content_rect.center
    rects = {"panel": panel, "fuel_close": pygame.Rect(panel.right - 128, panel.bottom - 52, 104, 32)}
    section = state.settings_section if state is not None else "Evolution"
    for index, label in enumerate(SETTINGS_SECTIONS):
        rects["section_" + label] = pygame.Rect(panel.x + 24 + index * 150, panel.y + 84, 142, 32)
    for index, key in enumerate(SETTINGS_SECTIONS[section]):
        rects[key] = pygame.Rect(panel.right - 164, panel.y + 136 + index * 60, 140, 36)
    if section == "Evolution":
        rects["evaluation_backend"] = pygame.Rect(panel.right - 164, panel.y + 136 + len(SETTINGS_SECTIONS[section]) * 60, 140, 36)
    if section == "Presets":
        rects["preset_name"] = pygame.Rect(panel.x + 24, panel.y + 156, 408, 36)
        rects["preset_save"] = pygame.Rect(panel.right - 184, panel.y + 156, 160, 36)
        rects["preset_list"] = pygame.Rect(panel.x + 24, panel.y + 228, panel.width - 48, 168)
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
    playback_rate: float = 0.25
    playback_playing: bool = False
    follow_generations: bool = True
    inspector: SpecimenInspector | None = None
    generation_review: GenerationReviewView | None = None
    saved_presets: list[RunPreset] = field(default_factory=list)
    preset_name: str = ""
    editing_preset_name: bool = False
    preset_name_replace: bool = False
    preset_scroll: int = 0
    preset_message: str = ""
    evaluation_backend: str = "cpu"
    backend_status: str = ""
    family_history: FamilyHistory = field(default_factory=FamilyHistory)
    show_family_trends: bool = True

    def __post_init__(self) -> None:
        if not self.seed_text:
            self.seed_text = str(self.seed)
        if self.summaries is None:
            self.summaries = []
        if self.population_results is None:
            self.population_results = {}


def _font(size: int, *, mono: bool = False) -> pygame.font.Font:
    return pygame.font.SysFont("consolas" if mono else "segoeui", size)


def _make_fonts() -> dict[str, pygame.font.Font]:
    return {
        "brand": pygame.font.SysFont("segoeui", 22),
        "title": pygame.font.SysFont("segoeui", 24),
        "section": pygame.font.SysFont("segoeui", 16),
        "body": pygame.font.SysFont("segoeui", 14),
        "small": pygame.font.SysFont("segoeui", 12),
        "number": pygame.font.SysFont("consolas", 14),
    }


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
) -> None:
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    pygame.draw.rect(surface, EDGE, rect, width=1, border_radius=radius)


def _nav_rects(layout: Layout) -> dict[str, pygame.Rect]:
    item_width = 112
    item_gap = 8
    total = len(NAV_ITEMS) * item_width + (len(NAV_ITEMS) - 1) * item_gap
    start_x = layout.width - layout.margin - total
    return {
        key: pygame.Rect(start_x + index * (item_width + item_gap), 16, item_width, 40)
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
    gap = 6
    button_width = (width - gap * 2) // 3
    y = panel.y + 260
    height = 32
    return {
        "pause": pygame.Rect(left, y, button_width, height),
        "step": pygame.Rect(left + button_width + gap, y, button_width, height),
        "speed": pygame.Rect(left + 2 * (button_width + gap), y, width - 2 * (button_width + gap), height),
    }


def _focus_items(page: str, training_state: TrainingViewState | None = None) -> tuple[tuple[str, str], ...]:
    if page == "training" and training_state is not None and training_state.fuel_settings_open:
        if training_state.settings_section == "Presets":
            return tuple(("training", key) for key in (*("section_" + name for name in SETTINGS_SECTIONS), "preset_name", "preset_save", *(f"preset_load_{index}" for index in range(training_state.preset_scroll, min(len(training_state.saved_presets), training_state.preset_scroll + 5))), "fuel_close"))
        extra = ("evaluation_backend",) if training_state.settings_section == "Evolution" else ()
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
        if not training_state.population_view:
            items.append(("training", "family_trends"))
        if training_state.population_view:
            items.extend(("training", key) for key in ("generation_previous", "generation_next", "agent_previous", "playback", "agent_next", "slower", "faster", "all_specimens", "review_generation"))
    elif page == "compare":
        items.extend(("compare", key) for key in ("start", "stop", "evolved", "random", "replay"))
    elif page == "runs":
        items.extend(("runs", key) for key in RunRecordsView.ACTIONS)
    return tuple(items)


def _training_rects(layout: Layout) -> dict[str, pygame.Rect]:
    content = layout.content_rect
    left = content.x + 24
    y = content.y + 162
    body_left = content.x + 16
    chart_width = int((content.width - 32 - 16) * 0.62)
    chart_right = body_left + chart_width
    return {
        "seed": pygame.Rect(left, y, 146, 32),
        "seed_save": pygame.Rect(left + 154, y, 32, 32),
        "saved_seeds": pygame.Rect(left + 194, y, 156, 32),
        "population": pygame.Rect(left + 364, y, 124, 32),
        "generations": pygame.Rect(left + 500, y, 124, 32),
        "start": pygame.Rect(left + 636, y, 104, 32),
        "stop": pygame.Rect(left + 636, y, 104, 32),
        "replay": pygame.Rect(left + 752, y, 120, 32),
        "fuel_settings": pygame.Rect(left + 884, y, 136, 32),
        "view": pygame.Rect(chart_right - 168, content.y + 318, 152, 32),
        "family_trends": pygame.Rect(chart_right - 100, content.y + 308 + (content.height - 328) // 2 + 6, 84, 24),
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
    if font.size(value)[0] <= width:
        return value
    while value and font.size(value + "...")[0] > width:
        value = value[:-1]
    return value + "..."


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
    _panel(surface, panel, fill=RAISED)
    _text(surface, "Save seed", (panel.x + 24, panel.y + 16), fonts["title"])
    _text(surface, f"Seed {state.seed}", (panel.x + 24, panel.y + 48), fonts["number"], SECONDARY)
    pygame.draw.rect(surface, SURFACE, rects["name"], border_radius=8)
    pygame.draw.rect(surface, AMBER, rects["name"], 1, border_radius=8)
    display = state.seed_name + "|"
    while fonts["body"].size(display)[0] > rects["name"].width - 24:
        display = display[1:]
    _text(surface, display, (rects["name"].x + 12, rects["name"].y + 10), fonts["body"])
    _text(surface, _fitted_text(str(default_seed_path()), fonts["small"], panel.width - 48), (panel.x + 24, panel.y + 132), fonts["small"], MUTED)
    if state.seed_message:
        _text(surface, _fitted_text(state.seed_message, fonts["small"], panel.width - 48), (panel.x + 24, panel.y + 158), fonts["small"], CORAL)
    _draw_control_button(surface, rects["seed_save_cancel"], "Cancel", fonts, mouse, focus, "seed_save_cancel")
    _draw_control_button(surface, rects["seed_save_confirm"], "Save", fonts, mouse, focus, "seed_save_confirm")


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
    body_y = content.y + 308
    body_height = content.bottom - 20 - body_y
    body_left = content.x + 16
    body_width = content.width - 32
    gap = 16
    map_width = int((body_width - gap) * 0.68)
    map_panel = pygame.Rect(body_left, body_y, map_width, body_height)
    roster = pygame.Rect(map_panel.right + gap, body_y, body_width - map_width - gap, body_height)
    return {
        "map": map_panel,
        "roster": roster,
        "generation_previous": pygame.Rect(map_panel.x + 156, map_panel.y + 12, 32, 28),
        "generation_next": pygame.Rect(map_panel.x + 322, map_panel.y + 12, 32, 28),
        "agent_previous": pygame.Rect(map_panel.x + 16, map_panel.y + 48, 76, 28),
        "playback": pygame.Rect(map_panel.x + 100, map_panel.y + 48, 96, 28),
        "agent_next": pygame.Rect(map_panel.x + 204, map_panel.y + 48, 76, 28),
        "slower": pygame.Rect(map_panel.x + 288, map_panel.y + 48, 72, 28),
        "faster": pygame.Rect(map_panel.x + 368, map_panel.y + 48, 72, 28),
        "all_specimens": pygame.Rect(map_panel.x + 500, map_panel.y + 48, 120, 28),
        "review_generation": pygame.Rect(roster.right - 128, roster.y + 72, 112, 24),
        "family_bar": pygame.Rect(roster.x + 12, roster.y + 100, roster.width - 24, 12),
        "view": pygame.Rect(roster.right - 168, roster.y + 10, 152, 32),
        "roster_list": pygame.Rect(roster.x + 12, roster.y + 116, roster.width - 24, roster.height - 128),
    }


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

    _text(surface, "Glowbug", (layout.margin, 12), fonts["brand"])
    _text(surface, "Ray-sensing navigation experiment", (layout.margin + 2, 40), fonts["small"], SECONDARY)

    for key, label in NAV_ITEMS:
        rect = _nav_rects(layout)[key]
        selected = page == key
        hovering = rect.collidepoint(mouse)
        if selected or hovering:
            pygame.draw.rect(surface, RAISED if selected else HOVER, rect, border_radius=8)
        _center_text(surface, label, rect, fonts["body"], TEXT if selected or hovering else SECONDARY)
        if selected:
            pygame.draw.line(surface, AMBER, (rect.x + 20, rect.bottom - 2), (rect.right - 20, rect.bottom - 2), 2)
        if focus == ("nav", key):
            pygame.draw.rect(surface, SECONDARY, rect.inflate(4, 4), width=2, border_radius=10)


def _draw_map_shape(surface, shape, point, scale):
    if isinstance(shape, Circle):
        pygame.draw.circle(surface, OBSTACLE, point((shape.cx, shape.cy)), max(1, round(shape.radius * scale)))
    else:
        pygame.draw.polygon(surface, OBSTACLE, [point(vertex) for vertex in shape_vertices(shape)])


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

    for _, obstacle in episode.course.obstacles:
        _draw_map_shape(surface, obstacle, layout.point, layout.world_scale)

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
        pygame.draw.line(surface, ray_color, position, end, 2 if reading.result.hit else 1)
        if reading.result.hit:
            pygame.draw.circle(surface, ray_color, end, max(2, round(3 * layout.world_scale)))

    radius = max(7, round(AGENT_RADIUS * layout.world_scale))
    pygame.draw.circle(surface, BG, position, radius + 2)
    pygame.draw.circle(surface, agent_color, position, radius)
    eye = layout.point(
        (
            episode.position[0] + 5 * cos(episode.heading),
            episode.position[1] + 5 * sin(episode.heading),
        )
    )
    pygame.draw.circle(surface, BG, eye, max(2, round(2 * layout.world_scale)))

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
        if focus == ("scenario", scenario.value):
            pygame.draw.rect(surface, SECONDARY, rect.inflate(4, 4), width=2, border_radius=10)


def _draw_playback_controls(
    surface: pygame.Surface,
    layout: Layout,
    fonts: dict[str, pygame.font.Font],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    paused: bool,
    speed: float,
    terminal: bool,
) -> None:
    rects = _playback_rects(layout)
    pause_label = "Ended" if terminal else "Resume · Space" if paused else "Pause · Space"
    labels = {
        "pause": pause_label,
        "step": "Step · N",
        "speed": f"Speed {speed:g}× [ ]",
    }
    for key, rect in rects.items():
        hovering = rect.collidepoint(mouse)
        pygame.draw.rect(surface, HOVER if hovering else RAISED, rect, border_radius=8)
        pygame.draw.rect(surface, EDGE_LIGHT if hovering else EDGE, rect, width=1, border_radius=8)
        _center_text(
            surface,
            labels[key],
            rect,
            fonts["small"],
            TEXT if key == "pause" and not paused and not terminal else SECONDARY,
        )
        if focus == ("playback", key):
            pygame.draw.rect(surface, SECONDARY, rect.inflate(4, 4), width=2, border_radius=10)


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
    if focus == ("restart", "restart"):
        pygame.draw.rect(surface, SECONDARY, restart.inflate(4, 4), width=2, border_radius=10)
    _center_text(surface, "Restart · R", restart, fonts["small"], TEXT if hovering else SECONDARY)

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
    fuel_label = f"Fuel · charging +{episode.charge_rate:.0f}/s" if episode.charge_rate > 0 else "Fuel"
    _text(surface, fuel_label, (left, note_y + 44), fonts["small"], GREEN if episode.charge_rate > 0 else SECONDARY)
    fuel_value = f"{episode.fuel:.1f}/{episode.fuel_config.capacity:g}"
    _text(surface, fuel_value, (right - fonts["number"].size(fuel_value)[0], note_y + 44), fonts["number"], TEXT)
    fuel_bar = pygame.Rect(left, note_y + 64, right - left, 8)
    pygame.draw.rect(surface, SURFACE, fuel_bar, border_radius=4)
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

    readings_y = panel.y + 296
    pygame.draw.line(surface, EDGE, (left, readings_y), (right, readings_y), 1)
    _text(surface, "Sensor readings", (left, readings_y + 12), fonts["section"])
    _text(surface, f"{episode.sensor_config.ray_length:g} px | {len(episode.sensor_angles)} detectors (first 12 below)", (left, readings_y + 36), fonts["small"], SECONDARY)

    readings = episode.sensors()
    sensor_top = readings_y + 60
    cell_width = (right - left - 16) // 2
    for index, reading in enumerate(readings[:12]):
        column = index % 2
        row = index // 2
        x = left + column * (cell_width + 16)
        y = sensor_top + row * 22
        _text(surface, f"R{index + 1:02d}", (x, y), fonts["small"], MUTED)
        if reading.result.hit:
            value = f"{reading.result.distance:4.0f} px"
            state = "hit"
            state_color = AMBER
        else:
            value = "—"
            state = "clear"
            state_color = SECONDARY
        _text(surface, value, (x + 34, y), fonts["number"], TEXT)
        _text(surface, state, (x + 98, y), fonts["small"], state_color)

    state_y = panel.y + 496
    pygame.draw.line(surface, EDGE, (left, state_y), (right, state_y), 1)
    _text(surface, "Agent state", (left, state_y + 10), fonts["section"])
    _text(surface, "Position", (left, state_y + 34), fonts["small"], SECONDARY)
    _text(
        surface,
        f"{episode.position[0]:.1f}, {episode.position[1]:.1f} px",
        (left + 70, state_y + 34),
        fonts["number"],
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
    _text(surface, "Action", (left, state_y + 58), fonts["small"], SECONDARY)
    _text(surface, action_value, (left + 70, state_y + 58), fonts["small"], TEXT)

    footer_y = panel.bottom - 28
    _text(surface, "Space pause · N step · R restart", (left, footer_y), fonts["small"], SECONDARY)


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
    return state.status in ("running", "stopping")


def _update_training_state(state: TrainingViewState) -> None:
    if state.run is None:
        return
    for kind, payload in state.run.drain_events():
        if kind == "candidate":
            generation, candidate = payload
            state.current_generation, state.current_candidate = generation, candidate
        elif kind == "episode":
            result, completed = payload
            state.current_generation = result.generation
            state.current_candidate = result.candidate
            state.episodes_completed = completed
            generation_results = state.population_results.setdefault(result.generation, [])
            generation_results.append(result)
            generation_results.sort(key=lambda item: item.candidate)
            if state.best_episode is None or result.fitness > state.best_episode.fitness:
                state.best_episode = result
        elif kind == "generation":
            state.summaries.append(payload)
            state.generations_completed = payload.generation
            state.current_generation = payload.generation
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

    if state.status in ("running", "stopping") and not state.run.running:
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
    state.current_generation = 0
    state.current_candidate = 0
    state.episodes_completed = 0
    state.generations_completed = 0
    state.summaries.clear()
    state.population_results.clear()
    _population_trail_cache.clear()
    state.view_generation = 1
    state.selected_candidate = 1
    state.population_scroll = 0
    state.family_scroll = 0
    state.generation_review = None
    state.family_history = FamilyHistory()
    state.playback_position = 0
    state.playback_playing = True
    state.population_view = True
    state.all_specimens = True
    state.follow_generations = True
    state.best_episode = None
    state.status = "running"
    state.status_detail = (
        f"Running seed {seed} · population {state.population_size} · "
        f"{state.generation_limit} generations."
    )
    state.run = TrainingRun(
        TrainingConfig(seed, state.population_size, state.generation_limit, fuel_config=state.fuel_config, map_definition=state.map_definition, kill_percentage=state.kill_percentage, protect_top=state.protect_top, sensor_config=state.sensor_config, step_limit=state.step_limit, mutation_percentage=state.mutation_percentage, evaluation_backend=state.evaluation_backend)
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
            elif field == "population":
                value = int(state.field_text)
                if value < 1:
                    raise ValueError("Population must be a positive whole number")
                state.population_size = value
            else:
                value = int(state.field_text)
                if value < 1:
                    raise ValueError("Generation limit must be a positive whole number")
                state.generation_limit = value
        except (ValueError, OverflowError) as error:
            state.fuel_input_error = str(error) if field in RUN_FIELDS else None
            if field not in RUN_FIELDS:
                state.status_detail = str(error)
                state.status = "error"
    state.field_text = ""
    state.editing_field = None
    state.field_replace = False
    pygame.key.stop_text_input()


def _begin_training_field(state: TrainingViewState, field: str) -> None:
    if _training_active(state):
        return
    if field == "step_limit":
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
    state.field_text = str(value) if field in ("population", "generations", "step_limit", "protect_top") else f"{value:g}"
    state.field_replace = True
    pygame.key.start_text_input()


def _draw_fuel_settings(surface, layout, fonts, mouse, focus, state):
    overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 170))
    surface.blit(overlay, (0, 0))
    rects = _fuel_settings_rects(layout, state)
    panel = rects["panel"]
    _panel(surface, panel, fill=RAISED)
    _text(surface, "Run settings", (panel.x + 24, panel.y + 20), fonts["title"])
    _text(surface, "Applies to the next training run", (panel.x + 24, panel.y + 54), fonts["body"], SECONDARY)
    for label in SETTINGS_SECTIONS:
        key = "section_" + label
        _draw_control_button(surface, rects[key], label, fonts, mouse, focus, key)
        if state.settings_section == label:
            pygame.draw.line(surface, AMBER, (rects[key].x + 12, rects[key].bottom - 2), (rects[key].right - 12, rects[key].bottom - 2), 2)
    if state.settings_section == "Presets":
        _draw_run_presets(surface, layout, fonts, mouse, focus, state)
        _draw_control_button(surface, rects["fuel_close"], "Done", fonts, mouse, focus, "fuel_close")
        return
    for key, (label, help_text) in SETTINGS_SECTIONS[state.settings_section].items():
        rect = rects[key]
        _text(surface, label, (panel.x + 24, rect.y), fonts["body"])
        _text(surface, help_text, (panel.x + 24, rect.y + 22), fonts["small"], SECONDARY)
        if key == "recharge_at_walls":
            enabled = state.fuel_config.recharge_at_walls
            _draw_control_button(surface, rect, "On" if enabled else "Off", fonts, mouse, focus, key)
            continue
        editing = state.editing_field == key
        pygame.draw.rect(surface, SURFACE, rect, border_radius=8)
        pygame.draw.rect(surface, AMBER if editing or focus == ("training", key) else EDGE, rect, 1, border_radius=8)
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
        rect = rects["evaluation_backend"]
        _text(surface, "Evaluation backend", (panel.x + 24, rect.y), fonts["body"])
        _text(surface, "GPU uses OpenCL when available; otherwise it falls back to CPU", (panel.x + 24, rect.y + 22), fonts["small"], SECONDARY)
        _draw_control_button(surface, rect, state.evaluation_backend.upper(), fonts, mouse, focus, "evaluation_backend")
    if state.fuel_input_error:
        _text(surface, state.fuel_input_error[:85], (panel.x + 24, panel.bottom - 84), fonts["small"], CORAL)
    else:
        _text(surface, "Detector counts and angles evolve; ray length is a run setting" if state.settings_section == "Detectors" else "Protection is based on fitness; parent selection among others stays weighted-random" if state.settings_section == "Evolution" else "Lowering capacity also caps starting fuel", (panel.x + 24, panel.bottom - 84), fonts["small"], MUTED)
    _draw_control_button(surface, rects["fuel_close"], "Done", fonts, mouse, focus, "fuel_close")


def _reload_run_presets(state):
    try:
        state.saved_presets = load_presets()
        state.preset_message = ""
    except (OSError, ValueError) as error:
        state.preset_message = f"Could not read presets: {error}"


def _save_run_preset(state):
    try:
        preset = RunPreset(
            name=state.preset_name, population_size=state.population_size,
            generation_limit=state.generation_limit, step_limit=state.step_limit,
            kill_percentage=state.kill_percentage, protect_top=state.protect_top, mutation_percentage=state.mutation_percentage,
            fuel_config=state.fuel_config,
            sensor_config=state.sensor_config, seed_mode=state.seed_mode, seed=state.seed,
            evaluation_backend=state.evaluation_backend)
        save_preset(preset)
        _reload_run_presets(state)
        state.preset_message = f"Saved {state.preset_name.strip()}"
    except (OSError, ValueError) as error:
        state.preset_message = f"Could not save preset: {error}"
    state.editing_preset_name = False
    pygame.key.stop_text_input()


def _load_run_preset(state, index):
    if _training_active(state) or not 0 <= index < len(state.saved_presets):
        return
    preset = state.saved_presets[index]
    for name in ("population_size", "generation_limit", "step_limit", "kill_percentage", "protect_top", "mutation_percentage", "fuel_config", "sensor_config", "evaluation_backend"):
        setattr(state, name, getattr(preset, name))
    state.seed_mode = "random" if preset.seed_mode == "random" else "manual"
    state.seed = random_seed() if state.seed_mode == "random" else preset.seed
    state.seed_text = str(state.seed)
    state.seed_used = False
    state.seed_label = "Random each run" if state.seed_mode == "random" else f"Preset: {preset.name}"
    state.preset_name = preset.name
    state.preset_message = f"Loaded {preset.name}"


def _run_preset_rows(layout, state):
    state.preset_scroll = max(0, min(state.preset_scroll, max(0, len(state.saved_presets) - 5)))
    area = _fuel_settings_rects(layout, state)["preset_list"]
    return [
        (index, pygame.Rect(area.x + 4, area.y + 4 + row * 32, area.width - 8, 32))
        for row, index in enumerate(range(state.preset_scroll, min(len(state.saved_presets), state.preset_scroll + 5)))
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
        state.preset_scroll = max(0, min(max(0, len(state.saved_presets) - 5), state.preset_scroll - event.y))
        return True
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        state.editing_preset_name = False
        pygame.key.stop_text_input()
        for index, rect in _run_preset_rows(layout, state):
            if rect.collidepoint(event.pos):
                _load_run_preset(state, index)
                return True
    return False


def _draw_run_presets(surface, layout, fonts, mouse, focus, state):
    rects = _fuel_settings_rects(layout, state)
    panel, name_rect = rects["panel"], rects["preset_name"]
    _text(surface, "Preset name", (name_rect.x, name_rect.y - 22), fonts["small"], SECONDARY)
    pygame.draw.rect(surface, SURFACE, name_rect, border_radius=8)
    pygame.draw.rect(surface, AMBER if state.editing_preset_name or focus == ("training", "preset_name") else EDGE, name_rect, 1, border_radius=8)
    label = state.preset_name + ("|" if state.editing_preset_name else "")
    _text(surface, _fitted_text(label, fonts["body"], name_rect.width - 24), (name_rect.x + 12, name_rect.y + 10), fonts["body"])
    _draw_control_button(surface, rects["preset_save"], "Save current settings", fonts, mouse, focus, "preset_save")
    _text(surface, "Population, generations, seed mode, evolution, fuel, and detectors", (panel.x + 24, panel.y + 204), fonts["small"], SECONDARY)
    area = rects["preset_list"]
    pygame.draw.rect(surface, SURFACE, area, border_radius=8)
    for index, rect in _run_preset_rows(layout, state):
        preset = state.saved_presets[index]
        if rect.collidepoint(mouse) or focus == ("training", f"preset_load_{index}"):
            pygame.draw.rect(surface, HOVER, rect, border_radius=4)
        _text(surface, _fitted_text(preset.name, fonts["body"], rect.width - 148), (rect.x + 10, rect.y + 8), fonts["body"])
        _text(surface, "Load settings", (rect.right - 108, rect.y + 8), fonts["small"], SECONDARY)
    if not state.saved_presets:
        _center_text(surface, "No saved presets", area, fonts["body"], MUTED)
    _text(surface, _fitted_text(str(default_preset_path()), fonts["small"], panel.width - 48), (panel.x + 24, panel.y + 412), fonts["small"], MUTED)
    _text(surface, _fitted_text(state.preset_message or "Click a preset to load it; scroll to see more", fonts["small"], panel.width - 48), (panel.x + 24, panel.bottom - 84), fonts["small"], SECONDARY)


def _draw_control_button(
    surface: pygame.Surface,
    rect: pygame.Rect,
    label: str,
    fonts: dict[str, pygame.font.Font],
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
    key: str,
    *,
    enabled: bool = True,
) -> None:
    hovering = enabled and rect.collidepoint(mouse)
    fill = HOVER if hovering else RAISED
    border = EDGE_LIGHT if hovering else EDGE
    color = TEXT if enabled else MUTED
    pygame.draw.rect(surface, fill, rect, border_radius=8)
    pygame.draw.rect(surface, AMBER if focus == ("training", key) else border, rect, width=1, border_radius=8)
    _center_text(surface, label, rect, fonts["small"], color)
    if focus == ("training", key):
        pygame.draw.rect(surface, SECONDARY, rect.inflate(4, 4), width=2, border_radius=10)


_population_trail_cache = {}


def _draw_population_trails(surface, rect, population, selected, step, point, palette):
    """Extend the viewed trails instead of transforming every past point each frame."""
    cache = _population_trail_cache
    key = (surface.get_size(), tuple(rect), tuple(id(item) for item in population),
           selected.candidate if selected else None)
    if cache.get("key") != key or step < cache.get("step", 0):
        cache.clear()
        cache.update(key=key, step=step, records=tuple(population),
                     layer=pygame.Surface(surface.get_size(), pygame.SRCALPHA),
                     points={}, indices={})
        cache["layer"].set_clip(rect)
    for specimen in population:
        if not specimen.path:
            continue
        identity = id(specimen)
        last = _population_path_index(specimen, step)
        points = cache["points"].setdefault(identity, [])
        if len(points) <= last:
            points.extend(point(position) for position in specimen.path[len(points):last + 1])
        previous = cache["indices"].get(identity, 0)
        if last > previous:
            focused = selected is not None and selected.candidate == specimen.candidate
            color = family_color(specimen.family_name)
            if selected is not None and not focused:
                color = tuple(round(COURSE[i] + (color[i] - COURSE[i]) * .12) for i in range(3))
            pygame.draw.lines(cache["layer"], color, False, points[previous:last + 1], 3 if focused else 1)
        cache["indices"][identity] = last
    cache["step"] = step
    surface.blit(cache["layer"], (0, 0))


def _draw_population_map(
    surface: pygame.Surface,
    rect: pygame.Rect,
    result: EpisodeResult | None,
    population: list[EpisodeResult],
    playback_position: float,
) -> None:
    pygame.draw.rect(surface, COURSE, rect, border_radius=6)
    scale = min((rect.width - 20) / ARENA_WIDTH, (rect.height - 20) / ARENA_HEIGHT)
    width, height = round(ARENA_WIDTH * scale), round(ARENA_HEIGHT * scale)
    ox, oy = rect.x + (rect.width - width) // 2, rect.y + (rect.height - height) // 2
    def point(pos):
        return round(ox + pos[0] * scale), round(oy + pos[1] * scale)
    definition = population[0].map_definition if population else default_map()
    course = definition.course
    bounds = course.bounds
    pygame.draw.rect(surface, EDGE_LIGHT, pygame.Rect(round(ox + bounds.x * scale), round(oy + bounds.y * scale), round(bounds.width * scale), round(bounds.height * scale)), 1)
    if not population or population[0].goal_platform_enabled:
        draw_goal_platform(surface, point(definition.waypoints[-1]), scale)
    for _, obstacle in course.obstacles:
        _draw_map_shape(surface, obstacle, point, scale)
    pygame.draw.circle(surface, SECONDARY, point(definition.start), 4, 1)
    pygame.draw.circle(surface, AMBER, point(definition.waypoints[-1]), 5, 1)
    palette = tuple(family_color(specimen.family_name) for specimen in population)
    if not population:
        _center_text(surface, "Evaluated specimens appear here", rect, _font(13), MUTED)
        return
    _draw_population_trails(surface, rect, population, result, playback_position, point, palette)
    draw_order = sorted(population, key=lambda specimen: result is not None and specimen.candidate == result.candidate)
    for specimen in draw_order:
        if not specimen.path:
            continue
        focused = result is not None and specimen.candidate == result.candidate
        dimmed = result is not None and not focused
        color = family_color(specimen.family_name)
        if dimmed:
            color = tuple(round(COURSE[i] + (color[i] - COURSE[i]) * 0.12) for i in range(3))
        last_index = _population_path_index(specimen, playback_position)
        position = specimen.path[last_index]
        dead = playback_position >= specimen.steps and specimen.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL)
        marker_color = color
        if focused:
            heading = specimen.path_headings[last_index]
            for ray_index in specimen.genome.ray_angles:
                ray = sensed_ray(specimen.map_definition.course, position, heading + ray_index, specimen.sensor_config.ray_length,
                                 specimen.map_definition.waypoints[-1] if specimen.goal_platform_enabled else None)
                pygame.draw.line(surface, GREEN if ray.hit_label == GOAL_LABEL else AMBER if ray.hit else RAY_MISS, point(position), point(ray.end), 2 if ray.hit else 1)
                if ray.hit:
                    pygame.draw.circle(surface, GREEN if ray.hit_label == GOAL_LABEL else AMBER, point(ray.end), 2)
        center = point(position)
        radius = max(3, round(AGENT_RADIUS * scale))
        pygame.draw.circle(surface, BG, center, radius + 2)
        pygame.draw.circle(surface, marker_color, center, radius)
        if dead and not dimmed:
            pygame.draw.circle(surface, CORAL, center, radius + 2, 2)
            pygame.draw.line(surface, BG, (center[0]-3, center[1]-3), (center[0]+3, center[1]+3), 2)
            pygame.draw.line(surface, BG, (center[0]-3, center[1]+3), (center[0]+3, center[1]-3), 2)
        if focused:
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


def _draw_generation_fuel(surface, rect, fonts, summaries) -> None:
    _text(surface, "Generation fuel · per specimen average", (rect.x + 16, rect.y + 8), fonts["section"])
    series = (
        ("Spent", "mean_fuel_consumed", AMBER),
        ("Regained", "mean_fuel_recharged", GREEN),
        ("Remaining", "mean_fuel_remaining", SECONDARY),
        ("Detector use", "mean_detector_fuel_consumed", CORAL),
    )
    for index, (label, _, color) in enumerate(series):
        _text(surface, label, (rect.x + 16 + index * 100, rect.y + 34), fonts["small"], color)
    plot = pygame.Rect(rect.x + 48, rect.y + 60, rect.width - 68, max(30, rect.height - 84))
    maximum = _chart_maximum(getattr(summary, field) for summary in summaries for _, field, _ in series)
    for fraction in (0, 0.5, 1):
        y = round(plot.bottom - plot.height * fraction)
        pygame.draw.line(surface, EDGE, (plot.x, y), (plot.right, y), 1)
        _text(surface, f"{maximum * fraction:.3g}", (rect.x + 8, y - 7), fonts["small"], MUTED)
    for _, field, color in series:
        points = [
            (round(plot.x + (index / (len(summaries) - 1) if len(summaries) > 1 else 0.5) * plot.width),
             round(plot.bottom - getattr(summary, field) / maximum * plot.height))
            for index, summary in enumerate(summaries)
        ]
        if len(points) > 1:
            pygame.draw.lines(surface, color, False, points, 2)
        for position in points:
            pygame.draw.circle(surface, color, position, 3)
    if summaries:
        _text(surface, str(summaries[0].generation), (plot.x, plot.bottom + 4), fonts["small"], MUTED)
        _text(surface, str(summaries[-1].generation), (plot.right - 16, plot.bottom + 4), fonts["small"], MUTED)
    else:
        _center_text(surface, "Fuel data appears after a complete generation", plot, fonts["small"], MUTED)


def _population_candidate_at(layout: Layout, position: tuple[int, int], state: TrainingViewState) -> int | None:
    rects = _population_view_rects(layout)
    roster = state.population_results.get(state.view_generation, []) if state.population_results else []
    area = rects["roster_list"]
    if not area.collidepoint(position):
        return None
    col_width = (area.width - 8) // 2
    row_height = 76
    row_gap = 6
    col = min(1, max(0, (position[0] - area.x) // (col_width + 8)))
    row = state.population_scroll + (position[1] - area.y) // (row_height + row_gap)
    result_index = row * 2 + col
    if 0 <= result_index < len(roster):
        cell_y = area.y + (row - state.population_scroll) * (row_height + row_gap)
        cell_x = area.x + col * (col_width + 8)
        if pygame.Rect(cell_x, cell_y, col_width, row_height).collidepoint(position):
            return roster[result_index].candidate
    return None


def _population_more_rects(layout, state):
    area = _population_view_rects(layout)["roster_list"]
    results = (state.population_results or {}).get(state.view_generation, [])
    width = (area.width - 8) // 2
    visible_rows = max(1, (area.height + 6) // 82)
    return {
        item.candidate: pygame.Rect(area.x + (index % 2) * (width + 8) + width - 30,
                                    area.y + (index // 2 - state.population_scroll) * 82 + 4, 24, 20)
        for index, item in enumerate(results)
        if state.population_scroll <= index // 2 < state.population_scroll + visible_rows
    }


def _open_specimen_inspector(state, candidate):
    result = next((item for item in (state.population_results or {}).get(state.view_generation, []) if item.candidate == candidate), None)
    if result is None:
        return
    summary = next((item for item in state.summaries or [] if item.generation == state.view_generation), None)
    protected = set(getattr(summary, "protected_candidates", ())) if summary else set()
    selection = "Not selected yet" if summary is None else "Protected" if candidate in protected else "Selected as parent" if candidate in summary.survivor_candidates else "Purged from parent pool"
    state.inspector = SpecimenInspector(result, state.playback_position, selection)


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
    generations = sorted(state.population_results or {})
    generation_count = max(1, state.current_generation, max(generations, default=1))
    state.view_generation = max(1, min(generation_count, state.view_generation))
    results = (state.population_results or {}).get(state.view_generation, [])
    state.selected_candidate = max(1, min(max(1, len(results)), state.selected_candidate))
    selected = None if state.all_specimens else next((item for item in results if item.candidate == state.selected_candidate), None)

    _text(surface, "Population path", (map_panel.x + 16, map_panel.y + 16), fonts["section"])
    _draw_control_button(surface, rects["generation_previous"], "‹", fonts, mouse, focus, "generation_previous", enabled=state.view_generation > 1)
    _text(surface, f"Gen {state.view_generation} / {state.generation_limit}", (map_panel.x + 196, map_panel.y + 18), fonts["small"], SECONDARY)
    _draw_control_button(surface, rects["generation_next"], "›", fonts, mouse, focus, "generation_next", enabled=state.view_generation < generation_count)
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
        _text(surface, f"{selected.codename}", (map_panel.right - 292, map_panel.y + 18), fonts["small"], CORAL if status == "Dead" else SECONDARY)
    else:
        _text(surface, f"All specimens - {len(results)} evaluated", (map_panel.right - 192, map_panel.y + 18), fonts["small"], SECONDARY)

    _draw_control_button(surface, rects["agent_previous"], "Previous", fonts, mouse, focus, "agent_previous", enabled=state.selected_candidate > 1)
    _draw_control_button(surface, rects["playback"], "Pause" if state.playback_playing else "Play", fonts, mouse, focus, "playback", enabled=bool(results))
    _draw_control_button(surface, rects["agent_next"], "Next", fonts, mouse, focus, "agent_next", enabled=state.selected_candidate < len(results))
    _draw_control_button(surface, rects["slower"], "Slower", fonts, mouse, focus, "slower", enabled=state.playback_rate > 0.125)
    _draw_control_button(surface, rects["faster"], "Faster", fonts, mouse, focus, "faster", enabled=state.playback_rate < PLAYBACK_SPEEDS[-1])
    _text(surface, f"{state.playback_rate:.3g}×", (map_panel.x + 448, map_panel.y + 54), fonts["small"], MUTED)
    _draw_control_button(surface, rects["all_specimens"], "All specimens" if not state.all_specimens else "All selected", fonts, mouse, focus, "all_specimens")
    map_rect = pygame.Rect(map_panel.x + 16, map_panel.y + 124, map_panel.width - 32, map_panel.height - 140)
    _draw_population_map(surface, map_rect, selected, results, state.playback_position)
    fuel_strip = pygame.Rect(map_panel.x + 16, map_panel.y + 84, map_panel.width - 32, 32)
    pygame.draw.rect(surface, SURFACE, fuel_strip, border_radius=6)
    if selected:
        percent = fuel / config.capacity * 100.0
        _text(surface, f"Fuel {fuel:.1f}/{config.capacity:g} ({percent:.0f}%) | Rays {len(selected.genome.ray_angles)}", (fuel_strip.x + 12, fuel_strip.y + 8), fonts["number"], TEXT)
        gauge = pygame.Rect(fuel_strip.x + 324, fuel_strip.y + 12, max(40, fuel_strip.width - 514), 8)
        pygame.draw.rect(surface, EDGE, gauge, border_radius=4)
        fill = round(gauge.width * max(0.0, min(1.0, percent / 100.0)))
        if fill:
            pygame.draw.rect(surface, GREEN if percent > 25 else CORAL, (gauge.x, gauge.y, fill, gauge.height), border_radius=4)
        charging = f"Recharge +{charge_rate:.1f}/s" if charge_rate and status != "Dead" else "No recharge"
        _text(surface, charging, (fuel_strip.right - 168, fuel_strip.y + 8), fonts["small"], GREEN if charge_rate and status != "Dead" else SECONDARY)
    else:
        _text(surface, "Select a specimen in the grid to inspect its fuel", (fuel_strip.x + 12, fuel_strip.y + 8), fonts["body"], SECONDARY)


    dead_count = sum(state.playback_position >= item.steps and item.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL) for item in results)
    living_count = len(results) - dead_count
    _text(surface, f"Population · {state.population_size}", (roster_panel.x + 16, roster_panel.y + 16), fonts["section"])
    summary = next((item for item in state.summaries or [] if item.generation == state.view_generation), None)
    survivors = set(summary.survivor_candidates) if summary else set()
    _text(surface, f"Alive {living_count} | Dead {dead_count} | Parents {len(survivors)}", (roster_panel.x + 16, roster_panel.y + 50), fonts["small"], SECONDARY)

    family_counts: dict[str, int] = {}
    for item in results:
        family_counts[item.family_name] = family_counts.get(item.family_name, 0) + 1
    review_rect = rects["review_generation"]
    _draw_control_button(surface, review_rect, "Review gen", fonts, mouse, focus, "review_generation")
    bar = rects["family_bar"]
    family_range = f"{state.family_scroll + 1}-{min(len(family_counts), state.family_scroll + bar.width)}/{len(family_counts)} wheel" if len(family_counts) > bar.width else f"{len(family_counts)} families"
    family_title = f"G{state.view_generation} families {family_range}"
    title_width = max(0, review_rect.x - bar.x - 8)
    _text(surface, _fitted_text(family_title, fonts["small"], title_width), (bar.x, bar.y - 22), fonts["small"], SECONDARY)
    if family_counts:
        from .family_bar import draw_family_bar
        max_scroll = max(0, len(family_counts) - bar.width)
        state.family_scroll = max(0, min(max_scroll, state.family_scroll))
        draw_family_bar(surface, bar, family_counts, scroll=state.family_scroll, mouse=mouse)

    area = rects["roster_list"]
    pygame.draw.rect(surface, SURFACE, area, border_radius=6)
    cell_width = (area.width - 8) // 2
    row_height, row_gap = 76, 6
    total_rows = (len(results) + 1) // 2
    visible_rows = max(1, (area.height + row_gap) // (row_height + row_gap))
    state.population_scroll = max(0, min(state.population_scroll, max(0, total_rows - visible_rows)))
    clip = surface.get_clip()
    surface.set_clip(area)
    for index, item in enumerate(results):
        row, col = divmod(index, 2)
        if not state.population_scroll <= row < state.population_scroll + visible_rows:
            continue
        card = pygame.Rect(area.x + col * (cell_width + 8), area.y + (row - state.population_scroll) * (row_height + row_gap), cell_width, row_height)
        is_selected = not state.all_specimens and item.candidate == state.selected_candidate
        identity = family_color(item.family_name)
        intensity = 0.48 if is_selected else 0.28
        card_color = tuple(round(BG[i] + (identity[i] - BG[i]) * intensity) for i in range(3))
        border_color = tuple(round(BG[i] + (identity[i] - BG[i]) * 0.65) for i in range(3))
        pygame.draw.rect(surface, card_color, card, border_radius=6)
        pygame.draw.rect(surface, AMBER if is_selected else border_color, card, width=1, border_radius=6)
        ended = state.playback_position >= item.steps
        dead = ended and item.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL)
        outcome_color = CORAL if dead else GREEN if ended and item.outcome is Outcome.SUCCESS else SECONDARY
        codename = short_family_name(item.family_name)
        while fonts["small"].size(codename)[0] > card.width - 48 and len(codename) > 5:
            codename = codename[:-4] + "..."
        _text(surface, codename, (card.x + 8, card.y + 6), fonts["small"], TEXT)
        _text(surface, f"G{item.generation:02d}-{item.candidate:02d} | {len(item.genome.ray_angles)} rays", (card.x + 8, card.y + 26), fonts["small"], SECONDARY)
        _text(surface, f"{item.fitness:.1f} fit", (card.x + 8, card.y + 60), fonts["small"], MUTED)
        life_state = f"Dead: {item.outcome.value}" if dead else item.outcome.value.title() if ended else "Alive - Moving"
        _text(surface, life_state, (card.x + 8, card.y + 46), fonts["small"], outcome_color)
        if summary and state.playback_position >= max((entry.steps for entry in results), default=0):
            retained = item.candidate in survivors
            protected = item.candidate in set(getattr(summary, "protected_candidates", ()))
            status_label = "Protected" if protected else "Parent" if retained else "Purged"
            status_color = GREEN if protected else AMBER if retained else MUTED
            _text(surface, status_label, (card.right - fonts["small"].size(status_label)[0] - 8, card.y + 60), fonts["small"], status_color)
    for candidate, more_rect in _population_more_rects(Layout.for_size(*surface.get_size()), state).items():
        hover = more_rect.collidepoint(mouse)
        pygame.draw.rect(surface, EDGE_LIGHT if hover else SURFACE, more_rect, border_radius=4)
        for offset in (-5, 0, 5):
            pygame.draw.circle(surface, TEXT if hover else SECONDARY, (more_rect.centerx + offset, more_rect.centery), 1)
    surface.set_clip(clip)
    if total_rows > visible_rows:
        track = pygame.Rect(area.right - 4, area.y + 4, 3, area.height - 8)
        thumb_height = max(18, round(track.height * visible_rows / total_rows))
        thumb_y = track.y + round((track.height - thumb_height) * state.population_scroll / max(1, total_rows - visible_rows))
        pygame.draw.rect(surface, EDGE_LIGHT, pygame.Rect(track.x, thumb_y, track.width, thumb_height), border_radius=2)
    _text(surface, "Wheel to scroll · click an agent to inspect", (area.x, area.bottom + 4), fonts["small"], MUTED)


def _advance_population_playback(state: TrainingViewState, elapsed: float) -> None:
    if not state.playback_playing:
        return
    results = (state.population_results or {}).get(state.view_generation, [])
    if not results:
        # The worker can still be evaluating this generation; keep playback queued.
        return
    generation_complete = any(item.generation == state.view_generation for item in state.summaries or [])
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
    if state.follow_generations and state.playback_position < end_step + hold_steps:
        return
    next_generation = state.view_generation + 1
    if state.follow_generations and next_generation in (state.population_results or {}):
        state.view_generation = next_generation
        state.selected_candidate = 1
        state.population_scroll = 0
        state.family_scroll = 0
        state.playback_position = 0.0
    elif not _training_active(state) or not state.follow_generations:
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
    if state.seed_message and not state.seed_save_open and not state.seed_dropdown_open:
        detail += " | " + state.seed_message
    _text(surface, _fitted_text(detail, fonts["small"], rect.width - 48), (left, rect.y + 80), fonts["small"], status_color)
    pygame.draw.line(surface, EDGE, (left, rect.y + 108), (rect.right - 24, rect.y + 108), 1)

    controls = pygame.Rect(rect.x + 16, rect.y + 124, rect.width - 32, 84)
    _panel(surface, controls, fill=RAISED, radius=8)
    control_rects = _training_rects(layout)
    active = _training_active(state)
    label_y = controls.y + 10
    _text(surface, "Seed", (control_rects["seed"].x, label_y), fonts["small"], SECONDARY)
    _text(surface, "Population", (control_rects["population"].x, label_y), fonts["small"], SECONDARY)
    _text(surface, "Generation limit", (control_rects["generations"].x, label_y), fonts["small"], SECONDARY)
    _text(surface, "Run", (control_rects["start"].x, label_y), fonts["small"], SECONDARY)

    seed_rect = control_rects["seed"]
    seed_hover = seed_rect.collidepoint(mouse) and not active
    pygame.draw.rect(surface, SURFACE, seed_rect, border_radius=8)
    pygame.draw.rect(
        surface,
        AMBER if state.editing_seed or focus == ("training", "seed") else EDGE_LIGHT if seed_hover else EDGE,
        seed_rect,
        width=1,
        border_radius=8,
    )
    seed_display = _fitted_text(state.seed_text + ("|" if state.editing_seed else ""), fonts["number"], seed_rect.width - 20)
    _text(surface, seed_display, (seed_rect.x + 10, seed_rect.y + 7), fonts["number"], TEXT if not active else MUTED)
    if focus == ("training", "seed"):
        pygame.draw.rect(surface, SECONDARY, seed_rect.inflate(4, 4), width=2, border_radius=10)

    _text(surface, "Saved seeds", (control_rects["saved_seeds"].x, label_y), fonts["small"], SECONDARY)
    save_rect = control_rects["seed_save"]
    _draw_control_button(surface, save_rect, "", fonts, mouse, focus, "seed_save")
    icon = pygame.Rect(save_rect.x + 8, save_rect.y + 8, 16, 16)
    pygame.draw.rect(surface, SECONDARY, icon, 1, border_radius=2)
    pygame.draw.rect(surface, SECONDARY, (icon.x + 4, icon.y, 8, 6), 1)
    pygame.draw.rect(surface, SECONDARY, (icon.x + 3, icon.y + 10, 10, 6), 1)
    dropdown_label = _fitted_text(state.seed_label, fonts["small"], control_rects["saved_seeds"].width - 30)
    _draw_control_button(surface, control_rects["saved_seeds"], dropdown_label, fonts, mouse, focus, "saved_seeds", enabled=not active)
    arrow = control_rects["saved_seeds"]
    pygame.draw.polygon(surface, SECONDARY if not active else MUTED, [(arrow.right - 14, arrow.y + 14), (arrow.right - 6, arrow.y + 14), (arrow.right - 10, arrow.y + 18)])
    if save_rect.collidepoint(mouse):
        _text(surface, "Save seed", (save_rect.x - 10, save_rect.bottom + 4), fonts["small"], SECONDARY)

    for field, key, value in (
        ("population", "population", state.population_size),
        ("generations", "generations", state.generation_limit),
    ):
        field_rect = control_rects[key]
        hover = field_rect.collidepoint(mouse) and not active
        pygame.draw.rect(surface, SURFACE, field_rect, border_radius=8)
        pygame.draw.rect(
            surface,
            AMBER if state.editing_field == field or focus == ("training", field) else EDGE_LIGHT if hover else EDGE,
            field_rect,
            width=1,
            border_radius=8,
        )
        display = state.field_text if state.editing_field == field else str(value)
        _text(surface, _fitted_text(display + ("|" if state.editing_field == field else ""), fonts["number"], field_rect.width - 20), (field_rect.x + 10, field_rect.y + 7), fonts["number"], TEXT if not active else MUTED)

    if active:
        _draw_control_button(surface, control_rects["stop"], "Stop", fonts, mouse, focus, "stop")
    else:
        _draw_control_button(surface, control_rects["start"], "Start run", fonts, mouse, focus, "start")
    _draw_control_button(
        surface,
        control_rects["replay"],
        "Replay best",
        fonts,
        mouse,
        focus,
        "replay",
        enabled=state.best_episode is not None,
    )

    _draw_control_button(surface, control_rects["fuel_settings"], "Run settings", fonts, mouse, focus, "fuel_settings", enabled=not active)

    metric_rect = pygame.Rect(rect.x + 16, rect.y + 220, rect.width - 32, 72)
    _panel(surface, metric_rect, fill=RAISED, radius=8)
    last_summary = state.summaries[-1] if state.summaries else None
    metric_values = (
        ("Completed episodes", str(state.episodes_completed) if state.run else "—"),
        ("Generations complete", str(state.generations_completed) if state.run else "—"),
        ("Best fitness", f"{state.best_episode.fitness:.1f}" if state.best_episode else "—"),
        ("Mean detectors", f"{last_summary.mean_ray_count:.1f}" if last_summary else "--"),
    )
    cell_width = metric_rect.width // len(metric_values)
    for index, (label, value) in enumerate(metric_values):
        x = metric_rect.x + index * cell_width + 16
        if index:
            pygame.draw.line(
                surface,
                EDGE,
                (metric_rect.x + index * cell_width, metric_rect.y + 12),
                (metric_rect.x + index * cell_width, metric_rect.bottom - 12),
                1,
            )
        _text(surface, label, (x, metric_rect.y + 10), fonts["small"], SECONDARY)
        _text(surface, value, (x, metric_rect.y + 34), fonts["number"], TEXT)

    body_y = rect.y + 308
    body_height = rect.bottom - 20 - body_y
    body_left = rect.x + 16
    body_width = rect.width - 32
    gap = 16
    chart_width = int((body_width - gap) * 0.62)
    chart = pygame.Rect(body_left, body_y, chart_width, body_height)
    details = pygame.Rect(chart.right + gap, body_y, body_width - chart_width - gap, body_height)
    if state.population_view:
        _draw_population_workspace(surface, _population_view_rects(layout), fonts, mouse, focus, state)
        _draw_control_button(
            surface, _population_view_rects(layout)["view"], "Fitness trends", fonts, mouse, focus, "view"
        )
        return
    _panel(surface, chart, fill=RAISED, radius=8)
    view_rect = control_rects["view"]
    _draw_control_button(surface, view_rect, "Fitness trends" if state.population_view else "Population map", fonts, mouse, focus, "view")
    _text(surface, "Fitness by generation", (chart.x + 16, chart.y + 14), fonts["section"])
    _text(surface, "Best", (chart.x + 16, chart.y + 40), fonts["small"], AMBER)
    _text(surface, "Median", (chart.x + 64, chart.y + 40), fonts["small"], GREEN)
    fitness_height = chart.height // 2
    plot = pygame.Rect(chart.x + 44, chart.y + 54, chart.width - 60, max(30, fitness_height - 80))
    if not state.population_view:
        pygame.draw.line(surface, EDGE_LIGHT, plot.bottomleft, plot.bottomright, 1)
        pygame.draw.line(surface, EDGE_LIGHT, plot.topleft, plot.bottomleft, 1)
        for fraction in (0.25, 0.5, 0.75):
            y = round(plot.bottom - plot.height * fraction)
            pygame.draw.line(surface, EDGE, (plot.x, y), (plot.right, y), 1)

    summaries = state.summaries or []
    if summaries and not state.population_view:
        maximum = _chart_maximum(value for summary in summaries for value in (summary.best_fitness, summary.median_fitness))
        for fraction in (0, .5, 1):
            _text(surface, f"{maximum * fraction:.3g}", (chart.x + 8, round(plot.bottom - plot.height * fraction) - 7), fonts["small"], MUTED)
        points = []
        for index, summary in enumerate(summaries):
            x_fraction = 0.5 if len(summaries) == 1 else index / (len(summaries) - 1)
            y_fraction = summary.best_fitness / maximum
            points.append((round(plot.x + x_fraction * plot.width), round(plot.bottom - y_fraction * plot.height)))
        if len(points) > 1:
            pygame.draw.lines(surface, AMBER, False, points, 2)
        for point in points:
            pygame.draw.circle(surface, AMBER, point, 4)
        median_points = []
        for index, summary in enumerate(summaries):
            x_fraction = 0.5 if len(summaries) == 1 else index / (len(summaries) - 1)
            median_points.append((round(plot.x + x_fraction * plot.width), round(plot.bottom - summary.median_fitness / maximum * plot.height)))
        if len(median_points) > 1:
            pygame.draw.lines(surface, GREEN, False, median_points, 2)
        for point in median_points:
            pygame.draw.circle(surface, GREEN, point, 3)
        _text(surface, f"{summaries[0].generation}", (plot.x, plot.bottom + 4), fonts["small"], MUTED)
        _text(surface, f"{summaries[-1].generation}", (plot.right - 16, plot.bottom + 4), fonts["small"], MUTED)
    elif not state.population_view:
        _center_text(
            surface,
            "A complete generation will appear here",
            plot.inflate(-12, -12),
            fonts["body"],
            MUTED,
        )

    fuel_rect = pygame.Rect(chart.x, chart.y + fitness_height, chart.width, chart.height - fitness_height)
    pygame.draw.line(surface, EDGE, (chart.x + 16, fuel_rect.y), (chart.right - 16, fuel_rect.y), 1)
    if state.show_family_trends:
        state.family_history.update(state.population_results or {}, summaries)
        state.family_history.draw(surface, fuel_rect, fonts, mouse)
    else:
        _draw_generation_fuel(surface, fuel_rect, fonts, summaries)
    _draw_control_button(surface, control_rects["family_trends"], "Show fuel" if state.show_family_trends else "Families", fonts, mouse, focus, "family_trends")

    _panel(surface, details, fill=RAISED, radius=8)
    _text(surface, "Latest generation", (details.x + 16, details.y + 14), fonts["section"])
    if last_summary is None:
        _text(surface, "No complete generation yet.", (details.x + 16, details.y + 50), fonts["body"], MUTED)
    else:
        _text(surface, f"Generation {last_summary.generation}", (details.x + 16, details.y + 48), fonts["body"])
        _text(surface, f"Goal reached  {last_summary.success_count}", (details.x + 16, details.y + 78), fonts["small"], SECONDARY)
        _text(surface, f"Collisions  {last_summary.collision_count}", (details.x + 16, details.y + 100), fonts["small"], SECONDARY)
        _text(surface, f"Out of fuel  {last_summary.out_of_fuel_count}", (details.x + 16, details.y + 122), fonts["small"], SECONDARY)
        _text(surface, f"Timeouts  {last_summary.timeout_count}", (details.x + 16, details.y + 144), fonts["small"], SECONDARY)
        _text(surface, f"Median fitness  {last_summary.median_fitness:.1f}", (details.x + 16, details.y + 166), fonts["small"], SECONDARY)
        bar = pygame.Rect(details.x + 16, details.y + 188, details.width - 32, 8)
        pygame.draw.rect(surface, SURFACE, bar, border_radius=4)
        total = max(1, last_summary.success_count + last_summary.collision_count + last_summary.out_of_fuel_count + last_summary.timeout_count)
        success_width = round(bar.width * last_summary.success_count / total)
        collision_width = round(bar.width * last_summary.collision_count / total)
        fuel_width = round(bar.width * last_summary.out_of_fuel_count / total)
        if success_width:
            pygame.draw.rect(surface, GREEN, pygame.Rect(bar.x, bar.y, success_width, bar.height), border_radius=4)
        if collision_width:
            pygame.draw.rect(surface, CORAL, pygame.Rect(bar.x + success_width, bar.y, collision_width, bar.height))
        if fuel_width:
            pygame.draw.rect(surface, AMBER, pygame.Rect(bar.x + success_width + collision_width, bar.y, fuel_width, bar.height))
        timeout_width = bar.width - success_width - collision_width - fuel_width
        if timeout_width:
            pygame.draw.rect(surface, MUTED, pygame.Rect(bar.right - timeout_width, bar.y, timeout_width, bar.height), border_radius=4)

    separator_y = details.y + max(204, details.height // 2)
    pygame.draw.line(surface, EDGE, (details.x + 16, separator_y), (details.right - 16, separator_y), 1)
    _text(surface, "Best evaluated policy", (details.x + 16, separator_y + 12), fonts["section"])
    if state.best_episode is None:
        _text(surface, "No evaluated policy yet.", (details.x + 16, separator_y + 42), fonts["small"], MUTED)
    else:
        best = state.best_episode
        _text(surface, f"Generation {best.generation} · {best.outcome.value.title()}", (details.x + 16, separator_y + 42), fonts["small"], SECONDARY)
        _text(surface, f"Fitness {best.fitness:.1f} · {best.steps} steps", (details.x + 16, separator_y + 64), fonts["small"], TEXT)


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


def _draw(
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
            _draw_fuel_settings(surface, layout, fonts, mouse, focus, training_state)
        _draw_seed_overlay(surface, layout, fonts, mouse, focus, training_state)
        if training_state.inspector is not None:
            training_state.inspector.draw(surface, fonts, mouse)
        if training_state.generation_review is not None:
            training_state.generation_review.draw(surface, layout, fonts, mouse, focus)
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


def _run_app() -> None:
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
    accumulator = 0.0
    paused = False
    speed_index = PLAYBACK_SPEEDS.index(1.0)
    running = True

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
        if target == "seed_save":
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
            results = list((training_state.population_results or {}).get(generation, ()))
            summary = next((item for item in training_state.summaries or () if item.generation == generation), None)
            training_state.generation_review = GenerationReviewView(
                results, summary=summary, generation=generation
            )
            focus = ("training", target)
        elif target == "family_trends":
            training_state.show_family_trends = not training_state.show_family_trends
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
        elif target in ("population", "generations", *RUN_FIELDS):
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
            training_state.follow_generations = False
            maximum = max(training_state.current_generation, max((training_state.population_results or {}).keys(), default=1))
            delta = -1 if target == "generation_previous" else 1
            training_state.view_generation = max(1, min(maximum, training_state.view_generation + delta))
            training_state.selected_candidate = 1
            training_state.population_scroll = 0
            training_state.family_scroll = 0
            training_state.playback_position = 0.0
            training_state.playback_playing = False
            focus = ("training", target)
        elif target in ("agent_previous", "agent_next"):
            results = (training_state.population_results or {}).get(training_state.view_generation, [])
            delta = -1 if target == "agent_previous" else 1
            training_state.selected_candidate = max(1, min(max(1, len(results)), training_state.selected_candidate + delta))
            selected = next((item for item in results if item.candidate == training_state.selected_candidate), None)
            training_state.playback_position = 0.0
            training_state.all_specimens = False
            training_state.playback_playing = False
            focus = ("training", target)
        elif target == "all_specimens":
            training_state.all_specimens = True
            training_state.playback_position = 0.0
            training_state.playback_playing = True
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
            training_state.playback_playing = training_state.population_view

    while running:
        elapsed = clock.tick(60) / 1000.0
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
        mouse = pygame.mouse.get_pos()
        layout = Layout.for_size(*screen.get_size())

        for event in pygame.event.get():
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
                    running = False
                elif event.key == pygame.K_TAB:
                    items = _focus_items(page, training_state)
                    index = items.index(focus) if focus in items else -1
                    step = -1 if event.mod & pygame.KMOD_SHIFT else 1
                    focus = items[(index + step) % len(items)]
                elif (event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) or (event.key == pygame.K_SPACE and focus is not None and focus[0] in ("compare", "runs"))) and focus is not None:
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
                if page == "training" and training_state.population_view:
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
                            (key for key, rect in _training_rects(layout).items() if rect.collidepoint(event.pos) and (key != "family_trends" or not training_state.population_view)),
                            None,
                        )
                        if training_state.population_view:
                            selected_control = next(
                                (key for key, rect in _population_view_rects(layout).items() if key not in ("map", "roster", "roster_list", "family_bar") and rect.collidepoint(event.pos)),
                                selected_control,
                            )
                        if selected_control == "start" and _training_active(training_state):
                            selected_control = "stop"
                        if selected_control is not None:
                            activate_training_control(selected_control)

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

        _draw(
            screen,
            episode,
            page,
            fonts,
            mouse,
            focus,
            paused,
            PLAYBACK_SPEEDS[speed_index],
            training_state,
            map_editor,
            comparison_state,
            runs_view,
        )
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
