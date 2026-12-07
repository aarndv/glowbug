"""Pygame UI for the current course demo and future Glowbug views."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, sin

import pygame

from .geometry import Vec2
from .simulation import (
    AGENT_RADIUS,
    ARENA_HEIGHT,
    ARENA_WIDTH,
    FIXED_STEP,
    SENSOR_RANGE,
    Episode,
    Outcome,
    Scenario,
)

INITIAL_SIZE = (1360, 720)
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

NAV_ITEMS = (
    ("course", "Course"),
    ("training", "Training"),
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
        "Baseline runs are not available in this build",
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


def _font(size: int, *, mono: bool = False) -> pygame.font.Font:
    return pygame.font.SysFont("consolas" if mono else "segoeui", size)


def _make_fonts() -> dict[str, pygame.font.Font]:
    return {
        "brand": _font(22),
        "title": _font(24),
        "section": _font(16),
        "body": _font(14),
        "small": _font(12),
        "number": _font(14, mono=True),
    }


def _text(
    surface: pygame.Surface,
    value: str,
    position: tuple[int, int],
    font: pygame.font.Font,
    color: tuple[int, int, int] = TEXT,
) -> pygame.Rect:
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


def _focus_items(page: str) -> tuple[tuple[str, str], ...]:
    items = [("nav", key) for key, _ in NAV_ITEMS]
    if page == "course":
        items.extend(("scenario", scenario.value) for scenario in Scenario)
        items.append(("restart", "restart"))
    return tuple(items)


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


def _draw_course(
    surface: pygame.Surface,
    episode: Episode,
    fonts: dict[str, pygame.font.Font],
    layout: Layout,
) -> None:
    _panel(surface, layout.course_rect)
    _text(surface, "Course", (layout.course_rect.x + 16, layout.course_rect.y + 12), fonts["section"])
    _text(surface, "900 × 650 px", (layout.course_rect.right - 112, layout.course_rect.y + 14), fonts["small"], SECONDARY)

    world = layout.world_rect
    pygame.draw.rect(surface, COURSE, world, border_radius=8)

    # The course and the agent's traveled path carry the visual detail;
    # there is no decorative grid competing with either one.
    bounds = episode.course.bounds
    pygame.draw.rect(surface, EDGE_LIGHT, layout.rect(bounds.x, bounds.y, bounds.width, bounds.height), width=2)

    for label, obstacle in episode.course.obstacles:
        obstacle_rect = layout.rect(obstacle.x, obstacle.y, obstacle.width, obstacle.height)
        pygame.draw.rect(surface, OBSTACLE, obstacle_rect, border_radius=4)
        _center_text(
            surface,
            label,
            obstacle_rect,
            fonts["small"],
            SECONDARY,
        )

    start = (90.0, 300.0) if episode.scenario is Scenario.COLLISION else (80.0, 550.0)
    start_point = layout.point(start)
    goal_point = layout.point((820.0, 550.0))
    pygame.draw.circle(surface, SECONDARY, start_point, max(4, round(6 * layout.world_scale)), 2)
    pygame.draw.circle(surface, AMBER, goal_point, max(8, round(10 * layout.world_scale)), 2)
    _text(surface, "Start", (start_point[0] - 18, start_point[1] + 12), fonts["small"], SECONDARY)
    _text(surface, "Goal", (goal_point[0] - 16, goal_point[1] + 12), fonts["small"], AMBER)

    if len(episode.path) > 1:
        points = [layout.point(point) for point in episode.path]
        pygame.draw.lines(surface, AMBER, False, points, max(2, round(3 * layout.world_scale)))

    position = layout.point(episode.position)
    for reading in episode.sensors():
        end = layout.point(reading.result.end)
        ray_color = AMBER if reading.result.hit else RAY_MISS
        pygame.draw.line(surface, ray_color, position, end, 2 if reading.result.hit else 1)
        if reading.result.hit:
            pygame.draw.circle(surface, ray_color, end, max(2, round(3 * layout.world_scale)))

    radius = max(7, round(AGENT_RADIUS * layout.world_scale))
    pygame.draw.circle(surface, BG, position, radius + 2)
    pygame.draw.circle(surface, AMBER, position, radius)
    eye = layout.point(
        (
            episode.position[0] + 5 * cos(episode.heading),
            episode.position[1] + 5 * sin(episode.heading),
        )
    )
    pygame.draw.circle(surface, BG, eye, max(2, round(2 * layout.world_scale)))

    legend_y = layout.course_rect.bottom - 24
    x = layout.course_rect.x + 16
    pygame.draw.line(surface, AMBER, (x, legend_y + 7), (x + 20, legend_y + 7), 2)
    _text(surface, "Agent path / sensor hit", (x + 28, legend_y), fonts["small"], SECONDARY)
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
    selected: Scenario,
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
        active = scenario is selected
        hovering = rect.collidepoint(mouse)
        fill = AMBER_DARK if active else HOVER if hovering else RAISED
        pygame.draw.rect(surface, fill, rect, border_radius=8)
        pygame.draw.rect(surface, AMBER if active else EDGE, rect, width=1, border_radius=8)
        label, shortcut = labels[scenario]
        _center_text(surface, label, pygame.Rect(rect.x, rect.y + 4, rect.width, 20), fonts["body"], TEXT if active else SECONDARY)
        _center_text(surface, shortcut, pygame.Rect(rect.x, rect.y + 22, rect.width, 14), fonts["small"], AMBER if active else MUTED)
        if focus == ("scenario", scenario.value):
            pygame.draw.rect(surface, SECONDARY, rect.inflate(4, 4), width=2, border_radius=10)


def _draw_bar(surface: pygame.Surface, rect: pygame.Rect, progress: float, color: tuple[int, int, int]) -> None:
    pygame.draw.rect(surface, RAISED, rect, border_radius=4)
    width = max(0, min(rect.width, round(rect.width * progress)))
    if width:
        pygame.draw.rect(surface, color, pygame.Rect(rect.x, rect.y, width, rect.height), border_radius=4)


def _draw_inspector(
    surface: pygame.Surface,
    episode: Episode,
    fonts: dict[str, pygame.font.Font],
    layout: Layout,
    mouse: tuple[int, int],
    focus: tuple[str, str] | None,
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

    _text(surface, "Episode", (left, panel.y + 12), fonts["title"])
    _text(surface, episode.scenario.value.replace("_", " ").title(), (left, panel.y + 42), fonts["small"], SECONDARY)

    status, status_color = _outcome(episode.outcome)
    row_y = panel.y + 76
    _text(surface, "Outcome", (left, row_y), fonts["small"], SECONDARY)
    _text(surface, status, (left + 88, row_y), fonts["body"], status_color)
    _text(surface, "Step", (left, row_y + 24), fonts["small"], SECONDARY)
    _text(surface, f"{episode.steps} / {episode.step_limit}", (left + 88, row_y + 24), fonts["number"], TEXT)

    divider_y = panel.y + 132
    pygame.draw.line(surface, EDGE, (left, divider_y), (right, divider_y), 1)
    _text(surface, "Scenario", (left, divider_y + 12), fonts["section"])
    _draw_mode_buttons(surface, layout, episode.scenario, fonts, mouse, focus)

    note_y = panel.y + 220
    if episode.scenario is Scenario.SCRIPTED:
        _text(surface, "The agent follows fixed waypoints. Rays are", (left, note_y), fonts["small"], TEXT)
        _text(surface, "displayed but do not control its movement.", (left, note_y + 20), fonts["small"], SECONDARY)
    elif episode.scenario is Scenario.COLLISION:
        _text(surface, "This demonstration approaches a barrier and", (left, note_y), fonts["small"], TEXT)
        _text(surface, "stops before the agent can pass through it.", (left, note_y + 20), fonts["small"], SECONDARY)
    else:
        _text(surface, "This stationary demonstration ends when the", (left, note_y), fonts["small"], TEXT)
        _text(surface, "episode step limit is reached.", (left, note_y + 20), fonts["small"], SECONDARY)

    budget_y = panel.y + 272
    _text(surface, "Episode limit", (left, budget_y), fonts["small"], SECONDARY)
    _draw_bar(
        surface,
        pygame.Rect(left, budget_y + 22, right - left, 8),
        episode.steps / episode.step_limit if episode.step_limit else 0.0,
        status_color,
    )

    readings_y = panel.y + 320
    pygame.draw.line(surface, EDGE, (left, readings_y), (right, readings_y), 1)
    _text(surface, "Sensor readings", (left, readings_y + 12), fonts["section"])
    _text(surface, f"{SENSOR_RANGE} px range · — means no hit", (left, readings_y + 36), fonts["small"], SECONDARY)

    readings = episode.sensors()
    sensor_top = readings_y + 64
    cell_width = (right - left - 16) // 2
    for index, reading in enumerate(readings):
        column = index % 2
        row = index // 2
        x = left + column * (cell_width + 16)
        y = sensor_top + row * 28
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

    footer_y = panel.bottom - 28
    _text(surface, "Select a scenario · Esc to quit", (left, footer_y), fonts["small"], SECONDARY)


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


def _draw_compare_preview(surface: pygame.Surface, layout: Layout, fonts: dict[str, pygame.font.Font]) -> None:
    left, top, right, bottom = _future_header(surface, layout, "compare", fonts)
    table = pygame.Rect(left, top, right - left, bottom - top)
    _panel(surface, table, fill=RAISED, radius=8)
    columns = (
        (table.x + 20, "Metric"),
        (table.x + table.width * 0.45, "Evolved"),
        (table.x + table.width * 0.67, "Random baseline"),
        (table.x + table.width * 0.88, "Budget"),
    )
    header_y = table.y + 20
    for x, label in columns:
        _text(surface, label, (int(x), header_y), fonts["small"], SECONDARY)
    pygame.draw.line(surface, EDGE, (table.x + 16, table.y + 48), (table.right - 16, table.y + 48), 1)
    metrics = ("Successes and rate", "Median fitness", "Steps to goal", "Collisions", "Timeouts", "Episodes and step limit")
    for index, metric in enumerate(metrics):
        y = table.y + 64 + index * 48
        _text(surface, metric, (table.x + 20, y), fonts["body"])
        for x, _ in columns[1:]:
            _text(surface, "—", (int(x), y), fonts["body"], MUTED)
        pygame.draw.line(surface, EDGE, (table.x + 16, y + 28), (table.right - 16, y + 28), 1)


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
) -> None:
    width, height = surface.get_size()
    layout = Layout.for_size(width, height)
    surface.fill(BG)
    _draw_header(surface, layout, page, fonts, mouse, focus)

    if page == "course":
        _draw_course(surface, episode, fonts, layout)
        _draw_inspector(surface, episode, fonts, layout, mouse, focus)
    elif page == "training":
        _draw_training_preview(surface, layout, fonts)
    elif page == "compare":
        _draw_compare_preview(surface, layout, fonts)
    else:
        _draw_runs_preview(surface, layout, fonts)


def _mode_at(point: tuple[int, int], layout: Layout) -> Scenario | None:
    for scenario, rect in _mode_rects(layout).items():
        if rect.collidepoint(point):
            return scenario
    return None


def _run_app() -> None:
    pygame.init()
    pygame.display.set_caption("Glowbug — Course")
    screen = pygame.display.set_mode(INITIAL_SIZE, pygame.RESIZABLE)
    clock = pygame.time.Clock()
    fonts = _make_fonts()
    episode = Episode()
    page = "course"
    focus: tuple[str, str] | None = ("nav", "course")
    accumulator = 0.0
    running = True

    while running:
        elapsed = min(clock.tick(60) / 1000.0, 0.1)
        accumulator += elapsed
        mouse = pygame.mouse.get_pos()
        layout = Layout.for_size(*screen.get_size())

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                size = (max(1120, event.w), max(720, event.h))
                screen = pygame.display.set_mode(size, pygame.RESIZABLE)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_TAB:
                    items = _focus_items(page)
                    index = items.index(focus) if focus in items else -1
                    step = -1 if event.mod & pygame.KMOD_SHIFT else 1
                    focus = items[(index + step) % len(items)]
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE) and focus is not None:
                    kind, target = focus
                    if kind == "nav":
                        page = target
                        accumulator = 0.0
                    elif kind == "scenario":
                        episode = Episode(Scenario(target))
                        page = "course"
                        accumulator = 0.0
                    elif kind == "restart":
                        episode.restart()
                        page = "course"
                        accumulator = 0.0
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    selected = {
                        pygame.K_1: Scenario.SCRIPTED,
                        pygame.K_2: Scenario.COLLISION,
                        pygame.K_3: Scenario.TIMEOUT,
                    }[event.key]
                    episode = Episode(selected)
                    page = "course"
                    accumulator = 0.0
                elif event.key == pygame.K_r:
                    episode.restart()
                    page = "course"
                    accumulator = 0.0
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                selected_page = next(
                    (key for key, rect in _nav_rects(layout).items() if rect.collidepoint(event.pos)),
                    None,
                )
                if selected_page is not None:
                    page = selected_page
                    focus = ("nav", selected_page)
                    accumulator = 0.0
                elif page == "course":
                    selected_scenario = _mode_at(event.pos, layout)
                    if selected_scenario is not None:
                        episode = Episode(selected_scenario)
                        focus = ("scenario", selected_scenario.value)
                        accumulator = 0.0
                    elif _restart_rect(layout).collidepoint(event.pos):
                        episode.restart()
                        focus = ("restart", "restart")
                        accumulator = 0.0

        if page == "course":
            while accumulator >= FIXED_STEP and not episode.terminal:
                episode.step()
                accumulator -= FIXED_STEP
        else:
            accumulator = 0.0

        if episode.terminal:
            accumulator = 0.0

        _draw(screen, episode, page, fonts, mouse, focus)
        pygame.display.flip()

    pygame.quit()


def main() -> None:
    try:
        _run_app()
    except KeyboardInterrupt:
        pygame.quit()
