"""Pygame map editor for creating and saving Glowbug courses."""

from __future__ import annotations

from dataclasses import replace
from math import ceil, hypot
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import pygame

from .geometry import Circle, Polygon, Rect, shape_clearance, shape_vertices
from .maps import (
    FoodNode,
    MAX_FOOD_NODES,
    MapDefinition,
    auto_route,
    builtin_maps,
    default_map,
    load_map,
    save_map,
    validate_map,
)
from .goal_drawing import draw_goal_platform
from .goal import PLATFORM_RADIUS
from .icons import draw_icon
from .simulation import AGENT_SPEED, FIXED_STEP
from .theme import (
    AMBER,
    AMBER_DARK,
    BG,
    CORAL,
    COURSE,
    EDGE,
    EDGE_LIGHT,
    GREEN,
    HOVER,
    MUTED,
    OBSTACLE,
    RADIUS_CARD,
    RADIUS_CONTROL,
    RADIUS_PANEL,
    RAISED,
    SECONDARY,
    SURFACE,
    TEXT,
    aa_circle,
    blend,
    draw_button,
    draw_icon_button,
    draw_panel,
)

AGENT_RADIUS = 12
MAX_POLYGON_VERTICES = 64
FOOD_COLOR = (64, 212, 168)
FOOD_CORE = AMBER


def _draw_editor_icon(
    surface: pygame.Surface,
    name: str,
    center: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    if name in ("Food", "food"):
        cx, cy = int(round(center[0])), int(round(center[1]))
        aa_circle(surface, color, (cx, cy), 6, width=1)
        aa_circle(surface, color, (cx, cy), 3)
        pygame.draw.line(surface, color, (cx, cy - 8), (cx, cy - 6), 1)
        pygame.draw.line(surface, color, (cx, cy + 6), (cx, cy + 8), 1)
        pygame.draw.line(surface, color, (cx - 8, cy), (cx - 6, cy), 1)
        pygame.draw.line(surface, color, (cx + 6, cy), (cx + 8, cy), 1)
        return
    draw_icon(surface, name, center, color)


class MapEditor:
    """Editable map draft. The owner receives a map only after successful validation."""

    TOOLS = ("Select", "Rectangle", "Circle", "Triangle", "Diamond", "Free draw", "Fill", "Start", "Goal", "Waypoint", "Food")
    ACTIONS = ("Auto route", "Undo", "Redo", "Delete", "Clear route", "New blank", "Built-in", "Load JSON", "Save JSON", "Use map")
    PALETTE = (OBSTACLE, (178, 99, 80), (104, 145, 112), (77, 132, 158), (172, 139, 73), (132, 116, 157))

    def __init__(self, definition: MapDefinition):
        self.draft = definition
        self.saved_definition = definition
        self.tool = "Select"
        self.selected_items: set[tuple[str, int | None]] = set()
        self._primary_selected: tuple[str, int | None] | None = None
        self._drag_start: tuple[float, float] | None = None
        self._drag_origin: tuple[float, float] | None = None
        self._drag_current: tuple[float, float] | None = None
        self._drag_target: tuple[str, int | None] | None = None
        self._drag_moved = False
        self._pending_narrow: tuple[str, int | None] | None = None
        self._marquee_start: tuple[int, int] | None = None
        self._marquee_current: tuple[int, int] | None = None
        self._marquee_additive = False
        self._buttons: dict[str, pygame.Rect] = {}
        self._tool_buttons: dict[str, pygame.Rect] = {}
        self._builtin_menu_open = False
        self._builtin_menu_rects: list[tuple[pygame.Rect, MapDefinition]] = []
        self._focus: tuple[str, str] | None = None
        self._focus_order: list[tuple[str, str]] = []
        self._canvas = pygame.Rect(0, 0, 1, 1)
        self.message = "Select a tool, then edit the course."
        self.message_error = False
        self._dialog_root: tk.Tk | None = None
        self._free_points: list[tuple[float, float]] = []
        self._edit_before: MapDefinition | None = None
        self._undo: list[MapDefinition] = []
        self._redo: list[MapDefinition] = []
        self._fill_index = 0
        self._palette_buttons: dict[int, pygame.Rect] = {}
        self._tool_tip: tuple[str, tuple[int, int]] | None = None

    @property
    def selected(self) -> tuple[str, int | None] | None:
        if self._primary_selected in self.selected_items:
            return self._primary_selected
        return next(iter(self.selected_items), None)

    @selected.setter
    def selected(self, value: tuple[str, int | None] | None) -> None:
        if value is None:
            self.selected_items.clear()
            self._primary_selected = None
        else:
            self.selected_items = {value}
            self._primary_selected = value

    @property
    def dirty(self) -> bool:
        return self.draft != self.saved_definition

    @property
    def status(self) -> str:
        return self.message

    @status.setter
    def status(self, value: str) -> None:
        self.message = str(value)
        self.message_error = False

    def _root(self) -> tk.Tk:
        if self._dialog_root is None:
            self._dialog_root = tk.Tk()
            self._dialog_root.withdraw()
            self._dialog_root.attributes("-topmost", True)
        return self._dialog_root

    def _say(self, text: str, error: bool = False) -> None:
        self.message, self.message_error = text, error

    def _push_undo(self, before: MapDefinition | None) -> None:
        if before is not None and before != self.draft:
            self._undo.append(before)
            if len(self._undo) > 100:
                self._undo = self._undo[-100:]
            self._redo.clear()

    def _remember_edit(self) -> None:
        self._push_undo(self._edit_before)
        self._edit_before = None

    def _undo_edit(self, redo: bool = False) -> None:
        source, target = (self._redo, self._undo) if redo else (self._undo, self._redo)
        if not source:
            self._say("Nothing to redo." if redo else "Nothing to undo.")
            return
        target.append(self.draft)
        if len(target) > 100:
            del target[:-100]
        self.draft = source.pop()
        self._prune_selection()
        self._say("Redone." if redo else "Undone.")

    def _prune_selection(self) -> None:
        n_obs = len(self.draft.course.obstacles)
        n_wps = len(self.draft.waypoints)
        n_food = len(self.draft.food_nodes)
        self.selected_items = {
            item for item in self.selected_items
            if (item[0] == "start")
            or (item[0] == "shape" and item[1] is not None and 0 <= item[1] < n_obs)
            or (item[0] == "waypoint" and item[1] is not None and 0 <= item[1] < n_wps)
            or (item[0] == "food" and item[1] is not None and 0 <= item[1] < n_food)
        }
        if self._primary_selected not in self.selected_items:
            self._primary_selected = next(iter(self.selected_items), None)

    def _confirm_replace(self) -> bool:
        if not self.dirty:
            return True
        try:
            return messagebox.askyesnocancel(
                "Discard map changes?",
                "The current map has unsaved changes. Discard them?",
                parent=self._root(),
            ) is True
        except Exception as exc:
            self._say(f"Could not confirm discard: {exc}", True)
            return False

    def _replace(self, definition: MapDefinition) -> None:
        self.draft = definition
        self.saved_definition = definition
        self.selected = None
        self._undo.clear()
        self._redo.clear()
        self._builtin_menu_open = False
        self.tool = "Select"
        self._say(f"Loaded {definition.name}.")

    def _course_size(self) -> tuple[float, float]:
        return float(self.draft.course.width), float(self.draft.course.height)

    def _point(self, p: tuple[float, float]) -> tuple[float, float]:
        w, h = self._course_size()
        return ((p[0] - self._canvas.x) * w / self._canvas.width,
                (p[1] - self._canvas.y) * h / self._canvas.height)

    def _clamped_point(self, p: tuple[float, float]) -> tuple[float, float]:
        w, h = self._course_size()
        wx, wy = self._point(p)
        return (max(0.0, min(w, wx)), max(0.0, min(h, wy)))

    def _screen(self, p: tuple[float, float]) -> tuple[int, int]:
        w, h = self._course_size()
        return (round(self._canvas.x + p[0] * self._canvas.width / w),
                round(self._canvas.y + p[1] * self._canvas.height / h))

    def _shape_at(self, p: tuple[float, float]):
        for index in range(len(self.draft.course.obstacles) - 1, -1, -1):
            _, shape = self.draft.course.obstacles[index]
            if shape_clearance(p, shape) <= 0:
                return ("shape", index)
        if hypot(p[0] - self.draft.start[0], p[1] - self.draft.start[1]) < 20:
            return ("start", None)
        for i, point in enumerate(self.draft.waypoints):
            if hypot(p[0] - point[0], p[1] - point[1]) < 20:
                return ("waypoint", i)
        for i, node in enumerate(self.draft.food_nodes):
            if hypot(p[0] - node.x, p[1] - node.y) < max(node.radius + 4.0, 20.0):
                return ("food", i)
        return None

    def _items_in_marquee(self, screen_a: tuple[int, int], screen_b: tuple[int, int]) -> set[tuple[str, int | None]]:
        wa = self._point(screen_a)
        wb = self._point(screen_b)
        min_x, max_x = min(wa[0], wb[0]), max(wa[0], wb[0])
        min_y, max_y = min(wa[1], wb[1]), max(wa[1], wb[1])
        found: set[tuple[str, int | None]] = set()
        for index, (_, shape) in enumerate(self.draft.course.obstacles):
            s_min_x, s_min_y, s_max_x, s_max_y = _shape_bounds(shape)
            if not (s_max_x < min_x or s_min_x > max_x or s_max_y < min_y or s_min_y > max_y):
                found.add(("shape", index))
        for i, pt in enumerate(self.draft.waypoints):
            if min_x <= pt[0] <= max_x and min_y <= pt[1] <= max_y:
                found.add(("waypoint", i))
        for i, node in enumerate(self.draft.food_nodes):
            if min_x <= node.x <= max_x and min_y <= node.y <= max_y:
                found.add(("food", i))
        sx, sy = self.draft.start
        if min_x <= sx <= max_x and min_y <= sy <= max_y:
            found.add(("start", None))
        return found

    def _new_shape(self, start: tuple[float, float], end: tuple[float, float]):
        w, h = self._course_size()
        x1, y1 = max(0.0, min(w, start[0])), max(0.0, min(h, start[1]))
        x2, y2 = max(0.0, min(w, end[0])), max(0.0, min(h, end[1]))
        left, top = min(x1, x2), min(y1, y2)
        width, height = abs(x2 - x1), abs(y2 - y1)
        if width < 8 or height < 8:
            return None
        if self.tool == "Rectangle":
            return Rect(left, top, width, height)
        if self.tool == "Circle":
            radius = min(width, height) / 2
            return Circle(left + width / 2, top + height / 2, radius)
        if self.tool in ("Triangle", "Diamond"):
            if self.tool == "Triangle":
                pts = ((left + width / 2, top), (left + width, top + height), (left, top + height))
            else:
                pts = ((left + width / 2, top), (left + width, top + height / 2), (left + width / 2, top + height), (left, top + height / 2))
            return Polygon(pts)
        return None

    def _move_selected(self, dx: float, dy: float) -> None:
        items = self.selected_items or ({self._drag_target} if self._drag_target else set())
        if not items or (dx == 0.0 and dy == 0.0):
            return
        w, h = self._course_size()
        # Clamp group delta so every moved item stays inside the canvas.
        min_dx, max_dx = -w, w
        min_dy, max_dy = -h, h
        for kind, index in items:
            if kind == "shape" and index is not None and 0 <= index < len(self.draft.course.obstacles):
                bx0, by0, bx1, by1 = _shape_bounds(self.draft.course.obstacles[index][1])
                min_dx = max(min_dx, -bx0); max_dx = min(max_dx, w - bx1)
                min_dy = max(min_dy, -by0); max_dy = min(max_dy, h - by1)
            elif kind == "start":
                sx, sy = self.draft.start
                min_dx = max(min_dx, -sx); max_dx = min(max_dx, w - sx)
                min_dy = max(min_dy, -sy); max_dy = min(max_dy, h - sy)
            elif kind == "waypoint" and index is not None and 0 <= index < len(self.draft.waypoints):
                wx, wy = self.draft.waypoints[index]
                min_dx = max(min_dx, -wx); max_dx = min(max_dx, w - wx)
                min_dy = max(min_dy, -wy); max_dy = min(max_dy, h - wy)
            elif kind == "food" and index is not None and 0 <= index < len(self.draft.food_nodes):
                node = self.draft.food_nodes[index]
                b = self.draft.course.bounds
                min_dx = max(min_dx, b.left - node.x); max_dx = min(max_dx, b.right - node.x)
                min_dy = max(min_dy, b.top - node.y); max_dy = min(max_dy, b.bottom - node.y)
        dx = max(min_dx, min(max_dx, dx))
        dy = max(min_dy, min(max_dy, dy))
        if dx == 0.0 and dy == 0.0:
            return

        obstacles = list(self.draft.course.obstacles)
        obs_changed = False
        points = list(self.draft.waypoints)
        wps_changed = False
        foods = list(self.draft.food_nodes)
        food_changed = False
        new_start = self.draft.start
        start_changed = False
        for kind, index in items:
            if kind == "shape" and index is not None and 0 <= index < len(obstacles):
                label, shape = obstacles[index]
                obstacles[index] = (label, _translate(shape, dx, dy))
                obs_changed = True
            elif kind == "start":
                new_start = (new_start[0] + dx, new_start[1] + dy)
                start_changed = True
            elif kind == "waypoint" and index is not None and 0 <= index < len(points):
                points[index] = (points[index][0] + dx, points[index][1] + dy)
                wps_changed = True
            elif kind == "food" and index is not None and 0 <= index < len(foods):
                node = foods[index]
                foods[index] = replace(node, x=node.x + dx, y=node.y + dy)
                food_changed = True
        if obs_changed or wps_changed or start_changed or food_changed:
            course = replace(self.draft.course, obstacles=tuple(obstacles)) if obs_changed else self.draft.course
            self.draft = replace(
                self.draft,
                course=course,
                start=new_start if start_changed else self.draft.start,
                waypoints=tuple(points) if wps_changed else self.draft.waypoints,
                food_nodes=tuple(foods) if food_changed else self.draft.food_nodes,
            )

    def _duplicate_selected(self) -> None:
        shape_indices = sorted(idx for kind, idx in self.selected_items if kind == "shape" and idx is not None)
        if not shape_indices:
            self._say("Select one or more obstacles to duplicate.")
            return
        before = self.draft
        w, h = self._course_size()
        obstacles = list(self.draft.course.obstacles)
        colors = list(self._colors())
        new_selection: set[tuple[str, int | None]] = set()
        for idx in shape_indices:
            if idx >= len(before.course.obstacles):
                continue
            _, shape = before.course.obstacles[idx]
            bx0, by0, bx1, by1 = _shape_bounds(shape)
            dx = 20.0 if bx1 + 20.0 <= w else max(-bx0, w - bx1)
            dy = 20.0 if by1 + 20.0 <= h else max(-by0, h - by1)
            new_idx = len(obstacles)
            obstacles.append((f"Obstacle {new_idx + 1}", _translate(shape, dx, dy)))
            colors.append(colors[idx] if idx < len(colors) else None)
            new_selection.add(("shape", new_idx))
        if new_selection:
            self.draft = replace(
                self.draft,
                course=replace(self.draft.course, obstacles=tuple(obstacles)),
                obstacle_colors=tuple(colors) if any(c is not None for c in colors) else (),
            )
            self.selected_items = new_selection
            self._primary_selected = max(new_selection, key=lambda item: item[1] or 0)
            self._push_undo(before)
            count = len(new_selection)
            self._say(f"Duplicated {count} obstacle{'s' if count != 1 else ''}.")

    def draw(self, surface: pygame.Surface, content_rect: pygame.Rect, fonts: dict, mouse) -> None:
        surface.fill(BG, content_rect)
        sidebar = pygame.Rect(
            content_rect.x,
            content_rect.y,
            min(272, max(248, content_rect.width // 4)),
            content_rect.height,
        )
        canvas_area = pygame.Rect(
            sidebar.right + 12,
            content_rect.y,
            content_rect.right - sidebar.right - 12,
            content_rect.height,
        )
        draw_panel(surface, sidebar, fill=SURFACE, radius=RADIUS_PANEL)
        draw_panel(surface, canvas_area, fill=SURFACE, radius=RADIUS_PANEL)

        small = fonts.get("small", pygame.font.SysFont("segoeui", 12))
        title = fonts.get("title", pygame.font.SysFont("segoeui", 22))
        tight = content_rect.height < 560
        sx = sidebar.x + 16
        sw = sidebar.width - 32
        sec_pad = 8 if tight else 12

        self._tool_buttons = {}
        self._palette_buttons = {}
        self._buttons = {}
        tooltips = {
            "Undo": "Undo (Ctrl+Z)",
            "Redo": "Redo (Ctrl+Y / Ctrl+Shift+Z)",
            "Delete": "Delete selected (Del)",
            "New blank": "New blank map",
            "Load JSON": "Load map JSON (Ctrl+O)",
            "Save JSON": "Save map JSON (Ctrl+S)",
            "Built-in": "Choose a built-in map",
            "Auto route": "Generate route from Start to Goal",
            "Clear route": "Remove all waypoints and goal",
        }

        # --- Section 1: Map header ---
        y = sidebar.y + 14
        _text(surface, "Map editor", (sx, y), title, TEXT)
        y += title.get_height() + 4
        name_text = _fit_text(self.draft.name + (" *" if self.dirty else ""), small, sw)
        _text(surface, name_text, (sx, y), small, SECONDARY)
        y += small.get_height() + 8
        builtin_rect = pygame.Rect(sx, y, sw, 28)
        self._buttons["Built-in"] = builtin_rect
        builtin_hover = builtin_rect.collidepoint(mouse)
        draw_button(
            surface,
            builtin_rect,
            "Built-in",
            small,
            icon="chevron_down",
            active=self._builtin_menu_open,
            hover=builtin_hover,
            focus=(self._focus == ("action", "Built-in")),
            radius=RADIUS_CONTROL,
            draw_icon_fn=draw_icon,
        )
        if builtin_hover:
            self._tool_tip = (tooltips["Built-in"], mouse)
        y += 28 + sec_pad
        pygame.draw.line(surface, EDGE, (sx, y), (sidebar.right - 16, y), 1)
        y += sec_pad

        # --- Section 2: Drawing tools & fill palette ---
        _text(surface, "Tools", (sx, y), small, MUTED)
        y += small.get_height() + (4 if tight else 6)
        tool_h = 28 if tight else 32
        tool_gap = 4
        tool_cols = 6
        bw = (sw - tool_gap * (tool_cols - 1)) // tool_cols
        for i, tool in enumerate(self.TOOLS):
            rect = pygame.Rect(
                sx + (i % tool_cols) * (bw + tool_gap),
                y + (i // tool_cols) * (tool_h + tool_gap),
                bw,
                tool_h,
            )
            self._tool_buttons[tool] = rect
            is_active = tool == self.tool or (tool == "Food" and self.tool == "food")
            is_hover = rect.collidepoint(mouse)
            draw_icon_button(
                surface,
                rect,
                tool,
                hover=is_hover,
                active=is_active,
                focus=(self._focus == ("tool", tool)),
                radius=RADIUS_CONTROL,
                draw_icon_fn=_draw_editor_icon,
            )
            if tool == "Fill":
                bar = pygame.Rect(rect.x + 6, rect.bottom - 4, rect.width - 12, 3)
                pygame.draw.rect(surface, self.PALETTE[self._fill_index], bar, border_radius=1)
            if is_hover:
                tip = "Food / Energy node (+35)" if tool == "Food" else tool
                self._tool_tip = (tip, mouse)
        y += ((len(self.TOOLS) + tool_cols - 1) // tool_cols) * (tool_h + tool_gap) + (6 if tight else 10)

        swatch_size = 22 if tight else 24
        swatch_gap = 6
        _text(surface, "Fill", (sx, y + (swatch_size - small.get_height()) // 2), small, MUTED)
        swatch_start_x = sx + 34
        for index, color in enumerate(self.PALETTE):
            swatch = pygame.Rect(swatch_start_x + index * (swatch_size + swatch_gap), y, swatch_size, swatch_size)
            self._palette_buttons[index] = swatch
            pygame.draw.rect(surface, color, swatch, border_radius=4)
            if index == self._fill_index:
                pygame.draw.rect(surface, AMBER, swatch.inflate(4, 4), 2, border_radius=5)
            else:
                border_col = EDGE_LIGHT if swatch.collidepoint(mouse) else EDGE
                pygame.draw.rect(surface, border_col, swatch, 1, border_radius=4)
        y += swatch_size + sec_pad
        pygame.draw.line(surface, EDGE, (sx, y), (sidebar.right - 16, y), 1)
        y += sec_pad

        # --- Section 3: Utility icon row ---
        _text(surface, "Edit & File", (sx, y), small, MUTED)
        y += small.get_height() + (4 if tight else 6)
        utility_items = (
            ("Undo", "undo", bool(self._undo), False),
            ("Redo", "redo", bool(self._redo), False),
            ("Delete", "trash", bool(self.selected_items), True),
            ("New blank", "file_new", True, False),
            ("Load JSON", "load", True, False),
            ("Save JSON", "save", True, False),
        )
        util_h = 28 if tight else 32
        util_gap = 4
        util_w = (sw - util_gap * (len(utility_items) - 1)) // len(utility_items)
        for i, (action, icon_name, enabled, is_danger) in enumerate(utility_items):
            rect = pygame.Rect(sx + i * (util_w + util_gap), y, util_w, util_h)
            self._buttons[action] = rect
            is_hover = rect.collidepoint(mouse)
            draw_icon_button(
                surface,
                rect,
                icon_name,
                hover=is_hover and enabled,
                enabled=enabled,
                danger=is_danger,
                focus=(self._focus == ("action", action)),
                radius=RADIUS_CONTROL,
                draw_icon_fn=draw_icon,
            )
            if is_hover:
                self._tool_tip = (tooltips[action], mouse)
        y += util_h + sec_pad
        pygame.draw.line(surface, EDGE, (sx, y), (sidebar.right - 16, y), 1)
        y += sec_pad

        # --- Section 4: Route & Apply actions ---
        _text(surface, "Route", (sx, y), small, MUTED)
        y += small.get_height() + (4 if tight else 6)
        route_h = 28 if tight else 30
        route_gap = 6
        half_w = (sw - route_gap) // 2
        auto_rect = pygame.Rect(sx, y, half_w, route_h)
        clear_rect = pygame.Rect(sx + half_w + route_gap, y, sw - half_w - route_gap, route_h)
        self._buttons["Auto route"] = auto_rect
        self._buttons["Clear route"] = clear_rect
        draw_button(
            surface,
            auto_rect,
            "Auto route",
            small,
            icon="route",
            hover=auto_rect.collidepoint(mouse),
            focus=(self._focus == ("action", "Auto route")),
            radius=RADIUS_CONTROL,
            draw_icon_fn=draw_icon,
        )
        draw_button(
            surface,
            clear_rect,
            "Clear route",
            small,
            hover=clear_rect.collidepoint(mouse),
            focus=(self._focus == ("action", "Clear route")),
            radius=RADIUS_CONTROL,
            draw_icon_fn=draw_icon,
        )
        if auto_rect.collidepoint(mouse):
            self._tool_tip = (tooltips["Auto route"], mouse)
        elif clear_rect.collidepoint(mouse):
            self._tool_tip = (tooltips["Clear route"], mouse)
        y += route_h + (8 if tight else 10)

        use_rect = pygame.Rect(sx, y, sw, 34)
        self._buttons["Use map"] = use_rect
        draw_button(
            surface,
            use_rect,
            "Use map",
            small,
            icon="check",
            primary=True,
            hover=use_rect.collidepoint(mouse),
            focus=(self._focus == ("action", "Use map")),
            radius=RADIUS_CONTROL,
            draw_icon_fn=draw_icon,
        )
        y += 34 + (8 if tight else 12)

        self._focus_order = [("tool", k) for k in self.TOOLS] + [("action", k) for k in self.ACTIONS]
        if self._tool_tip is None and self._focus:
            kind, key = self._focus
            anchor = (self._tool_buttons if kind == "tool" else self._buttons).get(key)
            if anchor:
                self._tool_tip = (tooltips.get(key, key.replace(" JSON", "")), (anchor.centerx, anchor.centery))

        status_color = CORAL if self.message_error else SECONDARY
        status_top = min(y, sidebar.bottom - 64)
        status_h = max(18, sidebar.bottom - 26 - status_top)
        _wrap_text(surface, self.message, pygame.Rect(sx, status_top, sw, status_h), small, status_color)
        hint = (
            f"{len(self.selected_items)} selected · Drag/Arrows move · Del"
            if len(self.selected_items) > 1
            else "Ctrl/Shift+Click or drag box · Ctrl+Z/Y"
        )
        _text(surface, _fit_text(hint, small, sw), (sx, sidebar.bottom - 22), small, MUTED)

        # --- Canvas header (dynamic widths so labels never collide) ---
        header_y = canvas_area.y + 10
        course_label = "Course"
        _text(surface, course_label, (canvas_area.x + 16, header_y), small, MUTED)
        course_w = small.size(course_label)[0]

        dims_text = f"{int(self.draft.course.width)} × {int(self.draft.course.height)}"
        dims_w = small.size(dims_text)[0]
        dims_x = canvas_area.right - 16 - dims_w
        _text(surface, dims_text, (dims_x, header_y), small, MUTED)

        if self.draft.waypoints:
            route_pts = (self.draft.start, *self.draft.waypoints)
            route_dist = sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(route_pts, route_pts[1:]))
            step_dist = AGENT_SPEED * FIXED_STEP
            reach_dist = max(0.0, route_dist - max(0.0, PLATFORM_RADIUS - AGENT_RADIUS))
            min_steps = ceil(reach_dist / step_dist) if reach_dist > 0.0 else 0
            route_info = f"Min steps: {min_steps} ({round(route_dist)} px)"
            info_color = SECONDARY
        else:
            route_info = "Min steps: —"
            info_color = MUTED
        route_x = canvas_area.x + 16 + course_w + 14
        route_avail = max(0, dims_x - route_x - 14)
        if route_avail > 20:
            _text(surface, _fit_text(route_info, small, route_avail), (route_x, header_y), small, info_color)

        # Fit the map's native dimensions into its available area without distortion.
        bounds = self.draft.course.bounds
        aspect = self.draft.course.width / self.draft.course.height
        usable = pygame.Rect(canvas_area.x + 16, canvas_area.y + 36, canvas_area.width - 32, canvas_area.height - 52)
        cw = min(usable.width, round(usable.height * aspect))
        ch = round(cw / aspect)
        if ch > usable.height:
            ch = usable.height
            cw = round(ch * aspect)
        self._canvas = pygame.Rect(0, 0, max(1, cw), max(1, ch))
        self._canvas.center = usable.center
        pygame.draw.rect(surface, COURSE, self._canvas, border_radius=RADIUS_CONTROL)
        pygame.draw.rect(surface, EDGE, self._canvas, 1, border_radius=RADIUS_CONTROL)

        bx, by, bworld, hworld = bounds.x, bounds.y, bounds.width, bounds.height
        brect = self._world_rect((bx, by, bworld, hworld))
        pygame.draw.rect(surface, COURSE, brect)
        pygame.draw.rect(surface, EDGE_LIGHT, brect, 1)
        if self.draft.waypoints:
            draw_goal_platform(surface, self._screen(self.draft.waypoints[-1]), self._canvas.width / self.draft.course.width)
        for index, (label, shape) in enumerate(self.draft.course.obstacles):
            colors = self.draft.obstacle_colors
            is_sel = ("shape", index) in self.selected_items
            base_color = colors[index] if index < len(colors) and colors[index] else OBSTACLE
            color = AMBER if is_sel else base_color
            self._draw_shape(surface, shape, color, selected=is_sel)
            pts = ((shape.cx, shape.cy),) if isinstance(shape, Circle) else shape_vertices(shape)
            if pts:
                _text(surface, label, (self._screen(pts[0])[0] + 4, self._screen(pts[0])[1] + 3), small, TEXT if is_sel else SECONDARY)
        scale_food = self._canvas.width / self.draft.course.width
        for i, node in enumerate(self.draft.food_nodes):
            fp = self._screen((node.x, node.y))
            is_sel = ("food", i) in self.selected_items
            r_px = max(5, round(node.radius * scale_food))
            aura_r = r_px + 4
            aura_surf = pygame.Surface((aura_r * 2 + 2, aura_r * 2 + 2), pygame.SRCALPHA)
            pygame.draw.circle(aura_surf, (*FOOD_COLOR, 42), (aura_r + 1, aura_r + 1), aura_r)
            surface.blit(aura_surf, (fp[0] - aura_r - 1, fp[1] - aura_r - 1))
            aa_circle(surface, FOOD_COLOR, fp, aura_r, width=1)
            aa_circle(surface, blend(COURSE, FOOD_COLOR, 0.35), fp, r_px)
            aa_circle(surface, FOOD_COLOR, fp, r_px, width=1)
            aa_circle(surface, FOOD_CORE, fp, max(3, r_px // 2))
            if is_sel:
                aa_circle(surface, TEXT, fp, aura_r + 3, width=2)
            lbl = f"+{int(round(node.energy))}"
            _text(surface, lbl, (fp[0] + aura_r + 3, fp[1] - small.get_height() // 2), small, FOOD_COLOR if not is_sel else TEXT)
        route = (self.draft.start, *self.draft.waypoints)
        if len(route) > 1:
            pygame.draw.lines(surface, AMBER, False, [self._screen(p) for p in route], 2)
        label_stride = max(1, (len(self.draft.waypoints) + 11) // 12)
        for i, point in enumerate(self.draft.waypoints):
            p = self._screen(point)
            if ("waypoint", i) in self.selected_items:
                aa_circle(surface, TEXT, p, 10, width=2)
            aa_circle(surface, AMBER, p, 6)
            aa_circle(surface, BG, p, 2)
            if i == len(self.draft.waypoints) - 1:
                label = "G"
            elif len(self.draft.waypoints) <= 15 or (i + 1) % label_stride == 0:
                label = str(i + 1)
            else:
                label = ""
            if label:
                _text(surface, label, (p[0] + 8, p[1] - 9), small, TEXT)
        p = self._screen(self.draft.start)
        if ("start", None) in self.selected_items:
            aa_circle(surface, AMBER, p, AGENT_RADIUS + 6, width=2)
        aa_circle(surface, GREEN, p, AGENT_RADIUS + 2)
        aa_circle(surface, BG, p, 4)
        _text(surface, "S", (p[0] + 10, p[1] - 20), small, TEXT)
        if self._drag_start and self._drag_current and self.tool in ("Rectangle", "Circle", "Triangle", "Diamond"):
            shape = self._new_shape(self._point(self._drag_start), self._point(self._drag_current))
            if shape:
                self._draw_shape(surface, shape, AMBER, preview=True)
        if self.tool == "Free draw" and len(self._free_points) > 1:
            pygame.draw.lines(surface, AMBER, False, [self._screen(pt) for pt in self._free_points], 2)
        if self._marquee_start and self._marquee_current:
            mx1, my1 = self._marquee_start
            mx2, my2 = self._marquee_current
            mrect = pygame.Rect(min(mx1, mx2), min(my1, my2), abs(mx2 - mx1), abs(my2 - my1))
            if mrect.width > 1 and mrect.height > 1:
                overlay = pygame.Surface(mrect.size, pygame.SRCALPHA)
                overlay.fill((*AMBER, 36))
                surface.blit(overlay, mrect.topleft)
                pygame.draw.rect(surface, AMBER, mrect, 1)

        # --- Built-in dropdown ---
        self._builtin_menu_rects = []
        if self._builtin_menu_open and "Built-in" in self._buttons:
            anchor = self._buttons["Built-in"]
            maps = builtin_maps()
            menu_w = 212
            row_h = 28
            menu_h = len(maps) * row_h + 8
            menu_rect = pygame.Rect(anchor.right + 8, anchor.y, menu_w, menu_h)
            menu_rect.clamp_ip(surface.get_rect().inflate(-8, -8))
            draw_panel(surface, menu_rect, fill=RAISED, radius=RADIUS_CARD, border=EDGE_LIGHT)
            for idx, mdef in enumerate(maps):
                item_rect = pygame.Rect(menu_rect.x + 4, menu_rect.y + 4 + idx * row_h, menu_w - 8, row_h - 2)
                self._builtin_menu_rects.append((item_rect, mdef))
                is_current = mdef.name == self.draft.name
                hovered = item_rect.collidepoint(mouse)
                if hovered or is_current:
                    pygame.draw.rect(surface, AMBER_DARK if is_current else HOVER, item_rect, border_radius=RADIUS_CONTROL)
                _text(
                    surface,
                    _fit_text(mdef.name, small, item_rect.width - 16),
                    (item_rect.x + 10, item_rect.centery - small.get_height() // 2),
                    small,
                    AMBER if is_current else TEXT,
                )

        # --- Flat tooltip ---
        if self._tool_tip:
            label, anchor = self._tool_tip
            img = small.render(label, True, TEXT)
            tip = pygame.Rect(0, 0, img.get_width() + 14, img.get_height() + 8)
            tip.topleft = (anchor[0] + 12, anchor[1] + 10)
            tip.clamp_ip(surface.get_rect().inflate(-8, -8))
            draw_panel(surface, tip, fill=RAISED, radius=RADIUS_CONTROL, border=EDGE_LIGHT)
            surface.blit(img, (tip.x + 7, tip.y + 4))
        self._tool_tip = None

    def _world_rect(self, values) -> pygame.Rect:
        x, y, w, h = values; cw, ch = self._course_size()
        return pygame.Rect(
            round(self._canvas.x + x * self._canvas.width / cw),
            round(self._canvas.y + y * self._canvas.height / ch),
            max(1, round(w * self._canvas.width / cw)),
            max(1, round(h * self._canvas.height / ch)),
        )

    def _draw_shape(self, surface, shape, color, preview=False, selected=False):
        if isinstance(shape, Circle):
            center = self._screen((shape.cx, shape.cy))
            sx = shape.radius * self._canvas.width / self.draft.course.width
            sy = shape.radius * self._canvas.height / self.draft.course.height
            radius = max(1, round(min(sx, sy)))
            pygame.draw.circle(surface, color, center, radius, 2 if preview else 0)
            if not preview:
                pygame.draw.circle(surface, TEXT if selected else color, center, radius, 2)
            return
        points = [self._screen(p) for p in shape_vertices(shape)]
        if len(points) < 3:
            return
        pygame.draw.polygon(surface, color, points, 2 if preview else 0)
        if not preview:
            pygame.draw.polygon(surface, TEXT if selected else color, points, 2)

    def handle_event(self, event, content_rect: pygame.Rect) -> str | None:
        if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL,
                          pygame.WINDOWLEAVE, pygame.WINDOWFOCUSLOST):
            self._focus = None
        if event.type == pygame.KEYDOWN:
            mods = getattr(event, "mod", 0)
            ctrl = bool(mods & pygame.KMOD_CTRL)
            shift = bool(mods & pygame.KMOD_SHIFT)
            if ctrl and event.key == pygame.K_z:
                self._undo_edit(redo=shift)
                return None
            if ctrl and event.key == pygame.K_y:
                self._undo_edit(redo=True)
                return None
            if ctrl and event.key == pygame.K_a:
                self.tool = "Select"
                self.selected_items = {("shape", i) for i in range(len(self.draft.course.obstacles))}
                self._primary_selected = ("shape", 0) if self.selected_items else None
                self._say(f"Selected all {len(self.selected_items)} obstacles." if self.selected_items else "No obstacles to select.")
                return None
            if ctrl and event.key == pygame.K_d:
                self._duplicate_selected()
                return None
            if ctrl and event.key == pygame.K_s:
                self._save_dialog()
                return None
            if ctrl and event.key == pygame.K_o:
                self._load_dialog()
                return None
            if event.key == pygame.K_f:
                self._fill_index = (self._fill_index + 1) % len(self.PALETTE)
                self._say(f"Fill color {self._fill_index + 1} selected.")
                return None
            if event.key == pygame.K_TAB:
                if not self._focus_order:
                    self._focus_order = [("tool", k) for k in self.TOOLS] + [("action", k) for k in self.ACTIONS]
                index = self._focus_order.index(self._focus) if self._focus in self._focus_order else -1
                self._focus = self._focus_order[(index + (-1 if shift else 1)) % len(self._focus_order)]
                return None
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self._focus:
                kind, key = self._focus
                if kind == "tool":
                    self.tool = key
                    self._say("Fill selected. Press F to change its color." if key == "Fill" else f"{key} tool selected.")
                else:
                    return self._action(key)
                return None
            if event.key == pygame.K_ESCAPE:
                if self._builtin_menu_open:
                    self._builtin_menu_open = False
                elif self._drag_start or self._marquee_start or self._free_points:
                    self._drag_start = self._drag_origin = self._drag_current = None
                    self._drag_target = None
                    self._marquee_start = self._marquee_current = None
                    self._free_points = []
                    if self._edit_before is not None:
                        self.draft = self._edit_before
                        self._edit_before = None
                elif self.selected_items:
                    self.selected = None
                    self._say("Selection cleared.")
                return None
            if event.key in (pygame.K_DELETE, pygame.K_BACKSPACE):
                before = self.draft
                self._delete_selected()
                self._push_undo(before)
                return None
            if event.key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN) and self.selected_items:
                step = 10.0 if shift else 2.0
                dx = -step if event.key == pygame.K_LEFT else step if event.key == pygame.K_RIGHT else 0.0
                dy = -step if event.key == pygame.K_UP else step if event.key == pygame.K_DOWN else 0.0
                before = self.draft
                self._move_selected(dx, dy)
                self._push_undo(before)
                return None
            return None

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            if self._builtin_menu_open:
                for rect, mdef in self._builtin_menu_rects:
                    if rect.collidepoint(pos):
                        self._builtin_menu_open = False
                        if self._confirm_replace():
                            self._replace(mdef)
                        return None
                self._builtin_menu_open = False
                if "Built-in" in self._buttons and self._buttons["Built-in"].collidepoint(pos):
                    return None
            for index, rect in self._palette_buttons.items():
                if rect.collidepoint(pos):
                    self._fill_index = index
                    selected_shapes = [idx for kind, idx in self.selected_items if kind == "shape" and idx is not None]
                    if selected_shapes:
                        before = self.draft
                        colors = list(self._colors())
                        for idx in selected_shapes:
                            if idx < len(colors):
                                colors[idx] = self.PALETTE[index]
                        self.draft = replace(self.draft, obstacle_colors=tuple(colors))
                        self._push_undo(before)
                        self._say(f"Applied fill color {index + 1} to {len(selected_shapes)} obstacle{'s' if len(selected_shapes) != 1 else ''}.")
                    else:
                        self.tool = "Fill"
                        self._say("Click an obstacle to apply this fill color")
                    return None
            for tool, rect in self._tool_buttons.items():
                if rect.collidepoint(pos):
                    self.tool = tool
                    self._say("Fill selected. Press F to change its color." if tool == "Fill" else f"{tool} tool selected.")
                    return None
            for action, rect in self._buttons.items():
                if rect.collidepoint(pos):
                    return self._action(action)
            if self._canvas.collidepoint(pos):
                mods = pygame.key.get_mods()
                multi = bool(mods & (pygame.KMOD_CTRL | pygame.KMOD_SHIFT))
                world = self._clamped_point(pos)
                if self.tool == "Select":
                    hit = self._shape_at(world)
                    self._pending_narrow = None
                    self._drag_moved = False
                    if hit is not None:
                        if multi:
                            if hit in self.selected_items:
                                self.selected_items.remove(hit)
                                if self._primary_selected == hit:
                                    self._primary_selected = next(iter(self.selected_items), None)
                            else:
                                self.selected_items.add(hit)
                                self._primary_selected = hit
                            self._say(f"{len(self.selected_items)} selected." if self.selected_items else "Selection cleared.")
                            self._drag_target = None
                        else:
                            if hit in self.selected_items and len(self.selected_items) > 1:
                                self._pending_narrow = hit
                                self._primary_selected = hit
                            else:
                                self.selected = hit
                            self._edit_before = self.draft
                            self._drag_target = hit
                            self._drag_start = self._drag_origin = self._drag_current = pos
                    else:
                        self._marquee_start = self._marquee_current = pos
                        self._marquee_additive = multi
                        if not multi:
                            self.selected = None
                elif self.tool in ("Rectangle", "Circle", "Triangle", "Diamond"):
                    self._edit_before = self.draft
                    self._drag_start = self._drag_current = pos
                elif self.tool == "Free draw":
                    self._edit_before = self.draft
                    self._drag_start = self._drag_current = pos
                    self._free_points = [world]
                elif self.tool == "Fill":
                    before = self.draft
                    self._paint_at(world)
                    self._push_undo(before)
                elif self.tool == "Start":
                    before = self.draft
                    self.draft = replace(self.draft, start=world)
                    self._push_undo(before)
                    self._say("Start point placed.")
                elif self.tool == "Goal":
                    before = self.draft
                    self._place_goal(world)
                    self._push_undo(before)
                elif self.tool == "Waypoint":
                    before = self.draft
                    self._place_waypoint(world)
                    self._push_undo(before)
                elif self.tool in ("Food", "food"):
                    before = self.draft
                    self._place_food(world)
                    self._push_undo(before)
            return None

        if event.type == pygame.MOUSEMOTION:
            if self._marquee_start is not None:
                self._marquee_current = event.pos
                return None
            if self._drag_start:
                self._drag_current = event.pos
            if self.tool == "Free draw" and self._drag_start:
                p = self._clamped_point(event.pos)
                if not self._free_points or hypot(p[0] - self._free_points[-1][0], p[1] - self._free_points[-1][1]) >= 5:
                    self._free_points.append(p)
            if self._drag_target and self._drag_start and self.tool == "Select":
                if self._drag_origin and hypot(event.pos[0] - self._drag_origin[0], event.pos[1] - self._drag_origin[1]) >= 3:
                    self._drag_moved = True
                    self._pending_narrow = None
                a = self._point(self._drag_start)
                b = self._point(event.pos)
                self._move_selected(b[0] - a[0], b[1] - a[1])
                self._drag_start = event.pos

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self._marquee_start is not None:
                end_pos = self._marquee_current or event.pos
                if hypot(end_pos[0] - self._marquee_start[0], end_pos[1] - self._marquee_start[1]) >= 4:
                    picked = self._items_in_marquee(self._marquee_start, end_pos)
                    if self._marquee_additive:
                        self.selected_items |= picked
                    else:
                        self.selected_items = picked
                    self._primary_selected = next(iter(self.selected_items), None)
                    self._say(f"Selected {len(self.selected_items)} item{'s' if len(self.selected_items) != 1 else ''}." if self.selected_items else "No items in selection box.")
                self._marquee_start = self._marquee_current = None
                self._marquee_additive = False
                return None
            if self._pending_narrow is not None and not self._drag_moved:
                self.selected = self._pending_narrow
            self._pending_narrow = None
            self._drag_moved = False

            if self._drag_start and self.tool == "Free draw":
                p = self._clamped_point(event.pos)
                if not self._free_points or hypot(p[0] - self._free_points[-1][0], p[1] - self._free_points[-1][1]) >= 2:
                    self._free_points.append(p)
                w, h = self._course_size()
                simplified = _simplify_freeform_polygon(self._free_points, w, h, MAX_POLYGON_VERTICES)
                if simplified is not None:
                    obstacles = self.draft.course.obstacles
                    index = len(obstacles)
                    colors = self._colors()
                    self.draft = replace(
                        self.draft,
                        course=replace(self.draft.course, obstacles=(*obstacles, (f"Obstacle {index + 1}", Polygon(simplified)))),
                        obstacle_colors=(*colors, self.PALETTE[self._fill_index]),
                    )
                    self.selected = ("shape", index)
                    self._say(f"Freehand obstacle added ({len(simplified)} vertices).")
                elif len(self._free_points) >= 2:
                    self._say("Freehand shape was too small or thin; draw a wider loop.", True)
            elif self._drag_start and self.tool in ("Rectangle", "Circle", "Triangle", "Diamond"):
                shape = self._new_shape(self._clamped_point(self._drag_start), self._clamped_point(event.pos))
                if shape:
                    obstacles = self.draft.course.obstacles
                    label = f"Obstacle {len(obstacles) + 1}"
                    colors = self._colors()
                    self.draft = replace(
                        self.draft,
                        course=replace(self.draft.course, obstacles=(*obstacles, (label, shape))),
                        obstacle_colors=(*colors, self.PALETTE[self._fill_index]),
                    )
                    self.selected = ("shape", len(obstacles))
                    self._say(f"{self.tool} added.")
            self._drag_start = self._drag_origin = self._drag_current = None
            self._drag_target = None
            self._free_points = []
            self._remember_edit()
        return None

    def _place_goal(self, point):
        points = list(self.draft.waypoints)
        if points:
            points[-1] = point
        else:
            points.append(point)
        self.draft = replace(self.draft, waypoints=tuple(points))
        self._say("Goal placed.")

    def _colors(self):
        return self.draft.obstacle_colors or tuple(None for _ in self.draft.course.obstacles)

    def _paint_at(self, point):
        target = self._shape_at(point)
        if not target or target[0] != "shape":
            self._say("Choose an obstacle to fill.")
            return
        colors = list(self._colors())
        if target in self.selected_items and len(self.selected_items) > 1:
            indices = [idx for kind, idx in self.selected_items if kind == "shape" and idx is not None and idx < len(colors)]
            for idx in indices:
                colors[idx] = self.PALETTE[self._fill_index]
            self.draft = replace(self.draft, obstacle_colors=tuple(colors))
            self._say(f"Fill color {self._fill_index + 1} applied to {len(indices)} obstacles.")
        else:
            colors[target[1]] = self.PALETTE[self._fill_index]
            self.draft = replace(self.draft, obstacle_colors=tuple(colors))
            self.selected = target
            self._say(f"Fill color {self._fill_index + 1} applied. Press F to change color.")

    def _place_waypoint(self, point):
        points = list(self.draft.waypoints)
        if points:
            points.insert(len(points) - 1, point)
        else:
            points.append(point)
        self.draft = replace(self.draft, waypoints=tuple(points))
        self._say("Waypoint added before the goal.")

    def _place_food(self, point: tuple[float, float]) -> None:
        if len(self.draft.food_nodes) >= MAX_FOOD_NODES:
            self._say(f"Maximum of {MAX_FOOD_NODES} food nodes reached.", True)
            return
        b = self.draft.course.bounds
        x, y = float(point[0]), float(point[1])
        if not (b.left <= x <= b.right and b.top <= y <= b.bottom):
            self._say("Place food nodes inside the course bounds.", True)
            return
        if any(shape_clearance((x, y), shape) < 0.0 for _, shape in self.draft.course.obstacles):
            self._say("Food nodes cannot be placed inside an obstacle.", True)
            return
        node = FoodNode(x, y, radius=16.0, energy=35.0)
        foods = (*self.draft.food_nodes, node)
        self.draft = replace(self.draft, food_nodes=foods)
        self.selected = ("food", len(foods) - 1)
        self._say(f"Food node placed (+{int(round(node.energy))} energy).")

    def _delete_selected(self):
        if not self.selected_items:
            self._say("Select an obstacle, route point, or food node first.")
            return
        shape_indices = sorted({idx for kind, idx in self.selected_items if kind == "shape" and idx is not None}, reverse=True)
        wp_indices = sorted({idx for kind, idx in self.selected_items if kind == "waypoint" and idx is not None}, reverse=True)
        food_indices = sorted({idx for kind, idx in self.selected_items if kind == "food" and idx is not None}, reverse=True)
        has_start = ("start", None) in self.selected_items
        if not shape_indices and not wp_indices and not food_indices:
            if has_start:
                self._say("The start point cannot be deleted; move it instead.", True)
            self.selected = None
            return
        obstacles = list(self.draft.course.obstacles)
        colors = list(self._colors())
        removed_shapes = 0
        for index in shape_indices:
            if 0 <= index < len(obstacles):
                obstacles.pop(index)
                if index < len(colors):
                    colors.pop(index)
                removed_shapes += 1
        points = list(self.draft.waypoints)
        removed_wps = 0
        for index in wp_indices:
            if 0 <= index < len(points):
                points.pop(index)
                removed_wps += 1
        foods = list(self.draft.food_nodes)
        removed_foods = 0
        for index in food_indices:
            if 0 <= index < len(foods):
                foods.pop(index)
                removed_foods += 1
        self.draft = replace(
            self.draft,
            course=replace(self.draft.course, obstacles=tuple(obstacles)),
            obstacle_colors=tuple(colors) if any(c is not None for c in colors) else (),
            waypoints=tuple(points),
            food_nodes=tuple(foods),
        )
        self.selected = None
        parts = []
        if removed_shapes:
            parts.append(f"{removed_shapes} obstacle{'s' if removed_shapes != 1 else ''}")
        if removed_wps:
            parts.append(f"{removed_wps} route point{'s' if removed_wps != 1 else ''}")
        if removed_foods:
            parts.append(f"{removed_foods} food node{'s' if removed_foods != 1 else ''}")
        self._say("Deleted " + " and ".join(parts) + ".")

    def _action(self, action: str):
        before = self.draft
        if action == "Undo":
            self._undo_edit()
            return None
        if action == "Redo":
            self._undo_edit(True)
            return None
        if action == "Auto route":
            try:
                route = auto_route(self.draft)
                self.draft = replace(self.draft, waypoints=route)
                self._say(f"Route placed with {len(route)} points.")
            except (ValueError, IndexError) as exc:
                self._say(str(exc), True)
            self._push_undo(before)
            return None
        if action == "Delete":
            self._delete_selected()
        elif action == "Clear route":
            self.draft = replace(self.draft, waypoints=())
            self._prune_selection()
            self._say("Route cleared. Add a goal before using this map.")
        elif action == "New blank":
            if self._confirm_replace():
                base = default_map()
                empty = replace(
                    base,
                    name="Untitled map",
                    course=replace(base.course, obstacles=()),
                    waypoints=(),
                    obstacle_colors=(),
                    food_nodes=(),
                )
                self._replace(empty)
                self.saved_definition = empty
            return None
        elif action == "Built-in":
            self._builtin_menu_open = not self._builtin_menu_open
            return None
        elif action == "Load JSON":
            self._load_dialog()
            return None
        elif action == "Save JSON":
            self._save_dialog()
            return None
        elif action == "Use map":
            try:
                self.draft = self._validate_draft()
                return "apply"
            except Exception as exc:
                self._say(str(exc), True)
            return None
        self._push_undo(before)
        return None

    def _load_dialog(self):
        if not self._confirm_replace():
            return
        try:
            path = filedialog.askopenfilename(parent=self._root(), title="Open map", filetypes=(("JSON maps", "*.json"), ("All files", "*.*")))
            if not path:
                self._say("Open cancelled.")
                return
            definition = load_map(path)
            self._replace(definition)
        except Exception as exc:
            self._say(f"Could not load map: {exc}", True)

    def _save_dialog(self):
        try:
            valid = self._validate_draft()
            path = filedialog.asksaveasfilename(parent=self._root(), title="Save map as", defaultextension=".json", filetypes=(("JSON maps", "*.json"), ("All files", "*.*")))
            if not path:
                self._say("Save cancelled.")
                return
            save_map(valid, path)
            self.draft = valid
            self.saved_definition = valid
            self._say(f"Saved {Path(path).name}.")
        except Exception as exc:
            self._say(f"Could not save map: {exc}", True)

    def _validate_draft(self) -> MapDefinition:
        if not self.draft.waypoints:
            raise ValueError("Add a goal waypoint before using or saving this map.")
        return validate_map(self.draft)


def _shape_bounds(shape) -> tuple[float, float, float, float]:
    if isinstance(shape, Rect):
        return (shape.left, shape.top, shape.right, shape.bottom)
    if isinstance(shape, Circle):
        return (shape.cx - shape.radius, shape.cy - shape.radius, shape.cx + shape.radius, shape.cy + shape.radius)
    xs = [p[0] for p in shape.vertices]
    ys = [p[1] for p in shape.vertices]
    return (min(xs), min(ys), max(xs), max(ys))


def _translate(shape, dx, dy):
    if isinstance(shape, Rect):
        return Rect(shape.x + dx, shape.y + dy, shape.width, shape.height)
    if isinstance(shape, Circle):
        return Circle(shape.cx + dx, shape.cy + dy, shape.radius)
    return Polygon(tuple((x + dx, y + dy) for x, y in shape.vertices))


def _perp_dist(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    if length < 1e-9:
        return hypot(p[0] - a[0], p[1] - a[1])
    return abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / length


def _rdp(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(pts) <= 2:
        return pts
    max_d = -1.0
    max_i = 0
    a, b = pts[0], pts[-1]
    for i in range(1, len(pts) - 1):
        d = _perp_dist(pts[i], a, b)
        if d > max_d:
            max_d = d
            max_i = i
    if max_d > eps:
        left = _rdp(pts[:max_i + 1], eps)
        right = _rdp(pts[max_i:], eps)
        return left[:-1] + right
    return [a, b]


def _simplify_freeform_polygon(
    points: list[tuple[float, float]],
    width: float,
    height: float,
    max_vertices: int = MAX_POLYGON_VERTICES,
) -> tuple[tuple[float, float], ...] | None:
    """Clamp and simplify a freehand stroke to a valid saveable polygon (3..max_vertices)."""
    cleaned: list[tuple[float, float]] = []
    for x, y in points:
        pt = (max(0.0, min(width, float(x))), max(0.0, min(height, float(y))))
        if not cleaned or hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) >= 0.5:
            cleaned.append(pt)
    if len(cleaned) >= 2 and hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) < 0.5:
        cleaned.pop()
    if len(cleaned) < 3:
        return None
    if len(cleaned) > max_vertices:
        # Close loop for RDP simplification, then drop closing duplicate.
        closed = cleaned + [cleaned[0]]
        lo, hi = 0.5, max(width, height)
        best = cleaned
        for _ in range(18):
            mid = (lo + hi) * 0.5
            cand = _rdp(closed, mid)[:-1]
            if len(cand) <= max_vertices:
                best = cand
                hi = mid
            else:
                lo = mid
        cleaned = best
        if len(cleaned) > max_vertices:
            step = len(cleaned) / max_vertices
            cleaned = [cleaned[int(i * step)] for i in range(max_vertices)]
    if len(cleaned) < 3:
        return None
    area2 = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(cleaned, cleaned[1:] + cleaned[:1])))
    if area2 < 2.0:
        return None
    return tuple(cleaned)


def _inside_polygon(point, vertices):
    x, y = point; inside = False
    for i, (xi, yi) in enumerate(vertices):
        xj, yj = vertices[i - 1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
    return inside


def _text(surface, value, pos, font, color):
    surface.blit(font.render(value, True, color), pos)


def _fit_text(value: str, font, max_width: int) -> str:
    if max_width <= 0 or not value:
        return ""
    if font.size(value)[0] <= max_width:
        return value
    ellipsis = "…"
    lo, hi = 0, len(value)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if font.size(value[:mid] + ellipsis)[0] <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return (value[:lo] + ellipsis) if lo > 0 else ellipsis


def _wrap_text(surface, text, rect, font, color):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if font.size(candidate)[0] > rect.width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    line_h = font.get_height() + 2
    max_lines = max(1, min(3, rect.height // max(1, line_h)))
    for i, line in enumerate(lines[:max_lines]):
        _text(surface, line, (rect.x, rect.y + i * line_h), font, color)
