"""Pygame map editor for creating and saving Glowbug courses."""

from __future__ import annotations

from dataclasses import replace
from math import hypot
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import pygame

from .geometry import Circle, Polygon, Rect, shape_clearance, shape_vertices
from .maps import MapDefinition, auto_route, default_map, load_map, save_map, validate_map
from .goal_drawing import draw_goal_platform

BG = (14, 16, 19)
PANEL = (21, 24, 29)
RAISED = (29, 33, 40)
HOVER = (38, 43, 52)
EDGE = (45, 51, 61)
TEXT = (240, 242, 245)
SECONDARY = (172, 180, 192)
MUTED = (122, 131, 145)
AMBER = (245, 185, 66)
OBSTACLE = (78, 85, 98)
ROUTE = (245, 185, 66)
AGENT_RADIUS = 12


class MapEditor:
    """Editable map draft. The owner receives a map only after successful validation."""

    TOOLS = ("Select", "Rectangle", "Circle", "Triangle", "Diamond", "Free draw", "Fill", "Start", "Goal", "Waypoint")
    ACTIONS = ("Auto route", "Undo", "Redo", "Delete", "Clear route", "New blank", "Built-in", "Load JSON", "Save JSON", "Use map")
    PALETTE = ((78,85,98),(178,99,80),(104,145,112),(77,132,158),(172,139,73),(132,116,157))

    def __init__(self, definition: MapDefinition):
        self.draft = definition
        self.saved_definition = definition
        self.tool = "Select"
        self.selected: int | str | None = None
        self._drag_start: tuple[float, float] | None = None
        self._drag_current: tuple[float, float] | None = None
        self._drag_target: tuple[str, int | None] | None = None
        self._buttons: dict[str, pygame.Rect] = {}
        self._tool_buttons: dict[str, pygame.Rect] = {}
        self._focus: tuple[str, str] | None = None
        self._focus_order: list[tuple[str, str]] = []
        self._canvas = pygame.Rect(0, 0, 1, 1)
        self.message = "Select a tool, then edit the course."
        self.message_error = False
        self._dialog_root: tk.Tk | None = None
        self._free_points: list[tuple[float,float]] = []
        self._edit_before: MapDefinition | None = None
        self._undo: list[MapDefinition] = []
        self._redo: list[MapDefinition] = []
        self._fill_index = 0
        self._palette_buttons = {}
        self._tool_tip: tuple[str, tuple[int,int]] | None = None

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

    def _remember_edit(self) -> None:
        if self._edit_before is not None and self._edit_before != self.draft:
            self._undo.append(self._edit_before); self._undo=self._undo[-100:]; self._redo.clear()
        self._edit_before=None

    def _undo_edit(self, redo: bool = False) -> None:
        source, target = (self._redo,self._undo) if redo else (self._undo,self._redo)
        if not source: self._say("Nothing to redo." if redo else "Nothing to undo."); return
        target.append(self.draft); self.draft=source.pop(); self.selected=None
        self._say("Redone." if redo else "Undone.")

    def _confirm_replace(self) -> bool:
        if not self.dirty:
            return True
        try:
            return messagebox.askyesnocancel("Discard map changes?", "The current map has unsaved changes. Discard them?", parent=self._root()) is True
        except Exception as exc:
            self._say(f"Could not confirm discard: {exc}", True)
            return False

    def _replace(self, definition: MapDefinition) -> None:
        self.draft = definition
        self.saved_definition = definition
        self.selected = None
        self.tool = "Select"
        self._say(f"Loaded {definition.name}.")

    def _course_size(self) -> tuple[float, float]:
        return float(self.draft.course.width), float(self.draft.course.height)

    def _point(self, p: tuple[float, float]) -> tuple[float, float]:
        w, h = self._course_size()
        return ((p[0] - self._canvas.x) * w / self._canvas.width,
                (p[1] - self._canvas.y) * h / self._canvas.height)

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
        return None

    def _new_shape(self, start: tuple[float, float], end: tuple[float, float]):
        x1, y1 = start; x2, y2 = end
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
        kind, index = self._drag_target or (None, None)
        if kind == "shape" and index is not None:
            obstacles = list(self.draft.course.obstacles)
            label, shape = obstacles[index]
            obstacles[index] = (label, _translate(shape, dx, dy))
            self.draft = replace(self.draft, course=replace(self.draft.course, obstacles=tuple(obstacles)))
        elif kind == "start":
            self.draft = replace(self.draft, start=(self.draft.start[0] + dx, self.draft.start[1] + dy))
        elif kind == "waypoint" and index is not None:
            points = list(self.draft.waypoints)
            points[index] = (points[index][0] + dx, points[index][1] + dy)
            self.draft = replace(self.draft, waypoints=tuple(points))

    def draw(self, surface: pygame.Surface, content_rect: pygame.Rect, fonts: dict, mouse) -> None:
        surface.fill(BG, content_rect)
        sidebar = pygame.Rect(content_rect.x, content_rect.y, min(260, max(230, content_rect.width // 4)), content_rect.height)
        canvas_area = pygame.Rect(sidebar.right + 14, content_rect.y, content_rect.right - sidebar.right - 14, content_rect.height)
        pygame.draw.rect(surface, PANEL, sidebar, border_radius=10)
        pygame.draw.rect(surface, EDGE, sidebar, 1, border_radius=10)
        font = fonts.get("body", pygame.font.SysFont("segoeui", 14))
        small = fonts.get("small", pygame.font.SysFont("segoeui", 12))
        title = fonts.get("title", pygame.font.SysFont("segoeui", 22))
        _text(surface, "Map editor", (sidebar.x + 16, sidebar.y + 14), title, TEXT)
        _text(surface, self.draft.name[:26] + (" *" if self.dirty else ""), (sidebar.x + 16, sidebar.y + 48), small, SECONDARY)
        self._tool_buttons = {}
        tight = content_rect.height < 540
        tool_h, tool_gap = (24, 3) if tight else (29, 5)
        y = sidebar.y + 78
        _text(surface, "Tools", (sidebar.x + 16, y), small, MUTED); y += 22
        gap = 4; tool_cols=5; bw = (sidebar.width - 32 - gap*(tool_cols-1)) // tool_cols
        for i, tool in enumerate(self.TOOLS):
            rect = pygame.Rect(sidebar.x + 16 + (i % tool_cols) * (bw + gap), y + (i // tool_cols) * (tool_h + tool_gap), bw, tool_h)
            self._tool_buttons[tool] = rect
            if tool == self.tool or rect.collidepoint(mouse):
                pygame.draw.rect(surface, (68, 54, 32) if tool == self.tool else HOVER, rect, border_radius=6)
            ink=AMBER if tool==self.tool else TEXT
            _draw_editor_icon(surface,tool,rect.center,ink)
            if rect.collidepoint(mouse): self._tool_tip=(tool,mouse)
            if tool == "Fill":
                swatch=pygame.Rect(rect.right-9,rect.y+3,6,6)
                pygame.draw.rect(surface,self.PALETTE[self._fill_index],swatch,border_radius=2)
                pygame.draw.rect(surface,EDGE,swatch,1,border_radius=2)
            if self._focus == ("tool", tool): pygame.draw.rect(surface, TEXT, rect.inflate(4, 4), 1, border_radius=7)
        y += ((len(self.TOOLS) + 4) // 5) * (tool_h + tool_gap) + (8 if tight else 14)
        self._palette_buttons = {}
        _text(surface, "Fill", (sidebar.x + 16, y + 4), small, MUTED)
        for index, color in enumerate(self.PALETTE):
            swatch = pygame.Rect(sidebar.x + 52 + index * 28, y, 24, 24)
            self._palette_buttons[index] = swatch
            pygame.draw.rect(surface, color, swatch, border_radius=4)
            pygame.draw.rect(surface, TEXT if index == self._fill_index else EDGE, swatch, 2 if index == self._fill_index else 1, border_radius=4)
        y += 36
        _text(surface, "Map", (sidebar.x + 16, y), small, MUTED); y += 22
        self._buttons = {}
        action_h = 24 if tight else 29
        action_gap = 4 if tight else 6
        action_w = (sidebar.width - 32 - gap) // 2
        for i, action in enumerate(self.ACTIONS):
            row, col = divmod(i, 2)
            rect = pygame.Rect(sidebar.x + 16 + col * (action_w + gap), y + row * (action_h + action_gap), action_w, action_h)
            self._buttons[action] = rect
            icon_name={"Save JSON":"Save","Load JSON":"Load"}.get(action)
            _button(surface, rect, "" if icon_name else action, font, action == "Use map", rect.collidepoint(mouse))
            if icon_name:
                _draw_editor_icon(surface,icon_name,rect.center,AMBER if action==self.tool else SECONDARY)
                if rect.collidepoint(mouse): self._tool_tip=(action.replace(" JSON",""),mouse)
            if self._focus == ("action", action): pygame.draw.rect(surface, TEXT, rect.inflate(4, 4), 1, border_radius=7)
        y += ((len(self.ACTIONS)+1)//2)*(action_h+action_gap)
        self._focus_order = [("tool", k) for k in self.TOOLS] + [("action", k) for k in self.ACTIONS]
        if self._tool_tip is None and self._focus:
            kind,key=self._focus; anchor=(self._tool_buttons if kind=="tool" else self._buttons).get(key)
            if anchor: self._tool_tip=(key.replace(" JSON",""),(anchor.centerx,anchor.centery))
        status = self.message
        color = (224, 126, 116) if self.message_error else SECONDARY
        _wrap_text(surface, status, pygame.Rect(sidebar.x + 16, min(y + 2, sidebar.bottom - 58), sidebar.width - 32, 48), small, color)
        _text(surface, "Drag to draw or move  ·  Del removes selected", (sidebar.x + 16, sidebar.bottom - 26), small, MUTED)

        # Fit the map's native dimensions into its available area without distortion.
        bounds = self.draft.course.bounds
        aspect = self.draft.course.width / self.draft.course.height
        usable = canvas_area.inflate(-24, -52)
        cw = min(usable.width, round(usable.height * aspect)); ch = round(cw / aspect)
        if ch > usable.height:
            ch = usable.height; cw = round(ch * aspect)
        self._canvas = pygame.Rect(0, 0, cw, ch); self._canvas.center = (canvas_area.centerx, canvas_area.centery + 8)
        pygame.draw.rect(surface, (31, 31, 33), self._canvas, border_radius=4)
        _text(surface, "Course", (canvas_area.x + 8, canvas_area.y + 8), small, MUTED)
        _text(surface, f"{int(self.draft.course.width)} × {int(self.draft.course.height)}", (canvas_area.right - 120, canvas_area.y + 8), small, MUTED)
        bx, by, bworld, hworld = bounds.x, bounds.y, bounds.width, bounds.height
        brect = self._world_rect((bx, by, bworld, hworld))
        pygame.draw.rect(surface, (24, 24, 26), brect)
        pygame.draw.rect(surface, EDGE, brect, 2)
        if self.draft.waypoints:
            draw_goal_platform(surface, self._screen(self.draft.waypoints[-1]), self._canvas.width / self.draft.course.width)
        for index, (label, shape) in enumerate(self.draft.course.obstacles):
            colors=self.draft.obstacle_colors
            color = AMBER if self.selected == ("shape", index) else (colors[index] if index<len(colors) and colors[index] else OBSTACLE)
            self._draw_shape(surface, shape, color)
            pts = ((shape.cx, shape.cy),) if isinstance(shape, Circle) else shape_vertices(shape)
            if pts:
                _text(surface, label, (self._screen(pts[0])[0] + 4, self._screen(pts[0])[1] + 3), small, SECONDARY)
        route = (self.draft.start, *self.draft.waypoints)
        if len(route) > 1:
            pygame.draw.lines(surface, ROUTE, False, [self._screen(p) for p in route], 2)
        label_stride=max(1,(len(self.draft.waypoints)+11)//12)
        for i, point in enumerate(self.draft.waypoints):
            p = self._screen(point); pygame.draw.circle(surface, AMBER, p, 6)
            pygame.draw.circle(surface, BG, p, 2)
            if i == len(self.draft.waypoints)-1: label="G"
            elif len(self.draft.waypoints)<=15 or (i+1)%label_stride==0: label=str(i+1)
            else: label=""
            if label: _text(surface,label,(p[0]+8,p[1]-9),small,TEXT)
        p = self._screen(self.draft.start)
        pygame.draw.circle(surface, (113, 194, 145), p, AGENT_RADIUS + 2)
        pygame.draw.circle(surface, BG, p, 4)
        _text(surface, "S", (p[0] + 10, p[1] - 20), small, TEXT)
        if self._drag_start and self._drag_current and self.tool in ("Rectangle", "Circle", "Triangle", "Diamond"):
            shape = self._new_shape(self._point(self._drag_start), self._point(self._drag_current))
            if shape: self._draw_shape(surface, shape, AMBER, preview=True)
        if self.tool=="Free draw" and len(self._free_points)>1:
            pygame.draw.lines(surface,AMBER,False,[self._screen(p) for p in self._free_points],2)
        if self._tool_tip:
            label,anchor=self._tool_tip
            img=small.render(label,True,TEXT); tip=pygame.Rect(0,0,img.get_width()+12,img.get_height()+8)
            tip.topleft=(anchor[0]+12,anchor[1]+10); tip.clamp_ip(surface.get_rect().inflate(-8,-8))
            pygame.draw.rect(surface,RAISED,tip,border_radius=4); pygame.draw.rect(surface,EDGE,tip,1,border_radius=4)
            surface.blit(img,(tip.x+6,tip.y+4))
        self._tool_tip=None

    def _world_rect(self, values) -> pygame.Rect:
        x, y, w, h = values; cw, ch = self._course_size()
        return pygame.Rect(round(self._canvas.x + x * self._canvas.width / cw), round(self._canvas.y + y * self._canvas.height / ch), max(1, round(w * self._canvas.width / cw)), max(1, round(h * self._canvas.height / ch)))

    def _draw_shape(self, surface, shape, color, preview=False):
        if isinstance(shape, Circle):
            center = self._screen((shape.cx, shape.cy))
            sx = shape.radius * self._canvas.width / self.draft.course.width
            sy = shape.radius * self._canvas.height / self.draft.course.height
            radius = max(1, round(min(sx, sy)))
            pygame.draw.circle(surface, color, center, radius, 2 if preview else 0)
            if not preview: pygame.draw.circle(surface, color, center, radius, 2)
            return
        points = [self._screen(p) for p in shape_vertices(shape)]
        if len(points) < 3: return
        pygame.draw.polygon(surface, color, points, 2 if preview else 0)
        if not preview: pygame.draw.polygon(surface, color, points, 2)

    def handle_event(self, event, content_rect: pygame.Rect) -> str | None:
        if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL,
                          pygame.WINDOWLEAVE, pygame.WINDOWFOCUSLOST):
            self._focus = None
        if event.type == pygame.KEYDOWN:
            if event.key==pygame.K_f:
                self._fill_index=(self._fill_index+1)%len(self.PALETTE); self._say(f"Fill color {self._fill_index+1} selected."); return None
            if event.key == pygame.K_TAB:
                if not self._focus_order:
                    self._focus_order = [("tool", k) for k in self.TOOLS] + [("action", k) for k in self.ACTIONS]
                index = self._focus_order.index(self._focus) if self._focus in self._focus_order else -1
                self._focus = self._focus_order[(index + (-1 if getattr(event, "mod", 0) & pygame.KMOD_SHIFT else 1)) % len(self._focus_order)]
                return None
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self._focus:
                kind, key = self._focus
                if kind == "tool": self.tool = key; self._say("Fill selected. Press F to change its color." if key=="Fill" else f"{key} tool selected.")
                else: return self._action(key)
                return None
            if event.key == pygame.K_ESCAPE:
                self._drag_start = self._drag_current = None; self._drag_target = None
                return None
            if getattr(event,"mod",0)&pygame.KMOD_CTRL and event.key==pygame.K_z: self._undo_edit(); return None
            if getattr(event,"mod",0)&pygame.KMOD_CTRL and event.key==pygame.K_y: self._undo_edit(True); return None
            if event.key == pygame.K_DELETE or event.key == pygame.K_BACKSPACE:
                before=self.draft; self._delete_selected()
                if before!=self.draft: self._undo.append(before); self._redo.clear()
                return None
            mods = getattr(event, "mod", 0)
            if mods & pygame.KMOD_CTRL and event.key == pygame.K_s: self._save_dialog()
            elif mods & pygame.KMOD_CTRL and event.key == pygame.K_o: self._load_dialog()
            return None
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            for index, rect in self._palette_buttons.items():
                if rect.collidepoint(pos):
                    self._fill_index = index
                    self.tool = "Fill"
                    self._say("Click an obstacle to apply this fill color")
                    return None
            for tool, rect in self._tool_buttons.items():
                if rect.collidepoint(pos): self.tool = tool; self._say("Fill selected. Press F to change its color." if tool=="Fill" else f"{tool} tool selected."); return None
            for action, rect in self._buttons.items():
                if rect.collidepoint(pos): return self._action(action)
            if self._canvas.collidepoint(pos):
                self._edit_before=self.draft
                world = self._point(pos)
                if self.tool == "Select":
                    self._drag_target = self._shape_at(world); self.selected = self._drag_target
                    if self._drag_target: self._drag_start = self._drag_current = pos
                elif self.tool in ("Rectangle", "Circle", "Triangle", "Diamond"):
                    self._drag_start = self._drag_current = pos
                elif self.tool == "Free draw": self._drag_start=self._drag_current=pos; self._free_points=[world]
                elif self.tool == "Fill": self._paint_at(world); self._remember_edit()
                elif self.tool == "Start": self.draft = replace(self.draft, start=world); self._say("Start point placed.")
                elif self.tool == "Goal": self._place_goal(world)
                elif self.tool == "Waypoint": self._place_waypoint(world)
            return None
        if event.type == pygame.MOUSEMOTION:
            if self._drag_start: self._drag_current = event.pos
            if self.tool=="Free draw" and self._drag_start and self._canvas.collidepoint(event.pos):
                p=self._point(event.pos)
                if not self._free_points or hypot(p[0]-self._free_points[-1][0],p[1]-self._free_points[-1][1])>=5: self._free_points.append(p)
            if self._drag_target and self._drag_start and self.tool == "Select":
                a = self._point(self._drag_start); b = self._point(event.pos); self._move_selected(b[0]-a[0], b[1]-a[1]); self._drag_start = event.pos
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self._drag_start and self.tool == "Free draw" and self._canvas.collidepoint(event.pos):
                p=self._point(event.pos)
                if not self._free_points or hypot(p[0]-self._free_points[-1][0],p[1]-self._free_points[-1][1])>=2: self._free_points.append(p)
                if len(self._free_points)>=3:
                    obstacles=self.draft.course.obstacles; index=len(obstacles); colors=self._colors()
                    self.draft=replace(self.draft,course=replace(self.draft.course,obstacles=(*obstacles,(f"Obstacle {index+1}",Polygon(tuple(self._free_points))))),obstacle_colors=(*colors,self.PALETTE[self._fill_index]))
                    self.selected=("shape",index); self._say("Freehand obstacle added.")
            elif self._drag_start and self.tool in ("Rectangle", "Circle", "Triangle", "Diamond") and self._canvas.collidepoint(event.pos):
                shape = self._new_shape(self._point(self._drag_start), self._point(event.pos))
                if shape:
                    obstacles = self.draft.course.obstacles
                    label = f"Obstacle {len(obstacles) + 1}"
                    colors=self._colors()
                    self.draft = replace(self.draft, course=replace(self.draft.course, obstacles=(*obstacles, (label, shape))))
                    self.selected = ("shape", len(obstacles))
                    self._say(f"{self.tool} added.")
                    self.draft=replace(self.draft,obstacle_colors=(*colors,self.PALETTE[self._fill_index]))
            self._drag_start = self._drag_current = None; self._drag_target = None; self._free_points=[]; self._remember_edit()
        return None

    def _place_goal(self, point):
        points = list(self.draft.waypoints)
        if points: points[-1] = point
        else: points.append(point)
        self.draft = replace(self.draft, waypoints=tuple(points)); self._say("Goal placed.")

    def _colors(self):
        return self.draft.obstacle_colors or tuple(None for _ in self.draft.course.obstacles)

    def _paint_at(self, point):
        target=self._shape_at(point)
        if not target or target[0]!="shape": self._say("Choose an obstacle to fill."); return
        colors=list(self._colors()); colors[target[1]]=self.PALETTE[self._fill_index]
        self.draft=replace(self.draft,obstacle_colors=tuple(colors)); self.selected=target
        self._say(f"Fill color {self._fill_index+1} applied. Press F to change color.")

    def _place_waypoint(self, point):
        points = list(self.draft.waypoints)
        if points: points.insert(len(points) - 1, point)
        else: points.append(point)
        self.draft = replace(self.draft, waypoints=tuple(points)); self._say("Waypoint added before the goal.")

    def _delete_selected(self):
        kind, index = self.selected if isinstance(self.selected, tuple) else (None, None)
        if kind == "shape" and index is not None:
            obstacles = list(self.draft.course.obstacles)
            colors=list(self._colors())
            if index < len(obstacles):
                obstacles.pop(index)
                if index<len(colors): colors.pop(index)
            self.draft = replace(self.draft, course=replace(self.draft.course, obstacles=tuple(obstacles)),obstacle_colors=tuple(colors) if any(c is not None for c in colors) else ())
            self._say("Obstacle deleted.")
        elif kind == "waypoint" and index is not None:
            points = list(self.draft.waypoints)
            if index < len(points): points.pop(index)
            self.draft = replace(self.draft, waypoints=tuple(points)); self._say("Route point deleted.")
        elif kind == "start": self._say("The start point cannot be deleted; move it instead.", True)
        else: self._say("Select an obstacle or route point first.")
        self.selected = None

    def _action(self, action: str):
        before=self.draft
        if action=="Undo": self._undo_edit(); return None
        if action=="Redo": self._undo_edit(True); return None
        if action=="Auto route":
            try:
                route=auto_route(self.draft)
                self.draft=replace(self.draft,waypoints=route); self._say(f"Route placed with {len(route)} points.")
            except (ValueError,IndexError) as exc: self._say(str(exc),True)
            if before!=self.draft: self._undo.append(before); self._redo.clear()
            return None
        if action == "Delete": self._delete_selected()
        elif action == "Clear route":
            self.draft = replace(self.draft, waypoints=()); self.selected = None; self._say("Route cleared. Add a goal before using this map.")
        elif action == "New blank":
            if self._confirm_replace():
                base = default_map(); empty = replace(base, name="Untitled map", course=replace(base.course, obstacles=()), waypoints=())
                self._replace(empty); self.saved_definition = empty
        elif action == "Built-in":
            if self._confirm_replace(): self._replace(default_map())
        elif action == "Load JSON": self._load_dialog()
        elif action == "Save JSON": self._save_dialog()
        elif action == "Use map":
            try:
                self.draft = self._validate_draft()
                return "apply"
            except Exception as exc: self._say(str(exc), True)
        if before!=self.draft: self._undo.append(before); self._redo.clear()
        return None

    def _load_dialog(self):
        if not self._confirm_replace(): return
        try:
            path = filedialog.askopenfilename(parent=self._root(), title="Open map", filetypes=(("JSON maps", "*.json"), ("All files", "*.*")))
            if not path: self._say("Open cancelled."); return
            definition = load_map(path)
            self._replace(definition)
        except Exception as exc: self._say(f"Could not load map: {exc}", True)

    def _save_dialog(self):
        try:
            valid = self._validate_draft()
            path = filedialog.asksaveasfilename(parent=self._root(), title="Save map as", defaultextension=".json", filetypes=(("JSON maps", "*.json"), ("All files", "*.*")))
            if not path: self._say("Save cancelled."); return
            save_map(valid, path)
            self.draft = valid; self.saved_definition = valid
            self._say(f"Saved {Path(path).name}.")
        except Exception as exc: self._say(f"Could not save map: {exc}", True)

    def _validate_draft(self) -> MapDefinition:
        if not self.draft.waypoints:
            raise ValueError("Add a goal waypoint before using or saving this map.")
        return validate_map(self.draft)


def _translate(shape, dx, dy):
    if isinstance(shape, Rect): return Rect(shape.x + dx, shape.y + dy, shape.width, shape.height)
    if isinstance(shape, Circle): return Circle(shape.cx + dx, shape.cy + dy, shape.radius)
    return Polygon(tuple((x + dx, y + dy) for x, y in shape.vertices))


def _inside_polygon(point, vertices):
    x, y = point; inside = False
    for i, (xi, yi) in enumerate(vertices):
        xj, yj = vertices[i - 1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi: inside = not inside
    return inside


def _draw_editor_icon(surface, name, center, color):
    """Small one-weight vector glyphs keep compact editor controls legible."""
    x,y=center; w=2
    if name in ("Select",):
        pygame.draw.lines(surface,color,True,((x-5,y-7),(x+5,y),(x,y+1),(x-1,y+6),(x-5,y-7)),w)
    elif name in ("Rectangle",): pygame.draw.rect(surface,color,pygame.Rect(x-6,y-5,12,10),w,border_radius=1)
    elif name in ("Circle",): pygame.draw.circle(surface,color,(x,y),5,w)
    elif name in ("Triangle",): pygame.draw.polygon(surface,color,((x,y-6),(x+6,y+5),(x-6,y+5)),w)
    elif name in ("Diamond",): pygame.draw.polygon(surface,color,((x,y-6),(x+6,y),(x,y+6),(x-6,y)),w)
    elif name in ("Free draw",): pygame.draw.lines(surface,color,False,((x-6,y+4),(x-3,y-2),(x,y+2),(x+4,y-5),(x+6,y-3)),w)
    elif name in ("Fill",):
        pygame.draw.polygon(surface,color,((x-5,y-3),(x+2,y-6),(x+6,y+1),(x-1,y+6),(x-5,y+2)),w)
        pygame.draw.line(surface,color,(x-3,y+2),(x+3,y-2),1)
    elif name in ("Start",):
        pygame.draw.line(surface,color,(x-4,y-6),(x-4,y+6),w); pygame.draw.lines(surface,color,False,((x-3,y-5),(x+5,y-3),(x-3,y),(x-3,y-5)),w)
    elif name in ("Goal",): pygame.draw.circle(surface,color,(x,y),6,w); pygame.draw.circle(surface,color,(x,y),2,1)
    elif name in ("Waypoint",):
        pygame.draw.lines(surface,color,False,((x-6,y+4),(x,y-3),(x+6,y+3)),1)
        for px,py in ((x-6,y+4),(x,y-3),(x+6,y+3)): pygame.draw.circle(surface,color,(px,py),2)
    elif name=="Save":
        pygame.draw.rect(surface,color,pygame.Rect(x-6,y-6,12,12),w,border_radius=2)
        pygame.draw.rect(surface,color,pygame.Rect(x-3,y+2,6,3),1)
    elif name=="Load":
        pygame.draw.lines(surface,color,False,((x-6,y-2),(x-6,y+5),(x+6,y+5),(x+6,y-2),(x+1,y-2),(x-1,y-5),(x-5,y-5)),w)
        pygame.draw.line(surface,color,(x,y-4),(x,y+2),w); pygame.draw.lines(surface,color,False,((x-3,y-1),(x,y+2),(x+3,y-1)),w)


def _text(surface, value, pos, font, color):
    surface.blit(font.render(value, True, color), pos)


def _button(surface, rect, label, font, active=False, hover=False):
    fill = (68, 54, 32) if active else HOVER if hover else RAISED
    pygame.draw.rect(surface, fill, rect, border_radius=6)
    pygame.draw.rect(surface, AMBER if active else EDGE, rect, 1, border_radius=6)
    image = font.render(label, True, AMBER if active else TEXT)
    surface.blit(image, image.get_rect(center=rect.center))


def _wrap_text(surface, text, rect, font, color):
    words = text.split(); lines = []; current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if font.size(candidate)[0] > rect.width and current: lines.append(current); current = word
        else: current = candidate
    if current: lines.append(current)
    for i, line in enumerate(lines[:3]): _text(surface, line, (rect.x, rect.y + i * (font.get_height() + 2)), font, color)
