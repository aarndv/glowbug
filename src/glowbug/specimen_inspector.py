"""Episode inspector with lineage navigation and optional God mode editing."""
from __future__ import annotations

from bisect import bisect_right
from math import cos, pi, sin
from math import isfinite
import re

import pygame

from .geometry import Circle, Polygon, Rect, shape_clearance
from .families import family_color
from .family_view import FamilyView, ancestor_family_name
from .simulation import AGENT_RADIUS, MAX_CHARGE_PER_SECOND, Outcome
from .training import EpisodeResult, PolicyGenome
from .goal import GOAL_LABEL, sensed_ray
from .goal_drawing import draw_goal_platform
from . import theme


_GEN_CAND_RE = re.compile(r"\bG(\d+)-(\d+)\b")


class SpecimenInspector:
    """Inspect and replay an EpisodeResult with live fuel HUD, parent links, and family view."""

    def __init__(
        self,
        result: EpisodeResult,
        step: float = 0.0,
        selection_status: str = "Not selected yet",
        population_results: dict[int, list] | None = None,
        summaries: list | None = None,
        training_run=None,
    ) -> None:
        self.population_results = population_results or {}
        self.summaries = list(summaries or ())
        self.training_run = training_run
        self._edit_open = False
        self._edit_values: list[str] = []
        self._edit_labels: list[str] = []
        self._edit_focus = 0
        self._edit_error = ""
        self._edit_scroll = 0
        self._edit_viewport = pygame.Rect(0, 0, 0, 0)
        self._edit_scroll_max = 0
        self._edit_replace = True
        self._edit_original_angles: tuple[float, ...] = ()
        self._edit_original_angle_values: tuple[str, ...] = ()
        self._edit_rects: list[pygame.Rect] = []
        self._toolbar_rects: dict[str, pygame.Rect] = {}
        self._feedback = ""
        self._feedback_until = 0
        self._edit_cancel = pygame.Rect(0, 0, 0, 0)
        self._edit_save = pygame.Rect(0, 0, 0, 0)
        self._edit_add = pygame.Rect(0, 0, 0, 0)
        self._edit_remove = pygame.Rect(0, 0, 0, 0)
        self._summary_by_gen = {item.generation: item for item in self.summaries}
        self._by_codename: dict[str, EpisodeResult] = {}
        self._by_gen_cand: dict[tuple[int, int], EpisodeResult] = {}
        for gen, items in self.population_results.items():
            for item in items:
                self._by_codename[item.codename] = item
                self._by_gen_cand[(item.generation, item.candidate)] = item

        self._history: list[tuple[EpisodeResult, float, str]] = []
        self.family_view: FamilyView | None = None
        self.paused = True
        self.speed = 1.0
        self.zoom = 1.0
        self._buttons: dict[str, pygame.Rect] = {}
        self._parent_links: list[tuple[pygame.Rect, EpisodeResult]] = []
        self._family_btn = pygame.Rect(0, 0, 0, 0)
        self._ancestor_btn = pygame.Rect(0, 0, 0, 0)
        self._back_btn = pygame.Rect(0, 0, 0, 0)
        self._dragging = False
        self._drag_y = 0
        self._viewport = pygame.Rect(0, 0, 0, 0)
        self._detail_rect = pygame.Rect(0, 0, 0, 0)
        self._close_rect = pygame.Rect(0, 0, 0, 0)
        self._zoom_in_rect = pygame.Rect(0, 0, 0, 0)
        self._zoom_out_rect = pygame.Rect(0, 0, 0, 0)
        self._load_specimen(result, step, selection_status)

    def _selection_for(self, result: EpisodeResult) -> str:
        summary = self._summary_by_gen.get(result.generation)
        if summary is None:
            return "Not selected yet"
        if result.candidate in getattr(summary, "protected_candidates", ()):
            return "Protected"
        return "Selected as parent" if result.candidate in summary.survivor_candidates else "Purged from parent pool"

    def _resolve_parent(self, parent_code: str) -> EpisodeResult | None:
        found = self._by_codename.get(parent_code)
        if found is not None:
            return found
        match = _GEN_CAND_RE.search(parent_code)
        if match:
            return self._by_gen_cand.get((int(match.group(1)), int(match.group(2))))
        return None

    def _load_specimen(self, result: EpisodeResult, step: float, selection_status: str) -> None:
        self.result = result
        self.elapsed = max(0.0, min(float(step), float(result.steps)))
        self.selection_status = str(selection_status)
        self.detail_scroll = 0
        self._cached_elapsed: float | None = None
        self._cached_frame = None
        self._static_rows = self._build_static_rows(result, self.selection_status)

    def _build_static_rows(self, r: EpisodeResult, selection_status: str) -> list[tuple[str, str | None]]:
        rows: list[tuple[str, str | None]] = [
            ("Final result", None),
            ("Selection", selection_status),
            ("Outcome", f"Timeout · {r.step_limit} steps" if r.outcome is Outcome.TIMEOUT else r.outcome.value.title()),
            ("Duration", f"{r.steps} / {r.step_limit} steps ({r.steps / 60:.2f}s)"),
            ("Fitness", f"{r.fitness:.4f}"),
        ]
        if r.goal_platform_enabled:
            rows.append(("Best goal overlap", f"{r.peak_goal_overlap:.1%}"))
        rows.extend([
            ("Progress score", str(r.progress_score)),
            ("End fuel", f"{r.fuel_remaining:.2f} / {r.fuel_config.capacity:g}"),
            ("Fuel consumed", f"{r.fuel_consumed:.2f} (detectors {r.detector_fuel_consumed:.2f})"),
            ("Fuel recharged", f"{r.fuel_recharged:.2f}"),
            ("Configuration", None),
            ("Generation / ID", f"Gen {r.generation} · Candidate #{r.candidate} · Seed {r.seed}"),
            ("Map", r.map_definition.name),
            ("Fuel rules", f"start {r.fuel_config.start_amount:g} · cap {r.fuel_config.capacity:g} · move {r.fuel_config.movement_cost:g} · ×{r.fuel_config.recharge_multiplier:g} · walls {'on' if r.fuel_config.recharge_at_walls else 'off'}"),
            ("Sensor rules", f"{len(r.genome.ray_angles)} rays ({r.sensor_config.min_rays}–{r.sensor_config.max_rays}) · {r.sensor_config.ray_length:g}px · {r.sensor_config.fuel_per_ray_second:g}/s"),
        ])
        backend = getattr(r, "evaluation_backend", None)
        fitness_version = getattr(r, "fitness_version", None)
        if backend is not None:
            rows.append(("Backend", f"{backend} · {fitness_version or ''}"))
        rows.append(("Policy weights", None))
        rows.extend((f"w{i}", f"{v:.5f}") for i, v in enumerate(r.genome.weights))
        return rows

    def _frame_data(self):
        """Compute interpolated state, raycast hits, and live charge rate once per step."""
        if self._cached_elapsed == self.elapsed and self._cached_frame is not None:
            return self._cached_frame
        pos, heading, fuel = self._state()
        r = self.result
        course = r.map_definition.course
        goal_pos = r.map_definition.waypoints[-1] if r.goal_platform_enabled else None
        rays = [
            sensed_ray(course, pos, heading + rel, r.sensor_config.ray_length, goal_pos)
            for rel in r.genome.ray_angles
        ]
        # Compute live recharge rate for HUD
        clearance = min((shape_clearance(pos, obs) - AGENT_RADIUS for _, obs in course.obstacles), default=float("inf"))
        if r.fuel_config.recharge_at_walls:
            b = course.bounds
            wall_c = min(pos[0] - b.left, b.right - pos[0], pos[1] - b.top, b.bottom - pos[1]) - AGENT_RADIUS
            clearance = min(clearance, wall_c)
        dead = self.elapsed >= r.steps and r.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL)
        charge_rate = (
            MAX_CHARGE_PER_SECOND * r.fuel_config.recharge_multiplier * (1.0 - clearance / r.fuel_config.charge_range)
            if (not dead and 0.0 < clearance < r.fuel_config.charge_range) else 0.0
        )
        self._cached_elapsed = self.elapsed
        self._cached_frame = (pos, heading, fuel, rays, charge_rate)
        return self._cached_frame

    def update(self, elapsed: float) -> None:
        if self.family_view is not None:
            return
        if not self.paused and self.result.steps > 0:
            self.elapsed = min(float(self.result.steps), self.elapsed + max(0.0, elapsed) * 60.0 * self.speed)
            if self.elapsed >= self.result.steps:
                self.paused = True

    def handle_event(self, event: pygame.event.Event) -> bool:
        if self._edit_open:
            return self._handle_edit_event(event)
        if self.family_view is not None:
            if self.family_view.handle_event(event):
                self.family_view = None
            elif self.family_view.selected_specimen is not None:
                chosen = self.family_view.selected_specimen
                self.family_view = None
                self._navigate_to(chosen)
            return False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self._history:
                    self._navigate_back()
                    return False
                return True
            if event.key == pygame.K_SPACE:
                if self.elapsed >= self.result.steps:
                    self.elapsed = 0.0
                self.paused = not self.paused
            elif event.key == pygame.K_RIGHT:
                self.elapsed = min(float(self.result.steps), self.elapsed + 1.0)
                self.paused = True
            elif event.key == pygame.K_LEFT:
                self.elapsed = max(0.0, self.elapsed - 1.0)
                self.paused = True
            elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                self.zoom = min(4.0, self.zoom * 1.2)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.zoom = max(0.5, self.zoom / 1.2)
            elif event.key == pygame.K_LEFTBRACKET:
                self.speed = max(0.125, self.speed / 2)
            elif event.key == pygame.K_RIGHTBRACKET:
                self.speed = min(64.0, self.speed * 2)
        elif event.type == pygame.MOUSEWHEEL:
            position = pygame.mouse.get_pos()
            if self._detail_rect.collidepoint(position):
                self.detail_scroll = max(0, self.detail_scroll - event.y * 40)
            elif self._viewport.collidepoint(position):
                self.zoom = max(0.5, min(4.0, self.zoom * (1.12 ** event.y)))
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                pos = event.pos
                if self._history and self._back_btn.collidepoint(pos):
                    self._navigate_back()
                    return False
                if self._close_rect.collidepoint(pos):
                    return True
                for key, button in self._toolbar_rects.items():
                    if button.collidepoint(pos):
                        self._toolbar_action(key)
                        return False
                if self._family_btn.width > 0 and self._family_btn.collidepoint(pos):
                    fam = getattr(self.result, "family_name", "")
                    if fam:
                        self.family_view = FamilyView(fam, self.population_results, self.summaries, include_branches=False)
                    return False
                if self._ancestor_btn.width > 0 and self._ancestor_btn.collidepoint(pos):
                    fam = getattr(self.result, "family_name", "")
                    if fam:
                        self.family_view = FamilyView(ancestor_family_name(fam), self.population_results, self.summaries, include_branches=True)
                    return False
                for link_rect, parent_res in self._parent_links:
                    if link_rect.collidepoint(pos):
                        self._navigate_to(parent_res)
                        return False
                target = next((key for key, rect in self._buttons.items() if rect.collidepoint(pos)), None)
                if target == "play":
                    if self.elapsed >= self.result.steps:
                        self.elapsed = 0.0
                    self.paused = not self.paused
                elif target == "restart":
                    self.elapsed = 0.0
                    self.paused = True
                elif target == "step":
                    self.elapsed = min(float(self.result.steps), self.elapsed + 1.0)
                    self.paused = True
                elif target == "slower":
                    self.speed = max(0.125, self.speed / 2)
                elif target == "faster":
                    self.speed = min(64.0, self.speed * 2)
                if target is not None:
                    return False
                if self._zoom_in_rect.collidepoint(pos):
                    self.zoom = min(4.0, self.zoom * 1.2)
                elif self._zoom_out_rect.collidepoint(pos):
                    self.zoom = max(0.5, self.zoom / 1.2)
                elif self._detail_rect.collidepoint(pos):
                    self._dragging, self._drag_y = True, pos[1]
            elif event.button == 4:
                if self._viewport.collidepoint(event.pos):
                    self.zoom = min(4.0, self.zoom * 1.12)
                elif self._detail_rect.collidepoint(event.pos):
                    self.detail_scroll = max(0, self.detail_scroll - 36)
            elif event.button == 5:
                if self._viewport.collidepoint(event.pos):
                    self.zoom = max(0.5, self.zoom / 1.12)
                elif self._detail_rect.collidepoint(event.pos):
                    self.detail_scroll += 36
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._dragging = False
        elif event.type == pygame.MOUSEMOTION and self._dragging:
            delta = event.pos[1] - self._drag_y
            self._drag_y = event.pos[1]
            if self._detail_rect.collidepoint(event.pos):
                self.detail_scroll = max(0, self.detail_scroll - delta)
        return False

    def _navigate_to(self, target: EpisodeResult) -> None:
        self._history.append((self.result, self.elapsed, self.selection_status))
        self.paused = True
        self._load_specimen(target, 0.0, self._selection_for(target))

    def _god_enabled(self) -> bool:
        return bool(self.training_run is not None and getattr(self.training_run, "god_mode", False))

    def _can_edit(self) -> bool:
        return bool(self._god_enabled() and self.training_run.can_edit_specimen(self.result.generation))

    def _toolbar_action(self, action: str) -> None:
        if action == "edit":
            if self._can_edit():
                self._begin_edit()
            else:
                self._feedback = "Editing is available only while God mode is paused on the current generation"
        else:
            try:
                if action == "purge":
                    self.training_run.purge_specimen(self.result.generation, self.result.candidate)
                    self._feedback = "Specimen excluded from parent selection"
                elif action == "force":
                    self.training_run.force_parent(self.result.generation, self.result.candidate)
                    self._feedback = "Specimen forced into parent selection"
                elif action == "family":
                    self.training_run.purge_family(self.result.generation, self.result.family_name)
                    self._feedback = f"Family {self.result.family_name} excluded from parent selection"
            except ValueError as exc:
                self._feedback = str(exc)

    def _begin_edit(self) -> None:
        genome = self.result.genome
        n = len(genome.ray_angles)
        self._edit_labels = [f"Detector {i + 1} angle (deg)" for i in range(n)]
        self._edit_values = [repr(angle * 180 / pi) for angle in genome.ray_angles]
        self._edit_original_angles = genome.ray_angles
        self._edit_original_angle_values = tuple(self._edit_values)
        self._edit_labels += ["Turn bias", *(f"Turn detector {i + 1}" for i in range(n)), "Speed bias", *(f"Speed detector {i + 1}" for i in range(n))]
        self._edit_values += [repr(value) for value in genome.weights]
        self._edit_focus = 0
        self._edit_replace = True
        self._edit_scroll = 0
        self._edit_error = ""
        self._edit_open = True
        pygame.key.start_text_input()

    def _handle_edit_event(self, event) -> bool:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self._edit_open = False
                pygame.key.stop_text_input()
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._commit_edit()
            elif event.key == pygame.K_TAB and self._edit_values:
                step = -1 if event.mod & pygame.KMOD_SHIFT else 1
                self._edit_focus = (self._edit_focus + step) % len(self._edit_values)
                self._edit_replace = True
                self._ensure_edit_focus_visible()
            elif event.key == pygame.K_BACKSPACE:
                self._edit_values[self._edit_focus] = "" if self._edit_replace else self._edit_values[self._edit_focus][:-1]
                self._edit_replace = False
            elif event.key == pygame.K_a and (event.mod & pygame.KMOD_CTRL):
                self._edit_replace = True
        elif event.type == pygame.TEXTINPUT:
            value = event.text
            if all(char in "0123456789.-+eE" for char in value):
                if self._edit_replace:
                    self._edit_values[self._edit_focus] = ""
                self._edit_values[self._edit_focus] += value
                self._edit_replace = False
        elif event.type == pygame.MOUSEWHEEL and self._edit_viewport.collidepoint(pygame.mouse.get_pos()):
            self._edit_scroll = max(0, min(self._edit_scroll_max, self._edit_scroll - event.y * 50))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._edit_add.collidepoint(event.pos):
                self._adjust_detector_count(1)
            elif self._edit_remove.collidepoint(event.pos):
                self._adjust_detector_count(-1)
            elif self._edit_cancel.collidepoint(event.pos):
                self._edit_open = False
                pygame.key.stop_text_input()
            elif self._edit_save.collidepoint(event.pos):
                self._commit_edit()
            elif self._edit_viewport.collidepoint(event.pos):
                for index, rect in enumerate(self._edit_rects):
                    if rect.collidepoint(event.pos):
                        self._edit_focus = index
                        self._edit_replace = True
                        self._ensure_edit_focus_visible()
                        break
        return False

    def _adjust_detector_count(self, delta: int) -> None:
        n = self._edited_detector_count()
        config = self.result.sensor_config
        new_n = max(config.min_rays, min(config.max_rays, n + delta))
        if new_n == n:
            return
        angles = [self._safe_float(value, 0.0) for value in self._edit_values[:n]]
        weights = [self._safe_float(value, 0.0) for value in self._edit_values[n:]]
        bias, forward = weights[0], weights[1:1 + n]
        speed_bias, turn = weights[1 + n], weights[2 + n:]
        if new_n > n:
            angles.append(0.0); forward.append(0.0); turn.append(0.0)
        else:
            angles.pop(); forward.pop(); turn.pop()
        self._edit_labels = [f"Detector {i + 1} angle (deg)" for i in range(new_n)]
        self._edit_values = [repr(value) for value in angles]
        self._edit_labels += ["Turn bias", *(f"Turn detector {i + 1}" for i in range(new_n)), "Speed bias", *(f"Speed detector {i + 1}" for i in range(new_n))]
        self._edit_values += [repr(value) for value in (bias, *forward, speed_bias, *turn)]
        self._edit_focus = min(self._edit_focus, len(self._edit_values) - 1)
        self._ensure_edit_focus_visible()

    def _edited_detector_count(self) -> int:
        return max(0, (len(self._edit_values) - 2) // 3)

    def _ensure_edit_focus_visible(self) -> None:
        if not self._edit_values or not self._edit_viewport.height:
            return
        rows = (len(self._edit_values) + 1) // 2
        row = self._edit_focus % rows
        top, bottom = row * 28, row * 28 + 24
        if top < self._edit_scroll:
            self._edit_scroll = top
        elif bottom > self._edit_scroll + self._edit_viewport.height:
            self._edit_scroll = bottom - self._edit_viewport.height
        self._edit_scroll = max(0, min(self._edit_scroll_max, self._edit_scroll))

    @staticmethod
    def _safe_float(value, default):
        try:
            parsed = float(value)
            return parsed if isfinite(parsed) else default
        except (TypeError, ValueError):
            return default

    def _commit_edit(self) -> None:
        try:
            parsed = [float(value) for value in self._edit_values]
            if not all(isfinite(value) for value in parsed):
                raise ValueError("Enter finite numbers for every trait")
            n = self._edited_detector_count()
            angles = parsed[:n]
            if any(not -360.0 <= value <= 360.0 for value in angles):
                raise ValueError("Detector angles must be between -360 and 360 degrees")
            weights = parsed[n:]
            if any(not -4.0 <= value <= 4.0 for value in weights):
                raise ValueError("Policy weights must be between -4 and 4")
            normalized_angles = tuple(
                self._edit_original_angles[i] if i < len(self._edit_original_angles)
                and self._edit_values[i] == self._edit_original_angle_values[i]
                else (value * pi / 180.0) % (2.0 * pi)
                for i, value in enumerate(angles)
            )
            self.training_run.edit_specimen(
                self.result.generation, self.result.candidate,
                PolicyGenome(tuple(weights), normalized_angles),
            )
            self._edit_open = False
            pygame.key.stop_text_input()
            self._feedback = "Trait changes queued for authoritative reevaluation"
        except ValueError as exc:
            self._edit_error = str(exc)


    def _navigate_back(self) -> None:
        prev_res, prev_elapsed, prev_status = self._history.pop()
        self.paused = True
        self._load_specimen(prev_res, prev_elapsed, prev_status)

    def draw(self, surface: pygame.Surface, fonts: dict, mouse: tuple) -> None:
        from . import app

        if self.family_view is not None:
            self.family_view.draw(surface, fonts, mouse)
            return

        surface.blit(app._get_scrim(surface.get_size(), 170), (0, 0))
        w, h = surface.get_size()
        rect = pygame.Rect(10, 10, max(1, w - 20), max(1, h - 20)) if (w < 1120 or h < 720) else pygame.Rect(24, 24, w - 48, h - 48)
        theme.draw_panel(surface, rect, fill=theme.BG, radius=theme.RADIUS_PANEL, border=theme.EDGE_LIGHT)

        title_font = fonts["title"]
        small_font = fonts["small"]
        num_font = fonts["number_sm"]
        pad = 22
        header_h = 62

        family_name = getattr(self.result, "family_name", "")
        is_baseline = (self.result.baseline_action_seed is not None) or not family_name
        identity_color = theme.MUTED if is_baseline else family_color(family_name)

        self._close_rect = pygame.Rect(rect.right - pad - theme.ICON_BTN_SIZE, rect.y + 15, theme.ICON_BTN_SIZE, theme.ICON_BTN_SIZE)
        close_hover = self._close_rect.collidepoint(mouse)
        theme.draw_icon_button(surface, self._close_rect, "close", hover=close_hover)

        title_x = rect.x + pad
        if self._history:
            self._back_btn = pygame.Rect(rect.x + pad, rect.y + 15, 84, theme.CONTROL_HEIGHT)
            theme.draw_button(
                surface,
                self._back_btn,
                "Back",
                small_font,
                icon="chevron_left",
                hover=self._back_btn.collidepoint(mouse),
            )
            title_x = self._back_btn.right + 14
        else:
            self._back_btn = pygame.Rect(0, 0, 0, 0)

        theme.aa_circle(surface, identity_color, (title_x + 6, rect.y + 31), 6)
        title_width = max(80, self._close_rect.x - (title_x + 20) - 12)
        app._text(surface, app._fitted_text(self.result.codename, title_font, title_width), (title_x + 20, rect.y + 18), title_font, theme.TEXT)

        content_top = rect.y + header_h
        content_bottom = rect.bottom - 54
        content_h = max(120, content_bottom - content_top)
        left_w = int((rect.width - 3 * pad) * 0.60)
        left = pygame.Rect(rect.x + pad, content_top, left_w, content_h)
        right = pygame.Rect(left.right + pad, content_top, rect.right - pad - (left.right + pad), content_h)

        self._viewport = pygame.Rect(left.x, left.y, left.width, max(120, left.height - 54))
        theme.draw_panel(surface, left, fill=theme.SURFACE, radius=theme.RADIUS_CARD)
        theme.draw_panel(surface, right, fill=theme.SURFACE, radius=theme.RADIUS_CARD)

        pos, heading, fuel, rays, charge_rate = self._frame_data()
        self._draw_course(surface, self._viewport, fonts, pos, heading, fuel, rays, charge_rate)

        # Playback & zoom toolbar in a flat BG transport strip under viewport
        btn_s = theme.ICON_BTN_SIZE
        strip_y = left.bottom - 45
        strip_h = btn_s + 4
        btn_y = strip_y + 2
        cx = left.x + 12 + 4
        self._zoom_out_rect = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        self._zoom_in_rect = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 6
        divider_x = cx
        cx += 7

        self._buttons = {}
        self._buttons["play"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        self._buttons["restart"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        self._buttons["step"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 6
        self._buttons["slower"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        speed_rect = pygame.Rect(cx, btn_y, 46, btn_s)
        cx += 46 + 2
        self._buttons["faster"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 4

        strip_rect = pygame.Rect(left.x + 12, strip_y, cx - (left.x + 12), strip_h)
        theme.draw_panel(surface, strip_rect, fill=theme.BG, radius=theme.RADIUS_CARD)
        pygame.draw.line(surface, theme.EDGE, (divider_x, strip_rect.y + 6), (divider_x, strip_rect.bottom - 6), 1)

        theme.draw_icon_button(surface, self._zoom_out_rect, "zoom_out", hover=self._zoom_out_rect.collidepoint(mouse))
        theme.draw_icon_button(surface, self._zoom_in_rect, "zoom_in", hover=self._zoom_in_rect.collidepoint(mouse))

        for key, icon_name in (
            ("play", "play" if self.paused else "pause"),
            ("restart", "restart"),
            ("step", "step_forward"),
            ("slower", "slower"),
            ("faster", "faster"),
        ):
            button = self._buttons[key]
            theme.draw_icon_button(
                surface,
                button,
                icon_name,
                hover=button.collidepoint(mouse),
                active=(key == "play" and not self.paused),
            )
        app._center_text(surface, f"{self.speed:g}×", speed_rect, num_font, theme.SECONDARY)
        step_str = f"Step {int(self.elapsed)} / {self.result.steps}"
        step_img = num_font.render(step_str, True, theme.SECONDARY)
        surface.blit(step_img, (left.right - 14 - step_img.get_width(), strip_rect.centery - step_img.get_height() // 2))

        # Right panel: pinned Lineage & Family card on top, scrollable details below
        lineage_bottom = self._draw_lineage_card(surface, right, fonts, mouse, is_baseline, family_name)
        self._detail_rect = pygame.Rect(right.x, lineage_bottom + 6, right.width, max(60, right.bottom - (lineage_bottom + 6)))
        self._draw_details(surface, self._detail_rect, fonts, pos, heading, fuel, rays)

        pygame.draw.line(surface, theme.EDGE, (rect.x + pad, content_bottom + 10), (rect.right - pad, content_bottom + 10), 1)
        if not self._god_enabled():
            footer = "Space: play/pause  ·  Left / Right: step  ·  [ / ]: speed  ·  Wheel: zoom / scroll  ·  Click parents or family to navigate"
            app._text(surface, app._fitted_text(footer, small_font, rect.width - pad * 2), (rect.x + pad, rect.bottom - 32), small_font, theme.MUTED)

        self._toolbar_rects = {}
        if self._god_enabled():
            current = self.result.generation == getattr(self.training_run, "_population_generation", None)
            x = rect.x + pad
            btn_y = rect.bottom - 42
            for key, label, width, icon, is_danger in (
                ("purge", "Purge specimen", 148, "trash", True),
                ("force", "Force parent", 116, None, False),
                ("family", "Purge family", 128, "trash", True),
                ("edit", "Edit traits", 112, "edit", False),
            ):
                button = pygame.Rect(x, btn_y, width, theme.CONTROL_HEIGHT)
                self._toolbar_rects[key] = button
                enabled = current and (self._can_edit() if key == "edit" else True)
                theme.draw_button(
                    surface,
                    button,
                    label,
                    small_font,
                    icon=icon,
                    danger=is_danger,
                    hover=button.collidepoint(mouse),
                    enabled=enabled,
                )
                x = button.right + 8
            feedback = self._feedback or ("Current generation controls" if current else "Historical specimens are read only")
            fb_x = x + 6
            fb_w = max(0, rect.right - pad - fb_x)
            if fb_w > 24:
                fb_y = btn_y + (theme.CONTROL_HEIGHT - small_font.get_height()) // 2
                app._text(surface, app._fitted_text(feedback, small_font, fb_w), (fb_x, fb_y), small_font, theme.MUTED)

        if close_hover and not self._edit_open:
            app._draw_tooltip(surface, "Close (Esc)", self._close_rect, fonts)
        if self._edit_open:
            self._draw_edit_modal(surface, fonts, mouse)

    def _draw_edit_modal(self, surface, fonts, mouse):
        from . import app
        w, h = surface.get_size()
        surface.blit(app._get_scrim((w, h), 190), (0, 0))
        rows = (len(self._edit_values) + 1) // 2
        row_pitch = 28
        input_h = 24
        footer_h = 72
        modal_h = min(h - 36, 76 + rows * row_pitch + footer_h)
        modal_w = min(w - 32, 740)
        modal = pygame.Rect((w - modal_w) // 2, (h - modal_h) // 2, modal_w, modal_h)
        theme.draw_panel(surface, modal, fill=theme.BG, radius=theme.RADIUS_PANEL, border=theme.EDGE_LIGHT)

        app._text(surface, "Edit evolvable traits", (modal.x + 20, modal.y + 14), fonts["section"], theme.TEXT)
        app._text(surface, "Angles: -360 to 360 degrees  ·  Weights: -4 to 4", (modal.x + 20, modal.y + 42), fonts["small"], theme.MUTED)

        edited_count = self._edited_detector_count()
        self._edit_add = pygame.Rect(modal.right - 20 - 28, modal.y + 14, 28, 28)
        self._edit_remove = pygame.Rect(self._edit_add.x - 4 - 28, modal.y + 14, 28, 28)
        det_label = f"Detectors: {edited_count}"
        det_img = fonts["small"].render(det_label, True, theme.SECONDARY)
        surface.blit(det_img, (self._edit_remove.x - 10 - det_img.get_width(), self._edit_remove.centery - det_img.get_height() // 2))
        theme.draw_icon_button(
            surface,
            self._edit_remove,
            "minus",
            hover=self._edit_remove.collidepoint(mouse),
            enabled=edited_count > self.result.sensor_config.min_rays,
        )
        theme.draw_icon_button(
            surface,
            self._edit_add,
            "plus",
            hover=self._edit_add.collidepoint(mouse),
            enabled=edited_count < self.result.sensor_config.max_rays,
        )

        self._edit_rects = []
        gap = 20
        col_w = (modal.width - 40 - gap) // 2
        content_y = modal.y + 70
        self._edit_viewport = pygame.Rect(modal.x + 14, content_y, modal.width - 28, max(40, modal.bottom - footer_h - content_y))
        total_content_h = rows * row_pitch
        self._edit_scroll_max = max(0, total_content_h - self._edit_viewport.height)
        self._edit_scroll = max(0, min(self._edit_scroll, self._edit_scroll_max))
        old_clip = surface.get_clip()
        surface.set_clip(self._edit_viewport)
        for index, (label, value) in enumerate(zip(self._edit_labels, self._edit_values)):
            col, row = divmod(index, rows)
            x, y = modal.x + 20 + col * (col_w + gap), content_y + row * row_pitch - self._edit_scroll
            app._text(surface, app._fitted_text(label, fonts["small"], col_w - 94), (x, y + 4), fonts["small"], theme.MUTED)
            field = pygame.Rect(x + col_w - 88, y, 88, input_h)
            self._edit_rects.append(field)
            focused = index == self._edit_focus
            if focused and not self._edit_replace:
                shown = value
            else:
                try:
                    shown = f"{float(value):.6g}"
                except ValueError:
                    shown = value
            theme.draw_input(
                surface,
                field,
                shown,
                fonts["number_sm"],
                editing=focused,
                hover=field.collidepoint(mouse),
                padding_x=8,
            )
        surface.set_clip(old_clip)
        if self._edit_scroll_max:
            track = pygame.Rect(modal.right - 10, self._edit_viewport.y + 2, 4, self._edit_viewport.height - 4)
            theme.draw_scrollbar(surface, track, self._edit_scroll, self._edit_viewport.height, total_content_h)

        # Dedicated footer separated by hairline: error row above, scroll hint + actions below
        footer_top = modal.bottom - footer_h
        pygame.draw.line(surface, theme.EDGE, (modal.x + 20, footer_top + 4), (modal.right - 20, footer_top + 4), 1)
        if self._edit_error:
            app._text(surface, app._fitted_text(self._edit_error, fonts["small"], modal.width - 40), (modal.x + 20, footer_top + 10), fonts["small"], theme.CORAL)

        self._edit_save = pygame.Rect(modal.right - 20 - 92, modal.bottom - 40, 92, theme.CONTROL_HEIGHT)
        self._edit_cancel = pygame.Rect(self._edit_save.x - 8 - 88, modal.bottom - 40, 88, theme.CONTROL_HEIGHT)
        if self._edit_scroll_max:
            hint_w = max(40, self._edit_cancel.x - (modal.x + 20) - 12)
            hint_y = self._edit_cancel.centery - fonts["micro"].get_height() // 2
            app._text(surface, app._fitted_text("Scroll or Tab to reach every field", fonts["micro"], hint_w), (modal.x + 20, hint_y), fonts["micro"], theme.MUTED)
        theme.draw_button(surface, self._edit_cancel, "Cancel", fonts["small"], hover=self._edit_cancel.collidepoint(mouse))
        theme.draw_button(surface, self._edit_save, "Apply", fonts["small"], primary=True, hover=self._edit_save.collidepoint(mouse))

    def _draw_lineage_card(self, surface, right: pygame.Rect, fonts, mouse, is_baseline: bool, family_name: str) -> int:
        from . import app

        self._parent_links = []
        self._family_btn = pygame.Rect(0, 0, 0, 0)
        self._ancestor_btn = pygame.Rect(0, 0, 0, 0)

        card_x = right.x + 12
        card_w = right.width - 24
        y = right.y + 12
        ancestor = ancestor_family_name(family_name) if not is_baseline else ""
        is_branched = bool(ancestor and ancestor != family_name)
        parents = self.result.parent_codes or ()
        card_h = 114 + (32 if parents else 22)
        card = pygame.Rect(card_x, y, card_w, card_h)
        theme.draw_panel(surface, card, fill=theme.RAISED, radius=theme.RADIUS_CARD)

        # Current Family (prominent)
        app._text(surface, "Current family", (card.x + 14, card.y + 10), fonts["small"], theme.MUTED)
        if is_baseline:
            app._text(surface, "Baseline / unassigned", (card.x + 14, card.y + 28), fonts["section"], theme.SECONDARY)
        else:
            fam_col = family_color(family_name)
            theme.aa_circle(surface, fam_col, (card.x + 20, card.y + 39), 5)
            btn_w = 104
            app._text(surface, app._fitted_text(family_name, fonts["section"], card.width - btn_w - 48), (card.x + 32, card.y + 29), fonts["section"], theme.TEXT)
            if self.population_results:
                self._family_btn = pygame.Rect(card.right - btn_w - 12, card.y + 24, btn_w, 28)
                theme.draw_button(
                    surface,
                    self._family_btn,
                    "View family",
                    fonts["small"],
                    hover=self._family_btn.collidepoint(mouse),
                    radius=theme.RADIUS_CONTROL,
                )

        # Ancestor Family (prominent)
        anc_y = card.y + 62
        app._text(surface, "Ancestor family", (card.x + 14, anc_y), fonts["small"], theme.MUTED)
        if is_baseline:
            app._text(surface, "—", (card.x + 14, anc_y + 18), fonts["body"], theme.MUTED)
        else:
            anc_col = family_color(ancestor)
            theme.aa_circle(surface, anc_col, (card.x + 20, anc_y + 27), 4)
            btn_w = 104
            app._text(surface, app._fitted_text(ancestor, fonts["body"], card.width - btn_w - 48), (card.x + 32, anc_y + 18), fonts["body"], theme.TEXT if is_branched else theme.SECONDARY)
            if is_branched and self.population_results:
                self._ancestor_btn = pygame.Rect(card.right - btn_w - 12, anc_y + 12, btn_w, 28)
                theme.draw_button(
                    surface,
                    self._ancestor_btn,
                    "View lineage",
                    fonts["small"],
                    hover=self._ancestor_btn.collidepoint(mouse),
                    radius=theme.RADIUS_CONTROL,
                )
            else:
                tag_w = fonts["micro"].size("Founder")[0] + 14
                tag = pygame.Rect(card.right - tag_w - 12, anc_y + 17, tag_w, 19)
                theme.draw_badge(surface, tag, "Founder", fonts["micro"], fill=theme.SURFACE, ink=theme.MUTED, border=theme.EDGE)

        # Clickable Parent pointers
        par_y = card.y + 108
        pygame.draw.line(surface, theme.EDGE, (card.x + 12, par_y - 4), (card.right - 12, par_y - 4), 1)
        app._text(surface, "Parents", (card.x + 14, par_y + 4), fonts["small"], theme.MUTED)
        if not parents:
            app._text(surface, "Founder (no parents)", (card.x + 76, par_y + 4), fonts["small"], theme.SECONDARY)
        else:
            px = card.x + 74
            max_x = card.right - 12
            for pcode in parents:
                target = self._resolve_parent(pcode)
                match = _GEN_CAND_RE.search(pcode)
                short_lbl = f"G{match.group(1)}-{match.group(2)}" if match else pcode[:14]
                pill_w = min(max_x - px, fonts["number_sm"].size(short_lbl)[0] + (24 if target else 14))
                if pill_w < 34:
                    break
                pill = pygame.Rect(px, par_y + 1, pill_w, 22)
                if target is not None:
                    hov = pill.collidepoint(mouse)
                    pcol = family_color(target.family_name)
                    pygame.draw.rect(surface, theme.HOVER if hov else theme.RAISED, pill, border_radius=theme.RADIUS_CONTROL)
                    pygame.draw.rect(surface, theme.AMBER if hov else theme.EDGE_LIGHT, pill, 1, border_radius=theme.RADIUS_CONTROL)
                    theme.aa_circle(surface, pcol, (pill.x + 9, pill.centery), 3)
                    app._text(surface, short_lbl, (pill.x + 17, pill.y + 4), fonts["number_sm"], theme.AMBER if hov else theme.TEXT)
                    self._parent_links.append((pill, target))
                else:
                    pygame.draw.rect(surface, theme.SURFACE, pill, border_radius=theme.RADIUS_CONTROL)
                    app._center_text(surface, short_lbl, pill, fonts["number_sm"], theme.MUTED)
                px += pill_w + 6

        return card.bottom

    def _draw_course(self, surface, viewport, fonts, pos, heading, fuel, rays, charge_rate):
        from . import app

        result = self.result
        identity_color = theme.MUTED if result.baseline_action_seed is not None else family_color(result.family_name)
        definition = result.map_definition
        course = definition.course
        old_clip = surface.get_clip()
        surface.set_clip(viewport)
        pygame.draw.rect(surface, theme.COURSE, viewport, border_radius=theme.RADIUS_CARD)
        diameter = 2 * (result.sensor_config.ray_length + 30)
        scale = min((viewport.width - 48) / diameter, (viewport.height - 92) / diameter) * self.zoom
        ox = viewport.centerx - pos[0] * scale
        oy = viewport.centery - pos[1] * scale

        def p(point):
            return int(ox + point[0] * scale), int(oy + point[1] * scale)

        b = course.bounds
        brect = pygame.Rect(p((b.x, b.y)), (max(1, int(b.width * scale)), max(1, int(b.height * scale))))
        pygame.draw.rect(surface, theme.COURSE, brect)
        pygame.draw.rect(surface, theme.EDGE_LIGHT, brect, 2)
        if result.goal_platform_enabled:
            draw_goal_platform(surface, p(definition.waypoints[-1]), scale)
        obstacle_colors = getattr(definition, "obstacle_colors", ()) or ()
        for index, (name, shape) in enumerate(course.obstacles):
            color = obstacle_colors[index] if index < len(obstacle_colors) and obstacle_colors[index] is not None else theme.OBSTACLE
            if isinstance(shape, Rect):
                pygame.draw.rect(surface, color, pygame.Rect(p((shape.x, shape.y)), (max(1, int(shape.width * scale)), max(1, int(shape.height * scale)))))
            elif isinstance(shape, Circle):
                pygame.draw.circle(surface, color, p((shape.cx, shape.cy)), max(1, int(shape.radius * scale)))
            elif isinstance(shape, Polygon):
                pygame.draw.polygon(surface, color, [p(v) for v in shape.vertices])
        for point in definition.waypoints:
            theme.aa_circle(surface, theme.AMBER, p(point), max(3, int(4 * scale)))
        path = result.path
        if len(path) > 1:
            pygame.draw.lines(surface, identity_color, False, [p(point) for point in path], max(1, int(2 * scale)))
        center = p(pos)
        for hit in rays:
            end_pt = p(hit.end)
            if hit.hit:
                col = theme.GREEN if hit.hit_label == GOAL_LABEL else theme.AMBER
                pygame.draw.line(surface, col, center, end_pt, 2)
                theme.aa_circle(surface, col, end_pt, 2)
            else:
                theme.aa_line(surface, theme.RAY_MISS, center, end_pt)
        radius = max(7, int(12 * scale))
        theme.aa_circle(surface, theme.BG, center, radius + 2)
        theme.aa_circle(surface, identity_color, center, radius)
        tip = p((pos[0] + cos(heading) * 16, pos[1] + sin(heading) * 16))
        pygame.draw.line(surface, theme.BG, center, tip, max(2, int(2 * scale)))

        # Prominent live Fuel + Telemetry HUD strip at the bottom of the course viewport
        hud = pygame.Rect(viewport.x + 12, viewport.bottom - 52, viewport.width - 24, 40)
        theme.draw_panel(surface, hud, fill=theme.BG, radius=theme.RADIUS_CARD)
        cap = max(1e-6, result.fuel_config.capacity)
        pct = max(0.0, min(1.0, fuel / cap))
        fuel_color = theme.GREEN if pct > 0.25 else theme.CORAL
        fuel_label = f"Fuel {fuel:.1f}/{result.fuel_config.capacity:g} ({pct:.0%})"
        fuel_img = fonts["number_sm"].render(fuel_label, True, theme.TEXT)
        surface.blit(fuel_img, (hud.x + 12, hud.y + 6))
        left_info_right = hud.x + 12 + fuel_img.get_width()
        if charge_rate > 0.0:
            chg_txt = f"+{charge_rate:.1f}/s"
            chg_img = fonts["number_sm"].render(chg_txt, True, theme.GREEN)
            chg_x = left_info_right + 10
            surface.blit(chg_img, (chg_x, hud.y + 6))
            left_info_right = chg_x + chg_img.get_width()
        gauge = pygame.Rect(hud.x + 12, hud.y + 25, min(220, hud.width // 2 - 24), 7)
        pygame.draw.rect(surface, theme.SURFACE, gauge, border_radius=4)
        fill_w = round(gauge.width * pct)
        if fill_w:
            pygame.draw.rect(surface, fuel_color, pygame.Rect(gauge.x, gauge.y, fill_w, gauge.height), border_radius=4)

        left_hud_right = max(gauge.right, left_info_right)
        telem_max_w = max(40, hud.right - 12 - left_hud_right - 16)
        telem = f"Pos {pos[0]:.1f}, {pos[1]:.1f}  ·  Hdg {heading * 180 / pi:.1f}°  ·  {len(rays)} rays"
        telem_img = fonts["number_sm"].render(app._fitted_text(telem, fonts["number_sm"], telem_max_w), True, theme.SECONDARY)
        surface.blit(telem_img, (hud.right - 12 - telem_img.get_width(), hud.centery - telem_img.get_height() // 2))
        surface.set_clip(old_clip)

    def _state(self):
        r = self.result
        if not r.path:
            return (r.map_definition.start, 0.0, r.fuel_config.start_amount)
        index = max(0, min(len(r.path) - 1, bisect_right(r.path_steps, self.elapsed) - 1))
        position = r.path[index]
        heading = r.path_headings[min(index, len(r.path_headings) - 1)]
        fuel = r.path_fuel[min(index, len(r.path_fuel) - 1)]
        if index + 1 < len(r.path) and index + 1 < len(r.path_steps):
            a, b = r.path_steps[index], r.path_steps[index + 1]
            t = max(0.0, min(1.0, (self.elapsed - a) / (b - a))) if b > a else 0.0
            nxt = r.path[index + 1]
            position = (position[0] + (nxt[0] - position[0]) * t, position[1] + (nxt[1] - position[1]) * t)
            heading = r.path_headings[index] + (r.path_headings[index + 1] - r.path_headings[index]) * t
            fuel = r.path_fuel[index] + (r.path_fuel[index + 1] - r.path_fuel[index]) * t
        return position, heading, fuel

    def _draw_details(self, surface, rect, fonts, pos, heading, fuel, rays):
        from . import app

        r = self.result
        small = fonts["small"]
        body = fonts["body"]
        num = fonts["number_sm"]
        live_rows: list[tuple[str, str | None]] = [
            ("Current state", None),
            ("Fuel", f"{fuel:.2f} / {r.fuel_config.capacity:g} ({fuel / max(1e-6, r.fuel_config.capacity):.0%})"),
            ("Step", f"{self.elapsed:.1f} / {r.steps}"),
            ("Position", f"{pos[0]:.1f}, {pos[1]:.1f}"),
            ("Heading", f"{heading * 180 / pi:.1f}°"),
            ("Ray readings", None),
        ]
        for i, (angle, hit) in enumerate(zip(r.genome.ray_angles, rays)):
            val = f"{hit.hit_label or 'hit'} · {hit.distance:.1f}px" if hit.hit else f"clear · {r.sensor_config.ray_length:.0f}px"
            live_rows.append((f"R{i + 1:02d} ({angle * 180 / pi:.0f}°)", val))

        rows = live_rows + self._static_rows
        old_clip = surface.get_clip()
        clip_rect = rect.inflate(-12, -8)
        surface.set_clip(clip_rect)
        y = rect.y + 8 - self.detail_scroll
        label_w = int(rect.width * 0.38)
        value_x = rect.x + int(rect.width * 0.42)
        value_w = rect.right - 16 - value_x
        row_h = 22
        head_h = 28

        for label, value in rows:
            if value is None:
                if y + head_h >= rect.y and y < rect.bottom:
                    app._text(surface, label, (rect.x + 14, y + 6), fonts["micro"], theme.AMBER)
                y += head_h
            else:
                if y + row_h >= rect.y and y < rect.bottom:
                    app._text(surface, app._fitted_text(label, small, label_w), (rect.x + 14, y + 2), small, theme.MUTED)
                    app._text(surface, app._fitted_text(value, num, value_w), (value_x, y + 3), num, theme.TEXT)
                y += row_h
        surface.set_clip(old_clip)

        total_h = (y + self.detail_scroll) - rect.y
        max_scroll = max(0, total_h - rect.height + 12)
        self.detail_scroll = min(max_scroll, self.detail_scroll)
        if max_scroll:
            track = pygame.Rect(rect.right - 6, rect.y + 8, 4, rect.height - 16)
            theme.draw_scrollbar(surface, track, self.detail_scroll, rect.height, rect.height + max_scroll)
