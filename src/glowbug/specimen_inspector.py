"""Full-screen, read-only inspector for one evolved episode with lineage navigation."""
from __future__ import annotations

from bisect import bisect_right
from math import cos, pi, sin
import re

import pygame

from .geometry import Circle, Polygon, Rect, shape_clearance
from .families import family_color
from .family_view import FamilyView, ancestor_family_name
from .simulation import AGENT_RADIUS, MAX_CHARGE_PER_SECOND, Outcome
from .training import EpisodeResult
from .goal import GOAL_LABEL, sensed_ray
from .goal_drawing import draw_goal_platform


BG = (14, 16, 19)
PANEL = (21, 24, 29)
CARD = (29, 33, 40)
INK = (240, 242, 245)
MUTED = (122, 131, 145)
AMBER = (245, 185, 66)
GREEN = (76, 195, 138)
RED = (229, 91, 91)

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
    ) -> None:
        self.population_results = population_results or {}
        self.summaries = list(summaries or ())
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
        app._panel(surface, rect, fill=BG, radius=14, border=app.EDGE_LIGHT)

        title_font = fonts["title"]
        section_font = fonts["section"]
        body_font = fonts["body"]
        small_font = fonts["small"]
        num_font = fonts["number_sm"]
        pad = 22
        header_h = 62

        family_name = getattr(self.result, "family_name", "")
        is_baseline = (self.result.baseline_action_seed is not None) or not family_name
        identity_color = MUTED if is_baseline else family_color(family_name)

        title_x = rect.x + pad
        if self._history:
            self._back_btn = pygame.Rect(rect.x + pad, rect.y + 14, 82, 34)
            app._draw_control_button(surface, self._back_btn, "Back", fonts, mouse, None, "insp_back", icon="chevron_left")
            title_x = self._back_btn.right + 14
        else:
            self._back_btn = pygame.Rect(0, 0, 0, 0)

        app._aa_circle(surface, identity_color, (title_x + 6, rect.y + 30), 6)
        app._text(surface, app._fitted_text(self.result.codename, title_font, rect.right - title_x - 100), (title_x + 20, rect.y + 17), title_font, INK)

        self._close_rect = pygame.Rect(rect.right - pad - 36, rect.y + 14, 36, 34)
        close_hover = self._close_rect.collidepoint(mouse)
        pygame.draw.rect(surface, app.HOVER if close_hover else CARD, self._close_rect, border_radius=8)
        pygame.draw.rect(surface, app.EDGE_LIGHT if close_hover else app.EDGE, self._close_rect, 1, border_radius=8)
        app._center_text(surface, "×", self._close_rect, body_font, INK)

        content_top = rect.y + header_h
        content_bottom = rect.bottom - 52
        content_h = max(120, content_bottom - content_top)
        left_w = int((rect.width - 3 * pad) * 0.60)
        left = pygame.Rect(rect.x + pad, content_top, left_w, content_h)
        right = pygame.Rect(left.right + pad, content_top, rect.right - pad - (left.right + pad), content_h)

        self._viewport = pygame.Rect(left.x, left.y, left.width, max(120, left.height - 54))
        app._panel(surface, left, fill=PANEL, radius=10)
        app._panel(surface, right, fill=PANEL, radius=10)

        pos, heading, fuel, rays, charge_rate = self._frame_data()
        self._draw_course(surface, self._viewport, fonts, pos, heading, fuel, rays, charge_rate)

        # Playback & zoom toolbar under viewport
        self._zoom_out_rect = pygame.Rect(left.x + 12, left.bottom - 43, 34, 32)
        self._zoom_in_rect = pygame.Rect(left.x + 52, left.bottom - 43, 34, 32)
        for r, label in ((self._zoom_out_rect, "-"), (self._zoom_in_rect, "+")):
            hov = r.collidepoint(mouse)
            pygame.draw.rect(surface, app.HOVER if hov else CARD, r, border_radius=8)
            pygame.draw.rect(surface, app.EDGE_LIGHT if hov else app.EDGE, r, 1, border_radius=8)
            app._center_text(surface, label, r, body_font, INK)

        self._buttons = {}
        for key, icon_name, offset, width in (
            ("play", "play" if self.paused else "pause", 100, 42),
            ("restart", "restart", 148, 36),
            ("step", "step_forward", 190, 36),
            ("slower", "slower", 240, 34),
            ("faster", "faster", 332, 34),
        ):
            button = pygame.Rect(left.x + offset, left.bottom - 43, width, 32)
            self._buttons[key] = button
            hov = button.collidepoint(mouse)
            is_play_active = key == "play" and not self.paused
            fill = app.AMBER_DARK if is_play_active else (app.HOVER if hov else CARD)
            border = AMBER if is_play_active else (app.EDGE_LIGHT if hov else app.EDGE)
            ink = AMBER if is_play_active else (INK if hov else app.SECONDARY)
            pygame.draw.rect(surface, fill, button, border_radius=8)
            pygame.draw.rect(surface, border, button, 1, border_radius=8)
            app._draw_icon(surface, icon_name, button.center, ink)
        speed_rect = pygame.Rect(left.x + 276, left.bottom - 43, 54, 32)
        app._center_text(surface, f"{self.speed:g}×", speed_rect, num_font, app.SECONDARY)
        step_str = f"Step {int(self.elapsed)} / {self.result.steps}"
        step_img = num_font.render(step_str, True, app.SECONDARY)
        surface.blit(step_img, (left.right - 14 - step_img.get_width(), left.bottom - 34))

        # Right panel: pinned Lineage & Family card on top, scrollable details below
        lineage_bottom = self._draw_lineage_card(surface, right, fonts, mouse, is_baseline, family_name)
        self._detail_rect = pygame.Rect(right.x, lineage_bottom + 6, right.width, max(60, right.bottom - (lineage_bottom + 6)))
        self._draw_details(surface, self._detail_rect, fonts, pos, heading, fuel, rays)

        pygame.draw.line(surface, app.EDGE, (rect.x + pad, content_bottom + 12), (rect.right - pad, content_bottom + 12), 1)
        footer = "Space: play/pause  ·  Left / Right: step  ·  [ / ]: speed  ·  Wheel: zoom / scroll  ·  Click parents or family to navigate"
        app._text(surface, app._fitted_text(footer, small_font, rect.width - pad * 2), (rect.x + pad, rect.bottom - 32), small_font, MUTED)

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
        pygame.draw.rect(surface, CARD, card, border_radius=10)
        pygame.draw.rect(surface, app.EDGE, card, 1, border_radius=10)

        # Current Family (prominent)
        app._text(surface, "Current family", (card.x + 14, card.y + 10), fonts["small"], MUTED)
        if is_baseline:
            app._text(surface, "Baseline / unassigned", (card.x + 14, card.y + 28), fonts["section"], app.SECONDARY)
        else:
            fam_col = family_color(family_name)
            app._aa_circle(surface, fam_col, (card.x + 20, card.y + 39), 5)
            btn_w = 104
            app._text(surface, app._fitted_text(family_name, fonts["section"], card.width - btn_w - 48), (card.x + 32, card.y + 29), fonts["section"], INK)
            if self.population_results:
                self._family_btn = pygame.Rect(card.right - btn_w - 12, card.y + 24, btn_w, 28)
                app._draw_control_button(surface, self._family_btn, "View family", fonts, mouse, None, "view_family")

        # Ancestor Family (prominent)
        anc_y = card.y + 62
        app._text(surface, "Ancestor family", (card.x + 14, anc_y), fonts["small"], MUTED)
        if is_baseline:
            app._text(surface, "—", (card.x + 14, anc_y + 18), fonts["body"], MUTED)
        else:
            anc_col = family_color(ancestor)
            app._aa_circle(surface, anc_col, (card.x + 20, anc_y + 27), 4)
            btn_w = 104
            app._text(surface, app._fitted_text(ancestor, fonts["body"], card.width - btn_w - 48), (card.x + 32, anc_y + 18), fonts["body"], INK if is_branched else app.SECONDARY)
            if is_branched and self.population_results:
                self._ancestor_btn = pygame.Rect(card.right - btn_w - 12, anc_y + 13, btn_w, 26)
                app._draw_control_button(surface, self._ancestor_btn, "View lineage", fonts, mouse, None, "view_ancestor")
            else:
                tag_w = fonts["micro"].size("Founder")[0] + 12
                tag = pygame.Rect(card.right - tag_w - 12, anc_y + 17, tag_w, 19)
                pygame.draw.rect(surface, PANEL, tag, border_radius=4)
                app._center_text(surface, "Founder", tag, fonts["micro"], MUTED)

        # Clickable Parent pointers
        par_y = card.y + 108
        pygame.draw.line(surface, app.EDGE, (card.x + 12, par_y - 4), (card.right - 12, par_y - 4), 1)
        app._text(surface, "Parents", (card.x + 14, par_y + 4), fonts["small"], MUTED)
        if not parents:
            app._text(surface, "Founder (no parents)", (card.x + 76, par_y + 4), fonts["small"], app.SECONDARY)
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
                    pygame.draw.rect(surface, app.HOVER if hov else PANEL, pill, border_radius=5)
                    pygame.draw.rect(surface, AMBER if hov else app.EDGE_LIGHT, pill, 1, border_radius=5)
                    app._aa_circle(surface, pcol, (pill.x + 9, pill.centery), 3)
                    app._text(surface, short_lbl, (pill.x + 17, pill.y + 4), fonts["number_sm"], AMBER if hov else INK)
                    self._parent_links.append((pill, target))
                else:
                    pygame.draw.rect(surface, PANEL, pill, border_radius=5)
                    app._center_text(surface, short_lbl, pill, fonts["number_sm"], MUTED)
                px += pill_w + 6

        return card.bottom

    def _draw_course(self, surface, viewport, fonts, pos, heading, fuel, rays, charge_rate):
        from . import app

        result = self.result
        identity_color = MUTED if result.baseline_action_seed is not None else family_color(result.family_name)
        definition = result.map_definition
        course = definition.course
        old_clip = surface.get_clip()
        surface.set_clip(viewport)
        pygame.draw.rect(surface, app.COURSE, viewport, border_radius=10)
        diameter = 2 * (result.sensor_config.ray_length + 30)
        scale = min((viewport.width - 48) / diameter, (viewport.height - 92) / diameter) * self.zoom
        ox = viewport.centerx - pos[0] * scale
        oy = viewport.centery - pos[1] * scale

        def p(point):
            return int(ox + point[0] * scale), int(oy + point[1] * scale)

        b = course.bounds
        brect = pygame.Rect(p((b.x, b.y)), (max(1, int(b.width * scale)), max(1, int(b.height * scale))))
        pygame.draw.rect(surface, (18, 21, 26), brect)
        pygame.draw.rect(surface, app.EDGE_LIGHT, brect, 2)
        if result.goal_platform_enabled:
            draw_goal_platform(surface, p(definition.waypoints[-1]), scale)
        for name, shape in course.obstacles:
            color = app.OBSTACLE
            if isinstance(shape, Rect):
                pygame.draw.rect(surface, color, pygame.Rect(p((shape.x, shape.y)), (max(1, int(shape.width * scale)), max(1, int(shape.height * scale)))))
            elif isinstance(shape, Circle):
                pygame.draw.circle(surface, color, p((shape.cx, shape.cy)), max(1, int(shape.radius * scale)))
            elif isinstance(shape, Polygon):
                pygame.draw.polygon(surface, color, [p(v) for v in shape.vertices])
        for point in definition.waypoints:
            app._aa_circle(surface, AMBER, p(point), max(3, int(4 * scale)))
        path = result.path
        if len(path) > 1:
            pygame.draw.lines(surface, identity_color, False, [p(point) for point in path], max(1, int(2 * scale)))
        center = p(pos)
        for hit in rays:
            end_pt = p(hit.end)
            if hit.hit:
                col = GREEN if hit.hit_label == GOAL_LABEL else AMBER
                pygame.draw.line(surface, col, center, end_pt, 2)
                app._aa_circle(surface, col, end_pt, 2)
            else:
                app._aa_line(surface, app.RAY_MISS, center, end_pt)
        radius = max(7, int(12 * scale))
        app._aa_circle(surface, BG, center, radius + 2)
        app._aa_circle(surface, identity_color, center, radius)
        tip = p((pos[0] + cos(heading) * 16, pos[1] + sin(heading) * 16))
        pygame.draw.line(surface, BG, center, tip, max(2, int(2 * scale)))

        # Prominent live Fuel + Telemetry HUD strip at the bottom of the course viewport
        hud = pygame.Rect(viewport.x + 12, viewport.bottom - 52, viewport.width - 24, 40)
        pygame.draw.rect(surface, (16, 19, 24), hud, border_radius=8)
        pygame.draw.rect(surface, app.EDGE, hud, 1, border_radius=8)
        cap = max(1e-6, result.fuel_config.capacity)
        pct = max(0.0, min(1.0, fuel / cap))
        fuel_color = GREEN if pct > 0.25 else RED
        fuel_label = f"Fuel {fuel:.1f}/{result.fuel_config.capacity:g} ({pct:.0%})"
        app._text(surface, fuel_label, (hud.x + 12, hud.y + 6), fonts["number_sm"], INK)
        if charge_rate > 0.0:
            chg_txt = f"+{charge_rate:.1f}/s"
            app._text(surface, chg_txt, (hud.x + 186, hud.y + 6), fonts["number_sm"], GREEN)
        gauge = pygame.Rect(hud.x + 12, hud.y + 25, min(220, hud.width // 2 - 24), 7)
        pygame.draw.rect(surface, PANEL, gauge, border_radius=4)
        fill_w = round(gauge.width * pct)
        if fill_w:
            pygame.draw.rect(surface, fuel_color, pygame.Rect(gauge.x, gauge.y, fill_w, gauge.height), border_radius=4)

        telem = f"Pos {pos[0]:.1f}, {pos[1]:.1f}  ·  Hdg {heading * 180 / pi:.1f}°  ·  {len(rays)} rays"
        telem_img = fonts["number_sm"].render(app._fitted_text(telem, fonts["number_sm"], hud.width - gauge.width - 44), True, app.SECONDARY)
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
                    app._text(surface, label, (rect.x + 14, y + 6), fonts["micro"], AMBER)
                y += head_h
            else:
                if y + row_h >= rect.y and y < rect.bottom:
                    app._text(surface, app._fitted_text(label, small, label_w), (rect.x + 14, y + 2), small, MUTED)
                    app._text(surface, app._fitted_text(value, num, value_w), (value_x, y + 3), num, INK)
                y += row_h
        surface.set_clip(old_clip)

        total_h = (y + self.detail_scroll) - rect.y
        max_scroll = max(0, total_h - rect.height + 12)
        self.detail_scroll = min(max_scroll, self.detail_scroll)
        if max_scroll:
            track = pygame.Rect(rect.right - 6, rect.y + 8, 3, rect.height - 16)
            height = max(24, round(track.height * rect.height / (rect.height + max_scroll)))
            top = track.y + round((track.height - height) * self.detail_scroll / max_scroll)
            pygame.draw.rect(surface, app.EDGE_LIGHT, (track.x, top, track.width, height), border_radius=2)
