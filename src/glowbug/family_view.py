"""Single-screen overview of one specimen family across all evaluated generations."""
from __future__ import annotations

from math import cos, sin

import pygame

from .families import family_color, short_family_name
from .simulation import Outcome


def ancestor_family_name(family_name: str) -> str:
    """Return the root founder family name before any branch suffix."""
    return str(family_name).partition(" / ")[0].strip() or str(family_name)


class FamilyView:
    """Inspect every member of a family, its best/worst specimens, and lineage stats."""

    def __init__(
        self,
        family_name: str,
        population_results: dict[int, list] | None,
        summaries: list | None = None,
        *,
        include_branches: bool = False,
    ) -> None:
        self.family_name = str(family_name)
        self.ancestor_name = ancestor_family_name(self.family_name)
        self.include_branches = bool(include_branches)
        self.population_results = population_results or {}
        self.summaries = list(summaries or ())
        self._summary_by_gen = {item.generation: item for item in self.summaries}
        self.sort_mode = "fitness"  # "fitness" or "generation"
        self.scroll = 0
        self._max_scroll = 0
        self._card_height = 96
        self._gap = 10
        self._cards: list[tuple[pygame.Rect, object]] = []
        self._back_rect = pygame.Rect(0, 0, 0, 0)
        self._sort_rect = pygame.Rect(0, 0, 0, 0)
        self._scope_rect = pygame.Rect(0, 0, 0, 0)
        self._best_rect = pygame.Rect(0, 0, 0, 0)
        self._worst_rect = pygame.Rect(0, 0, 0, 0)
        self._grid_rect = pygame.Rect(0, 0, 0, 0)
        self.selected_specimen = None
        self._rebuild_members()

    def _matches(self, result) -> bool:
        if self.include_branches:
            return ancestor_family_name(result.family_name) == self.ancestor_name
        return result.family_name == self.family_name

    def _rebuild_members(self) -> None:
        members = [
            result
            for gen in sorted(self.population_results)
            for result in self.population_results[gen]
            if self._matches(result)
        ]
        self.members_by_fitness = tuple(sorted(members, key=lambda r: (-r.fitness, r.generation, r.candidate)))
        self.members_by_gen = tuple(sorted(members, key=lambda r: (-r.generation, -r.fitness, r.candidate)))
        self.best = self.members_by_fitness[0] if self.members_by_fitness else None
        self.worst = self.members_by_fitness[-1] if self.members_by_fitness else None

        n = len(members)
        self.count = n
        self.gens = sorted({r.generation for r in members})
        self.successes = sum(r.outcome is Outcome.SUCCESS for r in members)
        self.collisions = sum(r.outcome is Outcome.COLLISION for r in members)
        self.out_of_fuel = sum(r.outcome is Outcome.OUT_OF_FUEL for r in members)
        self.timeouts = sum(r.outcome is Outcome.TIMEOUT for r in members)
        self.mean_rays = (sum(len(r.genome.ray_angles) for r in members) / n) if n else 0.0
        fits = sorted(r.fitness for r in members)
        self.median_fitness = (fits[n // 2] if n % 2 else (fits[n // 2 - 1] + fits[n // 2]) / 2.0) if n else 0.0
        self.retained_count = 0
        self.protected_count = 0
        for r in members:
            summary = self._summary_by_gen.get(r.generation)
            if summary is not None:
                if r.candidate in summary.survivor_candidates:
                    self.retained_count += 1
                if r.candidate in getattr(summary, "protected_candidates", ()):
                    self.protected_count += 1
        self.scroll = 0

    def _ordered_members(self):
        return self.members_by_fitness if self.sort_mode == "fitness" else self.members_by_gen

    def _status(self, result) -> str:
        summary = self._summary_by_gen.get(result.generation)
        if summary is None:
            return "Pending"
        if result.candidate in getattr(summary, "protected_candidates", ()):
            return "Protected"
        return "Retained" if result.candidate in summary.survivor_candidates else "Evicted"

    def _column_count(self) -> int:
        width = self._grid_rect.width
        return max(1, (width + self._gap) // (168 + self._gap)) if width else 6

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handle input; return True when the FamilyView should close."""
        self.selected_specimen = None
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return True
        elif event.type == pygame.MOUSEWHEEL:
            if self._grid_rect.collidepoint(pygame.mouse.get_pos()):
                self.scroll = max(0, min(self._max_scroll, self.scroll - event.y * (self._card_height + self._gap)))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            if self._back_rect.collidepoint(pos):
                return True
            if self._sort_rect.collidepoint(pos):
                self.sort_mode = "generation" if self.sort_mode == "fitness" else "fitness"
                self.scroll = 0
                return False
            if self._scope_rect.width > 0 and self._scope_rect.collidepoint(pos):
                self.include_branches = not self.include_branches
                self._rebuild_members()
                return False
            if self.best is not None and self._best_rect.collidepoint(pos):
                self.selected_specimen = self.best
                return False
            if self.worst is not None and self._worst_rect.collidepoint(pos):
                self.selected_specimen = self.worst
                return False
            if self._grid_rect.collidepoint(pos):
                for rect, result in self._cards:
                    if rect.collidepoint(pos):
                        self.selected_specimen = result
                        return False
        return False

    def draw(self, surface: pygame.Surface, fonts: dict, mouse: tuple[int, int]) -> None:
        from . import app

        surface.blit(app._get_scrim(surface.get_size(), 185), (0, 0))
        w, h = surface.get_size()
        pad = 24 if (w >= 1120 and h >= 720) else 12
        rect = pygame.Rect(pad, pad, max(1, w - pad * 2), max(1, h - pad * 2))
        app._panel(surface, rect, fill=app.SURFACE, radius=14, border=app.EDGE_LIGHT)

        color = family_color(self.ancestor_name if self.include_branches else self.family_name)
        app._aa_circle(surface, color, (rect.x + 30, rect.y + 30), 7)
        heading = f"{self.ancestor_name} (all branches)" if self.include_branches else self.family_name
        app._text(surface, app._fitted_text(heading, fonts["title"], rect.width - 440), (rect.x + 48, rect.y + 18), fonts["title"], app.TEXT)

        sub = f"Ancestor lineage: {self.ancestor_name}" if self.family_name != self.ancestor_name else "Founder lineage"
        if self.gens:
            sub += f" · Active Gen {self.gens[0]}–{self.gens[-1]}"
        app._text(surface, app._fitted_text(sub, fonts["small"], rect.width - 440), (rect.x + 48, rect.y + 48), fonts["small"], app.SECONDARY)

        # Header action buttons
        self._back_rect = pygame.Rect(rect.right - 124, rect.y + 20, 100, 34)
        self._sort_rect = pygame.Rect(self._back_rect.x - 156, rect.y + 20, 146, 34)
        app._draw_control_button(surface, self._back_rect, "Back", fonts, mouse, None, "family_back")
        sort_label = "Sort: Fitness" if self.sort_mode == "fitness" else "Sort: Generation"
        app._draw_control_button(surface, self._sort_rect, sort_label, fonts, mouse, None, "family_sort")
        if self.family_name != self.ancestor_name or self.include_branches:
            self._scope_rect = pygame.Rect(self._sort_rect.x - 160, rect.y + 20, 150, 34)
            scope_label = "Exact branch" if self.include_branches else "Include branches"
            app._draw_control_button(surface, self._scope_rect, scope_label, fonts, mouse, None, "family_scope", active=self.include_branches)
        else:
            self._scope_rect = pygame.Rect(0, 0, 0, 0)

        # KPI strip (4 cards)
        kpi_y = rect.y + 76
        kpi_rect = pygame.Rect(rect.x + 24, kpi_y, rect.width - 48, 72)
        app._panel(surface, kpi_rect, fill=app.RAISED, radius=10)
        success_rate = f"{self.successes}/{self.count} ({self.successes / self.count:.0%})" if self.count else "—"
        kpis = (
            ("Total members", str(self.count), app.TEXT),
            ("Best / Median fit", f"{self.best.fitness:.1f} / {self.median_fitness:.1f}" if self.best else "—", app.AMBER),
            ("Goal reached", success_rate, app.GREEN if self.successes else app.SECONDARY),
            ("Mean rays · Retained", f"{self.mean_rays:.1f} · {self.retained_count} ({self.protected_count} prot)", app.TEXT),
        )
        cell_w = kpi_rect.width // len(kpis)
        for idx, (lbl, val, col) in enumerate(kpis):
            cx = kpi_rect.x + idx * cell_w + 18
            if idx:
                pygame.draw.line(surface, app.EDGE, (kpi_rect.x + idx * cell_w, kpi_rect.y + 12), (kpi_rect.x + idx * cell_w, kpi_rect.bottom - 12), 1)
            app._text(surface, lbl, (cx, kpi_rect.y + 12), fonts["small"], app.MUTED)
            app._text(surface, app._fitted_text(val, fonts["section"], cell_w - 28), (cx, kpi_rect.y + 36), fonts["section"], col)

        # Outcome breakdown bar
        bar_y = kpi_rect.bottom + 10
        bar = pygame.Rect(rect.x + 24, bar_y, rect.width - 48, 8)
        pygame.draw.rect(surface, app.BG, bar, border_radius=4)
        if self.count:
            sw = round(bar.width * self.successes / self.count)
            cw = round(bar.width * self.collisions / self.count)
            fw = round(bar.width * self.out_of_fuel / self.count)
            tw = max(0, bar.width - sw - cw - fw)
            if sw:
                pygame.draw.rect(surface, app.GREEN, pygame.Rect(bar.x, bar.y, sw, bar.height), border_radius=4)
            if cw:
                pygame.draw.rect(surface, app.CORAL, pygame.Rect(bar.x + sw, bar.y, cw, bar.height))
            if fw:
                pygame.draw.rect(surface, app.AMBER, pygame.Rect(bar.x + sw + cw, bar.y, fw, bar.height))
            if tw:
                pygame.draw.rect(surface, app.MUTED, pygame.Rect(bar.right - tw, bar.y, tw, bar.height), border_radius=4)

        # Best & Worst spotlight cards side-by-side
        spot_y = bar.bottom + 14
        spot_h = 74
        spot_w = (rect.width - 48 - 16) // 2
        self._best_rect = pygame.Rect(rect.x + 24, spot_y, spot_w, spot_h)
        self._worst_rect = pygame.Rect(self._best_rect.right + 16, spot_y, rect.width - 48 - 16 - spot_w, spot_h)
        for box, tag, accent, member in (
            (self._best_rect, "Best member", app.GREEN, self.best),
            (self._worst_rect, "Worst member", app.CORAL, self.worst),
        ):
            hov = member is not None and box.collidepoint(mouse)
            pygame.draw.rect(surface, app.HOVER if hov else app.RAISED, box, border_radius=10)
            pygame.draw.rect(surface, accent if hov else app.EDGE, box, width=1, border_radius=10)
            app._aa_circle(surface, accent, (box.x + 16, box.y + 18), 4)
            app._text(surface, tag, (box.x + 28, box.y + 10), fonts["micro"], accent)
            if member is None:
                app._text(surface, "No members yet", (box.x + 16, box.y + 38), fonts["small"], app.MUTED)
            else:
                app._text(
                    surface,
                    app._fitted_text(f"G{member.generation:02d}-{member.candidate:02d} · {member.codename}", fonts["body"], box.width - 140),
                    (box.x + 16, box.y + 30),
                    fonts["body"],
                    app.TEXT,
                )
                meta = f"{member.outcome.value.title()} · {member.steps} steps · {len(member.genome.ray_angles)} rays · fuel {member.fuel_remaining:.1f}"
                app._text(surface, app._fitted_text(meta, fonts["small"], box.width - 140), (box.x + 16, box.y + 51), fonts["small"], app.SECONDARY)
                fit_str = f"{member.fitness:.2f}"
                fit_img = fonts["metric"].render(fit_str, True, accent)
                surface.blit(fit_img, (box.right - 16 - fit_img.get_width(), box.centery - fit_img.get_height() // 2))

        # Member grid header & scrollable list
        grid_top = spot_y + spot_h + 18
        app._text(surface, f"All members ({self.count}) · click any specimen to inspect", (rect.x + 24, grid_top), fonts["small"], app.MUTED)
        self._grid_rect = pygame.Rect(rect.x + 24, grid_top + 22, rect.width - 48, max(80, rect.bottom - 20 - (grid_top + 22)))

        ordered = self._ordered_members()
        cols = self._column_count()
        rows = (len(ordered) + cols - 1) // cols
        content_height = rows * (self._card_height + self._gap) - (self._gap if rows else 0)
        self._max_scroll = max(0, content_height - self._grid_rect.height)
        self.scroll = max(0, min(self._max_scroll, self.scroll))
        self._cards = []

        old_clip = surface.get_clip()
        surface.set_clip(self._grid_rect)
        grid_w = self._grid_rect.width - (10 if self._max_scroll else 0)
        card_w = (grid_w - (cols - 1) * self._gap) // cols
        for index, result in enumerate(ordered):
            row, col = divmod(index, cols)
            card = pygame.Rect(
                self._grid_rect.x + col * (card_w + self._gap),
                self._grid_rect.y + row * (self._card_height + self._gap) - self.scroll,
                card_w,
                self._card_height,
            )
            self._cards.append((card, result))
            if not card.colliderect(self._grid_rect):
                continue
            hov = card.collidepoint(mouse)
            is_best = result is self.best
            is_worst = result is self.worst and self.count > 1
            m_color = family_color(result.family_name)
            border = app.AMBER if hov else (app.GREEN if is_best else (app.CORAL if is_worst else app.EDGE))
            pygame.draw.rect(surface, app.HOVER if hov else app.RAISED, card, border_radius=8)
            pygame.draw.rect(surface, border, card, width=1, border_radius=8)

            # Mini detector glyph
            center = (card.right - 18, card.y + 20)
            for angle in result.genome.ray_angles:
                app._aa_line(surface, m_color, center, (round(center[0] + cos(angle) * 10), round(center[1] + sin(angle) * 10)))
            app._aa_circle(surface, m_color, center, 2)

            app._aa_circle(surface, m_color, (card.x + 14, card.y + 15), 3)
            app._text(surface, f"G{result.generation:02d}-C{result.candidate:02d}", (card.x + 23, card.y + 8), fonts["number_sm"], app.TEXT)
            app._text(surface, f"{result.fitness:.2f} fit", (card.x + 10, card.y + 29), fonts["number"], app.AMBER if is_best else app.TEXT)
            out_col = app.GREEN if result.outcome is Outcome.SUCCESS else (app.CORAL if result.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL) else app.SECONDARY)
            app._text(surface, app._fitted_text(f"{result.outcome.value.title()} · {len(result.genome.ray_angles)}r", fonts["small"], card.width - 20), (card.x + 10, card.y + 51), fonts["small"], out_col)
            status = self._status(result)
            st_col = app.GREEN if status == "Protected" else (app.AMBER if status == "Retained" else (app.CORAL if status == "Evicted" else app.MUTED))
            app._text(surface, status, (card.x + 10, card.y + 71), fonts["micro"], st_col)
            if self.include_branches and result.family_name != self.ancestor_name:
                b_lbl = short_family_name(result.family_name)
                b_w = min(card.width - 80, fonts["small"].size(b_lbl)[0])
                app._text(surface, app._fitted_text(b_lbl, fonts["small"], b_w), (card.right - b_w - 8, card.y + 71), fonts["small"], app.MUTED)
        surface.set_clip(old_clip)

        if self._max_scroll:
            track = pygame.Rect(self._grid_rect.right - 4, self._grid_rect.y + 4, 4, self._grid_rect.height - 8)
            pygame.draw.rect(surface, app.BG, track, border_radius=2)
            thumb_h = max(24, round(track.height * self._grid_rect.height / content_height))
            thumb_y = track.y + round((track.height - thumb_h) * self.scroll / self._max_scroll)
            pygame.draw.rect(surface, app.EDGE_LIGHT, pygame.Rect(track.x, thumb_y, track.width, thumb_h), border_radius=2)
