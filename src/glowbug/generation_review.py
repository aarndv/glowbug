"""Scrollable fitness-ranked review of one evaluated generation."""
from __future__ import annotations

from math import cos, sin

import pygame

from .families import family_color, short_family_name
from .specimen_inspector import SpecimenInspector


def _blend(a: tuple[int, int, int], b: tuple[int, int, int], weight: float) -> tuple[int, int, int]:
    return tuple(round(ca * weight + cb * (1.0 - weight)) for ca, cb in zip(a, b))


class GenerationReviewView:
    """Review a generation snapshot and open individual specimen inspectors.

    ``results`` is copied and stably sorted by descending fitness. Selection
    labels come only from a completed ``GenerationSummary``.
    """

    def __init__(self, results, summary=None, generation=None, population_results=None, summaries=None, training_run=None):
        self.results = tuple(sorted(results, key=lambda result: (-result.fitness, result.candidate)))
        self.all_results = self.results
        self.mark_purged = False
        self._ranks = {result.candidate: rank + 1 for rank, result in enumerate(self.all_results)}
        self.summary = summary
        self.population_results = population_results
        self.summaries = summaries
        self.training_run = training_run
        self.generation = generation if generation is not None else (
            summary.generation if summary is not None else
            (self.results[0].generation if self.results else 1)
        )
        self.inspector: SpecimenInspector | None = None
        self.scroll = 0
        self.focus_index = 0
        self._cards: list[tuple[pygame.Rect, object, str]] = []
        self._back_rect = pygame.Rect(0, 0, 0, 0)
        self._filter_rect = pygame.Rect(0, 0, 0, 0)
        self._grid_rect = pygame.Rect(0, 0, 0, 0)
        self._max_scroll = 0
        self._card_height = 104
        self._gap = 10

    def update(self, elapsed: float) -> None:
        if self.inspector is not None:
            self.inspector.update(elapsed)

    def handle_event(self, event, layout) -> bool:
        """Handle input; return True when the review should close."""
        if self.inspector is not None:
            if self.inspector.handle_event(event):
                self.inspector = None
            return False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return True
            if event.key == pygame.K_p:
                self._toggle_purged()
                return False
            columns = max(1, self._column_count())
            if event.key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN):
                delta = 0
                if event.key == pygame.K_LEFT:
                    delta = -1
                elif event.key == pygame.K_RIGHT:
                    delta = 1
                elif event.key == pygame.K_UP:
                    delta = -columns
                else:
                    delta = columns
                if self.results:
                    self.focus_index = max(0, min(len(self.results) - 1, self.focus_index + delta))
                    self._ensure_focus_visible()
                return False
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.results:
                self._open(self.results[self.focus_index])
                return False
        elif event.type == pygame.MOUSEWHEEL:
            if self._grid_rect.collidepoint(pygame.mouse.get_pos()):
                self.scroll = max(0, min(self._max_scroll, self.scroll - event.y * (self._card_height + self._gap)))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._filter_rect.collidepoint(event.pos):
                self._toggle_purged()
                return False
            if self._back_rect.collidepoint(event.pos):
                return True
            if not self._grid_rect.collidepoint(event.pos):
                return False
            for rect, result, _status in self._cards:
                if rect.collidepoint(event.pos):
                    self.focus_index = self.results.index(result)
                    self._open(result)
                    return False
        return False

    def _open(self, result):
        self.inspector = SpecimenInspector(
            result, 0, self._status(result),
            population_results=self.population_results,
            summaries=self.summaries,
            training_run=self.training_run,
        )

    def _toggle_purged(self):
        if self.summary is None:
            return
        self.mark_purged = not self.mark_purged

    def _status(self, result) -> str:
        if self.summary is None:
            return "Not selected yet"
        candidate = result.candidate
        protected = set(getattr(self.summary, "protected_candidates", ()))
        survivors = set(getattr(self.summary, "survivor_candidates", ()))
        if candidate in protected:
            return "Protected"
        return "Retained" if candidate in survivors else "Evicted"

    def _column_count(self):
        width = self._grid_rect.width
        return max(1, (width + self._gap) // (148 + self._gap)) if width else 7

    def _ensure_focus_visible(self):
        cols = self._column_count()
        row = self.focus_index // cols
        top = row * (self._card_height + self._gap)
        bottom = top + self._card_height
        if top < self.scroll:
            self.scroll = top
        elif bottom > self.scroll + self._grid_rect.height:
            self.scroll = bottom - self._grid_rect.height
        self.scroll = max(0, min(self._max_scroll, self.scroll))

    def draw(self, surface, layout, fonts, mouse, focus=None) -> None:
        # Import app styling lazily so app.py can import this view without a cycle.
        from .app import (
            BG, SURFACE, RAISED, HOVER, EDGE, EDGE_LIGHT, TEXT, SECONDARY, MUTED,
            AMBER, GREEN, CORAL, _aa_circle, _aa_line, _panel, _text, _fitted_text, _draw_control_button,
        )

        def label(value, position, font, color, width=None):
            if width is not None:
                value = _fitted_text(str(value), font, width)
            _text(surface, str(value), position, font, color)

        rect = layout.content_rect
        _panel(surface, rect, fill=SURFACE, radius=14)
        label(
            f"Generation {self.generation} review",
            (rect.x + 24, rect.y + 18),
            fonts["title"],
            TEXT,
            max(100, rect.width - 596),
        )
        label(
            f"Sorted by fitness · highest first · {len(self.results)} specimens",
            (rect.x + 24, rect.y + 52),
            fonts["small"],
            SECONDARY,
        )

        self._back_rect = pygame.Rect(rect.right - 180, rect.y + 20, 156, 36)
        self._filter_rect = pygame.Rect(self._back_rect.x - 180, rect.y + 20, 168, 36)
        _draw_control_button(surface, self._back_rect, "Back to population", fonts, mouse, focus, "generation_review_back")

        mark_label = f"Mark purged: {'On' if self.mark_purged else 'Off'} (P)"
        if self.mark_purged and self.summary is not None:
            hovering = self._filter_rect.collidepoint(mouse)
            fill = _blend(CORAL, RAISED, 0.30 if hovering else 0.22)
            pygame.draw.rect(surface, fill, self._filter_rect, border_radius=8)
            pygame.draw.rect(surface, CORAL, self._filter_rect, width=1, border_radius=8)
            img = fonts["small"].render(mark_label, True, TEXT)
            surface.blit(img, img.get_rect(center=self._filter_rect.center))
        else:
            _draw_control_button(
                surface, self._filter_rect, mark_label, fonts, mouse, None,
                "purged_filter", enabled=self.summary is not None,
            )

        if self.summary is None:
            summary_text = "Selection pending · this generation has no completed purge summary"
            summary_color = MUTED
        else:
            evicted = len(self.all_results) - len(self.summary.survivor_candidates)
            summary_text = (
                f"Purge {self.summary.kill_percentage:g}% requested · {evicted}/{len(self.all_results)} evicted · "
                f"{len(self.summary.survivor_candidates)} retained · "
                f"{len(self.summary.protected_candidates)} protected (top {self.summary.protect_top})"
            )
            if self.mark_purged:
                summary_text += " · Highlighting purged specimens in context"
            summary_color = CORAL if self.mark_purged else AMBER
        label(summary_text, (rect.x + 24, rect.y + 78), fonts["small"], summary_color, rect.width - 48)
        pygame.draw.line(surface, EDGE, (rect.x + 24, rect.y + 104), (rect.right - 24, rect.y + 104), 1)

        self._grid_rect = pygame.Rect(rect.x + 24, rect.y + 116, rect.width - 48, rect.height - 136)
        cols = self._column_count()
        rows = (len(self.results) + cols - 1) // cols
        content_height = rows * (self._card_height + self._gap) - (self._gap if rows else 0)
        self._max_scroll = max(0, content_height - self._grid_rect.height)
        self.scroll = max(0, min(self._max_scroll, self.scroll))
        self._cards = []

        old_clip = surface.get_clip()
        surface.set_clip(self._grid_rect)
        grid_w = self._grid_rect.width - (10 if self._max_scroll else 0)
        card_w = (grid_w - (cols - 1) * self._gap) // cols
        if not self.results:
            label("No completed specimens yet.", (self._grid_rect.x + 8, self._grid_rect.y + 12), fonts["body"], SECONDARY)

        pitch = self._card_height + self._gap
        first_row = max(0, self.scroll // pitch)
        last_row = min(rows - 1, (self.scroll + self._grid_rect.height) // pitch + 1) if rows else -1
        start_idx = first_row * cols
        end_idx = min(len(self.results), (last_row + 1) * cols) if last_row >= 0 else 0

        for index in range(start_idx, end_idx):
            result = self.results[index]
            row, col = divmod(index, cols)
            card = pygame.Rect(
                self._grid_rect.x + col * (card_w + self._gap),
                self._grid_rect.y + row * pitch - self.scroll,
                card_w,
                self._card_height,
            )
            status = self._status(result)
            self._cards.append((card, result, status))
            if not card.colliderect(self._grid_rect):
                continue

            selected = index == self.focus_index
            hovered = card.collidepoint(mouse)
            family = family_color(result.family_name)
            is_evicted = status == "Evicted"

            if self.mark_purged:
                if is_evicted:
                    card_fill = _blend(CORAL, RAISED, 0.28 if (selected or hovered) else 0.20)
                    border_col = CORAL
                    border_w = 2
                    accent_col = CORAL
                    rank_col = TEXT
                    fam_col = (242, 204, 204)
                    fit_col = TEXT
                    ray_col = _blend(CORAL, TEXT, 0.72)
                else:
                    card_fill = _blend(SURFACE, BG, 0.75) if not hovered else RAISED
                    border_col = EDGE_LIGHT if selected else EDGE
                    border_w = 2 if selected else 1
                    accent_col = _blend(family, SURFACE, 0.35)
                    rank_col = MUTED
                    fam_col = MUTED
                    fit_col = SECONDARY
                    ray_col = _blend(family, SURFACE, 0.35)
            else:
                card_fill = HOVER if hovered else (_blend(family, RAISED, 0.16) if selected else RAISED)
                border_col = AMBER if selected else (EDGE_LIGHT if hovered else EDGE)
                border_w = 2 if selected else 1
                accent_col = family
                rank_col = TEXT
                fam_col = SECONDARY
                fit_col = TEXT
                ray_col = family

            pygame.draw.rect(surface, card_fill, card, border_radius=10)
            pygame.draw.rect(surface, border_col, card, border_w, border_radius=10)

            # Detector ray mini-glyph (antialiased)
            center = (card.right - 20, card.y + 22)
            for angle in result.genome.ray_angles:
                _aa_line(
                    surface,
                    ray_col,
                    center,
                    (round(center[0] + cos(angle) * 11), round(center[1] + sin(angle) * 11)),
                )
            _aa_circle(surface, ray_col, center, 3)

            # Purged corner X mark when mark_purged is enabled
            if self.mark_purged and is_evicted:
                mx, my = card.right - 15, card.bottom - 16
                _aa_circle(surface, _blend(CORAL, BG, 0.35), (mx, my), 8)
                _aa_line(surface, CORAL, (mx - 3, my - 3), (mx + 3, my + 3))
                _aa_line(surface, CORAL, (mx - 3, my + 3), (mx + 3, my - 3))

            x_text = card.x + 12
            label(f"#{self._ranks[result.candidate]} · C{result.candidate:02d}", (x_text, card.y + 10), fonts["number_sm"], MUTED if not (self.mark_purged and is_evicted) else rank_col, card.width - 48)
            family_label = short_family_name(result.family_name)
            _aa_circle(surface, accent_col, (x_text + 4, card.y + 36), 4)
            label(family_label, (x_text + 14, card.y + 29), fonts["small"], fam_col, card.width - 54)
            label(f"{result.fitness:.2f}", (x_text, card.y + 52), fonts["number"], fit_col, card.width - 24)

            # Status pill
            pill_text = "PURGED" if (self.mark_purged and is_evicted) else status
            if self.mark_purged and is_evicted:
                pill_fill = CORAL
                pill_ink = BG
            elif status == "Protected":
                pill_fill = _blend(GREEN, SURFACE, 0.22)
                pill_ink = GREEN
            elif status == "Retained":
                pill_fill = _blend(AMBER, SURFACE, 0.18)
                pill_ink = AMBER if not self.mark_purged else SECONDARY
            elif status == "Evicted":
                pill_fill = _blend(CORAL, SURFACE, 0.20)
                pill_ink = (242, 168, 165)
            else:
                pill_fill = SURFACE
                pill_ink = MUTED

            pill_w = min(card.width - 36, fonts["micro"].size(pill_text)[0] + 12)
            pill_rect = pygame.Rect(x_text, card.bottom - 26, pill_w, 18)
            pygame.draw.rect(surface, pill_fill, pill_rect, border_radius=4)
            pill_img = fonts["micro"].render(_fitted_text(pill_text, fonts["micro"], pill_w - 8), True, pill_ink)
            surface.blit(pill_img, pill_img.get_rect(center=pill_rect.center))

        surface.set_clip(old_clip)
        if self._max_scroll:
            track = pygame.Rect(self._grid_rect.right - 4, self._grid_rect.y + 4, 4, self._grid_rect.height - 8)
            pygame.draw.rect(surface, BG, track, border_radius=2)
            thumb_h = max(24, round(track.height * self._grid_rect.height / content_height))
            thumb_y = track.y + round((track.height - thumb_h) * self.scroll / self._max_scroll)
            pygame.draw.rect(surface, EDGE_LIGHT, pygame.Rect(track.x, thumb_y, track.width, thumb_h), border_radius=2)
        if self.inspector is not None:
            self.inspector.draw(surface, fonts, mouse)
