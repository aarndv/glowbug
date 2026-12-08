"""Scrollable fitness-ranked review of one evaluated generation."""
from __future__ import annotations

from math import cos, sin

import pygame

from .families import family_color, short_family_name
from .specimen_inspector import SpecimenInspector


class GenerationReviewView:
    """Review a generation snapshot and open individual specimen inspectors.

    ``results`` is copied and stably sorted by descending fitness. Selection
    labels come only from a completed ``GenerationSummary``.
    """

    def __init__(self, results, summary=None, generation=None):
        self.results = tuple(sorted(results, key=lambda result: (-result.fitness, result.candidate)))
        self.all_results = self.results
        self.show_purged = False
        self._ranks = {result.candidate: rank + 1 for rank, result in enumerate(self.all_results)}
        self.summary = summary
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
        self._card_height = 92
        self._gap = 6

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
                if event.key == pygame.K_LEFT: delta = -1
                elif event.key == pygame.K_RIGHT: delta = 1
                elif event.key == pygame.K_UP: delta = -columns
                else: delta = columns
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
        self.inspector = SpecimenInspector(result, 0, self._status(result))

    def _toggle_purged(self):
        if self.summary is None:
            return
        self.show_purged = not self.show_purged
        self.results = tuple(r for r in self.all_results if self._status(r) == "Evicted") if self.show_purged else self.all_results
        self._cards = []
        self.scroll = self.focus_index = 0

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
        return max(1, (width + self._gap) // (120 + self._gap)) if width else 8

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
        from .app import SURFACE, RAISED, HOVER, EDGE, EDGE_LIGHT, TEXT, SECONDARY, MUTED, AMBER, GREEN, CORAL, _text, _fitted_text, _draw_control_button

        def label(value, position, font, color, width=None):
            if width is not None:
                value = _fitted_text(str(value), font, width)
            _text(surface, str(value), position, font, color)

        rect = layout.content_rect
        pygame.draw.rect(surface, SURFACE, rect, border_radius=8)
        label(f"Generation {self.generation} review", (rect.x + 20, rect.y + 14), fonts["title"], TEXT)
        label(f"Sorted by fitness · highest first · {len(self.results)} specimens", (rect.x + 22, rect.y + 54), fonts["small"], SECONDARY)
        self._back_rect = pygame.Rect(rect.right - 174, rect.y + 16, 152, 34)
        self._filter_rect = pygame.Rect(rect.right - 346, rect.y + 16, 156, 34)
        _draw_control_button(surface, self._back_rect, "Back to population", fonts, mouse, focus, "generation_review_back")
        _draw_control_button(surface, self._filter_rect, f"Purged only: {'On' if self.show_purged else 'Off'} (P)", fonts, mouse,
                             ("training", "purged_filter") if self.show_purged else None, "purged_filter", enabled=self.summary is not None)

        if self.summary is None:
            summary_text = "Selection pending · this generation has no completed purge summary"
        else:
            evicted = len(self.all_results) - len(self.summary.survivor_candidates)
            summary_text = (f"Purge {self.summary.kill_percentage:g}% requested · {evicted}/{len(self.all_results)} evicted · "
                            f"{len(self.summary.survivor_candidates)} retained · "
                            f"{len(self.summary.protected_candidates)} protected (top {self.summary.protect_top})")
        label(summary_text, (rect.x + 22, rect.y + 82), fonts["small"], AMBER if self.summary else MUTED, rect.width - 44)

        self._grid_rect = pygame.Rect(rect.x + 18, rect.y + 112, rect.width - 36, rect.height - 130)
        cols = self._column_count()
        rows = (len(self.results) + cols - 1) // cols
        content_height = rows * (self._card_height + self._gap) - (self._gap if rows else 0)
        self._max_scroll = max(0, content_height - self._grid_rect.height)
        self.scroll = max(0, min(self._max_scroll, self.scroll))
        self._cards = []
        pygame.draw.rect(surface, SURFACE, self._grid_rect, border_radius=8)
        old_clip = surface.get_clip()
        surface.set_clip(self._grid_rect)
        card_w = (self._grid_rect.width - (cols - 1) * self._gap) // cols
        if not self.results:
            label("No purged specimens in this generation." if self.show_purged else "No completed specimens yet.",
                  (self._grid_rect.x + 12, self._grid_rect.y + 18), fonts["body"], SECONDARY)
        for index, result in enumerate(self.results):
            row, col = divmod(index, cols)
            card = pygame.Rect(self._grid_rect.x + col * (card_w + self._gap),
                               self._grid_rect.y + row * (self._card_height + self._gap) - self.scroll,
                               card_w, self._card_height)
            status = self._status(result)
            self._cards.append((card, result, status))
            if not card.colliderect(self._grid_rect):
                continue
            selected = index == self.focus_index
            family = family_color(result.family_name)
            base = SURFACE if selected else RAISED
            tint = tuple(round(c * (0.40 if selected else 0.30) + b * (0.60 if selected else 0.70))
                          for c, b in zip(family, base))
            pygame.draw.rect(surface, tint, card, border_radius=6)
            pygame.draw.rect(surface, family, card, 2 if selected else 1, border_radius=6)
            if card.collidepoint(mouse) and not selected:
                pygame.draw.rect(surface, HOVER, card, 1, border_radius=6)
            center = (card.right - 17, card.y + 19)
            for angle in result.genome.ray_angles:
                pygame.draw.line(surface, family, center,
                                 (round(center[0] + cos(angle) * 11), round(center[1] + sin(angle) * 11)), 1)
            pygame.draw.circle(surface, family, center, 3)
            label(f"#{self._ranks[result.candidate]} C{result.candidate:02d}", (card.x + 7, card.y + 8), fonts["small"], TEXT, card.width - 33)
            family_label = short_family_name(result.family_name)
            label(family_label, (card.x + 7, card.y + 31), fonts["small"], SECONDARY, card.width - 14)
            status_color = (255, 203, 194) if status == "Evicted" else TEXT
            label(f"Fit {result.fitness:.2f}", (card.x + 7, card.y + 53), fonts["body"], TEXT, card.width - 14)
            label(status, (card.x + 7, card.y + 73), fonts["small"], status_color, card.width - 14)
        surface.set_clip(old_clip)
        if self._max_scroll:
            track = pygame.Rect(self._grid_rect.right - 5, self._grid_rect.y + 6, 3, self._grid_rect.height - 12)
            thumb_h = max(24, round(track.height * self._grid_rect.height / content_height))
            thumb_y = track.y + round((track.height - thumb_h) * self.scroll / self._max_scroll)
            pygame.draw.rect(surface, EDGE_LIGHT, pygame.Rect(track.x, thumb_y, track.width, thumb_h), border_radius=2)
        if self.inspector is not None:
            self.inspector.draw(surface, fonts, mouse)
