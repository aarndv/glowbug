"""Scrollable fitness-ranked review of one evaluated generation."""
from __future__ import annotations

from math import cos, sin

import pygame

from .families import family_color, short_family_name
from .specimen_inspector import SpecimenInspector
from . import theme


class GenerationReviewView:
    """Review a generation snapshot and open individual specimen inspectors.

    ``results`` is copied and stably sorted by descending fitness. Selection
    labels come only from a completed ``GenerationSummary``.
    """

    def __init__(self, results, summary=None, generation=None, population_results=None, summaries=None, training_run=None, *, on_cryofreeze=None, on_cryofreeze_group=None):
        self.results = tuple(sorted(results, key=lambda result: (-result.fitness, result.candidate)))
        self.all_results = self.results
        self.mark_purged = False
        self._ranks = {result.candidate: rank + 1 for rank, result in enumerate(self.all_results)}
        self.summary = summary
        self.population_results = population_results
        self.summaries = summaries
        self.training_run = training_run
        self.on_cryofreeze = on_cryofreeze
        self.on_cryofreeze_group = on_cryofreeze_group
        self._cryo_hits: list[tuple[pygame.Rect, object]] = []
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
            if self.on_cryofreeze is not None:
                for crect, cresult in self._cryo_hits:
                    if crect.collidepoint(event.pos):
                        self.on_cryofreeze(cresult)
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
            on_cryofreeze=self.on_cryofreeze,
            on_cryofreeze_group=self.on_cryofreeze_group,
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
        # Import app text helpers lazily so app.py can import this view without a cycle.
        from .app import _text, _fitted_text, _draw_tooltip

        def label(value, position, font, color, width=None):
            if width is not None:
                value = _fitted_text(str(value), font, width)
            _text(surface, str(value), position, font, color)

        rect = layout.content_rect
        theme.draw_panel(surface, rect, fill=theme.SURFACE, radius=theme.RADIUS_PANEL)

        btn_y = rect.y + 18
        self._back_rect = pygame.Rect(rect.right - 24 - 92, btn_y, 92, theme.CONTROL_HEIGHT)
        self._filter_rect = pygame.Rect(self._back_rect.x - 8 - 104, btn_y, 104, theme.CONTROL_HEIGHT)

        # Reserve 104px to the left of _filter_rect for the Files button drawn by generation_library_ui.
        title_max_w = max(100, (self._filter_rect.x - 104) - (rect.x + 24) - 16)
        label(
            f"Generation {self.generation} review",
            (rect.x + 24, rect.y + 18),
            fonts["title"],
            theme.TEXT,
            title_max_w,
        )
        label(
            f"Sorted by fitness · highest first · {len(self.results)} specimens",
            (rect.x + 24, rect.y + 52),
            fonts["small"],
            theme.SECONDARY,
            title_max_w,
        )

        back_focus = focus == ("training", "generation_review_back")
        theme.draw_button(
            surface,
            self._back_rect,
            "Back",
            fonts["small"],
            icon="chevron_left",
            hover=self._back_rect.collidepoint(mouse),
            focus=back_focus,
        )

        purged_enabled = self.summary is not None
        purged_active = self.mark_purged and purged_enabled
        purged_hover = self._filter_rect.collidepoint(mouse)
        theme.draw_button(
            surface,
            self._filter_rect,
            "Purged",
            fonts["small"],
            icon="filter",
            active=purged_active,
            danger=purged_active,
            hover=purged_hover,
            enabled=purged_enabled,
        )
        if purged_hover and self.inspector is None:
            tip = "Hide purged highlights (P)" if purged_active else "Highlight purged specimens (P)"
            _draw_tooltip(surface, tip, self._filter_rect, fonts)

        if self.summary is None:
            summary_text = "Selection pending · this generation has no completed purge summary"
            summary_color = theme.MUTED
        else:
            evicted = len(self.all_results) - len(self.summary.survivor_candidates)
            summary_text = (
                f"Purge {self.summary.kill_percentage:g}% requested · {evicted}/{len(self.all_results)} evicted · "
                f"{len(self.summary.survivor_candidates)} retained · "
                f"{len(self.summary.protected_candidates)} protected (top {self.summary.protect_top})"
            )
            if self.mark_purged:
                summary_text += " · Highlighting purged specimens in context"
            summary_color = theme.CORAL if self.mark_purged else theme.AMBER
        label(summary_text, (rect.x + 24, rect.y + 78), fonts["small"], summary_color, rect.width - 48)
        pygame.draw.line(surface, theme.EDGE, (rect.x + 24, rect.y + 104), (rect.right - 24, rect.y + 104), 1)

        self._grid_rect = pygame.Rect(rect.x + 24, rect.y + 116, rect.width - 48, rect.height - 136)
        cols = self._column_count()
        rows = (len(self.results) + cols - 1) // cols
        content_height = rows * (self._card_height + self._gap) - (self._gap if rows else 0)
        self._max_scroll = max(0, content_height - self._grid_rect.height)
        self.scroll = max(0, min(self._max_scroll, self.scroll))
        self._cards = []
        self._cryo_hits = []

        old_clip = surface.get_clip()
        surface.set_clip(self._grid_rect)
        grid_w = self._grid_rect.width - (10 if self._max_scroll else 0)
        card_w = (grid_w - (cols - 1) * self._gap) // cols
        if not self.results:
            label("No completed specimens yet.", (self._grid_rect.x + 8, self._grid_rect.y + 12), fonts["body"], theme.SECONDARY)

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
                    card_fill = theme.CORAL_DARK_HOVER if (selected or hovered) else theme.CORAL_DARK
                    border_col = theme.CORAL
                    border_w = 2
                    accent_col = theme.CORAL
                    rank_col = theme.TEXT
                    fam_col = theme.blend(theme.CORAL, theme.TEXT, 0.72)
                    fit_col = theme.TEXT
                    ray_col = theme.blend(theme.CORAL, theme.TEXT, 0.28)
                else:
                    card_fill = theme.RAISED if hovered else theme.blend(theme.BG, theme.SURFACE, 0.75)
                    border_col = theme.EDGE_LIGHT if selected else theme.EDGE
                    border_w = 2 if selected else 1
                    accent_col = theme.blend(theme.SURFACE, family, 0.35)
                    rank_col = theme.MUTED
                    fam_col = theme.MUTED
                    fit_col = theme.SECONDARY
                    ray_col = theme.blend(theme.SURFACE, family, 0.35)
            else:
                card_fill = theme.HOVER if hovered else (theme.blend(theme.RAISED, family, 0.16) if selected else theme.RAISED)
                border_col = theme.AMBER if selected else (theme.EDGE_LIGHT if hovered else theme.EDGE)
                border_w = 2 if selected else 1
                accent_col = family
                rank_col = theme.TEXT
                fam_col = theme.SECONDARY
                fit_col = theme.TEXT
                ray_col = family

            pygame.draw.rect(surface, card_fill, card, border_radius=theme.RADIUS_CARD)
            pygame.draw.rect(surface, border_col, card, border_w, border_radius=theme.RADIUS_CARD)

            # Detector ray mini-glyph (antialiased)
            center = (card.right - 20, card.y + 22)
            for angle in result.genome.ray_angles:
                theme.aa_line(
                    surface,
                    ray_col,
                    center,
                    (round(center[0] + cos(angle) * 11), round(center[1] + sin(angle) * 11)),
                )
            theme.aa_circle(surface, ray_col, center, 3)

            # Purged corner X mark when mark_purged is enabled
            show_purged_mark = self.mark_purged and is_evicted
            if self.on_cryofreeze is not None:
                cryo_r = pygame.Rect(card.right - 28, card.y + 44, 22, 22)
                self._cryo_hits.append((cryo_r, result))
                cryo_hov = cryo_r.collidepoint(mouse)
                theme.draw_icon_button(surface, cryo_r, "cryo", hover=cryo_hov, radius=theme.RADIUS_BADGE)
                if cryo_hov:
                    _draw_tooltip(surface, "Cryofreeze specimen", cryo_r, fonts)
            if show_purged_mark:
                mx, my = card.right - 16, card.bottom - 17
                theme.aa_circle(surface, theme.blend(theme.BG, theme.CORAL, 0.35), (mx, my), 7)
                theme.aa_line(surface, theme.CORAL, (mx - 3, my - 3), (mx + 3, my + 3))
                theme.aa_line(surface, theme.CORAL, (mx - 3, my + 3), (mx + 3, my - 3))

            x_text = card.x + 12
            label(f"#{self._ranks[result.candidate]} · C{result.candidate:02d}", (x_text, card.y + 10), fonts["number_sm"], theme.MUTED if not show_purged_mark else rank_col, card.width - 48)
            family_label = short_family_name(result.family_name)
            theme.aa_circle(surface, accent_col, (x_text + 4, card.y + 36), 4)
            label(family_label, (x_text + 14, card.y + 29), fonts["small"], fam_col, card.width - 54)
            label(f"{result.fitness:.2f}", (x_text, card.y + 52), fonts["number"], fit_col, card.width - 24)

            # Sentence-case status badge (never collides with purged corner mark on 148px cards)
            if show_purged_mark:
                pill_text = "Purged"
                pill_fill = theme.CORAL
                pill_ink = theme.BG
            elif status == "Protected":
                pill_text = "Protected"
                pill_fill = theme.GREEN_DARK
                pill_ink = theme.GREEN
            elif status == "Retained":
                pill_text = "Retained"
                pill_fill = theme.AMBER_DARK
                pill_ink = theme.AMBER if not self.mark_purged else theme.SECONDARY
            elif status == "Evicted":
                pill_text = "Evicted"
                pill_fill = theme.CORAL_DARK
                pill_ink = theme.CORAL
            else:
                pill_text = "Pending"
                pill_fill = theme.SURFACE
                pill_ink = theme.MUTED

            max_pill_w = max(36, card.width - (44 if show_purged_mark else 24))
            pill_w = min(max_pill_w, fonts["micro"].size(pill_text)[0] + 12)
            pill_rect = pygame.Rect(x_text, card.bottom - 26, pill_w, 18)
            theme.draw_badge(
                surface,
                pill_rect,
                _fitted_text(pill_text, fonts["micro"], pill_w - 8),
                fonts["micro"],
                fill=pill_fill,
                ink=pill_ink,
            )

        surface.set_clip(old_clip)
        if self._max_scroll:
            track = pygame.Rect(self._grid_rect.right - 4, self._grid_rect.y + 4, 4, self._grid_rect.height - 8)
            theme.draw_scrollbar(surface, track, self.scroll, self._grid_rect.height, content_height)
        if self.inspector is not None:
            self.inspector.draw(surface, fonts, mouse)
