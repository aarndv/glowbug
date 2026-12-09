"""A 100% stacked family-share area chart of completed generations."""
from bisect import bisect_left
from collections import Counter
from math import ceil
import time

import pygame

from . import theme
from .families import active_family_palette, family_color


class FamilyHistory:
    def __init__(self):
        self.points = []
        self._seen = set()
        self._last_summary_count = 0
        self._cache_key = None
        self._image = None
        self._last_rebuild = 0.0
        self._color_cache_palette = None
        self._color_cache = {}
        self._hover_visible = []

    def update(self, population_results, summaries):
        total = len(summaries)
        if total <= self._last_summary_count:
            return
        for summary in summaries[self._last_summary_count:]:
            if summary.generation not in self._seen:
                counts = Counter(r.family_name for r in population_results.get(summary.generation, ()))
                if counts:
                    self.points.append((summary.generation, counts))
                    self._seen.add(summary.generation)
        self._last_summary_count = total

    @staticmethod
    def _column(generation, counts):
        names = sorted(counts)
        total = sum(counts.values())
        prefix = [0.0]
        inv_total = 1.0 / total
        for name in names:
            prefix.append(prefix[-1] + counts[name] * inv_total)
        prefix[-1] = 1.0
        return generation, names, prefix

    @staticmethod
    def _bounds(column, name):
        _, names, prefix = column
        index = bisect_left(names, name)
        return prefix[index], prefix[index + 1] if index < len(names) and names[index] == name else prefix[index]

    def _color_for(self, name: str) -> tuple[int, int, int]:
        palette = active_family_palette()
        if palette != self._color_cache_palette:
            self._color_cache.clear()
            self._color_cache_palette = palette
        color = self._color_cache.get(name)
        if color is None:
            color = family_color(name)
            self._color_cache[name] = color
        return color

    def draw(self, surface, rect, fonts, mouse, max_generations: int = 0, *, refresh_interval=0.15):
        from . import app

        title_pos = (rect.x + 20, rect.y + 12)
        title_rect = app._text(surface, "Family share · 100%", title_pos, fonts["section"])
        hint = "Hover a band"
        small = fonts["small"]
        hint_x = title_rect.right + 12
        hint_w = small.size(hint)[0]
        if hint_x + hint_w <= rect.right - 44:
            hint_y = title_pos[1] + max(0, fonts["section"].get_ascent() - small.get_ascent())
            app._text(surface, hint, (hint_x, hint_y), small, theme.MUTED)

        plot = pygame.Rect(rect.x + 52, rect.y + 42, rect.width - 72, max(20, rect.height - 66))
        if not self.points:
            self._hover_visible = []
            app._center_text(surface, "Family shares appear after a complete generation", plot, small, theme.MUTED)
            return

        visible = self.points[-max_generations:] if max_generations > 0 else self.points
        self._hover_visible = visible
        palette = active_family_palette()
        key = (plot.size, len(visible), visible[0][0], visible[-1][0], palette)
        now = time.perf_counter()
        size_or_theme_changed = self._cache_key is None or self._cache_key[0] != plot.size or self._cache_key[4] != palette
        if key != self._cache_key and (size_or_theme_changed or self._image is None or (now - self._last_rebuild) >= refresh_interval):
            # Cap horizontal resolution to 240 columns so long runs (hundreds of generations)
            # render in a few milliseconds without starving the background training thread.
            max_cols = max(2, min(plot.width, 240))
            stride = max(1, ceil(len(visible) / max_cols))
            columns = []
            for start in range(0, len(visible), stride):
                group = visible[start:start + stride]
                if len(group) == 1:
                    counts = group[0][1]
                else:
                    counts = Counter()
                    for _, values in group:
                        counts.update(values)
                columns.append(self._column(group[0][0], counts))
            if self._image is None or self._image.get_size() != plot.size:
                self._image = pygame.Surface(plot.size)
            self._image.fill(theme.SURFACE)
            if len(columns) == 1:
                columns = [columns[0], columns[0]]
            denom = len(columns) - 1
            h = plot.height
            w_minus_1 = plot.width - 1
            for index, (a, b) in enumerate(zip(columns, columns[1:])):
                x0 = round(index * w_minus_1 / denom)
                x1 = round((index + 1) * w_minus_1 / denom)
                if x1 <= x0 and index < denom - 1:
                    continue
                for name in sorted(set(a[1]) | set(b[1])):
                    lo_a, hi_a = self._bounds(a, name)
                    lo_b, hi_b = self._bounds(b, name)
                    y0, y1 = round((1.0 - lo_a) * h), round((1.0 - hi_a) * h)
                    y2, y3 = round((1.0 - hi_b) * h), round((1.0 - lo_b) * h)
                    if y0 != y1 or y2 != y3:
                        pygame.draw.polygon(self._image, self._color_for(name), ((x0, y0), (x0, y1), (x1, y2), (x1, y3)))
            self._cache_key = key
            self._last_rebuild = now

        surface.blit(self._image, plot)
        num_font = fonts["number_sm"]
        label_h = num_font.get_height()
        for fraction in (0.0, 0.5, 1.0):
            y = round(plot.bottom - 1 - fraction * (plot.height - 1))
            txt = f"{fraction:.0%}"
            tw = num_font.size(txt)[0]
            ly = max(plot.y, min(plot.bottom - label_h, y - label_h // 2))
            app._text(surface, txt, (plot.x - 8 - tw, ly), num_font, theme.MUTED)
        app._text(surface, str(visible[0][0]), (plot.x, plot.bottom + 4), num_font, theme.MUTED)
        if len(visible) > 1:
            end_label = str(visible[-1][0])
            app._text(surface, end_label, (plot.right - num_font.size(end_label)[0], plot.bottom + 4), num_font, theme.MUTED)
        self.draw_hover(surface, rect, fonts, mouse)

    def draw_hover(self, surface, rect, fonts, mouse):
        from . import app

        visible = self._hover_visible
        plot = pygame.Rect(rect.x + 52, rect.y + 42, rect.width - 72, max(20, rect.height - 66))
        if visible and plot.collidepoint(mouse):
            fraction = (mouse[0] - plot.x) / max(1, plot.width - 1)
            generation, counts = visible[min(len(visible) - 1, round(fraction * (len(visible) - 1)))]
            total = sum(counts.values())
            height_fraction = min(1.0, max(0.0, (plot.bottom - mouse[1]) / plot.height))
            cumulative = 0.0
            for name in sorted(counts):
                cumulative += counts[name] / total
                if height_fraction <= cumulative:
                    label = f"Gen {generation} · {name} · {counts[name] / total:.1%} ({counts[name]}/{total})"
                    label = app._fitted_text(label, fonts["small"], rect.width - 32)
                    app._draw_tooltip(surface, label, pygame.Rect(mouse[0], mouse[1] - 4, 1, 1), fonts)
                    break
