"""A 100% stacked family-share area chart of completed generations."""
from bisect import bisect_left
from collections import Counter
from math import ceil

import pygame

from .families import family_color


class FamilyHistory:
    def __init__(self):
        self.points = []
        self._seen = set()
        self._cache_key = None
        self._image = None

    def update(self, population_results, summaries):
        for summary in summaries:
            if summary.generation not in self._seen:
                counts = Counter(r.family_name for r in population_results.get(summary.generation, ()))
                if counts:
                    self.points.append((summary.generation, counts))
                    self._seen.add(summary.generation)

    @staticmethod
    def _column(generation, counts):
        names = sorted(counts)
        total = sum(counts.values())
        prefix = [0.0]
        for name in names:
            prefix.append(prefix[-1] + counts[name] / total)
        prefix[-1] = 1.0
        return generation, names, prefix

    @staticmethod
    def _bounds(column, name):
        _, names, prefix = column
        index = bisect_left(names, name)
        return prefix[index], prefix[index + 1] if index < len(names) and names[index] == name else prefix[index]

    def draw(self, surface, rect, fonts, mouse):
        from . import app
        app._text(surface, "Family share · 100%", (rect.x + 16, rect.y + 8), fonts["section"])
        app._text(surface, "Hover a band for details", (rect.x + 220, rect.y + 12), fonts["small"], app.MUTED)
        plot = pygame.Rect(rect.x + 48, rect.y + 40, rect.width - 68, max(20, rect.height - 64))
        if not self.points:
            app._center_text(surface, "Family shares appear after a complete generation", plot, fonts["small"], app.MUTED)
            return
        key = (plot.size, len(self.points))
        if key != self._cache_key:
            # Aggregate sub-pixel generations rather than discarding rare families.
            stride = max(1, ceil(len(self.points) / max(1, plot.width)))
            columns = []
            for start in range(0, len(self.points), stride):
                group = self.points[start:start + stride]
                counts = Counter()
                for _, values in group:
                    counts.update(values)
                columns.append(self._column(group[0][0], counts))
            self._image = pygame.Surface(plot.size)
            self._image.fill(app.SURFACE)
            count = len(columns)
            if count == 1:
                columns = [columns[0], columns[0]]
            for index, (a, b) in enumerate(zip(columns, columns[1:])):
                x0 = round(index * (plot.width - 1) / (len(columns) - 1))
                x1 = round((index + 1) * (plot.width - 1) / (len(columns) - 1))
                for name in sorted(set(a[1]) | set(b[1])):
                    lo_a, hi_a = self._bounds(a, name)
                    lo_b, hi_b = self._bounds(b, name)
                    y0, y1 = round((1-lo_a)*plot.height), round((1-hi_a)*plot.height)
                    y2, y3 = round((1-hi_b)*plot.height), round((1-lo_b)*plot.height)
                    if y0 != y1 or y2 != y3:
                        pygame.draw.polygon(self._image, family_color(name), ((x0,y0),(x0,y1),(x1,y2),(x1,y3)))
            self._cache_key = key
        surface.blit(self._image, plot)
        for fraction in (0.0, 0.5, 1.0):
            y = round(plot.bottom - fraction * plot.height)
            app._text(surface, f"{fraction:.0%}", (rect.x + 8, y - 7), fonts["small"], app.MUTED)
        app._text(surface, str(self.points[0][0]), (plot.x, plot.bottom + 4), fonts["small"], app.MUTED)
        if len(self.points) > 1:
            app._text(surface, str(self.points[-1][0]), (plot.right - 18, plot.bottom + 4), fonts["small"], app.MUTED)
        if plot.collidepoint(mouse):
            fraction = (mouse[0] - plot.x) / max(1, plot.width - 1)
            generation, counts = self.points[min(len(self.points)-1, round(fraction*(len(self.points)-1)))]
            total = sum(counts.values())
            height_fraction = min(1.0, max(0.0, (plot.bottom-mouse[1])/plot.height))
            cumulative = 0.0
            for name in sorted(counts):
                cumulative += counts[name]/total
                if height_fraction <= cumulative:
                    label = f"Gen {generation} · {name} · {counts[name]/total:.1%} ({counts[name]}/{total})"
                    label = app._fitted_text(label, fonts["small"], rect.width - 32)
                    image = fonts["small"].render(label, True, app.TEXT)
                    tooltip = pygame.Rect(mouse[0]+10, mouse[1]-30, image.get_width()+16, image.get_height()+12)
                    tooltip.clamp_ip(rect)
                    pygame.draw.rect(surface, app.SURFACE, tooltip, border_radius=4)
                    surface.blit(image, (tooltip.x+8, tooltip.y+6))
                    break
