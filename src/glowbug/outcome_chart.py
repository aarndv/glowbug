"""Live per-generation outcome counts for the training chart area."""

from math import ceil

import pygame


class OutcomeChart:
    """Draw rolling counts for success, collision, fuel, and timeout outcomes."""

    SERIES = (
        ("Goal reached", "success_count", (76, 195, 138)),
        ("Collisions", "collision_count", (229, 91, 91)),
        ("Out of fuel", "out_of_fuel_count", (245, 185, 66)),
        ("Timeouts", "timeout_count", (116, 169, 226)),
    )

    def __init__(self):
        self._cache_key = None
        self._image = None
        self._input_key = None
        self._values = ()
        self._y_max = 1

    def draw(self, surface, rect, fonts, summaries, mouse, max_generations=0, *, revision=0) -> None:
        from . import app

        app._text(surface, "Outcomes by generation", (rect.x + 20, rect.y + 10), fonts["section"])
        compact = rect.width < 700
        plot_top = 68 if compact else 52
        plot = pygame.Rect(rect.x + 52, rect.y + plot_top, max(1, rect.width - 72), max(1, rect.height - plot_top - 24))
        if not summaries:
            self._values = ()
            self._input_key = None
            app._center_text(surface, "Outcome counts appear after a complete generation", plot, fonts["small"], app.MUTED)
            return

        input_key = (id(summaries), len(summaries), id(summaries[0]), id(summaries[-1]), max_generations, revision)
        if input_key != self._input_key:
            visible = summaries[-max_generations:] if max_generations > 0 else summaries
            self._values = tuple((s.generation, s.success_count, s.collision_count,
                                  s.out_of_fuel_count, s.timeout_count) for s in visible)
            self._input_key = input_key
        values = self._values
        key = (plot.size, values)
        if key != self._cache_key or self._image is None:
            if self._image is None or self._image.get_size() != plot.size:
                self._image = pygame.Surface(plot.size)
            self._image.fill(app.SURFACE)
            max_count = max(1, max((max(row[1:]) for row in values), default=0))
            # A little headroom keeps peaks clear of the top edge.
            y_max = max_count if max_count == 1 else ceil(max_count * 1.12)
            self._y_max = y_max
            w, h = plot.size
            for fraction in (0.0, 0.5, 1.0):
                y = round((1 - fraction) * (h - 1))
                pygame.draw.line(self._image, app.EDGE, (0, y), (w - 1, y), 1)
            stride = max(1, len(values) // max(1, min(240, w // 2)))
            for series_index, (_, _, color) in enumerate(self.SERIES, start=1):
                indices = {0, len(values) - 1}
                for start in range(0, len(values), stride):
                    bucket = range(start, min(len(values), start + stride))
                    indices.add(min(bucket, key=lambda i: values[i][series_index]))
                    indices.add(max(bucket, key=lambda i: values[i][series_index]))
                points = [(round((i / max(1, len(values) - 1) if len(values) > 1 else .5) * (w - 1)),
                           h - 1 - round(values[i][series_index] / y_max * (h - 1))) for i in sorted(indices)]
                if len(points) > 1:
                    pygame.draw.lines(self._image, color, False, points, 2)
                if len(values) <= 60:
                    for point in points:
                        pygame.draw.circle(self._image, color, point, 3)
            self._cache_key = key

        surface.blit(self._image, plot)
        y_max = self._y_max
        for value in sorted({0, y_max // 2, y_max}):
            fraction = value / y_max
            y = round(plot.bottom - fraction * plot.height)
            app._text(surface, str(value), (rect.x + 8, y - 7), fonts["number_sm"], app.MUTED)

        start_label, end_label = str(values[0][0]), str(values[-1][0])
        app._text(surface, start_label, (plot.x, plot.bottom + 3), fonts["number_sm"], app.MUTED)
        if len(values) > 1:
            app._text(surface, end_label, (plot.right - fonts["number_sm"].size(end_label)[0], plot.bottom + 3), fonts["number_sm"], app.MUTED)

        # Keep a two-row legend on narrow chart slots, where one row would collide.
        columns = 2 if compact else 4
        legend_y = rect.y + 31
        cell_width = (rect.width - 40) // columns
        for index, (label, _, color) in enumerate(self.SERIES):
            col, row = index % columns, index // columns
            lx = rect.x + 20 + col * cell_width
            ly = legend_y + row * 16
            pygame.draw.line(surface, color, (lx, ly + 6), (lx + 12, ly + 6), 2)
            app._text(surface, label, (lx + 17, ly), fonts["small"], app.SECONDARY)

        self.draw_hover(surface, rect, fonts, mouse)

    def draw_hover(self, surface, rect, fonts, mouse):
        from . import app
        values = self._values
        plot_top = 68 if rect.width < 700 else 52
        plot = pygame.Rect(rect.x + 52, rect.y + plot_top, max(1, rect.width - 72), max(1, rect.height - plot_top - 24))
        if values and plot.collidepoint(mouse):
            fraction = (mouse[0] - plot.x) / max(1, plot.width - 1)
            row = values[min(len(values) - 1, round(fraction * (len(values) - 1)))]
            details = " · ".join(f"{label}: {row[index + 1]}" for index, (label, _, _) in enumerate(self.SERIES))
            label = app._fitted_text(f"Gen {row[0]} · {details}", fonts["small"], rect.width - 32)
            image = fonts["small"].render(label, True, app.TEXT)
            tooltip = pygame.Rect(mouse[0] + 10, mouse[1] - image.get_height() - 12, image.get_width() + 16, image.get_height() + 12)
            tooltip.clamp_ip(rect)
            pygame.draw.rect(surface, app.RAISED, tooltip, border_radius=6)
            pygame.draw.rect(surface, app.EDGE_LIGHT, tooltip, 1, border_radius=6)
            surface.blit(image, (tooltip.x + 8, tooltip.y + 6))
