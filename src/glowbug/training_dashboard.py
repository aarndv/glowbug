"""A bounded-refresh chart dashboard, independent of evaluation throughput."""
from time import perf_counter

import pygame

REFRESH_SECONDS = 0.1
GRAPH_NAMES = ("fitness", "outcomes", "families", "fuel")
GRAPH_TITLES = {
    "fitness": "Fitness by generation",
    "outcomes": "Outcomes by generation",
    "families": "Family share · 100%",
    "fuel": "Generation fuel · per specimen average",
}


def _cells(rect):
    gap = 12
    width = (rect.width - gap) // 2
    height = (rect.height - gap) // 2
    return tuple(pygame.Rect(rect.x + col * (width + gap), rect.y + row * (height + gap),
                             width if col == 0 else rect.width - width - gap,
                             height if row == 0 else rect.height - height - gap)
                 for row, col in ((0, 0), (0, 1), (1, 0), (1, 1)))


def control_rects(rect):
    return {name: pygame.Rect(cell.right - 38, cell.y + 7, 30, 28)
            for name, cell in zip(GRAPH_NAMES, _cells(rect))}


def _fitness(surface, rect, fonts, summaries):
    from . import app
    app._text(surface, "Fitness by generation", (rect.x + 20, rect.y + 12), fonts["section"])
    for x, label, color in ((20, "Best", app.AMBER), (100, "Median", app.GREEN)):
        pygame.draw.line(surface, color, (rect.x + x, rect.y + 39), (rect.x + x + 12, rect.y + 39), 2)
        app._text(surface, label, (rect.x + x + 18, rect.y + 32), fonts["small"], app.SECONDARY)
    plot = pygame.Rect(rect.x + 52, rect.y + 54, rect.width - 72, max(24, rect.height - 78))
    if not summaries:
        app._center_text(surface, "Waiting for a complete generation", plot, fonts["small"], app.MUTED)
        return
    maximum = app._chart_maximum(v for s in summaries for v in (s.best_fitness, s.median_fitness))
    for fraction in (0, .5, 1):
        y = round(plot.bottom - 1 - (plot.height - 1) * fraction)
        pygame.draw.line(surface, app.EDGE, (plot.x, y), (plot.right, y))
        app._text(surface, f"{maximum * fraction:.3g}", (rect.x + 8, y - 7), fonts["number_sm"], app.MUTED)
    # Preserve each pixel bucket's peaks and troughs rather than drawing every
    # generation or silently losing spikes with uniform subsampling.
    stride = max(1, len(summaries) // max(1, min(240, plot.width // 2)))
    for field, color in (("best_fitness", app.AMBER), ("median_fitness", app.GREEN)):
        indices = {0, len(summaries) - 1}
        for start in range(0, len(summaries), stride):
            bucket = range(start, min(len(summaries), start + stride))
            indices.add(min(bucket, key=lambda i: getattr(summaries[i], field)))
            indices.add(max(bucket, key=lambda i: getattr(summaries[i], field)))
        points = [(plot.x + round((i / max(1, len(summaries) - 1) if len(summaries) > 1 else .5) * (plot.width - 1)),
                   plot.bottom - 1 - round(getattr(summaries[i], field) / maximum * (plot.height - 1)))
                  for i in sorted(indices)]
        if len(points) > 1:
            pygame.draw.lines(surface, color, False, points, 2)
        if len(summaries) <= 60:
            for point in points:
                pygame.draw.circle(surface, color, point, 3)
    app._text(surface, str(summaries[0].generation), (plot.x, plot.bottom + 3), fonts["number_sm"], app.MUTED)
    end = str(summaries[-1].generation)
    if len(summaries) > 1:
        app._text(surface, end, (plot.right - fonts["number_sm"].size(end)[0], plot.bottom + 3), fonts["number_sm"], app.MUTED)


def draw_dashboard(surface, rect, fonts, mouse, state, focus=None):
    from . import app
    summaries = state.summaries
    visibility = tuple(getattr(state, "dashboard_visibility", {}).get(name, True) for name in GRAPH_NAMES)
    any_visible = any(visibility)
    data_token = ((id(summaries), len(summaries), id(summaries[0]) if summaries else 0,
                   id(summaries[-1]) if summaries else 0, state.summary_revision)
                  if any_visible else None)
    run_token = id(state.run) if any_visible else None
    token = (rect.size, run_token, data_token,
             state.graph_max_generations if any_visible else None,
             app.active_family_palette() if any_visible else None, visibility)
    cached = getattr(state, "_dashboard_cache", None)
    now = perf_counter()
    must_resize = cached is None or cached[0][0] != rect.size or cached[0][1] != run_token
    visibility_changed = cached is not None and cached[0][-1] != visibility
    if must_resize or visibility_changed or (token != cached[0] and now - cached[1] >= REFRESH_SECONDS):
        layer = pygame.Surface(rect.size)
        layer.fill(app.SURFACE)
        fitness, outcomes, families, fuel = _cells(layer.get_rect())
        cells = (fitness, outcomes, families, fuel)
        for cell in cells:
            app._panel(layer, cell, fill=app.RAISED, radius=10)
        visible = (tuple(summaries[-state.graph_max_generations:] if state.graph_max_generations > 0 else summaries)
                   if any_visible else ())
        if visibility[0]:
            _fitness(layer, fitness, fonts, visible)
        if visibility[1]:
            state.outcome_chart.draw(layer, outcomes, fonts, visible, (-1, -1), revision=state.summary_revision)
        if visibility[2]:
            state.family_history.update(state.population_results or {}, summaries)
            state.family_history.draw(layer, families, fonts, (-1, -1),
                                      max_generations=state.graph_max_generations, refresh_interval=0.0)
        if visibility[3]:
            app._draw_generation_fuel(layer, fuel, fonts, visible, revision=state.summary_revision)
        for name, cell, shown in zip(GRAPH_NAMES, cells, visibility):
            if not shown:
                app._text(layer, GRAPH_TITLES[name], (cell.x + 20, cell.y + 12), fonts["section"])
        cached = state._dashboard_cache = (token, now, layer)
    surface.blit(cached[2], rect.topleft)
    _, outcomes, families, _ = _cells(rect)
    # Hover feedback stays responsive at the window frame rate; it doesn't
    # rebuild chart geometry or pause the training worker.
    if visibility[1]:
        state.outcome_chart.draw_hover(surface, outcomes, fonts, mouse)
    if visibility[2]:
        state.family_history.draw_hover(surface, families, fonts, mouse)
    for name, button in control_rects(rect).items():
        shown = visibility[GRAPH_NAMES.index(name)]
        app._draw_control_button(surface, button, "", fonts, mouse, focus, f"graph_{name}",
                                 active=shown, icon="eye" if shown else "eye_off")
        if button.collidepoint(mouse) or focus == ("training", f"graph_{name}"):
            app._draw_tooltip(surface, f"Hide {GRAPH_TITLES[name].lower()}" if shown else f"Show {GRAPH_TITLES[name].lower()}", button, fonts)
