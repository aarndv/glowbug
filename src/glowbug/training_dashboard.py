"""A bounded-refresh chart dashboard, independent of evaluation throughput."""
from math import ceil, floor
from time import perf_counter

import pygame

from .families import family_color, short_family_name

REFRESH_SECONDS = 0.1
STRIP_HEIGHT = 56
STRIP_GAP = 10
GRAPH_NAMES = ("fitness", "outcomes", "families", "progress")
GRAPH_TITLES = {
    "fitness": "Fitness by generation",
    "outcomes": "Outcomes by generation",
    "families": "Family share · 100%",
    "progress": "Corridor progress · Peak & Median",
}


def _grid_rect(rect: pygame.Rect) -> pygame.Rect:
    top = rect.y + STRIP_HEIGHT + STRIP_GAP
    return pygame.Rect(rect.x, top, rect.width, max(40, rect.bottom - top))


def _cells(rect: pygame.Rect):
    grid = _grid_rect(rect)
    gap = 12
    width = (grid.width - gap) // 2
    height = (grid.height - gap) // 2
    return tuple(pygame.Rect(grid.x + col * (width + gap), grid.y + row * (height + gap),
                             width if col == 0 else grid.width - width - gap,
                             height if row == 0 else grid.height - height - gap)
                 for row, col in ((0, 0), (0, 1), (1, 0), (1, 1)))


def control_rects(rect):
    return {name: pygame.Rect(cell.right - 38, cell.y + 7, 30, 28)
            for name, cell in zip(GRAPH_NAMES, _cells(rect))}


def graph_at(rect: pygame.Rect, pos: tuple[int, int]) -> str | None:
    """Return the graph name under pos (excluding eye toggle buttons), or None."""
    controls = control_rects(rect)
    for name, cell in zip(GRAPH_NAMES, _cells(rect)):
        if cell.collidepoint(pos) and not controls[name].collidepoint(pos):
            return name
    return None


def _draw_telemetry_strip(surface, rect, fonts, summaries, population_size):
    """Render live numeric diagnostics and per-generation fuel averages (O(1))."""
    from . import app
    app._panel(surface, rect, fill=app.RAISED, radius=8)
    small = fonts["small"]
    num = fonts["number_sm"]
    if not summaries:
        app._text(surface, "Diagnostics & Fuel · Waiting for generation 1", (rect.x + 16, rect.y + 18), small, app.MUTED)
        return

    latest = summaries[-1]
    stag = getattr(latest, "stagnant_generations", 0)
    eff_mut = getattr(latest, "effective_mutation", 0.0)
    peak_prog = getattr(latest, "best_goal_progress", 0.0)
    active_fam = getattr(latest, "active_families", 0)
    mean_rays = getattr(latest, "mean_ray_count", 0.0)
    gen_sec = getattr(latest, "generation_seconds", 0.0)
    gen_s = (1.0 / gen_sec) if gen_sec > 0 else 0.0
    ep_s = (population_size / gen_sec) if gen_sec > 0 else 0.0

    stag_color = app.CORAL if stag >= 8 else (app.AMBER if stag >= 4 else app.GREEN)
    row1 = (
        ("Stagnation", f"{stag} gen{'s' if stag != 1 else ''}", "999 gens", stag_color),
        ("Eff. Mutation", f"{eff_mut:.0f}%", "100%", app.AMBER if eff_mut > 0 else app.TEXT),
        ("Peak Progress", f"{peak_prog:.0%}", "100%", app.GREEN if peak_prog >= 0.75 else app.TEXT),
        ("Families", f"{active_fam}", "999", app.TEXT),
        ("Avg Rays", f"{mean_rays:.1f}", "32.0", app.TEXT),
        ("Speed", f"{gen_s:.1f} gen/s · {ep_s:.0f} ep/s" if gen_sec > 0 else "—", "99.9 gen/s · 99999 ep/s", app.SECONDARY),
    )
    row2 = (
        ("Fuel Spent", f"{latest.mean_fuel_consumed:.1f}", "999.9", app.AMBER),
        ("Fuel Regained", f"{latest.mean_fuel_recharged:.1f}", "999.9", app.GREEN),
        ("Fuel Remaining", f"{latest.mean_fuel_remaining:.1f}", "999.9", app.SECONDARY),
        ("Detector Use", f"{latest.mean_detector_fuel_consumed:.2f}", "999.99", app.CORAL),
    )

    ascent_delta = small.get_ascent() - num.get_ascent()
    right_limit = rect.right - 14

    # Row 1: Diagnostics numbers (fixed slots so changing digits never shift neighbors)
    x = rect.x + 16
    y1_small = rect.y + (28 - small.get_height()) // 2 + 1
    y1_num = y1_small + ascent_delta
    for index, (label, value, sample, color) in enumerate(row1):
        lbl = f"{label}: "
        lbl_w = small.size(lbl)[0]
        is_last = index == len(row1) - 1
        slot_w = max(0, right_limit - x) if is_last else (lbl_w + num.size(sample)[0] + 18)
        if x + lbl_w + 16 > right_limit:
            break
        app._text(surface, lbl, (x, y1_small), small, app.MUTED)
        val_max_w = max(12, min(right_limit - (x + lbl_w), slot_w - lbl_w - (0 if is_last else 10)))
        app._text(surface, app._fitted_text(value, num, val_max_w), (x + lbl_w, y1_num), num, color)
        x += slot_w

    # Divider
    pygame.draw.line(surface, app.EDGE, (rect.x + 14, rect.y + 28), (rect.right - 14, rect.y + 28), 1)

    # Row 2: Fuel numbers (fixed slots + baseline-aligned with labels)
    x = rect.x + 16
    y2_small = rect.y + 29 + (27 - small.get_height()) // 2
    y2_num = y2_small + ascent_delta
    dot_y = y2_small + round(small.get_ascent() * 0.65)
    prefix_slot_w = small.size("Gen 9999 Fuel avg:")[0] + 14
    prefix_text = app._fitted_text(f"Gen {latest.generation} Fuel avg:", small, prefix_slot_w - 8)
    app._text(surface, prefix_text, (x, y2_small), small, app.MUTED)
    x += prefix_slot_w
    for index, (label, value, sample, color) in enumerate(row2):
        lbl = f"{label} "
        lbl_w = small.size(lbl)[0]
        is_last = index == len(row2) - 1
        slot_w = max(0, right_limit - x) if is_last else (12 + lbl_w + num.size(sample)[0] + 20)
        if x + 12 + lbl_w + 16 > right_limit:
            break
        app._aa_circle(surface, color, (x + 4, dot_y), 3)
        app._text(surface, lbl, (x + 12, y2_small), small, app.SECONDARY)
        val_max_w = max(12, min(right_limit - (x + 12 + lbl_w), slot_w - 12 - lbl_w - (0 if is_last else 10)))
        app._text(surface, app._fitted_text(value, num, val_max_w), (x + 12 + lbl_w, y2_num), num, app.TEXT)
        x += slot_w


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


def _progress_chart(surface, rect, fonts, summaries):
    from . import app
    app._text(surface, GRAPH_TITLES["progress"], (rect.x + 20, rect.y + 12), fonts["section"])
    for x, label, color in ((20, "Peak", app.AMBER), (96, "Median", app.GREEN)):
        pygame.draw.line(surface, color, (rect.x + x, rect.y + 39), (rect.x + x + 12, rect.y + 39), 2)
        app._text(surface, label, (rect.x + x + 18, rect.y + 32), fonts["small"], app.SECONDARY)
    plot = pygame.Rect(rect.x + 52, rect.y + 54, rect.width - 72, max(24, rect.height - 78))
    if not summaries:
        app._center_text(surface, "Corridor progress appears after a complete generation", plot, fonts["small"], app.MUTED)
        return
    for fraction in (0.0, 0.5, 1.0):
        y = round(plot.bottom - 1 - (plot.height - 1) * fraction)
        pygame.draw.line(surface, app.EDGE, (plot.x, y), (plot.right, y))
        app._text(surface, f"{fraction:.0%}", (rect.x + 8, y - 7), fonts["number_sm"], app.MUTED)
    stride = max(1, len(summaries) // max(1, min(240, plot.width // 2)))
    for field, color in (("best_goal_progress", app.AMBER), ("median_goal_progress", app.GREEN)):
        indices = {0, len(summaries) - 1}
        for start in range(0, len(summaries), stride):
            bucket = range(start, min(len(summaries), start + stride))
            indices.add(min(bucket, key=lambda i: getattr(summaries[i], field, 0.0)))
            indices.add(max(bucket, key=lambda i: getattr(summaries[i], field, 0.0)))
        points = [(plot.x + round((i / max(1, len(summaries) - 1) if len(summaries) > 1 else .5) * (plot.width - 1)),
                   plot.bottom - 1 - round(max(0.0, min(1.0, getattr(summaries[i], field, 0.0))) * (plot.height - 1)))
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


def _bar_widths(values: list[float], width: int) -> list[int]:
    """Apportion horizontal bar pixels proportionally for positive values."""
    total = sum(values)
    if not values or total <= 0 or width <= 0:
        return [0] * len(values)
    nonzero = [i for i, v in enumerate(values) if v > 0]
    if len(nonzero) > width:
        nonzero = sorted(nonzero, key=lambda i: values[i], reverse=True)[:width]
        nonzero_set = set(nonzero)
        values = [v if i in nonzero_set else 0.0 for i, v in enumerate(values)]
        total = sum(values)
    exact = [width * v / total if v > 0 else 0.0 for v in values]
    widths = [max(1, floor(e)) if v > 0 else 0 for v, e in zip(values, exact)]
    while sum(widths) > width:
        idx = max((i for i, w in enumerate(widths) if w > 1), key=lambda i: widths[i] - exact[i], default=None)
        if idx is None:
            break
        widths[idx] -= 1
    leftover = width - sum(widths)
    if leftover > 0:
        order = sorted((i for i, v in enumerate(values) if v > 0), key=lambda i: exact[i] - floor(exact[i]), reverse=True)
        for idx in order[:leftover]:
            widths[idx] += 1
    return widths


def _draw_stacked_bar_card(surface, rect, fonts, title, gen_text, segments, legend_items):
    """Draw a compact per-generation 100% stacked bar with numeric breakdowns."""
    from . import app
    app._text(surface, title, (rect.x + 20, rect.y + 12), fonts["section"])
    if gen_text:
        gen_w = fonts["number_sm"].size(gen_text)[0]
        app._text(surface, gen_text, (rect.right - 48 - gen_w, rect.y + 14), fonts["number_sm"], app.MUTED)
    body = pygame.Rect(rect.x + 20, rect.y + 44, rect.width - 40, max(24, rect.height - 56))
    total = sum(val for _, val, _ in segments)
    if not segments or total <= 0:
        app._center_text(surface, "Waiting for a complete generation", body, fonts["small"], app.MUTED)
        return

    bar_h = min(34, max(22, body.height // 4))
    bar_rect = pygame.Rect(body.x, body.y + 4, body.width, bar_h)
    pygame.draw.rect(surface, app.BG, bar_rect, border_radius=6)
    widths = _bar_widths([val for _, val, _ in segments], bar_rect.width)
    left = bar_rect.x
    num_font = fonts["number_sm"]
    for (_, value, color), seg_w in zip(segments, widths):
        if seg_w <= 0:
            continue
        seg_rect = pygame.Rect(left, bar_rect.y, seg_w, bar_rect.height)
        pygame.draw.rect(surface, color, seg_rect)
        pct_text = f"{value / total:.0%}"
        if seg_w >= num_font.size(pct_text)[0] + 8:
            img = num_font.render(pct_text, True, app.BG)
            surface.blit(img, (left + (seg_w - img.get_width()) // 2, bar_rect.y + (bar_rect.height - img.get_height()) // 2))
        left += seg_w
    pygame.draw.rect(surface, app.EDGE, bar_rect, 1, border_radius=6)

    grid_y = bar_rect.bottom + 12
    avail_h = max(0, body.bottom - grid_y)
    row_h = 21
    max_rows = max(1, avail_h // row_h)
    cols = 2
    col_w = (body.width - 12) // cols
    shown_items = legend_items[:max_rows * cols]
    for idx, (label, num_str, color) in enumerate(shown_items):
        row, col = divmod(idx, cols)
        x = body.x + col * (col_w + 12)
        y = grid_y + row * row_h
        app._aa_circle(surface, color, (x + 5, y + 8), 4)
        num_w = num_font.size(num_str)[0]
        label_max = max(24, col_w - num_w - 20)
        fitted = app._fitted_text(label, fonts["small"], label_max)
        app._text(surface, fitted, (x + 15, y + 1), fonts["small"], app.SECONDARY)
        app._text(surface, num_str, (x + col_w - num_w, y + 1), num_font, app.TEXT)


def _draw_hidden_outcomes(surface, rect, fonts, summaries):
    if not summaries:
        _draw_stacked_bar_card(surface, rect, fonts, GRAPH_TITLES["outcomes"], "", [], [])
        return
    latest = summaries[-1]
    rows = (
        ("Goal reached", latest.success_count, (76, 195, 138)),
        ("Collisions", latest.collision_count, (229, 91, 91)),
        ("Out of fuel", latest.out_of_fuel_count, (245, 185, 66)),
        ("Timeouts", latest.timeout_count, (116, 169, 226)),
    )
    total = max(1, sum(v for _, v, _ in rows))
    legend = [(label, f"{count} ({count / total:.0%})", color) for label, count, color in rows]
    _draw_stacked_bar_card(surface, rect, fonts, GRAPH_TITLES["outcomes"], f"Gen {latest.generation}", rows, legend)


def _draw_hidden_families(surface, rect, fonts, family_history):
    if not family_history.points:
        _draw_stacked_bar_card(surface, rect, fonts, GRAPH_TITLES["families"], "", [], [])
        return
    generation, counts = family_history.points[-1]
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    total = max(1, sum(counts.values()))
    segments = [(name, count, family_color(name)) for name, count in ordered]
    max_legend = 6
    if len(ordered) > max_legend:
        top = ordered[:max_legend - 1]
        other_count = sum(c for _, c in ordered[max_legend - 1:])
        legend = [(short_family_name(name), f"{count} ({count / total:.0%})", family_color(name)) for name, count in top]
        legend.append((f"Other ({len(ordered) - len(top)})", f"{other_count} ({other_count / total:.0%})", (122, 131, 145)))
    else:
        legend = [(short_family_name(name), f"{count} ({count / total:.0%})", family_color(name)) for name, count in ordered]
    _draw_stacked_bar_card(surface, rect, fonts, GRAPH_TITLES["families"], f"Gen {generation} · {len(ordered)}", segments, legend)


def _draw_hidden_progress(surface, rect, fonts, summaries):
    if not summaries:
        _draw_stacked_bar_card(surface, rect, fonts, GRAPH_TITLES["progress"], "", [], [])
        return
    latest = summaries[-1]
    b0, b1, b2, b3 = getattr(latest, "progress_buckets", (0, 0, 0, 0))
    rows = (
        ("75–100% / Goal", b3, (76, 195, 138)),
        ("50–75%", b2, (245, 185, 66)),
        ("25–50%", b1, (116, 169, 226)),
        ("< 25%", b0, (122, 131, 145)),
    )
    total = max(1, sum(v for _, v, _ in rows))
    legend = [(label, f"{count} ({count / total:.0%})", color) for label, count, color in rows]
    _draw_stacked_bar_card(surface, rect, fonts, GRAPH_TITLES["progress"], f"Gen {latest.generation}", rows, legend)


def draw_dashboard(surface, rect, fonts, mouse, state, focus=None):
    from . import app
    summaries = state.summaries
    visibility = tuple(getattr(state, "dashboard_visibility", {}).get(name, True) for name in GRAPH_NAMES)
    data_token = (id(summaries), len(summaries), id(summaries[0]) if summaries else 0,
                  id(summaries[-1]) if summaries else 0, state.summary_revision)
    run_token = id(state.run)
    token = (rect.size, run_token, data_token,
             state.graph_max_generations, app.active_family_palette(), visibility)
    cached = getattr(state, "_dashboard_cache", None)
    now = perf_counter()
    must_resize = cached is None or cached[0][0] != rect.size or cached[0][1] != run_token
    visibility_changed = cached is not None and cached[0][-1] != visibility
    if must_resize or visibility_changed or (token != cached[0] and now - cached[1] >= REFRESH_SECONDS):
        layer = cached[2] if (cached is not None and cached[2].get_size() == rect.size) else pygame.Surface(rect.size)
        layer.fill(app.SURFACE)
        local_rect = layer.get_rect()
        strip_rect = pygame.Rect(local_rect.x, local_rect.y, local_rect.width, STRIP_HEIGHT)
        _draw_telemetry_strip(layer, strip_rect, fonts, summaries, state.population_size)
        fitness, outcomes, families, progress = _cells(local_rect)
        for cell in (fitness, outcomes, families, progress):
            app._panel(layer, cell, fill=app.RAISED, radius=10)
        visible = (tuple(summaries[-state.graph_max_generations:] if state.graph_max_generations > 0 else summaries)
                   if any(visibility) else ())
        if visibility[0]:
            _fitness(layer, fitness, fonts, visible)
        else:
            app._text(layer, GRAPH_TITLES["fitness"], (fitness.x + 20, fitness.y + 12), fonts["section"])
        if visibility[1]:
            state.outcome_chart.draw(layer, outcomes, fonts, visible, (-1, -1), revision=state.summary_revision)
        else:
            _draw_hidden_outcomes(layer, outcomes, fonts, summaries)
        state.family_history.update(state.population_results or {}, summaries)
        if visibility[2]:
            state.family_history.draw(layer, families, fonts, (-1, -1),
                                      max_generations=state.graph_max_generations, refresh_interval=0.0)
        else:
            _draw_hidden_families(layer, families, fonts, state.family_history)
        if visibility[3]:
            _progress_chart(layer, progress, fonts, visible)
        else:
            _draw_hidden_progress(layer, progress, fonts, summaries)
        cached = state._dashboard_cache = (token, now, layer)
    surface.blit(cached[2], rect.topleft)
    _, outcomes, families, _ = _cells(rect)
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
    # When training is idle/paused/completed, highlight hovered graph cards to signal zoom/explore.
    can_explore = app._can_explore_graphs(state)
    if can_explore:
        hovered_graph = graph_at(rect, mouse)
        if hovered_graph is not None:
            cell = _cells(rect)[GRAPH_NAMES.index(hovered_graph)]
            pygame.draw.rect(surface, app.AMBER, cell, 1, border_radius=10)
        hint = "Click any graph to zoom & explore"
        hw = fonts["small"].size(hint)[0]
        app._text(surface, hint, (rect.right - 16 - hw, rect.y + 33), fonts["small"], app.AMBER)


class GraphExplorer:
    """Interactive full-size zoom & pan modal for exploring completed run graphs."""

    TAB_LABELS = (
        ("fitness", "Fitness"),
        ("outcomes", "Outcomes"),
        ("families", "Families"),
        ("progress", "Progress"),
    )

    def __init__(self, graph_name: str = "fitness") -> None:
        self.graph = graph_name if graph_name in GRAPH_NAMES else "fitness"
        self.view_start = 0.0
        self.view_end = 1.0  # Normalized [0, 1] window over all generations
        self._dragging = False
        self._drag_last_x = 0
        self._plot_rect = pygame.Rect(0, 0, 1, 1)
        self._panel_rect = pygame.Rect(0, 0, 1, 1)
        self._buttons: dict[str, pygame.Rect] = {}
        self._tabs: dict[str, pygame.Rect] = {}

    def reset_view(self) -> None:
        self.view_start = 0.0
        self.view_end = 1.0

    def zoom(self, factor: float, anchor_fraction: float = 0.5, total_points: int = 1) -> None:
        span = self.view_end - self.view_start
        min_span = min(1.0, max(1e-4, 4.0 / max(1, total_points - 1))) if total_points > 5 else 1.0
        new_span = max(min_span, min(1.0, span / factor))
        anchor = self.view_start + span * max(0.0, min(1.0, anchor_fraction))
        new_start = anchor - new_span * max(0.0, min(1.0, anchor_fraction))
        new_end = new_start + new_span
        if new_start < 0.0:
            new_end -= new_start
            new_start = 0.0
        if new_end > 1.0:
            new_start = max(0.0, new_start - (new_end - 1.0))
            new_end = 1.0
        self.view_start, self.view_end = new_start, new_end

    def pan(self, delta_fraction: float) -> None:
        span = self.view_end - self.view_start
        new_start = max(0.0, min(1.0 - span, self.view_start + delta_fraction))
        self.view_start = new_start
        self.view_end = new_start + span

    def _window_indices(self, total: int) -> tuple[int, int]:
        if total <= 1:
            return (0, max(0, total - 1))
        lo = max(0, min(total - 1, floor(self.view_start * (total - 1))))
        hi = max(lo, min(total - 1, ceil(self.view_end * (total - 1))))
        return lo, hi

    def handle_event(self, event, total_points: int) -> bool:
        """Handle modal input. Return False to close the explorer."""
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False
            if event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.zoom(1.35, 0.5, total_points)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.zoom(1.0 / 1.35, 0.5, total_points)
            elif event.key == pygame.K_0:
                self.reset_view()
            elif event.key == pygame.K_LEFT:
                self.pan(-(self.view_end - self.view_start) * 0.15)
            elif event.key == pygame.K_RIGHT:
                self.pan((self.view_end - self.view_start) * 0.15)
            elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                self.graph = GRAPH_NAMES[event.key - pygame.K_1]
            return True
        if event.type == pygame.MOUSEWHEEL:
            mouse = pygame.mouse.get_pos()
            frac = ((mouse[0] - self._plot_rect.x) / max(1, self._plot_rect.width)
                    if self._plot_rect.collidepoint(mouse) else 0.5)
            factor = 1.35 ** event.y if event.y > 0 else (1.0 / 1.35) ** (-event.y)
            self.zoom(factor, frac, total_points)
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            if not self._panel_rect.collidepoint(pos):
                return False
            if self._buttons.get("close") and self._buttons["close"].collidepoint(pos):
                return False
            if self._buttons.get("zoom_in") and self._buttons["zoom_in"].collidepoint(pos):
                self.zoom(1.4, 0.5, total_points)
                return True
            if self._buttons.get("zoom_out") and self._buttons["zoom_out"].collidepoint(pos):
                self.zoom(1.0 / 1.4, 0.5, total_points)
                return True
            if self._buttons.get("reset") and self._buttons["reset"].collidepoint(pos):
                self.reset_view()
                return True
            for name, rect in self._tabs.items():
                if rect.collidepoint(pos):
                    self.graph = name
                    return True
            if self._plot_rect.collidepoint(pos):
                self._dragging = True
                self._drag_last_x = pos[0]
            return True
        if event.type == pygame.MOUSEMOTION and self._dragging:
            dx = event.pos[0] - self._drag_last_x
            self._drag_last_x = event.pos[0]
            span = self.view_end - self.view_start
            self.pan(-dx / max(1, self._plot_rect.width) * span)
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._dragging = False
            return True
        return True

    def draw(self, surface: pygame.Surface, bounds_rect: pygame.Rect, fonts: dict, mouse: tuple[int, int], state) -> None:
        from . import app
        surface.blit(app._get_scrim(surface.get_size(), 185), (0, 0))
        panel = bounds_rect.inflate(-36, -24)
        self._panel_rect = panel
        app._panel(surface, panel, fill=app.SURFACE, radius=12)
        pygame.draw.rect(surface, app.EDGE_LIGHT, panel, 1, border_radius=12)

        summaries = state.summaries or []
        total = len(summaries)
        lo, hi = self._window_indices(total)
        visible = summaries[lo:hi + 1] if summaries else []

        # Header & graph tabs
        app._text(surface, GRAPH_TITLES[self.graph], (panel.x + 22, panel.y + 16), fonts["title"])
        tab_x = panel.x + 22
        tab_y = panel.y + 52
        self._tabs = {}
        for key, label in self.TAB_LABELS:
            tw = max(84, fonts["small"].size(label)[0] + 24)
            trect = pygame.Rect(tab_x, tab_y, tw, 30)
            self._tabs[key] = trect
            active = key == self.graph
            app._draw_control_button(surface, trect, label, fonts, mouse, None, f"exp_tab_{key}", active=active)
            tab_x += tw + 8

        # Zoom & Close buttons on top-right
        btn_y = panel.y + 18
        close_r = pygame.Rect(panel.right - 92, btn_y, 70, 32)
        reset_r = pygame.Rect(close_r.x - 74, btn_y, 66, 32)
        zin_r = pygame.Rect(reset_r.x - 40, btn_y, 34, 32)
        zout_r = pygame.Rect(zin_r.x - 40, btn_y, 34, 32)
        self._buttons = {"close": close_r, "reset": reset_r, "zoom_in": zin_r, "zoom_out": zout_r}
        app._draw_control_button(surface, zout_r, "−", fonts, mouse, None, "exp_zout")
        app._draw_control_button(surface, zin_r, "+", fonts, mouse, None, "exp_zin")
        app._draw_control_button(surface, reset_r, "Reset", fonts, mouse, None, "exp_reset")
        app._draw_control_button(surface, close_r, "Done", fonts, mouse, None, "exp_close", primary=True)

        zoom_factor = 1.0 / max(1e-6, self.view_end - self.view_start)
        range_label = (f"{zoom_factor:.1f}× · Gen {visible[0].generation}–{visible[-1].generation} of {total}"
                       if visible else "No completed generations")
        rw = fonts["number_sm"].size(range_label)[0]
        app._text(surface, range_label, (panel.right - 22 - rw, tab_y + 7), fonts["number_sm"], app.SECONDARY)

        # Main plot area
        plot = pygame.Rect(panel.x + 68, tab_y + 44, panel.width - 96, max(120, panel.height - 216))
        self._plot_rect = plot
        pygame.draw.rect(surface, app.SURFACE, plot, border_radius=8)
        pygame.draw.rect(surface, app.EDGE, plot, 1, border_radius=8)

        hovered_idx = None
        if visible:
            if self.graph == "fitness":
                self._draw_line_series(
                    surface, plot, fonts, visible,
                    (("Best", "best_fitness", app.AMBER), ("Median", "median_fitness", app.GREEN)),
                    is_percent=False,
                )
            elif self.graph == "outcomes":
                self._draw_line_series(
                    surface, plot, fonts, visible,
                    (("Goal reached", "success_count", (76, 195, 138)),
                     ("Collisions", "collision_count", (229, 91, 91)),
                     ("Out of fuel", "out_of_fuel_count", (245, 185, 66)),
                     ("Timeouts", "timeout_count", (116, 169, 226))),
                    is_percent=False,
                )
            elif self.graph == "progress":
                self._draw_line_series(
                    surface, plot, fonts, visible,
                    (("Peak progress", "best_goal_progress", app.AMBER),
                     ("Median progress", "median_goal_progress", app.GREEN)),
                    is_percent=True,
                )
            elif self.graph == "families":
                self._draw_families_zoomed(surface, plot, fonts, state.family_history, lo, hi, mouse)

            # X-axis generation ticks
            n_vis = len(visible)
            tick_count = min(n_vis, max(2, plot.width // 110))
            for t in range(tick_count):
                frac = t / max(1, tick_count - 1) if tick_count > 1 else 0.0
                idx = round(frac * (n_vis - 1))
                tx = plot.x + round(frac * (plot.width - 1))
                pygame.draw.line(surface, app.EDGE_LIGHT, (tx, plot.bottom), (tx, plot.bottom + 5), 1)
                lbl = f"G{visible[idx].generation}"
                lw = fonts["number_sm"].size(lbl)[0]
                app._text(surface, lbl, (max(plot.x, min(plot.right - lw, tx - lw // 2)), plot.bottom + 8), fonts["number_sm"], app.MUTED)

            # Vertical crosshair on hover
            if plot.collidepoint(mouse):
                frac = (mouse[0] - plot.x) / max(1, plot.width - 1)
                hovered_idx = max(0, min(n_vis - 1, round(frac * (n_vis - 1))))
                cx = plot.x + round((hovered_idx / max(1, n_vis - 1) if n_vis > 1 else 0.5) * (plot.width - 1))
                pygame.draw.line(surface, app.TEXT, (cx, plot.y + 1), (cx, plot.bottom - 1), 1)

        # Detailed bottom readout strip
        detail_rect = pygame.Rect(panel.x + 22, plot.bottom + 32, panel.width - 44, panel.bottom - plot.bottom - 46)
        app._panel(surface, detail_rect, fill=app.RAISED, radius=8)
        inspected = visible[hovered_idx] if (visible and hovered_idx is not None) else (visible[-1] if visible else None)
        if inspected is not None:
            tag = "Hovered" if hovered_idx is not None else "Latest"
            line1 = (f"{tag} Gen {inspected.generation}  ·  "
                     f"Fitness Best {inspected.best_fitness:.1f} / Med {inspected.median_fitness:.1f}  ·  "
                     f"Progress Peak {getattr(inspected, 'best_goal_progress', 0.0):.0%} / Med {getattr(inspected, 'median_goal_progress', 0.0):.0%}  ·  "
                     f"Families {getattr(inspected, 'active_families', 0)}  ·  Rays {inspected.mean_ray_count:.1f}")
            line2 = (f"Outcomes: Goal {inspected.success_count} · Col {inspected.collision_count} · "
                     f"Fuel {inspected.out_of_fuel_count} · Time {inspected.timeout_count}   |   "
                     f"Fuel avg: Spent {inspected.mean_fuel_consumed:.1f} · Regained {inspected.mean_fuel_recharged:.1f} · "
                     f"Remaining {inspected.mean_fuel_remaining:.1f} · Det {inspected.mean_detector_fuel_consumed:.2f}")
            app._text(surface, app._fitted_text(line1, fonts["small"], detail_rect.width - 24), (detail_rect.x + 12, detail_rect.y + 8), fonts["small"], app.TEXT)
            app._text(surface, app._fitted_text(line2, fonts["small"], detail_rect.width - 24), (detail_rect.x + 12, detail_rect.y + 29), fonts["small"], app.SECONDARY)
        hint_bottom = "Wheel to zoom · Drag or Left/Right to pan · 1–4 switch graph · 0 reset · Esc close"
        app._text(surface, hint_bottom, (detail_rect.x + 12, detail_rect.bottom - 18), fonts["small"], app.MUTED)

    def _draw_line_series(self, surface, plot, fonts, visible, series, *, is_percent: bool):
        from . import app
        if is_percent:
            maximum = 1.0
        else:
            maximum = app._chart_maximum(getattr(s, f, 0.0) for s in visible for _, f, _ in series)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = round(plot.bottom - 1 - (plot.height - 1) * frac)
            pygame.draw.line(surface, app.EDGE, (plot.x + 1, y), (plot.right - 1, y), 1)
            lbl = f"{frac:.0%}" if is_percent else f"{maximum * frac:.3g}"
            lw = fonts["number_sm"].size(lbl)[0]
            app._text(surface, lbl, (plot.x - 10 - lw, y - 7), fonts["number_sm"], app.MUTED)
        # Legend inside top-left of plot
        lx = plot.x + 14
        for label, _, color in series:
            pygame.draw.line(surface, color, (lx, plot.y + 14), (lx + 14, plot.y + 14), 3)
            app._text(surface, label, (lx + 20, plot.y + 7), fonts["small"], app.SECONDARY)
            lx += fonts["small"].size(label)[0] + 38
        n = len(visible)
        stride = max(1, n // max(2, plot.width))
        show_dots = n <= 80
        for _, field, color in series:
            indices = {0, n - 1}
            for start in range(0, n, stride):
                bucket = range(start, min(n, start + stride))
                indices.add(min(bucket, key=lambda i: getattr(visible[i], field, 0.0)))
                indices.add(max(bucket, key=lambda i: getattr(visible[i], field, 0.0)))
            pts = []
            for i in sorted(indices):
                val = max(0.0, getattr(visible[i], field, 0.0))
                if is_percent:
                    val = min(1.0, val)
                x = plot.x + round((i / max(1, n - 1) if n > 1 else 0.5) * (plot.width - 1))
                y = plot.bottom - 1 - round((val / maximum) * (plot.height - 1))
                pts.append((x, y))
            if len(pts) > 1:
                pygame.draw.lines(surface, color, False, pts, 2)
            if show_dots:
                for pt in pts:
                    pygame.draw.circle(surface, color, pt, 3)

    def _draw_families_zoomed(self, surface, plot, fonts, family_history, lo: int, hi: int, mouse):
        from . import app
        pts = family_history.points[lo:hi + 1] if family_history.points else []
        if not pts:
            app._center_text(surface, "No family history recorded", plot, fonts["small"], app.MUTED)
            return
        from collections import Counter
        max_cols = max(2, min(plot.width, 320))
        stride = max(1, ceil(len(pts) / max_cols))
        columns = []
        for start in range(0, len(pts), stride):
            group = pts[start:start + stride]
            if len(group) == 1:
                counts = group[0][1]
            else:
                counts = Counter()
                for _, values in group:
                    counts.update(values)
            columns.append(family_history._column(group[0][0], counts))
        if len(columns) == 1:
            columns = [columns[0], columns[0]]
        denom = len(columns) - 1
        h = plot.height
        w_minus_1 = plot.width - 1
        clip = surface.get_clip()
        surface.set_clip(plot)
        for index, (a, b) in enumerate(zip(columns, columns[1:])):
            x0 = plot.x + round(index * w_minus_1 / denom)
            x1 = plot.x + round((index + 1) * w_minus_1 / denom)
            if x1 <= x0 and index < denom - 1:
                continue
            for name in sorted(set(a[1]) | set(b[1])):
                lo_a, hi_a = family_history._bounds(a, name)
                lo_b, hi_b = family_history._bounds(b, name)
                y0, y1 = plot.y + round((1.0 - lo_a) * h), plot.y + round((1.0 - hi_a) * h)
                y2, y3 = plot.y + round((1.0 - hi_b) * h), plot.y + round((1.0 - lo_b) * h)
                if y0 != y1 or y2 != y3:
                    pygame.draw.polygon(surface, family_history._color_for(name), ((x0, y0), (x0, y1), (x1, y2), (x1, y3)))
        surface.set_clip(clip)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = round(plot.bottom - frac * plot.height)
            lbl = f"{frac:.0%}"
            lw = fonts["number_sm"].size(lbl)[0]
            app._text(surface, lbl, (plot.x - 10 - lw, y - 7), fonts["number_sm"], app.MUTED)
        if plot.collidepoint(mouse):
            fraction = (mouse[0] - plot.x) / max(1, plot.width - 1)
            generation, counts = pts[min(len(pts) - 1, round(fraction * (len(pts) - 1)))]
            total = sum(counts.values())
            height_fraction = min(1.0, max(0.0, (plot.bottom - mouse[1]) / plot.height))
            cumulative = 0.0
            for name in sorted(counts):
                cumulative += counts[name] / total
                if height_fraction <= cumulative:
                    label = f"Gen {generation} · {name} · {counts[name] / total:.1%} ({counts[name]}/{total})"
                    image = fonts["small"].render(label, True, app.TEXT)
                    tip = pygame.Rect(mouse[0] + 12, mouse[1] - 32, image.get_width() + 16, image.get_height() + 12)
                    tip.clamp_ip(plot)
                    pygame.draw.rect(surface, app.RAISED, tip, border_radius=6)
                    pygame.draw.rect(surface, app.EDGE_LIGHT, tip, 1, border_radius=6)
                    surface.blit(image, (tip.x + 8, tip.y + 6))
                    break
