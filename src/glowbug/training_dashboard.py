"""A bounded-refresh chart dashboard, independent of evaluation throughput."""
from collections import Counter
from math import ceil, floor
from time import perf_counter

import pygame

from . import theme
from .families import family_color, short_family_name

REFRESH_SECONDS = 0.1
STRIP_HEIGHT = 56
STRIP_GAP = 10
GRAPH_NAMES = ("fitness", "outcomes", "families", "progress")
EXPLORER_GRAPH_NAMES = ("fitness", "outcomes", "families", "progress", "fuel", "dynamics")
GRAPH_TITLES = {
    "fitness": "Fitness by generation",
    "outcomes": "Outcomes by generation",
    "families": "Family share · 100%",
    "progress": "Corridor progress · Peak & Median",
    "fuel": "Fuel & foraging by generation",
    "dynamics": "Evolution dynamics",
}
FOOD_COLOR = (64, 212, 168)


def telemetry_graphs_button_rect(rect: pygame.Rect) -> pygame.Rect:
    """Compact pill button on the telemetry strip that opens Fuel & Dynamics graphs."""
    btn_w = min(168, max(124, rect.width // 6))
    return pygame.Rect(rect.right - 12 - btn_w, rect.y + 31, btn_w, 22)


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
    return {name: pygame.Rect(cell.right - 34, cell.y + 6, 28, 28)
            for name, cell in zip(GRAPH_NAMES, _cells(rect))}


def graph_at(rect: pygame.Rect, pos: tuple[int, int]) -> str | None:
    """Return the graph name under pos (excluding eye toggle buttons), or None."""
    if telemetry_graphs_button_rect(rect).collidepoint(pos):
        return "fuel"
    controls = control_rects(rect)
    for name, cell in zip(GRAPH_NAMES, _cells(rect)):
        if cell.collidepoint(pos) and not controls[name].collidepoint(pos):
            return name
    return None


def _draw_telemetry_strip(surface, rect, fonts, summaries, population_size, *, can_explore: bool = False):
    """Render live numeric diagnostics and per-generation fuel averages (O(1))."""
    from . import app

    theme.draw_panel(surface, rect, fill=theme.RAISED, radius=theme.RADIUS_CARD)
    small = fonts["small"]
    num = fonts["number_sm"]
    hint = "Click any graph to inspect"
    hint_w = small.size(hint)[0]
    right_limit = rect.right - 14

    if not summaries:
        msg = "Diagnostics & Fuel · Waiting for generation 1"
        msg_max = max(40, right_limit - (rect.x + 16) - (hint_w + 16 if can_explore else 0))
        y_mid = rect.y + (rect.height - small.get_height()) // 2
        msg_rect = app._text(surface, app._fitted_text(msg, small, msg_max), (rect.x + 16, y_mid), small, theme.MUTED)
        if can_explore and msg_rect.right + 16 + hint_w <= right_limit:
            app._text(surface, hint, (right_limit - hint_w, y_mid), small, theme.AMBER)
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

    stag_color = theme.CORAL if stag >= 8 else (theme.AMBER if stag >= 4 else theme.GREEN)
    row1 = (
        ("Stagnation", f"{stag} gen{'s' if stag != 1 else ''}", "999 gens", stag_color),
        ("Eff. Mutation", f"{eff_mut:.0f}%", "100%", theme.AMBER if eff_mut > 0 else theme.TEXT),
        ("Peak Progress", f"{peak_prog:.0%}", "100%", theme.GREEN if peak_prog >= 0.75 else theme.TEXT),
        ("Families", f"{active_fam}", "999", theme.TEXT),
        ("Avg Rays", f"{mean_rays:.1f}", "32.0", theme.TEXT),
        ("Speed", f"{gen_s:.1f} gen/s · {ep_s:.0f} ep/s" if gen_sec > 0 else "—", "99.9 gen/s · 99999 ep/s", theme.TEXT),
    )
    row2 = (
        ("Fuel Spent", f"{latest.mean_fuel_consumed:.1f}", "999.9", theme.AMBER, theme.AMBER),
        ("Fuel Regained", f"{latest.mean_fuel_recharged:.1f}", "999.9", theme.GREEN, theme.TEXT),
        ("Fuel Remaining", f"{latest.mean_fuel_remaining:.1f}", "999.9", theme.BLUE, theme.TEXT),
        ("Detector Use", f"{latest.mean_detector_fuel_consumed:.2f}", "999.99", theme.CORAL, theme.TEXT),
    )

    ascent_delta = small.get_ascent() - num.get_ascent()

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
        app._text(surface, lbl, (x, y1_small), small, theme.MUTED)
        val_max_w = max(12, min(right_limit - (x + lbl_w), slot_w - lbl_w - (0 if is_last else 10)))
        app._text(surface, app._fitted_text(value, num, val_max_w), (x + lbl_w, y1_num), num, color)
        x += slot_w

    # Divider
    pygame.draw.line(surface, theme.EDGE, (rect.x + 14, rect.y + 28), (rect.right - 14, rect.y + 28), 1)

    # Row 2: Fuel numbers (fixed slots + baseline-aligned with labels)
    row2_right_limit = (telemetry_graphs_button_rect(rect).x - 10) if can_explore else right_limit
    x = rect.x + 16
    y2_small = rect.y + 29 + (27 - small.get_height()) // 2
    y2_num = y2_small + ascent_delta
    dot_y = y2_small + round(small.get_ascent() * 0.65)
    prefix_slot_w = small.size("Gen 9999 Fuel avg:")[0] + 12
    prefix_text = app._fitted_text(f"Gen {latest.generation} Fuel avg:", small, prefix_slot_w - 6)
    app._text(surface, prefix_text, (x, y2_small), small, theme.MUTED)
    x += prefix_slot_w
    for label, value, sample, dot_color, val_color in row2:
        lbl = f"{label} "
        lbl_w = small.size(lbl)[0]
        slot_w = 12 + lbl_w + num.size(sample)[0] + 18
        if x + 12 + lbl_w + 16 > row2_right_limit:
            break
        theme.aa_circle(surface, dot_color, (x + 4, dot_y), 3)
        app._text(surface, lbl, (x + 12, y2_small), small, theme.MUTED)
        val_max_w = max(12, min(row2_right_limit - (x + 12 + lbl_w), slot_w - 12 - lbl_w - 10))
        fitted_val = app._fitted_text(value, num, val_max_w)
        app._text(surface, fitted_val, (x + 12 + lbl_w, y2_num), num, val_color)
        x += slot_w


def _fitness(surface, rect, fonts, summaries):
    from . import app

    app._text(surface, "Fitness by generation", (rect.x + 20, rect.y + 12), fonts["section"])
    small = fonts["small"]
    line_h = small.get_height()
    swatch_y = rect.y + 34 + line_h // 2
    for x, label, color in ((20, "Best", theme.AMBER), (100, "Median", theme.GREEN)):
        pygame.draw.line(surface, color, (rect.x + x, swatch_y), (rect.x + x + 12, swatch_y), 2)
        app._text(surface, label, (rect.x + x + 18, rect.y + 34), small, theme.SECONDARY)
    num_font = fonts["number_sm"]
    if not summaries:
        plot = pygame.Rect(rect.x + 52, rect.y + 56, rect.width - 72, max(24, rect.height - 80))
        app._center_text(surface, "Waiting for a complete generation", plot, small, theme.MUTED)
        return
    maximum = app._chart_maximum(v for s in summaries for v in (s.best_fitness, s.median_fitness))
    ticks = [(fraction, app._format_axis_value(maximum * fraction)) for fraction in (0, 0.5, 1)]
    max_lw = max(num_font.size(lbl)[0] for _, lbl in ticks)
    left_pad = max(52, max_lw + 20)
    right_pad = 20
    plot = pygame.Rect(rect.x + left_pad, rect.y + 56, max(24, rect.width - left_pad - right_pad), max(24, rect.height - 80))
    label_h = num_font.get_height()
    for fraction, lbl in ticks:
        y = round(plot.bottom - 1 - (plot.height - 1) * fraction)
        pygame.draw.line(surface, theme.EDGE, (plot.x, y), (plot.right, y))
        lw = num_font.size(lbl)[0]
        ly = max(plot.y, min(plot.bottom - label_h, y - label_h // 2))
        app._text(surface, lbl, (plot.x - 8 - lw, ly), num_font, theme.MUTED)
    stride = max(1, len(summaries) // max(1, min(240, plot.width // 2)))
    for field, color in (("best_fitness", theme.AMBER), ("median_fitness", theme.GREEN)):
        indices = {0, len(summaries) - 1}
        for start in range(0, len(summaries), stride):
            bucket = range(start, min(len(summaries), start + stride))
            indices.add(min(bucket, key=lambda i: getattr(summaries[i], field)))
            indices.add(max(bucket, key=lambda i: getattr(summaries[i], field)))
        points = [(plot.x + round((i / max(1, len(summaries) - 1) if len(summaries) > 1 else 0.5) * (plot.width - 1)),
                   plot.bottom - 1 - round(getattr(summaries[i], field) / maximum * (plot.height - 1)))
                  for i in sorted(indices)]
        if len(points) > 1:
            pygame.draw.lines(surface, color, False, points, 2)
        if len(summaries) <= 60:
            for point in points:
                pygame.draw.circle(surface, color, point, 3)
    app._text(surface, str(summaries[0].generation), (plot.x, plot.bottom + 3), num_font, theme.MUTED)
    end = str(summaries[-1].generation)
    if len(summaries) > 1:
        app._text(surface, end, (plot.right - num_font.size(end)[0], plot.bottom + 3), num_font, theme.MUTED)


def _progress_chart(surface, rect, fonts, summaries):
    from . import app

    app._text(surface, GRAPH_TITLES["progress"], (rect.x + 20, rect.y + 12), fonts["section"])
    small = fonts["small"]
    line_h = small.get_height()
    swatch_y = rect.y + 34 + line_h // 2
    for x, label, color in ((20, "Peak", theme.AMBER), (96, "Median", theme.GREEN)):
        pygame.draw.line(surface, color, (rect.x + x, swatch_y), (rect.x + x + 12, swatch_y), 2)
        app._text(surface, label, (rect.x + x + 18, rect.y + 34), small, theme.SECONDARY)
    plot = pygame.Rect(rect.x + 52, rect.y + 56, rect.width - 72, max(24, rect.height - 80))
    if not summaries:
        app._center_text(surface, "Corridor progress appears after a complete generation", plot, small, theme.MUTED)
        return
    num_font = fonts["number_sm"]
    label_h = num_font.get_height()
    for fraction in (0.0, 0.5, 1.0):
        y = round(plot.bottom - 1 - (plot.height - 1) * fraction)
        pygame.draw.line(surface, theme.EDGE, (plot.x, y), (plot.right, y))
        lbl = f"{fraction:.0%}"
        lw = num_font.size(lbl)[0]
        ly = max(plot.y, min(plot.bottom - label_h, y - label_h // 2))
        app._text(surface, lbl, (plot.x - 8 - lw, ly), num_font, theme.MUTED)
    stride = max(1, len(summaries) // max(1, min(240, plot.width // 2)))
    for field, color in (("best_goal_progress", theme.AMBER), ("median_goal_progress", theme.GREEN)):
        indices = {0, len(summaries) - 1}
        for start in range(0, len(summaries), stride):
            bucket = range(start, min(len(summaries), start + stride))
            indices.add(min(bucket, key=lambda i: getattr(summaries[i], field, 0.0)))
            indices.add(max(bucket, key=lambda i: getattr(summaries[i], field, 0.0)))
        points = [(plot.x + round((i / max(1, len(summaries) - 1) if len(summaries) > 1 else 0.5) * (plot.width - 1)),
                   plot.bottom - 1 - round(max(0.0, min(1.0, getattr(summaries[i], field, 0.0))) * (plot.height - 1)))
                  for i in sorted(indices)]
        if len(points) > 1:
            pygame.draw.lines(surface, color, False, points, 2)
        if len(summaries) <= 60:
            for point in points:
                pygame.draw.circle(surface, color, point, 3)
    app._text(surface, str(summaries[0].generation), (plot.x, plot.bottom + 3), num_font, theme.MUTED)
    end = str(summaries[-1].generation)
    if len(summaries) > 1:
        app._text(surface, end, (plot.right - num_font.size(end)[0], plot.bottom + 3), num_font, theme.MUTED)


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
        app._text(surface, gen_text, (rect.right - 44 - gen_w, rect.y + 14), fonts["number_sm"], theme.MUTED)
    body = pygame.Rect(rect.x + 20, rect.y + 44, rect.width - 40, max(24, rect.height - 56))
    total = sum(val for _, val, _ in segments)
    if not segments or total <= 0:
        app._center_text(surface, "Waiting for a complete generation", body, fonts["small"], theme.MUTED)
        return

    bar_h = min(34, max(22, body.height // 4))
    bar_rect = pygame.Rect(body.x, body.y + 4, body.width, bar_h)
    radius = theme.RADIUS_CONTROL
    pygame.draw.rect(surface, theme.BG, bar_rect, border_radius=radius)
    widths = _bar_widths([val for _, val, _ in segments], bar_rect.width)
    nonzero_indices = [i for i, w in enumerate(widths) if w > 0]
    first_idx = nonzero_indices[0] if nonzero_indices else -1
    last_idx = nonzero_indices[-1] if nonzero_indices else -1
    left = bar_rect.x
    num_font = fonts["number_sm"]
    for idx, ((_, value, color), seg_w) in enumerate(zip(segments, widths)):
        if seg_w <= 0:
            continue
        seg_rect = pygame.Rect(left, bar_rect.y, seg_w, bar_rect.height)
        r_left = radius if idx == first_idx else 0
        r_right = radius if idx == last_idx else 0
        pygame.draw.rect(
            surface,
            color,
            seg_rect,
            border_top_left_radius=r_left,
            border_bottom_left_radius=r_left,
            border_top_right_radius=r_right,
            border_bottom_right_radius=r_right,
        )
        pct_text = f"{value / total:.0%}"
        if seg_w >= num_font.size(pct_text)[0] + 8:
            img = num_font.render(pct_text, True, theme.BG)
            surface.blit(img, (left + (seg_w - img.get_width()) // 2, bar_rect.y + (bar_rect.height - img.get_height()) // 2))
        left += seg_w
    pygame.draw.rect(surface, theme.EDGE, bar_rect, 1, border_radius=radius)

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
        theme.aa_circle(surface, color, (x + 5, y + 8), 4)
        num_w = num_font.size(num_str)[0]
        label_max = max(24, col_w - num_w - 20)
        fitted = app._fitted_text(label, fonts["small"], label_max)
        app._text(surface, fitted, (x + 15, y + 1), fonts["small"], theme.SECONDARY)
        app._text(surface, num_str, (x + col_w - num_w, y + 1), num_font, theme.TEXT)


def _draw_hidden_outcomes(surface, rect, fonts, summaries):
    if not summaries:
        _draw_stacked_bar_card(surface, rect, fonts, GRAPH_TITLES["outcomes"], "", [], [])
        return
    latest = summaries[-1]
    rows = (
        ("Goal reached", latest.success_count, theme.GREEN),
        ("Collisions", latest.collision_count, theme.CORAL),
        ("Out of fuel", latest.out_of_fuel_count, theme.AMBER),
        ("Timeouts", latest.timeout_count, theme.BLUE),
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
        legend.append((f"Other ({len(ordered) - len(top)})", f"{other_count} ({other_count / total:.0%})", theme.MUTED))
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
        ("75–100% / Goal", b3, theme.GREEN),
        ("50–75%", b2, theme.AMBER),
        ("25–50%", b1, theme.BLUE),
        ("< 25%", b0, theme.MUTED),
    )
    total = max(1, sum(v for _, v, _ in rows))
    legend = [(label, f"{count} ({count / total:.0%})", color) for label, count, color in rows]
    _draw_stacked_bar_card(surface, rect, fonts, GRAPH_TITLES["progress"], f"Gen {latest.generation}", rows, legend)


def draw_dashboard(surface, rect, fonts, mouse, state, focus=None):
    from . import app

    summaries = state.summaries
    visibility = tuple(getattr(state, "dashboard_visibility", {}).get(name, True) for name in GRAPH_NAMES)
    can_explore = app._can_explore_graphs(state)
    data_token = (id(summaries), len(summaries), id(summaries[0]) if summaries else 0,
                  id(summaries[-1]) if summaries else 0, state.summary_revision)
    run_token = id(state.run)
    token = (rect.size, run_token, data_token,
             state.graph_max_generations, app.active_family_palette(), can_explore, visibility)
    cached = getattr(state, "_dashboard_cache", None)
    now = perf_counter()
    must_resize = cached is None or cached[0][0] != rect.size or cached[0][1] != run_token
    state_changed = cached is not None and (
        cached[0][-1] != visibility
        or cached[0][-2] != can_explore
        or cached[0][3:5] != token[3:5]
    )
    if must_resize or state_changed or (token != cached[0] and now - cached[1] >= REFRESH_SECONDS):
        layer = cached[2] if (cached is not None and cached[2].get_size() == rect.size) else pygame.Surface(rect.size)
        layer.fill(theme.SURFACE)
        local_rect = layer.get_rect()
        strip_rect = pygame.Rect(local_rect.x, local_rect.y, local_rect.width, STRIP_HEIGHT)
        _draw_telemetry_strip(layer, strip_rect, fonts, summaries, state.population_size, can_explore=can_explore)
        fitness, outcomes, families, progress = _cells(local_rect)
        for cell in (fitness, outcomes, families, progress):
            theme.draw_panel(layer, cell, fill=theme.RAISED, radius=theme.RADIUS_CARD)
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
        is_hover = button.collidepoint(mouse)
        is_focus = focus == ("training", f"graph_{name}")
        theme.draw_icon_button(
            surface,
            button,
            "eye" if shown else "eye_off",
            hover=is_hover,
            active=False,
            focus=is_focus,
            radius=theme.RADIUS_CONTROL,
        )
        if is_hover or is_focus:
            app._draw_tooltip(
                surface,
                f"Hide {GRAPH_TITLES[name].lower()}" if shown else f"Show {GRAPH_TITLES[name].lower()}",
                button,
                fonts,
            )
    # When training is idle/paused/completed, draw Fuel & Dynamics pill and highlight hovered graph cards.
    if can_explore:
        pill_rect = telemetry_graphs_button_rect(rect)
        pill_hover = pill_rect.collidepoint(mouse)
        theme.draw_button(
            surface,
            pill_rect,
            "Fuel & Dynamics",
            fonts["micro"],
            icon="chart",
            active=pill_hover,
            hover=pill_hover,
            radius=theme.RADIUS_CONTROL,
        )
        hovered_graph = graph_at(rect, mouse)
        if hovered_graph in GRAPH_NAMES:
            cell = _cells(rect)[GRAPH_NAMES.index(hovered_graph)]
            pygame.draw.rect(surface, theme.AMBER, cell, 1, border_radius=theme.RADIUS_CARD)


class GraphExplorer:
    """Interactive full-size zoom & pan modal for exploring completed run graphs."""

    TAB_LABELS = (
        ("fitness", "Fitness"),
        ("outcomes", "Outcomes"),
        ("families", "Families"),
        ("progress", "Progress"),
        ("fuel", "Fuel & Foraging"),
        ("dynamics", "Dynamics"),
    )

    def __init__(self, graph_name: str = "fitness", *, on_export_analytics=None) -> None:
        self.graph = graph_name if graph_name in EXPLORER_GRAPH_NAMES else "fitness"
        self.on_export_analytics = on_export_analytics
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
            elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6):
                self.graph = EXPLORER_GRAPH_NAMES[event.key - pygame.K_1]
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
            if self.on_export_analytics is not None:
                if self._buttons.get("export_csv") and self._buttons["export_csv"].collidepoint(pos):
                    self.on_export_analytics("csv")
                    return True
                if self._buttons.get("export_json") and self._buttons["export_json"].collidepoint(pos):
                    self.on_export_analytics("json")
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
        theme.draw_panel(surface, panel, fill=theme.SURFACE, radius=theme.RADIUS_PANEL, border=theme.EDGE_LIGHT)

        summaries = state.summaries or []
        total = len(summaries)
        lo, hi = self._window_indices(total)
        visible = summaries[lo:hi + 1] if summaries else []

        # Header title
        app._text(surface, GRAPH_TITLES[self.graph], (panel.x + 22, panel.y + 16), fonts["title"])

        # Top-right flat ghost icon controls: zoom_out, zoom_in, reset | close
        btn_y = panel.y + 14
        btn_sz = theme.ICON_BTN_SIZE
        close_r = pygame.Rect(panel.right - 18 - btn_sz, btn_y, btn_sz, btn_sz)
        div_x = close_r.x - 8
        reset_r = pygame.Rect(div_x - 8 - btn_sz, btn_y, btn_sz, btn_sz)
        zin_r = pygame.Rect(reset_r.x - 4 - btn_sz, btn_y, btn_sz, btn_sz)
        zout_r = pygame.Rect(zin_r.x - 4 - btn_sz, btn_y, btn_sz, btn_sz)
        self._buttons = {"close": close_r, "reset": reset_r, "zoom_in": zin_r, "zoom_out": zout_r}
        if self.on_export_analytics is not None:
            exp_json_r = pygame.Rect(zout_r.x - 12 - 90, btn_y, 90, btn_sz)
            exp_csv_r = pygame.Rect(exp_json_r.x - 6 - 84, btn_y, 84, btn_sz)
            self._buttons["export_json"] = exp_json_r
            self._buttons["export_csv"] = exp_csv_r
            theme.draw_button(surface, exp_csv_r, "CSV", fonts["micro"], icon="export", hover=exp_csv_r.collidepoint(mouse))
            theme.draw_button(surface, exp_json_r, "JSON", fonts["micro"], icon="export", hover=exp_json_r.collidepoint(mouse))

        pygame.draw.line(surface, theme.EDGE, (div_x, btn_y + 6), (div_x, btn_y + btn_sz - 6), 1)
        for key, icon_name, tip_text in (
            ("zoom_out", "zoom_out", "Zoom out (−)"),
            ("zoom_in", "zoom_in", "Zoom in (+)"),
            ("reset", "restart", "Reset zoom"),
            ("close", "close", "Close (Esc)"),
        ):
            brect = self._buttons[key]
            hovered = brect.collidepoint(mouse)
            theme.draw_icon_button(surface, brect, icon_name, hover=hovered, radius=theme.RADIUS_CONTROL)
            if hovered:
                app._draw_tooltip(surface, tip_text, brect, fonts)

        # Graph selector segmented control
        tab_y = panel.y + 52
        seg_pad = 3
        seg_gap = 2
        item_h = 26
        track_h = item_h + seg_pad * 2
        tab_widths = [max(72, fonts["small"].size(label)[0] + 18) for _, label in self.TAB_LABELS]
        max_track_w = max(240, panel.width - 44)
        raw_track_w = seg_pad * 2 + sum(tab_widths) + seg_gap * (len(tab_widths) - 1)
        if raw_track_w > max_track_w:
            avail_tabs = max_track_w - seg_pad * 2 - seg_gap * (len(tab_widths) - 1)
            scale_t = avail_tabs / max(1, sum(tab_widths))
            tab_widths = [max(44, int(w * scale_t)) for w in tab_widths]
        track_w = seg_pad * 2 + sum(tab_widths) + seg_gap * (len(tab_widths) - 1)
        track_rect = pygame.Rect(panel.x + 22, tab_y, track_w, track_h)
        theme.draw_segmented_track(surface, track_rect, radius=theme.RADIUS_CARD)

        self._tabs = {}
        tx = track_rect.x + seg_pad
        for (key, label), tw in zip(self.TAB_LABELS, tab_widths):
            trect = pygame.Rect(tx, track_rect.y + seg_pad, tw, item_h)
            self._tabs[key] = trect
            theme.draw_segmented_item(
                surface,
                trect,
                label,
                fonts["small"],
                active=(key == self.graph),
                hover=trect.collidepoint(mouse),
                radius=theme.RADIUS_CONTROL,
            )
            tx += tw + seg_gap

        zoom_factor = 1.0 / max(1e-6, self.view_end - self.view_start)
        range_label = (f"{zoom_factor:.1f}× · Gen {visible[0].generation}–{visible[-1].generation} of {total}"
                       if visible else "No completed generations")
        max_range_w = panel.right - 22 - (track_rect.right + 14)
        if max_range_w >= 48:
            fitted_range = app._fitted_text(range_label, fonts["number_sm"], max_range_w)
            rw = fonts["number_sm"].size(fitted_range)[0]
            ry = tab_y + (track_h - fonts["number_sm"].get_height()) // 2
            app._text(surface, fitted_range, (panel.right - 22 - rw, ry), fonts["number_sm"], theme.SECONDARY)

        # Bottom detail strip sized first so plot never overlaps it on shorter windows
        detail_h = 72 if panel.height >= 440 else 54
        detail_rect = pygame.Rect(panel.x + 22, panel.bottom - 14 - detail_h, panel.width - 44, detail_h)

        # Main plot area
        plot_top = tab_y + track_h + 12
        plot_h = max(80, detail_rect.y - 30 - plot_top)
        series_spec = self._line_series_spec(visible) if visible else None
        left_pad = 68
        if series_spec is not None:
            series, is_percent = series_spec
            num_font = fonts["number_sm"]
            maximum = 1.0 if is_percent else app._chart_maximum(
                getattr(s, f, 0.0) for s in visible for _, f, _ in series
            )
            max_lw = max(
                num_font.size(f"{frac:.0%}" if is_percent else app._format_axis_value(maximum * frac))[0]
                for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
            )
            left_pad = max(68, max_lw + 24)
        plot = pygame.Rect(panel.x + left_pad, plot_top, max(40, panel.width - left_pad - 22), plot_h)
        self._plot_rect = plot
        theme.draw_panel(surface, plot, fill=theme.BG, radius=theme.RADIUS_CARD, border=theme.EDGE)

        hovered_idx = None
        if visible:
            if series_spec is not None:
                series, is_percent = series_spec
                self._draw_line_series(surface, plot, fonts, visible, series, is_percent=is_percent)
            elif self.graph == "families":
                self._draw_families_zoomed(surface, plot, fonts, state.family_history, lo, hi, mouse)
            elif self.graph == "dynamics":
                self._draw_dynamics_series(surface, plot, fonts, visible)

            # X-axis generation ticks
            n_vis = len(visible)
            tick_count = min(n_vis, max(2, plot.width // 110))
            for t in range(tick_count):
                frac = t / max(1, tick_count - 1) if tick_count > 1 else 0.0
                idx = round(frac * (n_vis - 1))
                tx_tick = plot.x + round(frac * (plot.width - 1))
                pygame.draw.line(surface, theme.EDGE_LIGHT, (tx_tick, plot.bottom), (tx_tick, plot.bottom + 5), 1)
                lbl = f"G{visible[idx].generation}"
                lw = fonts["number_sm"].size(lbl)[0]
                app._text(surface, lbl, (max(plot.x, min(plot.right - lw, tx_tick - lw // 2)), plot.bottom + 8),
                          fonts["number_sm"], theme.MUTED)

            # Vertical crosshair on hover
            if plot.collidepoint(mouse):
                frac = (mouse[0] - plot.x) / max(1, plot.width - 1)
                hovered_idx = max(0, min(n_vis - 1, round(frac * (n_vis - 1))))
                cx = plot.x + round((hovered_idx / max(1, n_vis - 1) if n_vis > 1 else 0.5) * (plot.width - 1))
                pygame.draw.line(surface, theme.TEXT, (cx, plot.y + 1), (cx, plot.bottom - 1), 1)

        # Detailed bottom readout strip (clipped and spacing-safe)
        theme.draw_panel(surface, detail_rect, fill=theme.RAISED, radius=theme.RADIUS_CARD)
        old_clip = surface.get_clip()
        inner_detail = detail_rect.inflate(-16, -6)
        surface.set_clip(inner_detail.clip(old_clip) if old_clip else inner_detail)
        small = fonts["small"]
        line_h = small.get_height()
        max_text_w = max(24, detail_rect.width - 24)
        inspected = visible[hovered_idx] if (visible and hovered_idx is not None) else (visible[-1] if visible else None)
        if inspected is not None:
            tag = "Hovered" if hovered_idx is not None else "Latest"
            line1 = (f"{tag} Gen {inspected.generation}  ·  "
                     f"Fitness Best {inspected.best_fitness:.1f} / Med {inspected.median_fitness:.1f}  ·  "
                     f"Progress Peak {getattr(inspected, 'best_goal_progress', 0.0):.0%} / Med {getattr(inspected, 'median_goal_progress', 0.0):.0%}  ·  "
                     f"Families {getattr(inspected, 'active_families', 0)}  ·  Rays {inspected.mean_ray_count:.1f}  ·  "
                     f"Mut {getattr(inspected, 'effective_mutation', 0.0):.0f}%  ·  Stag {getattr(inspected, 'stagnant_generations', 0)}")
            line2 = (f"Outcomes: Goal {inspected.success_count} · Col {inspected.collision_count} · "
                     f"Fuel {inspected.out_of_fuel_count} · Time {inspected.timeout_count}   |   "
                     f"Fuel avg: Spent {inspected.mean_fuel_consumed:.1f} · Regained {inspected.mean_fuel_recharged:.1f} · "
                     f"Remaining {inspected.mean_fuel_remaining:.1f} · Det {inspected.mean_detector_fuel_consumed:.2f}")
            y_line1 = detail_rect.y + 8
            app._text(surface, app._fitted_text(line1, small, max_text_w), (detail_rect.x + 12, y_line1), small, theme.TEXT)
            y_line2 = y_line1 + line_h + 4
            if y_line2 + line_h <= detail_rect.bottom - 6:
                app._text(surface, app._fitted_text(line2, small, max_text_w), (detail_rect.x + 12, y_line2), small, theme.SECONDARY)
        hint_bottom = "Wheel to zoom · Drag or Left/Right to pan · 1–6 switch graph · 0 reset · Esc close"
        y_hint = detail_rect.bottom - line_h - 6
        if inspected is None or y_hint >= detail_rect.y + 8 + (line_h + 4) * 2:
            app._text(surface, app._fitted_text(hint_bottom, small, max_text_w), (detail_rect.x + 12, y_hint), small, theme.MUTED)
        surface.set_clip(old_clip)

    def _line_series_spec(self, visible):
        if self.graph == "fitness":
            return (
                (("Best", "best_fitness", theme.AMBER), ("Median", "median_fitness", theme.GREEN)),
                False,
            )
        if self.graph == "outcomes":
            return (
                (("Goal reached", "success_count", theme.GREEN),
                 ("Collisions", "collision_count", theme.CORAL),
                 ("Out of fuel", "out_of_fuel_count", theme.AMBER),
                 ("Timeouts", "timeout_count", theme.BLUE)),
                False,
            )
        if self.graph == "progress":
            return (
                (("Peak progress", "best_goal_progress", theme.AMBER),
                 ("Median progress", "median_goal_progress", theme.GREEN)),
                True,
            )
        if self.graph == "fuel":
            fuel_series = [
                ("Avg Spent", "mean_fuel_consumed", theme.AMBER),
                ("Avg Regained", "mean_fuel_recharged", theme.GREEN),
                ("Avg Remaining", "mean_fuel_remaining", theme.BLUE),
                ("Avg Detector", "mean_detector_fuel_consumed", theme.CORAL),
            ]
            if any(getattr(s, "mean_food_fuel_gained", 0.0) > 0.0 for s in visible):
                fuel_series.append(("Avg Food Fuel", "mean_food_fuel_gained", FOOD_COLOR))
            return (tuple(fuel_series), False)
        return None

    def _draw_line_series(self, surface, plot, fonts, visible, series, *, is_percent: bool):
        from . import app

        if is_percent:
            maximum = 1.0
        else:
            maximum = app._chart_maximum(getattr(s, f, 0.0) for s in visible for _, f, _ in series)
        num_font = fonts["number_sm"]
        label_h = num_font.get_height()
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = round(plot.bottom - 1 - (plot.height - 1) * frac)
            pygame.draw.line(surface, theme.EDGE, (plot.x + 1, y), (plot.right - 1, y), 1)
            lbl = f"{frac:.0%}" if is_percent else app._format_axis_value(maximum * frac)
            lw = num_font.size(lbl)[0]
            ly = max(plot.y, min(plot.bottom - label_h, y - label_h // 2))
            app._text(surface, lbl, (plot.x - 8 - lw, ly), num_font, theme.MUTED)
        # Legend inside top-left of plot
        small = fonts["small"]
        swatch_y = plot.y + 8 + small.get_height() // 2
        lx = plot.x + 14
        for label, _, color in series:
            pygame.draw.line(surface, color, (lx, swatch_y), (lx + 14, swatch_y), 3)
            app._text(surface, label, (lx + 20, plot.y + 8), small, theme.SECONDARY)
            lx += small.size(label)[0] + 38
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

    def _draw_dynamics_series(self, surface, plot, fonts, visible):
        """Draw normalized multi-scale evolution dynamics (rays, mutation %, stagnation, active families)."""
        from . import app

        def _fam_count(summary) -> float:
            shares = getattr(summary, "family_shares", None)
            if shares:
                return float(len(shares))
            return float(getattr(summary, "active_families", 0))

        ray_max = max(16.0, max((float(getattr(s, "mean_ray_count", 0.0)) for s in visible), default=16.0))
        mut_max = 100.0
        stag_max = max(10.0, max((float(getattr(s, "stagnant_generations", 0)) for s in visible), default=10.0))
        fam_max = max(4.0, max((_fam_count(s) for s in visible), default=4.0))

        series = (
            (f"Avg Rays (/{ray_max:.0f})", lambda s: float(getattr(s, "mean_ray_count", 0.0)) / ray_max, theme.BLUE),
            ("Eff. Mutation %", lambda s: float(getattr(s, "effective_mutation", 0.0)) / mut_max, theme.AMBER),
            (f"Stagnation (/{stag_max:.0f})", lambda s: float(getattr(s, "stagnant_generations", 0)) / stag_max, theme.CORAL),
            (f"Families (/{fam_max:.0f})", lambda s: _fam_count(s) / fam_max, theme.GREEN),
        )

        num_font = fonts["number_sm"]
        label_h = num_font.get_height()
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = round(plot.bottom - 1 - (plot.height - 1) * frac)
            pygame.draw.line(surface, theme.EDGE, (plot.x + 1, y), (plot.right - 1, y), 1)
            lbl = f"{frac:.0%}"
            lw = num_font.size(lbl)[0]
            ly = max(plot.y, min(plot.bottom - label_h, y - label_h // 2))
            app._text(surface, lbl, (plot.x - 8 - lw, ly), num_font, theme.MUTED)

        small = fonts["small"]
        swatch_y = plot.y + 8 + small.get_height() // 2
        lx = plot.x + 14
        for label, _, color in series:
            lw = small.size(label)[0]
            if lx + 20 + lw > plot.right - 8:
                break
            pygame.draw.line(surface, color, (lx, swatch_y), (lx + 14, swatch_y), 3)
            app._text(surface, label, (lx + 20, plot.y + 8), small, theme.SECONDARY)
            lx += lw + 34

        n = len(visible)
        stride = max(1, n // max(2, plot.width))
        show_dots = n <= 80
        for _, getter, color in series:
            indices = {0, n - 1}
            for start in range(0, n, stride):
                bucket = range(start, min(n, start + stride))
                indices.add(min(bucket, key=lambda i: getter(visible[i])))
                indices.add(max(bucket, key=lambda i: getter(visible[i])))
            pts = []
            for i in sorted(indices):
                val = max(0.0, min(1.0, getter(visible[i])))
                x = plot.x + round((i / max(1, n - 1) if n > 1 else 0.5) * (plot.width - 1))
                y = plot.bottom - 1 - round(val * (plot.height - 1))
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
            app._center_text(surface, "No family history recorded", plot, fonts["small"], theme.MUTED)
            return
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
        surface.set_clip(plot.inflate(-2, -2))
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
        num_font = fonts["number_sm"]
        label_h = num_font.get_height()
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = round(plot.bottom - 1 - frac * (plot.height - 1))
            lbl = f"{frac:.0%}"
            lw = num_font.size(lbl)[0]
            ly = max(plot.y, min(plot.bottom - label_h, y - label_h // 2))
            app._text(surface, lbl, (plot.x - 8 - lw, ly), num_font, theme.MUTED)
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
                    app._draw_tooltip(surface, label, pygame.Rect(mouse[0], mouse[1] - 4, 1, 1), fonts)
                    break
