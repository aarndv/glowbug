"""Compact family composition bar for a viewed generation."""

from __future__ import annotations

from collections.abc import Mapping
from math import floor

import pygame

from . import theme
from .families import family_color

_FONT_CACHE: dict[float, pygame.font.Font] = {}


def _cached_font(size: float):
    cached = _FONT_CACHE.get(size)
    if cached is None:
        from .app import _font

        cached = _font(size)
        _FONT_CACHE[size] = cached
    return cached


def _segment_widths(counts: list[int], width: int) -> list[int]:
    """Apportion pixels proportionally while keeping each family visible."""
    if not counts or width <= 0:
        return []
    total = sum(counts)
    if len(counts) > width:
        counts = counts[:width]
    exact = [width * count / total for count in counts]
    widths = [max(1, floor(value)) for value in exact]
    while sum(widths) > width:
        index = max((i for i, value in enumerate(widths) if value > 1),
                    key=lambda i: widths[i] - exact[i], default=None)
        if index is None:
            break
        widths[index] -= 1
    leftover = width - sum(widths)
    order = sorted(range(len(counts)), key=lambda index: exact[index] - floor(exact[index]), reverse=True)
    for index in order[:leftover]:
        widths[index] += 1
    return widths


def draw_family_bar(
    surface: pygame.Surface,
    rect: pygame.Rect,
    counts: Mapping[str, int],
    *,
    scroll: int = 0,
    mouse: tuple[int, int] = (-1, -1),
    fonts: Mapping[str, pygame.font.Font] | None = None,
) -> tuple[int, int]:
    """Draw a paged composition bar and hover details; return visible range."""
    radius = theme.RADIUS_CONTROL
    entries = [(name, count) for name, count in sorted(counts.items()) if count > 0]
    total = sum(count for _, count in entries)
    pygame.draw.rect(surface, theme.BG, rect, border_radius=radius)
    if not entries or not total:
        pygame.draw.rect(surface, theme.EDGE, rect, width=1, border_radius=radius)
        return (0, 0)
    page_size = max(1, rect.width)
    max_scroll = max(0, len(entries) - page_size)
    scroll = max(0, min(max_scroll, scroll))
    visible = entries[scroll:scroll + page_size]
    widths = _segment_widths([count for _, count in visible], rect.width)
    nonzero_indices = [i for i, width in enumerate(widths) if width > 0]
    first_idx = nonzero_indices[0] if nonzero_indices else -1
    last_idx = nonzero_indices[-1] if nonzero_indices else -1

    font = (fonts.get("number_sm") if fonts else None) or _cached_font(10.5)
    left = rect.x
    hovered = None
    for idx, ((name, count), width) in enumerate(zip(visible, widths)):
        if width <= 0:
            continue
        segment = pygame.Rect(left, rect.y, width, rect.height)
        r_left = radius if idx == first_idx else 0
        r_right = radius if idx == last_idx else 0
        pygame.draw.rect(
            surface,
            family_color(name),
            segment,
            border_top_left_radius=r_left,
            border_bottom_left_radius=r_left,
            border_top_right_radius=r_right,
            border_bottom_right_radius=r_right,
        )
        label = f"{count} | {count / total:.0%}"
        if width >= font.size(label)[0] + 8:
            surface.blit(
                font.render(label, True, theme.BG),
                (left + 4, rect.y + max(0, (rect.height - font.get_height()) // 2)),
            )
        if segment.collidepoint(mouse):
            hovered = (segment, name, count)
        left += width
    pygame.draw.rect(surface, theme.EDGE, rect, width=1, border_radius=radius)

    if hovered is not None:
        _, name, count = hovered
        tooltip_font = (fonts.get("small") if fonts else None) or _cached_font(12)
        label = f"{name} · {count} specimens · {count / total:.1%}"
        image = tooltip_font.render(label, True, theme.TEXT)
        tooltip = pygame.Rect(0, 0, image.get_width() + 16, image.get_height() + 10)
        tooltip.midbottom = (mouse[0], rect.y - 6)
        tooltip.clamp_ip(surface.get_rect().inflate(-8, -8))
        theme.draw_panel(
            surface,
            tooltip,
            fill=theme.RAISED,
            radius=theme.RADIUS_CONTROL,
            border=theme.EDGE_LIGHT,
        )
        surface.blit(image, (tooltip.x + 8, tooltip.y + 5))
    return (scroll, min(len(entries), scroll + len(visible)))
