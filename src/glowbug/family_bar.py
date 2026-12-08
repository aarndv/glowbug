"""Compact family composition bar for a viewed generation."""

from __future__ import annotations

from collections.abc import Mapping
from math import floor

import pygame

from .families import family_color
BG = (20, 20, 21)
EDGE = (58, 58, 61)
TEXT = (237, 237, 237)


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
) -> tuple[int, int]:
    """Draw a paged composition bar and hover details; return visible range."""
    entries = [(name, count) for name, count in sorted(counts.items()) if count > 0]
    total = sum(count for _, count in entries)
    pygame.draw.rect(surface, BG, rect, border_radius=5)
    if not entries or not total:
        return (0, 0)
    page_size = max(1, rect.width)
    max_scroll = max(0, len(entries) - page_size)
    scroll = max(0, min(max_scroll, scroll))
    visible = entries[scroll:scroll + page_size]
    widths = _segment_widths([count for _, count in visible], rect.width)
    left = rect.x
    font = pygame.font.SysFont("segoeui", 10)
    hovered = None
    for (name, count), width in zip(visible, widths):
        segment = pygame.Rect(left, rect.y, width, rect.height)
        pygame.draw.rect(surface, family_color(name), segment)
        label = f"{count} | {count / total:.0%}"
        if width >= font.size(label)[0] + 8:
            surface.blit(font.render(label, True, BG), (left + 4, rect.y + max(0, (rect.height - font.get_height()) // 2)))
        if segment.collidepoint(mouse):
            hovered = (segment, name, count)
        left += width
    pygame.draw.rect(surface, EDGE, rect, width=1, border_radius=5)
    if hovered is not None:
        segment, name, count = hovered
        tooltip_font = pygame.font.SysFont("segoeui", 12)
        label = f"{name} | {count} specimens | {count / total:.1%}"
        image = tooltip_font.render(label, True, TEXT)
        tooltip = pygame.Rect(mouse[0] + 12, rect.y - image.get_height() - 18, image.get_width() + 16, image.get_height() + 12)
        tooltip.clamp_ip(surface.get_rect())
        pygame.draw.rect(surface, (37, 37, 40), tooltip, border_radius=5)
        pygame.draw.rect(surface, EDGE, tooltip, 1, border_radius=5)
        surface.blit(image, (tooltip.x + 8, tooltip.y + 6))
    return (scroll, min(len(entries), scroll + len(visible)))
