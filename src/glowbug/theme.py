"""Flat "Optical Bench" design system tokens and UI primitives for Glowbug.

Design philosophy:
- Strictly flat surfaces: zero bevels, zero drop shadows, zero hue gradients.
- Depth comes solely from calm neutral tone steps (BG -> SURFACE -> RAISED -> HOVER)
  and crisp 1px hairlines (EDGE / EDGE_LIGHT).
- 4px spacing grid and nested border radii (panel 12, card 8, control 6, badge 4).
- Icons act directly as flat ghost buttons where their meaning is self-evident.
"""

from __future__ import annotations

import pygame
import pygame.gfxdraw

# ---------------------------------------------------------------------------
# Color Tokens — Matte Graphite-Slate Laboratory Ramp
# ---------------------------------------------------------------------------
BG = (13, 15, 19)
SURFACE = (20, 23, 29)
RAISED = (28, 32, 40)
HOVER = (37, 42, 52)
ACTIVE = (44, 50, 62)

EDGE = (42, 48, 59)
EDGE_LIGHT = (66, 75, 90)
# Kept as an alias for compatibility, never used for 3D bevel highlights.
HIGHLIGHT = EDGE_LIGHT

# Three text ink roles + disabled quiet ink
TEXT = (240, 243, 247)
SECONDARY = (168, 177, 191)
MUTED = (115, 125, 140)
QUIET = (86, 95, 110)

# Single brand accent (Glowbug amber) + restrained semantics
AMBER = (244, 185, 66)
AMBER_HOVER = (252, 202, 98)
AMBER_DARK = (48, 39, 22)
AMBER_DARK_HOVER = (62, 50, 28)

GREEN = (74, 194, 138)
GREEN_DARK = (24, 48, 38)

CORAL = (228, 92, 92)
CORAL_DARK = (56, 28, 32)
CORAL_DARK_HOVER = (74, 34, 39)

BLUE = (110, 166, 224)
BLUE_DARK = (26, 39, 54)

# Simulation Arena Tokens
COURSE = (18, 21, 27)
OBSTACLE = (72, 80, 94)
RAY_MISS = (112, 122, 138)

# ---------------------------------------------------------------------------
# Geometry Constants (4px Grid)
# ---------------------------------------------------------------------------
HEADER_HEIGHT = 60
RADIUS_PANEL = 12
RADIUS_CARD = 8
RADIUS_CONTROL = 6
RADIUS_BADGE = 4

CONTROL_HEIGHT = 32
ICON_BTN_SIZE = 32


# ---------------------------------------------------------------------------
# Antialiased Primitives
# ---------------------------------------------------------------------------
def aa_circle(
    surface: pygame.Surface,
    color: tuple[int, int, int],
    center: tuple[int, int],
    radius: int,
    *,
    width: int = 0,
) -> None:
    x, y = int(round(center[0])), int(round(center[1]))
    r = max(1, int(round(radius)))
    if width == 0:
        pygame.gfxdraw.filled_circle(surface, x, y, r, color)
        pygame.gfxdraw.aacircle(surface, x, y, r, color)
    elif width == 1:
        pygame.gfxdraw.aacircle(surface, x, y, r, color)
    else:
        pygame.draw.circle(surface, color, (x, y), r, width)


def aa_line(
    surface: pygame.Surface,
    color: tuple[int, int, int],
    start: tuple[int, int],
    end: tuple[int, int],
) -> None:
    pygame.draw.aaline(surface, color, start, end)


def aa_poly(
    surface: pygame.Surface,
    color: tuple[int, int, int],
    points: list[tuple[int, int]] | tuple[tuple[int, int], ...],
) -> None:
    pygame.gfxdraw.filled_polygon(surface, points, color)
    pygame.gfxdraw.aapolygon(surface, points, color)


def blend(
    a: tuple[int, int, int],
    b: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def sensitivity_ray_color(
    sensitivity: float,
    *,
    hit: bool = False,
) -> tuple[int, int, int]:
    """Map normalized ray weight sensitivity [0, 1] to a distinct heatmap color.

    Cool slate-blue (low weight) -> cyan-teal -> warm amber -> hot coral-red (dominant).
    """
    s = max(0.0, min(1.0, float(sensitivity)))
    c_low = (78, 120, 210)
    c_mid1 = (48, 206, 214)
    c_mid2 = (248, 194, 62)
    c_high = (255, 88, 96)
    if s < 0.35:
        base = blend(c_low, c_mid1, s / 0.35)
    elif s < 0.70:
        base = blend(c_mid1, c_mid2, (s - 0.35) / 0.35)
    else:
        base = blend(c_mid2, c_high, (s - 0.70) / 0.30)
    return blend(COURSE, base, 0.96 if hit else 0.64)


# ---------------------------------------------------------------------------
# Flat Structural & Interactive Primitives
# ---------------------------------------------------------------------------
def draw_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fill: tuple[int, int, int] = SURFACE,
    radius: int = RADIUS_PANEL,
    *,
    border: tuple[int, int, int] | None = EDGE,
) -> None:
    """Flat panel with optional 1px hairline border. No bevels or shadows."""
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    if border is not None:
        pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)


def draw_focus_ring(
    surface: pygame.Surface,
    rect: pygame.Rect,
    radius: int = RADIUS_CONTROL,
) -> None:
    """Crisp flat keyboard focus ring."""
    pygame.draw.rect(
        surface,
        AMBER,
        rect.inflate(4, 4),
        width=1,
        border_radius=radius + 2,
    )


def draw_icon_button(
    surface: pygame.Surface,
    rect: pygame.Rect,
    icon: str,
    *,
    hover: bool = False,
    active: bool = False,
    enabled: bool = True,
    danger: bool = False,
    primary: bool = False,
    focus: bool = False,
    radius: int = RADIUS_CONTROL,
    draw_icon_fn=None,
) -> None:
    """Flat ghost icon button: the icon itself is the button at rest.

    At rest, no box or border clutters the chrome; on hover, a clean flat
    surface tint appears; when active/primary/danger, semantic flat fill is used.
    """
    if draw_icon_fn is None:
        from .icons import draw_icon as draw_icon_fn

    fill: tuple[int, int, int] | None = None
    border: tuple[int, int, int] | None = None

    if not enabled:
        ink = QUIET
    elif primary:
        fill = AMBER_HOVER if hover else AMBER
        ink = BG
    elif danger:
        fill = CORAL_DARK_HOVER if hover else (CORAL_DARK if active else None)
        if hover:
            border = CORAL
        ink = CORAL
    elif active:
        fill = AMBER_DARK_HOVER if hover else AMBER_DARK
        border = AMBER if hover else None
        ink = AMBER
    else:
        fill = HOVER if hover else None
        ink = TEXT if hover else SECONDARY

    if fill is not None:
        pygame.draw.rect(surface, fill, rect, border_radius=radius)
    if border is not None:
        pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)
    if focus and enabled:
        draw_focus_ring(surface, rect, radius=radius)

    draw_icon_fn(surface, icon, rect.center, ink)


def draw_button(
    surface: pygame.Surface,
    rect: pygame.Rect,
    label: str,
    font,
    *,
    icon: str | None = None,
    primary: bool = False,
    danger: bool = False,
    active: bool = False,
    ghost: bool = False,
    hover: bool = False,
    enabled: bool = True,
    focus: bool = False,
    radius: int = RADIUS_CONTROL,
    draw_icon_fn=None,
) -> None:
    """Unified flat button supporting text, icon+text, or icon-only variants."""
    if icon and not label:
        draw_icon_button(
            surface,
            rect,
            icon,
            hover=hover,
            active=active,
            enabled=enabled,
            danger=danger,
            primary=primary,
            focus=focus,
            radius=radius,
            draw_icon_fn=draw_icon_fn,
        )
        return

    if draw_icon_fn is None:
        from .icons import draw_icon as draw_icon_fn

    fill: tuple[int, int, int] | None
    border: tuple[int, int, int] | None

    if not enabled:
        fill = None if ghost else SURFACE
        border = None if ghost else EDGE
        ink = QUIET
    elif primary:
        fill = AMBER_HOVER if hover else AMBER
        border = None
        ink = BG
    elif danger:
        fill = CORAL_DARK_HOVER if hover else CORAL_DARK
        border = CORAL if hover else blend(CORAL, CORAL_DARK, 0.45)
        ink = CORAL
    elif active:
        fill = AMBER_DARK_HOVER if hover else AMBER_DARK
        border = AMBER
        ink = AMBER
    elif ghost:
        fill = HOVER if hover else None
        border = None
        ink = TEXT if hover else SECONDARY
    else:
        fill = HOVER if hover else RAISED
        border = EDGE_LIGHT if hover else EDGE
        ink = TEXT

    if fill is not None:
        pygame.draw.rect(surface, fill, rect, border_radius=radius)
    if border is not None:
        pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)
    if focus and enabled:
        draw_focus_ring(surface, rect, radius=radius)

    img = font.render(label, True, ink)
    if icon:
        icon_w = 14
        gap = 7
        total_w = icon_w + gap + img.get_width()
        start_x = rect.centerx - total_w // 2
        draw_icon_fn(surface, icon, (start_x + icon_w // 2, rect.centery), ink)
        surface.blit(img, (start_x + icon_w + gap, rect.centery - img.get_height() // 2))
    else:
        surface.blit(img, img.get_rect(center=rect.center))


def draw_segmented_track(
    surface: pygame.Surface,
    rect: pygame.Rect,
    radius: int = RADIUS_CARD,
) -> None:
    """Flat recessed track behind a segmented control."""
    pygame.draw.rect(surface, BG, rect, border_radius=radius)
    pygame.draw.rect(surface, EDGE, rect, width=1, border_radius=radius)


def draw_segmented_item(
    surface: pygame.Surface,
    rect: pygame.Rect,
    label: str,
    font,
    *,
    icon: str | None = None,
    active: bool = False,
    hover: bool = False,
    focus: bool = False,
    radius: int = RADIUS_CONTROL,
    draw_icon_fn=None,
) -> None:
    """Single flat option inside a segmented control."""
    if draw_icon_fn is None:
        from .icons import draw_icon as draw_icon_fn

    if active:
        pygame.draw.rect(surface, RAISED, rect, border_radius=radius)
        pygame.draw.rect(surface, EDGE_LIGHT, rect, width=1, border_radius=radius)
        ink = TEXT
        icon_ink = AMBER
    elif hover:
        pygame.draw.rect(surface, SURFACE, rect, border_radius=radius)
        ink = TEXT
        icon_ink = SECONDARY
    else:
        ink = MUTED
        icon_ink = MUTED

    if focus:
        draw_focus_ring(surface, rect, radius=radius)

    if label:
        img = font.render(label, True, ink)
        if icon:
            icon_w = 14
            gap = 6
            total_w = icon_w + gap + img.get_width()
            start_x = rect.centerx - total_w // 2
            draw_icon_fn(surface, icon, (start_x + icon_w // 2, rect.centery), icon_ink)
            surface.blit(img, (start_x + icon_w + gap, rect.centery - img.get_height() // 2))
        else:
            surface.blit(img, img.get_rect(center=rect.center))
    elif icon:
        draw_icon_fn(surface, icon, rect.center, icon_ink)


def draw_input(
    surface: pygame.Surface,
    rect: pygame.Rect,
    value: str,
    font,
    *,
    editing: bool = False,
    hover: bool = False,
    focus: bool = False,
    enabled: bool = True,
    placeholder: str = "",
    error: bool = False,
    radius: int = RADIUS_CONTROL,
    padding_x: int = 10,
) -> None:
    """Unified flat text/number input field."""
    if not enabled:
        fill = SURFACE
        border = EDGE
    else:
        fill = BG if editing else (SURFACE if hover else BG)
        if error:
            border = CORAL
        elif editing or focus:
            border = AMBER
        elif hover:
            border = EDGE_LIGHT
        else:
            border = EDGE

    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)

    display = value if (value or (editing and enabled)) else placeholder
    ink = QUIET if not enabled else (TEXT if (value or editing) else QUIET)
    shown = f"{display}|" if (editing and enabled) else display
    img = font.render(shown, True, ink)
    clip = rect.inflate(-padding_x * 2, -4)
    old_clip = surface.get_clip()
    surface.set_clip(clip.clip(old_clip) if old_clip else clip)
    text_x = clip.x if img.get_width() <= clip.width else clip.right - img.get_width()
    surface.blit(img, (text_x, rect.centery - img.get_height() // 2))
    surface.set_clip(old_clip)


def draw_scrollbar(
    surface: pygame.Surface,
    track_rect: pygame.Rect,
    scroll: int,
    visible: int,
    total: int,
) -> None:
    """Minimal flat 4px scrollbar with subtle thumb."""
    if total <= visible or visible <= 0 or track_rect.height <= 8:
        return
    max_scroll = max(1, total - visible)
    thumb_h = max(24, round(track_rect.height * (visible / total)))
    travel = max(0, track_rect.height - thumb_h)
    thumb_y = track_rect.y + round((max(0, min(scroll, max_scroll)) / max_scroll) * travel)
    thumb = pygame.Rect(track_rect.x, thumb_y, track_rect.width, thumb_h)
    pygame.draw.rect(surface, EDGE_LIGHT, thumb, border_radius=max(1, track_rect.width // 2))


def draw_badge(
    surface: pygame.Surface,
    rect: pygame.Rect,
    label: str,
    font,
    *,
    fill: tuple[int, int, int] = RAISED,
    ink: tuple[int, int, int] = SECONDARY,
    border: tuple[int, int, int] | None = None,
    radius: int = RADIUS_BADGE,
) -> None:
    """Compact flat metadata pill/tag."""
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    if border is not None:
        pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)
    img = font.render(label, True, ink)
    surface.blit(img, img.get_rect(center=rect.center))
