"""Unified flat vector icon set for Glowbug.

Every icon is drawn on a 16x16 canonical coordinate grid around `center`
with consistent crisp 1.5-2px geometry and zero 3D shading.
"""

from __future__ import annotations

import math

import pygame

from .theme import aa_circle, aa_line, aa_poly

_STAR_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (
        round((6.2 if i % 2 == 0 else 2.6) * math.cos(math.radians(-90 + i * 36))),
        round((6.2 if i % 2 == 0 else 2.6) * math.sin(math.radians(-90 + i * 36))),
    )
    for i in range(10)
)


def _thick_line(
    surface: pygame.Surface,
    color: tuple[int, int, int],
    start: tuple[int, int],
    end: tuple[int, int],
    width: int = 2,
) -> None:
    if width <= 1:
        aa_line(surface, color, start, end)
    else:
        pygame.draw.line(surface, color, start, end, width)


def draw_icon(
    surface: pygame.Surface,
    name: str,
    center: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    cx, cy = int(round(center[0])), int(round(center[1]))

    # --- Navigation & Page Icons ---
    if name == "course":
        # Stylized arena crosshair / radar target
        aa_circle(surface, color, (cx, cy), 6, width=1)
        aa_circle(surface, color, (cx, cy), 2)
        pygame.draw.line(surface, color, (cx - 8, cy), (cx - 4, cy), 1)
        pygame.draw.line(surface, color, (cx + 4, cy), (cx + 8, cy), 1)
        pygame.draw.line(surface, color, (cx, cy - 8), (cx, cy - 4), 1)
        pygame.draw.line(surface, color, (cx, cy + 4), (cx, cy + 8), 1)
    elif name == "training":
        # Ascending fitness curve
        pts = [(cx - 6, cy + 4), (cx - 2, cy + 1), (cx + 1, cy + 2), (cx + 6, cy - 5)]
        pygame.draw.lines(surface, color, False, pts, 2)
        aa_circle(surface, color, (cx + 6, cy - 5), 2)
        pygame.draw.line(surface, color, (cx - 6, cy + 6), (cx + 6, cy + 6), 1)
    elif name == "maps":
        # Folded course map / blueprint
        pts = [
            (cx - 6, cy - 4), (cx - 2, cy - 6), (cx + 2, cy - 4), (cx + 6, cy - 6),
            (cx + 6, cy + 4), (cx + 2, cy + 6), (cx - 2, cy + 4), (cx - 6, cy + 6),
        ]
        pygame.draw.polygon(surface, color, pts, 1)
        pygame.draw.line(surface, color, (cx - 2, cy - 5), (cx - 2, cy + 3), 1)
        pygame.draw.line(surface, color, (cx + 2, cy - 3), (cx + 2, cy + 5), 1)
    elif name == "compare":
        # Side-by-side comparison bars
        pygame.draw.rect(surface, color, pygame.Rect(cx - 6, cy - 1, 4, 7), border_radius=1)
        pygame.draw.rect(surface, color, pygame.Rect(cx + 2, cy - 6, 4, 12), border_radius=1)
        pygame.draw.line(surface, color, (cx - 7, cy + 6), (cx + 7, cy + 6), 1)
    elif name == "runs":
        # Archive stack / log rows
        pygame.draw.rect(surface, color, pygame.Rect(cx - 6, cy - 6, 12, 4), width=1, border_radius=1)
        pygame.draw.rect(surface, color, pygame.Rect(cx - 6, cy - 1, 12, 4), width=1, border_radius=1)
        pygame.draw.rect(surface, color, pygame.Rect(cx - 6, cy + 4, 8, 2), border_radius=1)
    elif name in ("museum", "trophy"):
        # Hall of Fame trophy cup
        pygame.draw.rect(surface, color, pygame.Rect(cx - 4, cy - 6, 8, 7), width=1, border_radius=2)
        pygame.draw.line(surface, color, (cx - 6, cy - 5), (cx - 4, cy - 5), 1)
        pygame.draw.line(surface, color, (cx - 6, cy - 5), (cx - 6, cy - 2), 1)
        pygame.draw.line(surface, color, (cx - 6, cy - 2), (cx - 4, cy - 1), 1)
        pygame.draw.line(surface, color, (cx + 4, cy - 5), (cx + 6, cy - 5), 1)
        pygame.draw.line(surface, color, (cx + 6, cy - 5), (cx + 6, cy - 2), 1)
        pygame.draw.line(surface, color, (cx + 6, cy - 2), (cx + 4, cy - 1), 1)
        pygame.draw.line(surface, color, (cx, cy + 1), (cx, cy + 5), 2)
        pygame.draw.line(surface, color, (cx - 4, cy + 5), (cx + 4, cy + 5), 2)
    elif name in ("cryo", "snowflake"):
        # Six-point cryofreeze crystal
        for angle_deg in (0, 60, 120):
            rad = math.radians(angle_deg)
            dx = round(6 * math.cos(rad))
            dy = round(6 * math.sin(rad))
            pygame.draw.line(surface, color, (cx - dx, cy - dy), (cx + dx, cy + dy), 1)
        aa_circle(surface, color, (cx, cy), 2)
    elif name == "gauntlet":
        # Teleport / arena crossed blades & warp ring
        pygame.draw.line(surface, color, (cx - 5, cy - 5), (cx + 5, cy + 5), 2)
        pygame.draw.line(surface, color, (cx + 5, cy - 5), (cx - 5, cy + 5), 2)
        aa_circle(surface, color, (cx, cy), 6, width=1)
    elif name == "target":
        # Auto-stop / goal trigger bullseye
        aa_circle(surface, color, (cx, cy), 6, width=1)
        aa_circle(surface, color, (cx, cy), 3, width=1)
        aa_circle(surface, color, (cx, cy), 1)

    # --- Playback & Transport ---
    elif name == "play":
        aa_poly(surface, color, [(cx - 4, cy - 5), (cx + 5, cy), (cx - 4, cy + 5)])
    elif name == "pause":
        pygame.draw.rect(surface, color, pygame.Rect(cx - 5, cy - 5, 3, 10), border_radius=1)
        pygame.draw.rect(surface, color, pygame.Rect(cx + 2, cy - 5, 3, 10), border_radius=1)
    elif name == "stop":
        pygame.draw.rect(surface, color, pygame.Rect(cx - 4, cy - 4, 9, 9), border_radius=2)
    elif name == "step_back":
        pygame.draw.rect(surface, color, pygame.Rect(cx - 5, cy - 5, 2, 10), border_radius=1)
        aa_poly(surface, color, [(cx + 5, cy - 5), (cx - 2, cy), (cx + 5, cy + 5)])
    elif name == "step_forward":
        aa_poly(surface, color, [(cx - 5, cy - 5), (cx + 2, cy), (cx - 5, cy + 5)])
        pygame.draw.rect(surface, color, pygame.Rect(cx + 3, cy - 5, 2, 10), border_radius=1)
    elif name == "slower":
        aa_poly(surface, color, [(cx, cy - 4), (cx - 6, cy), (cx, cy + 4)])
        aa_poly(surface, color, [(cx + 6, cy - 4), (cx, cy), (cx + 6, cy + 4)])
    elif name == "faster":
        aa_poly(surface, color, [(cx - 6, cy - 4), (cx, cy), (cx - 6, cy + 4)])
        aa_poly(surface, color, [(cx, cy - 4), (cx + 6, cy), (cx, cy + 4)])
    elif name == "restart":
        arc_rect = pygame.Rect(cx - 5, cy - 5, 11, 11)
        pygame.draw.arc(surface, color, arc_rect, 0.55, 5.45, 2)
        aa_poly(surface, color, [(cx + 2, cy - 7), (cx + 6, cy - 3), (cx + 1, cy - 2)])
    elif name == "replay":
        # Distinct replay arrow-inside-frame (avoids colliding with restart)
        aa_poly(surface, color, [(cx - 2, cy - 3), (cx + 4, cy), (cx - 2, cy + 3)])
        pygame.draw.rect(surface, color, pygame.Rect(cx - 6, cy - 5, 13, 11), width=1, border_radius=2)

    # --- Navigation Chevrons & General Controls ---
    elif name == "chevron_left":
        _thick_line(surface, color, (cx + 2, cy - 4), (cx - 2, cy), 2)
        _thick_line(surface, color, (cx - 2, cy), (cx + 2, cy + 4), 2)
    elif name == "chevron_right":
        _thick_line(surface, color, (cx - 2, cy - 4), (cx + 2, cy), 2)
        _thick_line(surface, color, (cx + 2, cy), (cx - 2, cy + 4), 2)
    elif name == "chevron_down":
        _thick_line(surface, color, (cx - 4, cy - 2), (cx, cy + 2), 2)
        _thick_line(surface, color, (cx, cy + 2), (cx + 4, cy - 2), 2)
    elif name == "earliest":
        pygame.draw.rect(surface, color, pygame.Rect(cx - 5, cy - 5, 2, 10), border_radius=1)
        aa_poly(surface, color, [(cx + 5, cy - 5), (cx - 2, cy), (cx + 5, cy + 5)])
    elif name == "latest":
        aa_poly(surface, color, [(cx - 5, cy - 5), (cx + 2, cy), (cx - 5, cy + 5)])
        pygame.draw.rect(surface, color, pygame.Rect(cx + 3, cy - 5, 2, 10), border_radius=1)
    elif name == "star":
        aa_poly(surface, color, [(cx + dx, cy + dy) for dx, dy in _STAR_OFFSETS])
    elif name == "star_outline":
        pygame.draw.aalines(surface, color, True, [(cx + dx, cy + dy) for dx, dy in _STAR_OFFSETS])
    elif name == "tree":
        # Phylogenetic tree / lineage branching icon
        pygame.draw.line(surface, color, (cx - 5, cy - 4), (cx - 5, cy + 4), 2)
        pygame.draw.line(surface, color, (cx - 5, cy - 4), (cx + 3, cy - 4), 1)
        pygame.draw.line(surface, color, (cx - 5, cy), (cx + 1, cy), 1)
        pygame.draw.line(surface, color, (cx - 5, cy + 4), (cx + 3, cy + 4), 1)
        aa_circle(surface, color, (cx + 4, cy - 4), 2)
        aa_circle(surface, color, (cx + 2, cy), 2)
        aa_circle(surface, color, (cx + 4, cy + 4), 2)
    elif name == "follow":
        pygame.draw.line(surface, color, (cx - 5, cy - 3), (cx + 3, cy - 3), 2)
        aa_poly(surface, color, [(cx + 2, cy - 6), (cx + 6, cy - 3), (cx + 2, cy)])
        pygame.draw.line(surface, color, (cx - 3, cy + 3), (cx + 5, cy + 3), 2)
        aa_poly(surface, color, [(cx - 2, cy), (cx - 6, cy + 3), (cx - 2, cy + 6)])
    elif name == "close":
        _thick_line(surface, color, (cx - 4, cy - 4), (cx + 4, cy + 4), 2)
        _thick_line(surface, color, (cx + 4, cy - 4), (cx - 4, cy + 4), 2)
    elif name == "zoom_in":
        aa_circle(surface, color, (cx - 1, cy - 1), 5, width=1)
        _thick_line(surface, color, (cx + 3, cy + 3), (cx + 6, cy + 6), 2)
        pygame.draw.line(surface, color, (cx - 3, cy - 1), (cx + 1, cy - 1), 1)
        pygame.draw.line(surface, color, (cx - 1, cy - 3), (cx - 1, cy + 1), 1)
    elif name == "zoom_out":
        aa_circle(surface, color, (cx - 1, cy - 1), 5, width=1)
        _thick_line(surface, color, (cx + 3, cy + 3), (cx + 6, cy + 6), 2)
        pygame.draw.line(surface, color, (cx - 3, cy - 1), (cx + 1, cy - 1), 1)
    elif name == "expand":
        # Two diagonal outward corner arrows (top-right and bottom-left)
        pygame.draw.lines(surface, color, False, [(cx + 1, cy - 5), (cx + 5, cy - 5), (cx + 5, cy - 1)], 2)
        _thick_line(surface, color, (cx + 5, cy - 5), (cx + 1, cy - 1), 1)
        pygame.draw.lines(surface, color, False, [(cx - 5, cy + 1), (cx - 5, cy + 5), (cx - 1, cy + 5)], 2)
        _thick_line(surface, color, (cx - 5, cy + 5), (cx - 1, cy + 1), 1)
    elif name == "plus":
        pygame.draw.line(surface, color, (cx - 4, cy), (cx + 4, cy), 2)
        pygame.draw.line(surface, color, (cx, cy - 4), (cx, cy + 4), 2)
    elif name == "minus":
        pygame.draw.line(surface, color, (cx - 4, cy), (cx + 4, cy), 2)
    elif name == "more":
        for dx in (-4, 0, 4):
            aa_circle(surface, color, (cx + dx, cy), 1)

    # --- Utility & Laboratory Controls ---
    elif name == "dice":
        box = pygame.Rect(cx - 6, cy - 6, 13, 13)
        pygame.draw.rect(surface, color, box, width=1, border_radius=3)
        for dx, dy in ((-3, -3), (0, 0), (3, 3)):
            aa_circle(surface, color, (cx + dx, cy + dy), 1)
    elif name == "save":
        box = pygame.Rect(cx - 6, cy - 6, 13, 13)
        pygame.draw.rect(surface, color, box, width=1, border_radius=2)
        pygame.draw.rect(surface, color, pygame.Rect(cx - 3, cy - 6, 7, 5), width=1)
        pygame.draw.rect(surface, color, pygame.Rect(cx - 3, cy + 2, 7, 5), width=1)
    elif name == "load" or name == "import":
        # Tray with downward arrow
        pygame.draw.lines(surface, color, False, [(cx - 6, cy + 2), (cx - 6, cy + 6), (cx + 6, cy + 6), (cx + 6, cy + 2)], 2)
        pygame.draw.line(surface, color, (cx, cy - 6), (cx, cy + 2), 2)
        pygame.draw.lines(surface, color, False, [(cx - 3, cy - 1), (cx, cy + 2), (cx + 3, cy - 1)], 2)
    elif name == "export":
        # Tray with upward arrow
        pygame.draw.lines(surface, color, False, [(cx - 6, cy + 2), (cx - 6, cy + 6), (cx + 6, cy + 6), (cx + 6, cy + 2)], 2)
        pygame.draw.line(surface, color, (cx, cy + 2), (cx, cy - 6), 2)
        pygame.draw.lines(surface, color, False, [(cx - 3, cy - 3), (cx, cy - 6), (cx + 3, cy - 3)], 2)
    elif name == "files":
        # Folder outline
        pts = [(cx - 6, cy - 4), (cx - 2, cy - 4), (cx, cy - 2), (cx + 6, cy - 2), (cx + 6, cy + 5), (cx - 6, cy + 5)]
        pygame.draw.polygon(surface, color, pts, 1)
    elif name == "settings":
        for dy, kx in ((-4, -2), (0, 3), (4, -1)):
            pygame.draw.line(surface, color, (cx - 6, cy + dy), (cx + 6, cy + dy), 1)
            aa_circle(surface, color, (cx + kx, cy + dy), 2)
    elif name in ("eye", "eye_off"):
        pygame.draw.ellipse(surface, color, pygame.Rect(cx - 7, cy - 4, 14, 9), 1)
        aa_circle(surface, color, (cx, cy), 2)
        if name == "eye_off":
            _thick_line(surface, color, (cx - 6, cy + 5), (cx + 6, cy - 5), 2)
    elif name == "grid":
        for dx in (-5, 1):
            for dy in (-5, 1):
                pygame.draw.rect(surface, color, pygame.Rect(cx + dx, cy + dy, 4, 4), border_radius=1)
    elif name == "chart":
        pts = [(cx - 6, cy + 4), (cx - 2, cy - 1), (cx + 2, cy + 1), (cx + 6, cy - 4)]
        pygame.draw.lines(surface, color, False, pts, 2)
        pygame.draw.line(surface, color, (cx - 6, cy + 5), (cx + 6, cy + 5), 1)
    elif name == "population":
        aa_circle(surface, color, (cx - 3, cy - 2), 2)
        aa_circle(surface, color, (cx + 4, cy - 3), 2)
        aa_circle(surface, color, (cx + 1, cy + 4), 2)
    elif name == "god":
        # Lightning / intervention spark
        aa_poly(surface, color, [(cx + 1, cy - 6), (cx - 4, cy + 1), (cx, cy + 1), (cx - 1, cy + 6), (cx + 4, cy - 1), (cx, cy - 1)])
    elif name == "verify" or name == "check":
        pygame.draw.lines(surface, color, False, [(cx - 5, cy), (cx - 1, cy + 4), (cx + 6, cy - 4)], 2)
    elif name == "capture":
        pygame.draw.rect(surface, color, pygame.Rect(cx - 6, cy - 4, 12, 9), width=1, border_radius=2)
        aa_circle(surface, color, (cx, cy), 2)
    elif name == "filter":
        pygame.draw.polygon(surface, color, [(cx - 6, cy - 5), (cx + 6, cy - 5), (cx + 1, cy + 1), (cx + 1, cy + 6), (cx - 1, cy + 5), (cx - 1, cy + 1)], 1)
    elif name == "edit":
        pygame.draw.line(surface, color, (cx - 5, cy + 5), (cx + 4, cy - 4), 2)
        pygame.draw.line(surface, color, (cx - 6, cy + 6), (cx - 3, cy + 6), 1)
    elif name == "trash":
        pygame.draw.line(surface, color, (cx - 5, cy - 4), (cx + 5, cy - 4), 2)
        pygame.draw.line(surface, color, (cx - 2, cy - 6), (cx + 2, cy - 6), 1)
        pygame.draw.rect(surface, color, pygame.Rect(cx - 4, cy - 3, 8, 9), width=1, border_radius=1)
        pygame.draw.line(surface, color, (cx - 1, cy - 1), (cx - 1, cy + 4), 1)
        pygame.draw.line(surface, color, (cx + 1, cy - 1), (cx + 1, cy + 4), 1)
    elif name == "undo":
        arc_rect = pygame.Rect(cx - 5, cy - 3, 10, 9)
        pygame.draw.arc(surface, color, arc_rect, 0.0, 2.8, 2)
        aa_poly(surface, color, [(cx - 6, cy - 1), (cx - 2, cy - 5), (cx - 2, cy + 1)])
    elif name == "redo":
        arc_rect = pygame.Rect(cx - 5, cy - 3, 10, 9)
        pygame.draw.arc(surface, color, arc_rect, 0.35, 3.14, 2)
        aa_poly(surface, color, [(cx + 6, cy - 1), (cx + 2, cy - 5), (cx + 2, cy + 1)])
    elif name == "file_new":
        pts = [(cx - 5, cy - 6), (cx + 2, cy - 6), (cx + 5, cy - 3), (cx + 5, cy + 6), (cx - 5, cy + 6)]
        pygame.draw.polygon(surface, color, pts, 1)
        pygame.draw.line(surface, color, (cx, cy - 1), (cx, cy + 3), 1)
        pygame.draw.line(surface, color, (cx - 2, cy + 1), (cx + 2, cy + 1), 1)
    elif name == "route":
        # Auto-route path between two nodes
        pygame.draw.lines(surface, color, False, [(cx - 5, cy + 4), (cx - 1, cy - 2), (cx + 5, cy - 4)], 2)
        aa_circle(surface, color, (cx - 5, cy + 4), 2)
        aa_circle(surface, color, (cx + 5, cy - 4), 2)

    # --- Map Editor Tool Icons ---
    elif name == "Select":
        pygame.draw.lines(surface, color, True, ((cx - 4, cy - 6), (cx + 5, cy), (cx, cy + 1), (cx - 1, cy + 6)), 2)
    elif name == "Rectangle":
        pygame.draw.rect(surface, color, pygame.Rect(cx - 6, cy - 5, 12, 10), 2, border_radius=1)
    elif name == "Circle":
        aa_circle(surface, color, (cx, cy), 5, width=2)
    elif name == "Triangle":
        pygame.draw.polygon(surface, color, ((cx, cy - 6), (cx + 6, cy + 5), (cx - 6, cy + 5)), 2)
    elif name == "Diamond":
        pygame.draw.polygon(surface, color, ((cx, cy - 6), (cx + 6, cy), (cx, cy + 6), (cx - 6, cy)), 2)
    elif name == "Free draw":
        pygame.draw.lines(surface, color, False, ((cx - 6, cy + 4), (cx - 3, cy - 2), (cx, cy + 2), (cx + 4, cy - 5), (cx + 6, cy - 3)), 2)
    elif name == "Fill":
        pygame.draw.polygon(surface, color, ((cx - 5, cy - 2), (cx + 2, cy - 6), (cx + 6, cy + 1), (cx - 1, cy + 5)), 2)
        pygame.draw.line(surface, color, (cx - 3, cy + 2), (cx + 3, cy - 2), 1)
    elif name == "Start":
        pygame.draw.line(surface, color, (cx - 4, cy - 6), (cx - 4, cy + 6), 2)
        aa_poly(surface, color, [(cx - 3, cy - 6), (cx + 5, cy - 3), (cx - 3, cy)])
    elif name == "Goal":
        aa_circle(surface, color, (cx, cy), 6, width=2)
        aa_circle(surface, color, (cx, cy), 2)
    elif name == "Waypoint":
        pygame.draw.lines(surface, color, False, ((cx - 6, cy + 4), (cx, cy - 3), (cx + 6, cy + 3)), 1)
        for px, py in ((cx - 6, cy + 4), (cx, cy - 3), (cx + 6, cy + 3)):
            aa_circle(surface, color, (px, py), 2)
    elif name == "Save":
        draw_icon(surface, "save", center, color)
    elif name == "Load":
        draw_icon(surface, "load", center, color)
