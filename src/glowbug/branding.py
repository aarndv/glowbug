"""Flat geometric Glowbug brand emblem and desktop/window icon generator.

Visual concept ("Optical Firefly"):
- Minimalist top-down silhouette of a ray-sensing glowbug on a flat slate tile:
  * Three crisp forward optical sensor rays fanning from the head
  * Split geometric matte-slate carapace wings (elytra)
  * Solid flat Glowbug Amber (#F4B942) luminous core
- Zero gradients, zero drop shadows, zero 3D bevels.
- Supersampled rendering ensures crisp edges at every icon size (16px..256px).
"""

from __future__ import annotations

import ctypes
import io
from math import cos, pi, sin
from pathlib import Path
import struct
import sys

import pygame

from .theme import AMBER, BG, EDGE, EDGE_LIGHT, SURFACE, TEXT


def _draw_logo_vector(
    surface: pygame.Surface,
    rect: pygame.Rect,
    *,
    framed: bool = True,
    bg_color: tuple[int, int, int] = SURFACE,
) -> None:
    """Internal high-precision flat vector draw of the Glowbug emblem."""
    size = min(rect.width, rect.height)
    cx, cy = rect.centerx, rect.centery
    s = size / 64.0

    cut_color = bg_color
    if framed:
        tile = pygame.Rect(0, 0, size, size)
        tile.center = (cx, cy)
        radius = max(4, round(size * 0.22))
        pygame.draw.rect(surface, SURFACE, tile, border_radius=radius)
        pygame.draw.rect(surface, EDGE_LIGHT, tile, width=max(1, round(1.5 * s)), border_radius=radius)
        cut_color = SURFACE

    # 1. Three precision forward optical sensor rays
    ray_origin_y = cy - round(5.5 * s)
    ray_origin = (cx, ray_origin_y)
    ray_w = max(1, round(2.2 * s))
    ray_specs = (
        (-126.0, 18.0 * s),
        (-90.0, 19.5 * s),
        (-54.0, 18.0 * s),
    )
    for angle_deg, length in ray_specs:
        rad = angle_deg * pi / 180.0
        end = (
            round(ray_origin[0] + cos(rad) * length),
            round(ray_origin[1] + sin(rad) * length),
        )
        pygame.draw.line(surface, AMBER, ray_origin, end, ray_w)
        # Crisp flat circular sensor tip
        tip_r = max(1, round(1.8 * s))
        pygame.draw.circle(surface, AMBER, end, tip_r)

    # 2. Split geometric carapace wings (swept aerodynamic shields)
    wing_color = TEXT
    left_wing = [
        (round(cx - 2.5 * s), round(cy - 6.5 * s)),
        (round(cx - 14.5 * s), round(cy - 1.0 * s)),
        (round(cx - 17.5 * s), round(cy + 10.5 * s)),
        (round(cx - 9.5 * s), round(cy + 16.5 * s)),
        (round(cx - 3.5 * s), round(cy + 7.0 * s)),
    ]
    right_wing = [
        (round(cx + 2.5 * s), round(cy - 6.5 * s)),
        (round(cx + 14.5 * s), round(cy - 1.0 * s)),
        (round(cx + 17.5 * s), round(cy + 10.5 * s)),
        (round(cx + 9.5 * s), round(cy + 16.5 * s)),
        (round(cx + 3.5 * s), round(cy + 7.0 * s)),
    ]
    pygame.draw.polygon(surface, wing_color, left_wing)
    pygame.draw.polygon(surface, wing_color, right_wing)

    # 3. Seamless negative-space channel + compact head capsule
    head_y = round(cy - 6.5 * s)
    head_r = max(2, round(4.4 * s))
    pygame.draw.circle(surface, cut_color, (cx, head_y), head_r + max(1, round(2.2 * s)))
    pygame.draw.circle(surface, wing_color, (cx, head_y), head_r)

    # 4. Luminous flat Amber abdomen core (elongated hex/diamond nestled between wings)
    cutout = [
        (cx, round(cy - 2.5 * s)),
        (round(cx + 9.5 * s), round(cy + 8.0 * s)),
        (cx, round(cy + 23.0 * s)),
        (round(cx - 9.5 * s), round(cy + 8.0 * s)),
    ]
    core = [
        (cx, round(cy + 0.5 * s)),
        (round(cx + 7.0 * s), round(cy + 8.5 * s)),
        (cx, round(cy + 20.5 * s)),
        (round(cx - 7.0 * s), round(cy + 8.5 * s)),
    ]
    pygame.draw.polygon(surface, cut_color, cutout)
    pygame.draw.polygon(surface, AMBER, core)


_logo_cache: dict[tuple[int, bool, tuple[int, int, int]], pygame.Surface] = {}


def draw_logo_mark(
    surface: pygame.Surface,
    rect: pygame.Rect,
    *,
    framed: bool = True,
    bg_color: tuple[int, int, int] = SURFACE,
) -> None:
    """Blit a crisp supersampled flat Glowbug logo centered inside `rect`."""
    size = max(12, min(rect.width, rect.height))
    key = (size, framed, bg_color)
    cached = _logo_cache.get(key)
    if cached is None:
        if len(_logo_cache) > 16:
            _logo_cache.clear()
        scale = 4 if size <= 64 else 2
        hi_sz = size * scale
        hi = pygame.Surface((hi_sz, hi_sz), pygame.SRCALPHA)
        hi.fill((0, 0, 0, 0))
        _draw_logo_vector(hi, hi.get_rect(), framed=framed, bg_color=bg_color)
        cached = pygame.transform.smoothscale(hi, (size, size))
        _logo_cache[key] = cached
    surface.blit(cached, cached.get_rect(center=rect.center))


def create_app_icon_surface(size: int = 64) -> pygame.Surface:
    """Render a supersampled transparent-background desktop/window icon Surface."""
    scale = 4 if size <= 64 else 2
    hi_sz = size * scale
    hi = pygame.Surface((hi_sz, hi_sz), pygame.SRCALPHA)
    hi.fill((0, 0, 0, 0))
    margin = max(2, round(hi_sz * 0.04))
    _draw_logo_vector(hi, hi.get_rect().inflate(-margin * 2, -margin * 2), framed=True, bg_color=SURFACE)
    return pygame.transform.smoothscale(hi, (size, size))


def apply_window_icon() -> None:
    """Set the Pygame window icon and Windows AppUserModelID for the taskbar."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Glowbug.Laboratory.App")
        except Exception:
            pass
    try:
        icon = create_app_icon_surface(64)
        pygame.display.set_icon(icon)
    except Exception:
        pass


def _surface_to_png_bytes(surface: pygame.Surface) -> bytes:
    buf = io.BytesIO()
    pygame.image.save(surface, buf, "icon.png")
    return buf.getvalue()


def export_desktop_icons(assets_dir: Path) -> tuple[Path, Path]:
    """Generate flat desktop logo assets: `glowbug.png` (256px) and multi-res `glowbug.ico`."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    png_path = assets_dir / "glowbug.png"
    ico_path = assets_dir / "glowbug.ico"

    hi_logo = create_app_icon_surface(256)
    pygame.image.save(hi_logo, str(png_path))

    sizes = (16, 32, 48, 64, 128, 256)
    frames = [(sz, _surface_to_png_bytes(create_app_icon_surface(sz))) for sz in sizes]

    header = struct.pack("<HHH", 0, 1, len(frames))
    directory = bytearray()
    payload = bytearray()
    offset = 6 + 16 * len(frames)

    for sz, png_data in frames:
        dim = 0 if sz >= 256 else sz
        directory += struct.pack(
            "<BBBBHHII",
            dim, dim, 0, 0, 1, 32, len(png_data), offset,
        )
        payload += png_data
        offset += len(png_data)

    ico_path.write_bytes(header + directory + payload)
    return png_path, ico_path
