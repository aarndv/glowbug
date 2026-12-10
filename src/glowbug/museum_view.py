"""Specimen Museum: Hall of Fame, Cryo Vault, and Cryo Gauntlet Arena UI.

Follows Glowbug's flat Optical Bench design system and provides:
- Hall of Fame: global spotlights + per-map course records.
- Cryo Vault: searchable/group-filterable specimen archive, import/export,
  multi-select staging as the starting lineup for future training runs, and
  one-click dispatch into the Gauntlet Arena.
- Gauntlet Arena: single random/chosen map or teleporting multi-map series
  pitting cryofrozen specimens against other chosen or random contenders, with
  live teleport playback and full post-run analytics + CSV/JSON export.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Callable

import pygame

from .analytics_export import timestamped_export_path
from .cryo_vault import CryoSpecimen, CryoVault
from .families import family_color
from .gauntlet import (
    GauntletConfig,
    GauntletResult,
    export_gauntlet_csv,
    export_gauntlet_json,
    pick_random_maps,
    run_gauntlet,
)
from .geometry import Circle, Polygon, Rect
from .goal_drawing import draw_goal_platform
from .icons import draw_icon
from .maps import MapDefinition, builtin_maps
from .theme import (
    ACTIVE,
    AMBER,
    BG,
    BLUE,
    CORAL,
    COURSE,
    EDGE,
    EDGE_LIGHT,
    GREEN,
    HEADER_HEIGHT,
    HOVER,
    MUTED,
    OBSTACLE,
    QUIET,
    RADIUS_BADGE,
    RADIUS_CARD,
    RADIUS_CONTROL,
    RADIUS_PANEL,
    RAISED,
    SECONDARY,
    SURFACE,
    TEXT,
    aa_circle,
    aa_line,
    blend,
    draw_badge,
    draw_button,
    draw_input,
    draw_panel,
    draw_scrollbar,
    draw_segmented_item,
    draw_segmented_track,
)

SUBTABS: tuple[tuple[str, str, str], ...] = (
    ("hall", "Hall of Fame", "trophy"),
    ("vault", "Cryo Vault", "cryo"),
    ("gauntlet", "Gauntlet Arena", "gauntlet"),
)

BRAIN_CHOICES: tuple[str, ...] = ("mlp", "linear", "recurrent")
GAUNTLET_SPEEDS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def _fit_text(font: pygame.font.Font, text: str, max_w: int) -> str:
    if max_w <= 12 or font.size(text)[0] <= max_w:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if font.size(text[:mid] + "...")[0] <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + "..." if lo > 0 else ""


def _draw_text(surface: pygame.Surface, font: pygame.font.Font, text: str, color: tuple[int, int, int], pos: tuple[int, int], max_w: int | None = None) -> pygame.Rect:
    shown = _fit_text(font, text, max_w) if max_w is not None else text
    img = font.render(shown, True, color)
    rect = img.get_rect(topleft=pos)
    surface.blit(img, rect)
    return rect


def _draw_pill(surface: pygame.Surface, pos: tuple[int, int], label: str, font, accent: tuple[int, int, int]) -> pygame.Rect:
    w = font.size(label)[0] + 12
    rect = pygame.Rect(pos[0], pos[1], max(32, w), 20)
    draw_badge(surface, rect, label, font, fill=blend(accent, BG, 0.78), ink=accent, border=blend(accent, BG, 0.45))
    return rect


def _draw_ray_glyph(surface: pygame.Surface, center: tuple[int, int], radius: int, ray_angles: tuple[float, ...], color: tuple[int, int, int]) -> None:
    cx, cy = center
    aa_circle(surface, EDGE, (cx, cy), radius, width=1)
    ray_col = blend(color, TEXT, 0.25)
    for angle in ray_angles:
        ex = cx + round(math.cos(angle) * (radius - 2))
        ey = cy + round(math.sin(angle) * (radius - 2))
        aa_line(surface, ray_col, (cx, cy), (ex, ey))
    aa_circle(surface, color, (cx, cy), 3)


def _ask_open_cryo_file() -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        chosen = filedialog.askopenfilename(
            title="Import Cryo Pack or Specimen",
            filetypes=[
                ("Glowbug Cryo / Specimen", "*.glowcryo.json *.glowspec.json *.json"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        return Path(chosen) if chosen else None
    except Exception:
        return None


def _ask_save_file(title: str, default_name: str, ext: str, label: str) -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        chosen = filedialog.asksaveasfilename(
            title=title,
            initialfile=default_name,
            defaultextension=ext,
            filetypes=[(label, f"*{ext}"), ("All files", "*.*")],
        )
        root.destroy()
        return Path(chosen) if chosen else None
    except Exception:
        return timestamped_export_path(Path(default_name).stem, ext)


class MuseumView:
    """Top-level Specimen Museum page (Hall of Fame, Cryo Vault, Gauntlet Arena)."""

    def __init__(
        self,
        vault: CryoVault,
        *,
        on_stage_lineup: Callable[[tuple[CryoSpecimen, ...], str], None],
        on_toast: Callable[[str, str], None],
        get_active_map: Callable[[], MapDefinition],
    ) -> None:
        self.vault = vault
        self._on_stage_lineup = on_stage_lineup
        self._on_toast = on_toast
        self._get_active_map = get_active_map

        self.subtab: str = "hall"  # "hall" | "vault" | "gauntlet"
        # Vault state
        self.selected_ids: set[str] = set()
        self.search_text: str = ""
        self.editing_search: bool = False
        self.group_filter: str = ""  # "" = All
        self.vault_scroll: int = 0
        self.hall_scroll: int = 0
        self.fill_mode: str = "exact_plus_random"  # "exact_plus_random" | "clones_mutated"

        # Gauntlet setup state
        self.gauntlet_phase: str = "setup"  # "setup" | "live" | "analytics"
        self.gauntlet_selected_ids: list[str] = []
        self.gauntlet_mode: str = "series"  # "single" | "series"
        self.gauntlet_random_challengers: int = 4
        self.gauntlet_random_brain: str = "mlp"
        self.gauntlet_series_length: int = 4
        self.gauntlet_seed: int = random.randint(1000, 999_999)
        self.gauntlet_maps: list[MapDefinition] = list(pick_random_maps(4, self.gauntlet_seed))
        self.gauntlet_single_map_idx: int = 0
        self.gauntlet_map_scroll: int = 0

        # Gauntlet live / analytics state
        self.gauntlet_result: GauntletResult | None = None
        self.gauntlet_tick: float = 0.0
        self.gauntlet_playing: bool = True
        self.gauntlet_speed_idx: int = 2  # 2.0x
        self.gauntlet_follow_leader: bool = True
        self.gauntlet_view_stage: int = 0
        self.gauntlet_analytics_scroll: int = 0
        self._frozen_random_ids: set[str] = set()

        # Cached interactive rects populated during draw()
        self._rects: dict[str, pygame.Rect] = {}
        self._item_rects: list[tuple[str, str, pygame.Rect]] = []  # (kind, key, rect)

    # --- Public helpers ---

    def update(self, dt: float) -> None:
        if self.subtab == "gauntlet" and self.gauntlet_phase == "live" and self.gauntlet_result is not None:
            if self.gauntlet_playing:
                speed = GAUNTLET_SPEEDS[self.gauntlet_speed_idx]
                self.gauntlet_tick = min(
                    float(self.gauntlet_result.max_global_tick),
                    self.gauntlet_tick + dt * 60.0 * speed,
                )
                if self.gauntlet_follow_leader:
                    self.gauntlet_view_stage = self.gauntlet_result.leader_stage_at_tick(int(self.gauntlet_tick))
                if self.gauntlet_tick >= self.gauntlet_result.max_global_tick:
                    self.gauntlet_playing = False

    def _filtered_vault_entries(self) -> list[CryoSpecimen]:
        q = self.search_text.strip().lower()
        entries = list(self.vault.entries)
        if self.group_filter:
            entries = [e for e in entries if e.group_name == self.group_filter]
        if q:
            entries = [
                e
                for e in entries
                if q in e.label.lower()
                or q in e.family_name.lower()
                or q in e.source_map.lower()
                or q in e.group_name.lower()
                or any(q in t.lower() for t in e.tags)
            ]
        return entries

    def _selected_cryo_entries(self) -> tuple[CryoSpecimen, ...]:
        return tuple(e for e in self.vault.entries if e.cryo_id in self.selected_ids)

    def _all_available_maps(self) -> list[MapDefinition]:
        maps = list(builtin_maps())
        active = self._get_active_map()
        if active and all(m.name != active.name for m in maps):
            maps.insert(0, active)
        return maps

    def _launch_gauntlet(self, *, reshuffle_maps: bool = False) -> None:
        all_maps = self._all_available_maps()
        if reshuffle_maps:
            self.gauntlet_seed = random.randint(1000, 999_999)
            if self.gauntlet_mode == "single":
                self.gauntlet_single_map_idx = random.randrange(len(all_maps))
            else:
                self.gauntlet_maps = list(
                    pick_random_maps(self.gauntlet_series_length, self.gauntlet_seed, extra_maps=all_maps)
                )

        if self.gauntlet_mode == "single":
            idx = max(0, min(len(all_maps) - 1, self.gauntlet_single_map_idx))
            chosen_maps = (all_maps[idx],)
        else:
            if not self.gauntlet_maps:
                self.gauntlet_maps = list(
                    pick_random_maps(self.gauntlet_series_length, self.gauntlet_seed, extra_maps=all_maps)
                )
            chosen_maps = tuple(self.gauntlet_maps)

        selected_entries = [e for e in self.vault.entries if e.cryo_id in set(self.gauntlet_selected_ids)]
        if not selected_entries and self.gauntlet_random_challengers <= 0:
            self._on_toast("Select at least 1 Cryo specimen or add Random challengers.", "warning")
            return

        cfg = GauntletConfig(
            maps=chosen_maps,
            seed=self.gauntlet_seed,
            random_challengers=self.gauntlet_random_challengers,
            random_brain_type=self.gauntlet_random_brain,
        )
        try:
            result = run_gauntlet(selected_entries, cfg)
        except Exception as exc:
            self._on_toast(f"Gauntlet error: {exc}", "warning")
            return

        self.gauntlet_result = result
        self.gauntlet_tick = 0.0
        self.gauntlet_playing = True
        self.gauntlet_view_stage = 0
        self.gauntlet_analytics_scroll = 0
        self._frozen_random_ids.clear()
        self.gauntlet_phase = "live"

        # Record wins/runs in Cryo Vault
        cryo_participants = [r.contender.cryo_id for r in result.contender_runs if r.contender.cryo_id]
        winner_cryo_id = result.winner.contender.cryo_id if (result.winner and result.winner.stages_cleared > 0) else None
        if cryo_participants:
            self.vault.record_gauntlet_outcome(cryo_participants, winner_cryo_id)
        self._on_toast(
            f"Gauntlet launched: {len(result.contender_runs)} contenders across {len(chosen_maps)} map(s) ({result.elapsed_seconds*1000:.0f} ms).",
            "success",
        )

    # --- Event handling ---

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.TEXTINPUT and self.subtab == "vault" and self.editing_search:
            if len(self.search_text) < 48:
                self.search_text += event.text
                self.vault_scroll = 0
            return True

        if event.type == pygame.KEYDOWN:
            if self.subtab == "vault" and self.editing_search:
                if event.key == pygame.K_BACKSPACE:
                    self.search_text = self.search_text[:-1]
                    self.vault_scroll = 0
                    return True
                if event.key in (pygame.K_RETURN, pygame.K_ESCAPE):
                    self.editing_search = False
                    return True
                return True
            if self.subtab == "gauntlet" and self.gauntlet_phase == "live":
                if event.key == pygame.K_SPACE:
                    self.gauntlet_playing = not self.gauntlet_playing
                    return True
                if event.key == pygame.K_r:
                    self.gauntlet_tick = 0.0
                    self.gauntlet_playing = True
                    return True
                if event.key == pygame.K_LEFTBRACKET:
                    self.gauntlet_speed_idx = max(0, self.gauntlet_speed_idx - 1)
                    return True
                if event.key == pygame.K_RIGHTBRACKET:
                    self.gauntlet_speed_idx = min(len(GAUNTLET_SPEEDS) - 1, self.gauntlet_speed_idx + 1)
                    return True

        if event.type == pygame.MOUSEWHEEL:
            delta = -event.y * 42
            if self.subtab == "hall":
                self.hall_scroll = max(0, self.hall_scroll + delta)
                return True
            if self.subtab == "vault":
                self.vault_scroll = max(0, self.vault_scroll + delta)
                return True
            if self.subtab == "gauntlet":
                if self.gauntlet_phase == "setup":
                    self.gauntlet_map_scroll = max(0, self.gauntlet_map_scroll + delta)
                elif self.gauntlet_phase == "analytics":
                    self.gauntlet_analytics_scroll = max(0, self.gauntlet_analytics_scroll + delta)
                return True

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            # Subtab switcher
            for key, _, _ in SUBTABS:
                rect = self._rects.get(f"subtab:{key}")
                if rect and rect.collidepoint(pos):
                    self.subtab = key
                    self.editing_search = False
                    return True

            if self.subtab == "hall":
                return self._handle_hall_click(pos)
            if self.subtab == "vault":
                return self._handle_vault_click(pos)
            if self.subtab == "gauntlet":
                return self._handle_gauntlet_click(pos)

        return False

    def _handle_hall_click(self, pos: tuple[int, int]) -> bool:
        for kind, key, rect in self._item_rects:
            if not rect.collidepoint(pos):
                continue
            entry = self.vault.get(key)
            if entry is None:
                continue
            if kind == "hall_stage":
                self._on_stage_lineup((entry,), self.fill_mode)
                return True
            if kind == "hall_gauntlet":
                self.gauntlet_selected_ids = [entry.cryo_id]
                self.gauntlet_phase = "setup"
                self.subtab = "gauntlet"
                self._on_toast(f"Loaded {entry.label} into Gauntlet Arena.", "info")
                return True
        return False

    def _handle_vault_click(self, pos: tuple[int, int]) -> bool:
        search_rect = self._rects.get("vault_search")
        if search_rect and search_rect.collidepoint(pos):
            self.editing_search = True
            return True
        self.editing_search = False

        if self._rects.get("vault_select_all") and self._rects["vault_select_all"].collidepoint(pos):
            for e in self._filtered_vault_entries():
                self.selected_ids.add(e.cryo_id)
            return True
        if self._rects.get("vault_clear_sel") and self._rects["vault_clear_sel"].collidepoint(pos):
            self.selected_ids.clear()
            return True
        if self._rects.get("vault_fill_mode") and self._rects["vault_fill_mode"].collidepoint(pos):
            self.fill_mode = "clones_mutated" if self.fill_mode == "exact_plus_random" else "exact_plus_random"
            return True
        if self._rects.get("vault_stage") and self._rects["vault_stage"].collidepoint(pos):
            chosen = self._selected_cryo_entries()
            if not chosen:
                self._on_toast("Select one or more cryofrozen specimens first.", "warning")
            else:
                self._on_stage_lineup(chosen, self.fill_mode)
            return True
        if self._rects.get("vault_gauntlet") and self._rects["vault_gauntlet"].collidepoint(pos):
            chosen = self._selected_cryo_entries()
            if not chosen:
                self._on_toast("Select one or more cryofrozen specimens first.", "warning")
            else:
                self.gauntlet_selected_ids = [e.cryo_id for e in chosen]
                self.gauntlet_phase = "setup"
                self.subtab = "gauntlet"
                self._on_toast(f"Sent {len(chosen)} specimen(s) to Gauntlet Arena.", "info")
            return True
        if self._rects.get("vault_import") and self._rects["vault_import"].collidepoint(pos):
            path = _ask_open_cryo_file()
            if path is not None:
                try:
                    imported = self.vault.import_file(path)
                    for item in imported:
                        self.selected_ids.add(item.cryo_id)
                    self._on_toast(f"Imported {len(imported)} specimen(s) into Cryo Vault.", "success")
                except Exception as exc:
                    self._on_toast(f"Import failed: {exc}", "warning")
            return True
        if self._rects.get("vault_export") and self._rects["vault_export"].collidepoint(pos):
            chosen = self._selected_cryo_entries()
            if not chosen:
                self._on_toast("Select specimens to export first.", "warning")
                return True
            default_ext = ".glowspec.json" if len(chosen) == 1 else ".glowcryo.json"
            default_name = f"{chosen[0].family_name.lower().replace(' ', '_')}{default_ext}"
            dest = _ask_save_file("Export Cryo Specimens", default_name, default_ext, "Glowbug Cryo")
            if dest is not None:
                try:
                    count = self.vault.export_pack([e.cryo_id for e in chosen], dest)
                    self._on_toast(f"Exported {count} specimen(s) to {dest.name}.", "success")
                except Exception as exc:
                    self._on_toast(f"Export failed: {exc}", "warning")
            return True
        if self._rects.get("vault_delete") and self._rects["vault_delete"].collidepoint(pos):
            if self.selected_ids:
                removed = self.vault.remove(self.selected_ids)
                self.selected_ids.clear()
                self._on_toast(f"Removed {removed} specimen(s) from Cryo Vault.", "info")
            return True

        for kind, key, rect in self._item_rects:
            if not rect.collidepoint(pos):
                continue
            if kind == "vault_group":
                self.group_filter = key
                self.vault_scroll = 0
                return True
            if kind == "vault_card":
                if key in self.selected_ids:
                    self.selected_ids.remove(key)
                else:
                    self.selected_ids.add(key)
                return True
        return False

    def _handle_gauntlet_click(self, pos: tuple[int, int]) -> bool:
        if self.gauntlet_phase == "setup":
            if self._rects.get("g_mode_single") and self._rects["g_mode_single"].collidepoint(pos):
                self.gauntlet_mode = "single"
                return True
            if self._rects.get("g_mode_series") and self._rects["g_mode_series"].collidepoint(pos):
                self.gauntlet_mode = "series"
                return True
            if self._rects.get("g_use_vault") and self._rects["g_use_vault"].collidepoint(pos):
                self.gauntlet_selected_ids = [e.cryo_id for e in self._selected_cryo_entries()]
                return True
            if self._rects.get("g_pick_top4") and self._rects["g_pick_top4"].collidepoint(pos):
                ordered = sorted(self.vault.entries, key=lambda e: (1 if e.outcome in ("goal", "goal reached") else 0, e.fitness), reverse=True)
                self.gauntlet_selected_ids = [e.cryo_id for e in ordered[:4]]
                return True
            if self._rects.get("g_pick_finishers") and self._rects["g_pick_finishers"].collidepoint(pos):
                self.gauntlet_selected_ids = [e.cryo_id for e in self.vault.entries if e.outcome in ("goal", "goal reached")][:12]
                return True
            if self._rects.get("g_clear_contenders") and self._rects["g_clear_contenders"].collidepoint(pos):
                self.gauntlet_selected_ids.clear()
                return True
            if self._rects.get("g_rand_minus") and self._rects["g_rand_minus"].collidepoint(pos):
                self.gauntlet_random_challengers = max(0, self.gauntlet_random_challengers - 1)
                return True
            if self._rects.get("g_rand_plus") and self._rects["g_rand_plus"].collidepoint(pos):
                self.gauntlet_random_challengers = min(16, self.gauntlet_random_challengers + 1)
                return True
            if self._rects.get("g_brain_cycle") and self._rects["g_brain_cycle"].collidepoint(pos):
                idx = BRAIN_CHOICES.index(self.gauntlet_random_brain)
                self.gauntlet_random_brain = BRAIN_CHOICES[(idx + 1) % len(BRAIN_CHOICES)]
                return True
            if self._rects.get("g_len_minus") and self._rects["g_len_minus"].collidepoint(pos):
                self.gauntlet_series_length = max(2, self.gauntlet_series_length - 1)
                self.gauntlet_maps = list(pick_random_maps(self.gauntlet_series_length, self.gauntlet_seed, extra_maps=self._all_available_maps()))
                return True
            if self._rects.get("g_len_plus") and self._rects["g_len_plus"].collidepoint(pos):
                self.gauntlet_series_length = min(8, self.gauntlet_series_length + 1)
                self.gauntlet_maps = list(pick_random_maps(self.gauntlet_series_length, self.gauntlet_seed, extra_maps=self._all_available_maps()))
                return True
            if self._rects.get("g_shuffle_maps") and self._rects["g_shuffle_maps"].collidepoint(pos):
                self.gauntlet_seed = random.randint(1000, 999_999)
                all_maps = self._all_available_maps()
                if self.gauntlet_mode == "single":
                    self.gauntlet_single_map_idx = random.randrange(len(all_maps))
                else:
                    self.gauntlet_maps = list(pick_random_maps(self.gauntlet_series_length, self.gauntlet_seed, extra_maps=all_maps))
                return True
            if self._rects.get("g_launch") and self._rects["g_launch"].collidepoint(pos):
                self._launch_gauntlet(reshuffle_maps=False)
                return True

            for kind, key, rect in self._item_rects:
                if not rect.collidepoint(pos):
                    continue
                if kind == "g_cryo_toggle":
                    if key in self.gauntlet_selected_ids:
                        self.gauntlet_selected_ids.remove(key)
                    else:
                        self.gauntlet_selected_ids.append(key)
                    return True
                if kind == "g_map_pick":
                    idx = int(key)
                    all_maps = self._all_available_maps()
                    if 0 <= idx < len(all_maps):
                        if self.gauntlet_mode == "single":
                            self.gauntlet_single_map_idx = idx
                        else:
                            chosen = all_maps[idx]
                            if chosen in self.gauntlet_maps:
                                if len(self.gauntlet_maps) > 1:
                                    self.gauntlet_maps.remove(chosen)
                            elif len(self.gauntlet_maps) < 8:
                                self.gauntlet_maps.append(chosen)
                            self.gauntlet_series_length = max(2, len(self.gauntlet_maps))
                    return True
            return False

        if self.gauntlet_phase == "live":
            if self._rects.get("g_live_play") and self._rects["g_live_play"].collidepoint(pos):
                if self.gauntlet_result and self.gauntlet_tick >= self.gauntlet_result.max_global_tick:
                    self.gauntlet_tick = 0.0
                self.gauntlet_playing = not self.gauntlet_playing
                return True
            if self._rects.get("g_live_restart") and self._rects["g_live_restart"].collidepoint(pos):
                self.gauntlet_tick = 0.0
                self.gauntlet_playing = True
                return True
            if self._rects.get("g_live_speed") and self._rects["g_live_speed"].collidepoint(pos):
                self.gauntlet_speed_idx = (self.gauntlet_speed_idx + 1) % len(GAUNTLET_SPEEDS)
                return True
            if self._rects.get("g_live_follow") and self._rects["g_live_follow"].collidepoint(pos):
                self.gauntlet_follow_leader = not self.gauntlet_follow_leader
                return True
            if self._rects.get("g_live_analytics") and self._rects["g_live_analytics"].collidepoint(pos):
                self.gauntlet_playing = False
                self.gauntlet_phase = "analytics"
                return True
            if self._rects.get("g_live_setup") and self._rects["g_live_setup"].collidepoint(pos):
                self.gauntlet_playing = False
                self.gauntlet_phase = "setup"
                return True
            scrub = self._rects.get("g_live_scrubber")
            if scrub and scrub.collidepoint(pos) and self.gauntlet_result:
                frac = max(0.0, min(1.0, (pos[0] - scrub.x) / max(1, scrub.w)))
                self.gauntlet_tick = frac * self.gauntlet_result.max_global_tick
                if self.gauntlet_follow_leader:
                    self.gauntlet_view_stage = self.gauntlet_result.leader_stage_at_tick(int(self.gauntlet_tick))
                return True
            for kind, key, rect in self._item_rects:
                if kind == "g_stage_tab" and rect.collidepoint(pos):
                    self.gauntlet_view_stage = int(key)
                    self.gauntlet_follow_leader = False
                    return True
            return False

        if self.gauntlet_phase == "analytics":
            if self._rects.get("g_an_setup") and self._rects["g_an_setup"].collidepoint(pos):
                self.gauntlet_phase = "setup"
                return True
            if self._rects.get("g_an_replay") and self._rects["g_an_replay"].collidepoint(pos):
                self.gauntlet_tick = 0.0
                self.gauntlet_playing = True
                self.gauntlet_phase = "live"
                return True
            if self._rects.get("g_an_rematch") and self._rects["g_an_rematch"].collidepoint(pos):
                self._launch_gauntlet(reshuffle_maps=False)
                return True
            if self._rects.get("g_an_new_series") and self._rects["g_an_new_series"].collidepoint(pos):
                self._launch_gauntlet(reshuffle_maps=True)
                return True
            if self._rects.get("g_an_csv") and self._rects["g_an_csv"].collidepoint(pos) and self.gauntlet_result:
                dest = _ask_save_file("Export Gauntlet Analytics CSV", "gauntlet-analytics.csv", ".csv", "CSV Files")
                if dest is not None:
                    try:
                        saved = export_gauntlet_csv(dest, self.gauntlet_result)
                        self._on_toast(f"Exported Gauntlet CSV to {saved.name}.", "success")
                    except Exception as exc:
                        self._on_toast(f"CSV export failed: {exc}", "warning")
                return True
            if self._rects.get("g_an_json") and self._rects["g_an_json"].collidepoint(pos) and self.gauntlet_result:
                dest = _ask_save_file("Export Gauntlet Analytics JSON", "gauntlet-analytics.json", ".json", "JSON Files")
                if dest is not None:
                    try:
                        saved = export_gauntlet_json(dest, self.gauntlet_result)
                        self._on_toast(f"Exported Gauntlet JSON to {saved.name}.", "success")
                    except Exception as exc:
                        self._on_toast(f"JSON export failed: {exc}", "warning")
                return True
            for kind, key, rect in self._item_rects:
                if kind == "g_freeze_random" and rect.collidepoint(pos) and self.gauntlet_result:
                    for run in self.gauntlet_result.contender_runs:
                        if run.contender.contender_id == key and key not in self._frozen_random_ids:
                            best_stage = max(run.stages, key=lambda s: (1 if s.result.outcome.value in ("goal", "goal reached") else 0, s.result.fitness))
                            self.vault.freeze_result(
                                best_stage.result,
                                label=run.contender.family_name,
                                tags=("gauntlet", "random-challenger"),
                                trophies=("Gauntlet Victor",) if run is self.gauntlet_result.winner else (),
                            )
                            self._frozen_random_ids.add(key)
                            self._on_toast(f"Cryofrozen {run.contender.family_name} into Cryo Vault!", "success")
                            break
                    return True
        return False

    # --- Drawing ---

    def draw(self, surface: pygame.Surface, fonts: dict[str, pygame.font.Font], mouse: tuple[int, int]) -> None:
        self._rects.clear()
        self._item_rects.clear()
        w, h = surface.get_size()
        margin = 20
        top = HEADER_HEIGHT + 14

        # Top subtab bar
        bar_rect = pygame.Rect(margin, top, w - 2 * margin, 44)
        draw_panel(surface, bar_rect, fill=SURFACE, border=EDGE, radius=RADIUS_PANEL)

        seg_w = 430
        seg_rect = pygame.Rect(bar_rect.x + 8, bar_rect.y + 6, seg_w, 32)
        draw_segmented_track(surface, seg_rect)
        tab_w = seg_rect.w // len(SUBTABS)
        for idx, (key, label, icon_name) in enumerate(SUBTABS):
            tr = pygame.Rect(seg_rect.x + idx * tab_w + 2, seg_rect.y + 2, tab_w - 4, seg_rect.h - 4)
            self._rects[f"subtab:{key}"] = tr
            active = self.subtab == key
            draw_segmented_item(surface, tr, label, fonts["body"], active=active, hover=tr.collidepoint(mouse), icon=icon_name)

        # Right-side summary counts
        hof = self.vault.hall_of_fame()
        summary_text = f"Cryo Vault: {hof.total_frozen} frozen  ·  {hof.total_finishers} finishers  ·  {len(self.vault.groups())} squads"
        st_surf = fonts["small"].render(summary_text, True, SECONDARY)
        surface.blit(st_surf, (bar_rect.right - st_surf.get_width() - 16, bar_rect.centery - st_surf.get_height() // 2))

        body_rect = pygame.Rect(margin, bar_rect.bottom + 12, w - 2 * margin, h - bar_rect.bottom - 26)
        if self.subtab == "hall":
            self._draw_hall_of_fame(surface, fonts, body_rect, mouse)
        elif self.subtab == "vault":
            self._draw_cryo_vault(surface, fonts, body_rect, mouse)
        else:
            self._draw_gauntlet(surface, fonts, body_rect, mouse)

    def _draw_hall_of_fame(self, surface: pygame.Surface, fonts: dict[str, pygame.font.Font], area: pygame.Rect, mouse: tuple[int, int]) -> None:
        hof = self.vault.hall_of_fame()
        if hof.total_frozen == 0:
            draw_panel(surface, area, fill=SURFACE, border=EDGE, radius=RADIUS_PANEL)
            cx, cy = area.center
            draw_icon(surface, "cryo", (cx, cy - 36), BLUE)
            t1 = fonts["section"].render("The Specimen Museum is empty", True, TEXT)
            t2 = fonts["body"].render("Cryofreeze standout specimens from Population Map, Specimen Inspector, or Family View.", True, SECONDARY)
            t3 = fonts["small"].render("Or import .glowspec.json / .glowcryo.json files in the Cryo Vault tab.", True, MUTED)
            surface.blit(t1, t1.get_rect(center=(cx, cy - 4)))
            surface.blit(t2, t2.get_rect(center=(cx, cy + 24)))
            surface.blit(t3, t3.get_rect(center=(cx, cy + 48)))
            return

        # Top 4 spotlight trophy cards
        cards_h = 152
        gap = 12
        card_w = (area.w - 3 * gap) // 4
        spotlights: list[tuple[str, str, tuple[int, int, int], CryoSpecimen | None, str]] = [
            ("Peak Fitness", "Highest fitness score", AMBER, hof.peak_fitness, f"{hof.peak_fitness.fitness:.1f} pts" if hof.peak_fitness else "—"),
            ("Fastest Finisher", "Shortest goal time", GREEN, hof.fastest_finisher, f"{hof.fastest_finisher.steps/60:.2f}s ({hof.fastest_finisher.steps}t)" if hof.fastest_finisher else "No finisher yet"),
            ("Minimalist Finisher", "Fewest rays to goal", BLUE, hof.minimalist_finisher, f"{hof.minimalist_finisher.ray_count} rays · {hof.minimalist_finisher.steps/60:.2f}s" if hof.minimalist_finisher else "No finisher yet"),
            ("Gauntlet Champion", "Most arena victories", CORAL, hof.gauntlet_champion, f"{hof.gauntlet_champion.gauntlet_wins}W / {hof.gauntlet_champion.gauntlet_runs}R" if hof.gauntlet_champion else "No gauntlets yet"),
        ]
        for idx, (title, subtitle, accent, entry, headline) in enumerate(spotlights):
            cr = pygame.Rect(area.x + idx * (card_w + gap), area.y, card_w, cards_h)
            draw_panel(surface, cr, fill=SURFACE, border=EDGE, radius=RADIUS_CARD)
            pygame.draw.rect(surface, accent, pygame.Rect(cr.x, cr.y, cr.w, 3), border_top_left_radius=RADIUS_CARD, border_top_right_radius=RADIUS_CARD)
            draw_icon(surface, "trophy", (cr.x + 20, cr.y + 22), accent)
            _draw_text(surface, fonts["body"], title, TEXT, (cr.x + 36, cr.y + 13), cr.w - 48)
            _draw_text(surface, fonts["micro"], subtitle, MUTED, (cr.x + 36, cr.y + 30), cr.w - 48)
            if entry is None:
                _draw_text(surface, fonts["small"], headline, MUTED, (cr.x + 14, cr.y + 72), cr.w - 28)
            else:
                fcol = family_color(entry.family_name)
                _draw_ray_glyph(surface, (cr.right - 34, cr.y + 74), 22, entry.genome.ray_angles, fcol)
                _draw_text(surface, fonts["section"], headline, accent, (cr.x + 14, cr.y + 52), cr.w - 78)
                _draw_text(surface, fonts["small"], entry.label, TEXT, (cr.x + 14, cr.y + 78), cr.w - 78)
                _draw_text(surface, fonts["micro"], f"{entry.family_name} · {entry.source_map}", SECONDARY, (cr.x + 14, cr.y + 96), cr.w - 78)
                btn_y = cr.bottom - 34
                b1 = pygame.Rect(cr.x + 12, btn_y, (cr.w - 30) // 2, 24)
                b2 = pygame.Rect(b1.right + 6, btn_y, (cr.w - 30) // 2, 24)
                draw_button(surface, b1, "Stage", fonts["micro"], hover=b1.collidepoint(mouse))
                draw_button(surface, b2, "Gauntlet", fonts["micro"], hover=b2.collidepoint(mouse))
                self._item_rects.append(("hall_stage", entry.cryo_id, b1))
                self._item_rects.append(("hall_gauntlet", entry.cryo_id, b2))

        # Per-map records panel
        table_rect = pygame.Rect(area.x, area.y + cards_h + 14, area.w, area.h - cards_h - 14)
        draw_panel(surface, table_rect, fill=SURFACE, border=EDGE, radius=RADIUS_PANEL)
        _draw_text(surface, fonts["section"], "Per-Map Course Records", TEXT, (table_rect.x + 16, table_rect.y + 12))
        _draw_text(surface, fonts["micro"], f"{len(hof.per_map_best)} maps with cryofrozen champions", MUTED, (table_rect.x + 220, table_rect.y + 16))

        header_y = table_rect.y + 42
        cols = [
            ("Map", 16, 200),
            ("Champion", 220, 220),
            ("Family", 448, 170),
            ("Outcome", 626, 90),
            ("Fitness", 724, 90),
            ("Time", 820, 80),
            ("Rays", 906, 60),
        ]
        for label, dx, _ in cols:
            _draw_text(surface, fonts["micro"], label, MUTED, (table_rect.x + dx, header_y))
        pygame.draw.line(surface, EDGE, (table_rect.x + 12, header_y + 20), (table_rect.right - 12, header_y + 20), 1)

        list_rect = pygame.Rect(table_rect.x + 8, header_y + 24, table_rect.w - 22, table_rect.bottom - header_y - 32)
        row_h = 40
        total_h = len(hof.per_map_best) * row_h
        max_scroll = max(0, total_h - list_rect.h)
        self.hall_scroll = max(0, min(self.hall_scroll, max_scroll))

        prev_clip = surface.get_clip()
        surface.set_clip(list_rect)
        for idx, (map_name, entry) in enumerate(hof.per_map_best):
            ry = list_rect.y + idx * row_h - self.hall_scroll
            if ry + row_h < list_rect.y or ry > list_rect.bottom:
                continue
            rr = pygame.Rect(list_rect.x + 4, ry + 2, list_rect.w - 8, row_h - 4)
            pygame.draw.rect(surface, RAISED if idx % 2 == 0 else SURFACE, rr, border_radius=RADIUS_CONTROL)
            fcol = family_color(entry.family_name)
            _draw_text(surface, fonts["small"], map_name, TEXT, (table_rect.x + 16, ry + 11), 194)
            _draw_text(surface, fonts["small"], entry.label, TEXT, (table_rect.x + 220, ry + 11), 216)
            aa_circle(surface, fcol, (table_rect.x + 454, ry + 19), 4)
            _draw_text(surface, fonts["small"], entry.family_name, SECONDARY, (table_rect.x + 464, ry + 11), 152)
            out_col = GREEN if entry.outcome in ("goal", "goal reached") else (CORAL if entry.outcome == "collision" else AMBER)
            _draw_pill(surface, (table_rect.x + 626, ry + 9), "GOAL" if entry.outcome in ("goal", "goal reached") else entry.outcome.upper(), fonts["micro"], out_col)
            _draw_text(surface, fonts["number_sm"], f"{entry.fitness:.1f}", TEXT, (table_rect.x + 724, ry + 11), 86)
            _draw_text(surface, fonts["number_sm"], f"{entry.steps/60:.2f}s", SECONDARY, (table_rect.x + 820, ry + 11), 76)
            _draw_text(surface, fonts["number_sm"], f"{entry.ray_count}", SECONDARY, (table_rect.x + 906, ry + 11), 50)
            b_stage = pygame.Rect(rr.right - 148, ry + 7, 68, 24)
            b_gaunt = pygame.Rect(rr.right - 74, ry + 7, 68, 24)
            draw_button(surface, b_stage, "Stage", fonts["micro"], hover=b_stage.collidepoint(mouse))
            draw_button(surface, b_gaunt, "Gauntlet", fonts["micro"], hover=b_gaunt.collidepoint(mouse))
            self._item_rects.append(("hall_stage", entry.cryo_id, b_stage))
            self._item_rects.append(("hall_gauntlet", entry.cryo_id, b_gaunt))
        surface.set_clip(prev_clip)
        if max_scroll > 0:
            sb = pygame.Rect(table_rect.right - 10, list_rect.y, 4, list_rect.h)
            draw_scrollbar(surface, sb, self.hall_scroll, list_rect.h, total_h)

    def _draw_cryo_vault(self, surface: pygame.Surface, fonts: dict[str, pygame.font.Font], area: pygame.Rect, mouse: tuple[int, int]) -> None:
        # Top toolbar
        toolbar = pygame.Rect(area.x, area.y, area.w, 84)
        draw_panel(surface, toolbar, fill=SURFACE, border=EDGE, radius=RADIUS_PANEL)

        # Row 1: search + action buttons
        search_r = pygame.Rect(toolbar.x + 12, toolbar.y + 10, 260, 30)
        self._rects["vault_search"] = search_r
        draw_input(
            surface,
            search_r,
            self.search_text,
            fonts["small"],
            editing=self.editing_search,
            placeholder="Search specimen, family, map...",
        )

        x = search_r.right + 10
        sel_count = len(self.selected_ids)
        b_all = pygame.Rect(x, toolbar.y + 10, 74, 30)
        b_clr = pygame.Rect(b_all.right + 6, toolbar.y + 10, 58, 30)
        b_imp = pygame.Rect(b_clr.right + 10, toolbar.y + 10, 78, 30)
        b_exp = pygame.Rect(b_imp.right + 6, toolbar.y + 10, 78, 30)
        b_del = pygame.Rect(b_exp.right + 6, toolbar.y + 10, 68, 30)
        self._rects["vault_select_all"] = b_all
        self._rects["vault_clear_sel"] = b_clr
        self._rects["vault_import"] = b_imp
        self._rects["vault_export"] = b_exp
        self._rects["vault_delete"] = b_del
        draw_button(surface, b_all, "Select all", fonts["micro"], hover=b_all.collidepoint(mouse))
        draw_button(surface, b_clr, "Clear", fonts["micro"], hover=b_clr.collidepoint(mouse), enabled=sel_count > 0)
        draw_button(surface, b_imp, "Import", fonts["micro"], icon="load", hover=b_imp.collidepoint(mouse))
        draw_button(surface, b_exp, "Export", fonts["micro"], icon="export", hover=b_exp.collidepoint(mouse), enabled=sel_count > 0)
        draw_button(surface, b_del, "Delete", fonts["micro"], danger=True, hover=b_del.collidepoint(mouse), enabled=sel_count > 0)

        # Right side primary dispatch actions
        b_gaunt = pygame.Rect(toolbar.right - 154, toolbar.y + 10, 142, 30)
        b_stage = pygame.Rect(b_gaunt.x - 166, toolbar.y + 10, 158, 30)
        b_fill = pygame.Rect(b_stage.x - 122, toolbar.y + 10, 114, 30)
        self._rects["vault_gauntlet"] = b_gaunt
        self._rects["vault_stage"] = b_stage
        self._rects["vault_fill_mode"] = b_fill
        fill_lbl = "Fill: +Random" if self.fill_mode == "exact_plus_random" else "Fill: +Mutated"
        draw_button(surface, b_fill, fill_lbl, fonts["micro"], hover=b_fill.collidepoint(mouse))
        draw_button(surface, b_stage, f"Stage for Run ({sel_count})", fonts["micro"], primary=True, hover=b_stage.collidepoint(mouse), enabled=sel_count > 0)
        draw_button(surface, b_gaunt, f"Gauntlet ({sel_count})", fonts["micro"], icon="gauntlet", hover=b_gaunt.collidepoint(mouse), enabled=sel_count > 0)

        # Row 2: Cryo Group filter pills
        gx = toolbar.x + 12
        gy = toolbar.y + 49
        _draw_text(surface, fonts["micro"], "Squads:", MUTED, (gx, gy + 5))
        gx += 54
        groups = ("", *self.vault.groups())
        for grp in groups:
            lbl = "All" if not grp else grp
            pw = min(140, fonts["micro"].size(lbl)[0] + 20)
            if gx + pw > toolbar.right - 12:
                break
            pr = pygame.Rect(gx, gy, pw, 24)
            draw_button(surface, pr, _fit_text(fonts["micro"], lbl, pw - 10), fonts["micro"], active=(self.group_filter == grp), hover=pr.collidepoint(mouse))
            self._item_rects.append(("vault_group", grp, pr))
            gx += pw + 6

        # Gallery Grid
        grid_panel = pygame.Rect(area.x, toolbar.bottom + 10, area.w, area.h - toolbar.h - 10)
        draw_panel(surface, grid_panel, fill=SURFACE, border=EDGE, radius=RADIUS_PANEL)

        entries = self._filtered_vault_entries()
        if not entries:
            msg = "No cryofrozen specimens match your filter." if self.vault.entries else "Cryo Vault is empty — cryofreeze specimens from any run or Import a file."
            t = fonts["body"].render(msg, True, MUTED)
            surface.blit(t, t.get_rect(center=grid_panel.center))
            return

        cols = 3 if grid_panel.w >= 960 else 2
        pad = 12
        card_w = (grid_panel.w - 22 - (cols + 1) * pad) // cols
        card_h = 116
        rows = (len(entries) + cols - 1) // cols
        total_h = rows * (card_h + pad) + pad
        view_rect = pygame.Rect(grid_panel.x + 4, grid_panel.y + 4, grid_panel.w - 18, grid_panel.h - 8)
        max_scroll = max(0, total_h - view_rect.h)
        self.vault_scroll = max(0, min(self.vault_scroll, max_scroll))

        prev_clip = surface.get_clip()
        surface.set_clip(view_rect)
        for idx, entry in enumerate(entries):
            r = idx // cols
            c = idx % cols
            cx = view_rect.x + pad + c * (card_w + pad)
            cy = view_rect.y + pad + r * (card_h + pad) - self.vault_scroll
            if cy + card_h < view_rect.y or cy > view_rect.bottom:
                continue
            card = pygame.Rect(cx, cy, card_w, card_h)
            selected = entry.cryo_id in self.selected_ids
            hovered = card.collidepoint(mouse)
            fill = ACTIVE if selected else (HOVER if hovered else RAISED)
            border = AMBER if selected else (EDGE_LIGHT if hovered else EDGE)
            draw_panel(surface, card, fill=fill, border=border, radius=RADIUS_CARD)
            self._item_rects.append(("vault_card", entry.cryo_id, card))

            fcol = family_color(entry.family_name)
            # Selection checkbox
            cb = pygame.Rect(card.x + 10, card.y + 10, 14, 14)
            pygame.draw.rect(surface, AMBER if selected else SURFACE, cb, border_radius=3)
            pygame.draw.rect(surface, AMBER if selected else EDGE_LIGHT, cb, width=1, border_radius=3)
            if selected:
                pygame.draw.lines(surface, BG, False, [(cb.x + 3, cb.y + 7), (cb.x + 6, cb.y + 10), (cb.x + 11, cb.y + 4)], 2)

            _draw_text(surface, fonts["body"], entry.label, TEXT, (cb.right + 8, card.y + 8), card.w - 94)
            aa_circle(surface, fcol, (card.x + 15, card.y + 36), 4)
            _draw_text(surface, fonts["micro"], f"{entry.family_name} · Gen {entry.source_generation}", SECONDARY, (card.x + 25, card.y + 29), card.w - 92)
            _draw_text(surface, fonts["micro"], f"Map: {entry.source_map}", MUTED, (card.x + 10, card.y + 48), card.w - 84)

            # Ray morphology glyph on right
            _draw_ray_glyph(surface, (card.right - 34, card.y + 42), 22, entry.genome.ray_angles, fcol)

            # Bottom metrics & badges
            out_col = GREEN if entry.outcome in ("goal", "goal reached") else (CORAL if entry.outcome == "collision" else AMBER)
            bx = card.x + 10
            by = card.bottom - 30
            br = _draw_pill(surface, (bx, by), "GOAL" if entry.outcome in ("goal", "goal reached") else entry.outcome.upper(), fonts["micro"], out_col)
            bx = br.right + 6
            _draw_text(surface, fonts["number_sm"], f"Fit {entry.fitness:.0f}", TEXT, (bx, by + 2))
            _draw_text(surface, fonts["micro"], f"{entry.ray_count}r · {entry.brain_type}", SECONDARY, (bx + 68, by + 3))
            if entry.group_name:
                _draw_pill(surface, (card.right - 88, by), _fit_text(fonts["micro"], entry.group_name, 74), fonts["micro"], BLUE)
            elif entry.gauntlet_runs > 0:
                _draw_text(surface, fonts["micro"], f"Arena {entry.gauntlet_wins}W/{entry.gauntlet_runs}R", AMBER, (card.right - 82, by + 3))

        surface.set_clip(prev_clip)
        if max_scroll > 0:
            sb = pygame.Rect(grid_panel.right - 10, view_rect.y, 4, view_rect.h)
            draw_scrollbar(surface, sb, self.vault_scroll, view_rect.h, total_h)

    def _draw_gauntlet(self, surface: pygame.Surface, fonts: dict[str, pygame.font.Font], area: pygame.Rect, mouse: tuple[int, int]) -> None:
        if self.gauntlet_phase == "setup":
            self._draw_gauntlet_setup(surface, fonts, area, mouse)
        elif self.gauntlet_phase == "live":
            self._draw_gauntlet_live(surface, fonts, area, mouse)
        else:
            self._draw_gauntlet_analytics(surface, fonts, area, mouse)

    def _draw_gauntlet_setup(self, surface: pygame.Surface, fonts: dict[str, pygame.font.Font], area: pygame.Rect, mouse: tuple[int, int]) -> None:
        gap = 14
        left_w = (area.w - gap) // 2
        right_w = area.w - gap - left_w
        bottom_h = 56
        col_h = area.h - bottom_h - 10

        left = pygame.Rect(area.x, area.y, left_w, col_h)
        right = pygame.Rect(left.right + gap, area.y, right_w, col_h)
        footer = pygame.Rect(area.x, left.bottom + 10, area.w, bottom_h)

        # Left panel: Contenders
        draw_panel(surface, left, fill=SURFACE, border=EDGE, radius=RADIUS_PANEL)
        _draw_text(surface, fonts["section"], "1. Choose Contenders", TEXT, (left.x + 14, left.y + 12))
        _draw_text(surface, fonts["micro"], f"{len(self.gauntlet_selected_ids)} Cryo + {self.gauntlet_random_challengers} Random", AMBER, (left.right - 150, left.y + 16))

        # Quick select buttons
        qy = left.y + 42
        b1 = pygame.Rect(left.x + 12, qy, 118, 26)
        b2 = pygame.Rect(b1.right + 6, qy, 76, 26)
        b3 = pygame.Rect(b2.right + 6, qy, 102, 26)
        b4 = pygame.Rect(b3.right + 6, qy, 58, 26)
        self._rects["g_use_vault"] = b1
        self._rects["g_pick_top4"] = b2
        self._rects["g_pick_finishers"] = b3
        self._rects["g_clear_contenders"] = b4
        draw_button(surface, b1, "Vault selection", fonts["micro"], hover=b1.collidepoint(mouse))
        draw_button(surface, b2, "Top 4", fonts["micro"], hover=b2.collidepoint(mouse))
        draw_button(surface, b3, "All finishers", fonts["micro"], hover=b3.collidepoint(mouse))
        draw_button(surface, b4, "Clear", fonts["micro"], hover=b4.collidepoint(mouse))

        # Random challengers row
        ry = qy + 36
        _draw_text(surface, fonts["small"], "Random challengers:", SECONDARY, (left.x + 14, ry + 5))
        bm = pygame.Rect(left.x + 160, ry, 28, 26)
        bp = pygame.Rect(bm.right + 36, ry, 28, 26)
        bb = pygame.Rect(bp.right + 14, ry, 118, 26)
        self._rects["g_rand_minus"] = bm
        self._rects["g_rand_plus"] = bp
        self._rects["g_brain_cycle"] = bb
        draw_button(surface, bm, "-", fonts["body"], hover=bm.collidepoint(mouse))
        _draw_text(surface, fonts["number_sm"], f"{self.gauntlet_random_challengers}", TEXT, (bm.right + 12, ry + 5))
        draw_button(surface, bp, "+", fonts["body"], hover=bp.collidepoint(mouse))
        draw_button(surface, bb, f"Brain: {self.gauntlet_random_brain}", fonts["micro"], hover=bb.collidepoint(mouse))

        # Cryo specimens checklist
        list_r = pygame.Rect(left.x + 12, ry + 38, left.w - 24, left.bottom - ry - 50)
        pygame.draw.rect(surface, BG, list_r, border_radius=RADIUS_CARD)
        pygame.draw.rect(surface, EDGE, list_r, width=1, border_radius=RADIUS_CARD)
        if not self.vault.entries:
            t = fonts["small"].render("No Cryo specimens yet — you can still race Random challengers!", True, MUTED)
            surface.blit(t, t.get_rect(center=list_r.center))
        else:
            prev_clip = surface.get_clip()
            surface.set_clip(list_r.inflate(-4, -4))
            row_h = 34
            for idx, entry in enumerate(self.vault.entries[:40]):
                ey = list_r.y + 6 + idx * row_h
                if ey > list_r.bottom:
                    break
                rr = pygame.Rect(list_r.x + 6, ey, list_r.w - 12, row_h - 4)
                sel = entry.cryo_id in self.gauntlet_selected_ids
                pygame.draw.rect(surface, ACTIVE if sel else (HOVER if rr.collidepoint(mouse) else SURFACE), rr, border_radius=RADIUS_CONTROL)
                if sel:
                    pygame.draw.rect(surface, AMBER, rr, width=1, border_radius=RADIUS_CONTROL)
                aa_circle(surface, family_color(entry.family_name), (rr.x + 14, rr.centery), 4)
                _draw_text(surface, fonts["small"], entry.label, TEXT, (rr.x + 26, rr.y + 7), rr.w - 180)
                _draw_text(surface, fonts["micro"], f"Fit {entry.fitness:.0f} · {entry.ray_count}r · {entry.outcome}", SECONDARY, (rr.right - 148, rr.y + 8), 140)
                self._item_rects.append(("g_cryo_toggle", entry.cryo_id, rr))
            surface.set_clip(prev_clip)

        # Right panel: Course / Teleport Series
        draw_panel(surface, right, fill=SURFACE, border=EDGE, radius=RADIUS_PANEL)
        _draw_text(surface, fonts["section"], "2. Course & Teleport Series", TEXT, (right.x + 14, right.y + 12))

        mode_track = pygame.Rect(right.x + 12, right.y + 42, 260, 30)
        draw_segmented_track(surface, mode_track)
        m1 = pygame.Rect(mode_track.x + 2, mode_track.y + 2, mode_track.w // 2 - 3, mode_track.h - 4)
        m2 = pygame.Rect(m1.right + 2, mode_track.y + 2, mode_track.w // 2 - 3, mode_track.h - 4)
        self._rects["g_mode_single"] = m1
        self._rects["g_mode_series"] = m2
        draw_segmented_item(surface, m1, "Single Map", fonts["micro"], active=(self.gauntlet_mode == "single"), hover=m1.collidepoint(mouse))
        draw_segmented_item(surface, m2, "Teleport Series", fonts["micro"], active=(self.gauntlet_mode == "series"), hover=m2.collidepoint(mouse))

        shuf = pygame.Rect(mode_track.right + 10, right.y + 42, 128, 30)
        self._rects["g_shuffle_maps"] = shuf
        draw_button(surface, shuf, "Randomize", fonts["micro"], icon="dice", hover=shuf.collidepoint(mouse))

        if self.gauntlet_mode == "series":
            ly = right.y + 80
            _draw_text(surface, fonts["small"], "Series length:", SECONDARY, (right.x + 14, ly + 4))
            lm = pygame.Rect(right.x + 114, ly, 26, 24)
            lp = pygame.Rect(lm.right + 30, ly, 26, 24)
            self._rects["g_len_minus"] = lm
            self._rects["g_len_plus"] = lp
            draw_button(surface, lm, "-", fonts["body"], hover=lm.collidepoint(mouse))
            _draw_text(surface, fonts["number_sm"], f"{len(self.gauntlet_maps)}", TEXT, (lm.right + 10, ly + 4))
            draw_button(surface, lp, "+", fonts["body"], hover=lp.collidepoint(mouse))
            _draw_text(surface, fonts["micro"], "Finishing a map teleports the specimen to the next map.", MUTED, (lp.right + 12, ly + 5), right.right - lp.right - 22)
            map_list_top = ly + 34
        else:
            map_list_top = right.y + 82

        all_maps = self._all_available_maps()
        mlist = pygame.Rect(right.x + 12, map_list_top, right.w - 24, right.bottom - map_list_top - 12)
        pygame.draw.rect(surface, BG, mlist, border_radius=RADIUS_CARD)
        pygame.draw.rect(surface, EDGE, mlist, width=1, border_radius=RADIUS_CARD)
        row_h = 34
        total_mh = len(all_maps) * row_h + 12
        max_ms = max(0, total_mh - mlist.h)
        self.gauntlet_map_scroll = max(0, min(self.gauntlet_map_scroll, max_ms))

        prev_clip = surface.get_clip()
        surface.set_clip(mlist.inflate(-4, -4))
        for idx, mdef in enumerate(all_maps):
            my = mlist.y + 6 + idx * row_h - self.gauntlet_map_scroll
            if my + row_h < mlist.y or my > mlist.bottom:
                continue
            mr = pygame.Rect(mlist.x + 6, my, mlist.w - 18, row_h - 4)
            if self.gauntlet_mode == "single":
                sel = idx == self.gauntlet_single_map_idx
                stage_badge = "SELECTED" if sel else ""
            else:
                sel = mdef in self.gauntlet_maps
                stage_badge = f"STAGE {self.gauntlet_maps.index(mdef) + 1}" if sel else ""
            pygame.draw.rect(surface, ACTIVE if sel else (HOVER if mr.collidepoint(mouse) else SURFACE), mr, border_radius=RADIUS_CONTROL)
            if sel:
                pygame.draw.rect(surface, AMBER, mr, width=1, border_radius=RADIUS_CONTROL)
            _draw_text(surface, fonts["small"], mdef.name, TEXT, (mr.x + 10, mr.y + 7), mr.w - 130)
            if stage_badge:
                _draw_pill(surface, (mr.right - 84, mr.y + 5), stage_badge, fonts["micro"], AMBER if self.gauntlet_mode == "series" else GREEN)
            self._item_rects.append(("g_map_pick", str(idx), mr))
        surface.set_clip(prev_clip)
        if max_ms > 0:
            draw_scrollbar(surface, pygame.Rect(mlist.right - 8, mlist.y + 4, 4, mlist.h - 8), self.gauntlet_map_scroll, mlist.h, total_mh)

        # Footer Launch CTA
        draw_panel(surface, footer, fill=SURFACE, border=EDGE, radius=RADIUS_PANEL)
        summary = (
            f"Ready: {len(self.gauntlet_selected_ids)} Cryo + {self.gauntlet_random_challengers} Random contenders  ·  "
            + (f"Single Map: {all_maps[max(0, min(len(all_maps)-1, self.gauntlet_single_map_idx))].name}" if self.gauntlet_mode == "single" else f"Teleport Series: {len(self.gauntlet_maps)} maps")
        )
        _draw_text(surface, fonts["body"], summary, SECONDARY, (footer.x + 16, footer.centery - 9), footer.w - 220)
        launch_r = pygame.Rect(footer.right - 186, footer.y + 10, 174, 36)
        self._rects["g_launch"] = launch_r
        draw_button(surface, launch_r, "Launch Gauntlet", fonts["body"], icon="gauntlet", primary=True, hover=launch_r.collidepoint(mouse))

    def _draw_gauntlet_live(self, surface: pygame.Surface, fonts: dict[str, pygame.font.Font], area: pygame.Rect, mouse: tuple[int, int]) -> None:
        res = self.gauntlet_result
        if res is None:
            self.gauntlet_phase = "setup"
            return
        tick = int(self.gauntlet_tick)

        # Top stage tabs bar
        top_bar = pygame.Rect(area.x, area.y, area.w, 40)
        draw_panel(surface, top_bar, fill=SURFACE, border=EDGE, radius=RADIUS_CARD)
        tx = top_bar.x + 8
        for s_idx, mdef in enumerate(res.config.maps):
            # Count contenders currently on this stage
            on_stage = 0
            for run in res.contender_runs:
                st = res.stage_state_at_tick(run, tick)
                if st and st.stage_index == s_idx:
                    on_stage += 1
            lbl = f"S{s_idx+1}: {_fit_text(fonts['micro'], mdef.name, 90)} ({on_stage})"
            tw = min(168, fonts["micro"].size(lbl)[0] + 20)
            tr = pygame.Rect(tx, top_bar.y + 6, tw, 28)
            draw_button(surface, tr, lbl, fonts["micro"], active=(self.gauntlet_view_stage == s_idx), hover=tr.collidepoint(mouse))
            self._item_rects.append(("g_stage_tab", str(s_idx), tr))
            tx += tw + 6

        b_setup = pygame.Rect(top_bar.right - 84, top_bar.y + 6, 76, 28)
        b_an = pygame.Rect(b_setup.x - 122, top_bar.y + 6, 116, 28)
        b_fol = pygame.Rect(b_an.x - 116, top_bar.y + 6, 110, 28)
        self._rects["g_live_setup"] = b_setup
        self._rects["g_live_analytics"] = b_an
        self._rects["g_live_follow"] = b_fol
        draw_button(surface, b_fol, "Follow leader", fonts["micro"], active=self.gauntlet_follow_leader, hover=b_fol.collidepoint(mouse))
        draw_button(surface, b_an, "Final Analytics", fonts["micro"], primary=(tick >= res.max_global_tick), hover=b_an.collidepoint(mouse))
        draw_button(surface, b_setup, "Setup", fonts["micro"], hover=b_setup.collidepoint(mouse))

        # Main split: Canvas + Leaderboard
        sidebar_w = 320
        bottom_h = 48
        canvas_r = pygame.Rect(area.x, top_bar.bottom + 10, area.w - sidebar_w - 12, area.h - top_bar.h - bottom_h - 20)
        side_r = pygame.Rect(canvas_r.right + 12, canvas_r.y, sidebar_w, canvas_r.h)
        ctrl_r = pygame.Rect(area.x, canvas_r.bottom + 10, area.w, bottom_h)

        # Draw active stage map
        draw_panel(surface, canvas_r, fill=COURSE, border=EDGE, radius=RADIUS_PANEL)
        stage_idx = max(0, min(len(res.config.maps) - 1, self.gauntlet_view_stage))
        mdef = res.config.maps[stage_idx]
        pad = 16
        cw, ch = mdef.course.width, mdef.course.height
        scale = min((canvas_r.w - 2 * pad) / cw, (canvas_r.h - 2 * pad) / ch)
        ox = canvas_r.x + (canvas_r.w - cw * scale) * 0.5
        oy = canvas_r.y + (canvas_r.h - ch * scale) * 0.5

        def to_px(pt: tuple[float, float]) -> tuple[int, int]:
            return (round(ox + pt[0] * scale), round(oy + pt[1] * scale))

        course_box = pygame.Rect(round(ox), round(oy), round(cw * scale), round(ch * scale))
        pygame.draw.rect(surface, BG, course_box)
        pygame.draw.rect(surface, EDGE, course_box, 1)

        # Obstacles
        for o_idx, (_, shape) in enumerate(mdef.course.obstacles):
            col = (
                mdef.obstacle_colors[o_idx]
                if o_idx < len(mdef.obstacle_colors) and mdef.obstacle_colors[o_idx] is not None
                else OBSTACLE
            )
            if isinstance(shape, Rect):
                r = pygame.Rect(
                    round(ox + shape.x * scale),
                    round(oy + shape.y * scale),
                    max(2, round(shape.width * scale)),
                    max(2, round(shape.height * scale)),
                )
                pygame.draw.rect(surface, col, r)
            elif isinstance(shape, Circle):
                pygame.draw.circle(surface, col, to_px((shape.cx, shape.cy)), max(2, round(shape.radius * scale)))
            elif isinstance(shape, Polygon) and len(shape.vertices) >= 3:
                pygame.draw.polygon(surface, col, [to_px(p) for p in shape.vertices])

        # Food nodes
        for node in mdef.food_nodes:
            aa_circle(surface, GREEN, to_px((node.x, node.y)), max(3, round(6 * scale)))

        # Start & Goal
        start_px = to_px(mdef.start)
        aa_circle(surface, BLUE, start_px, max(4, round(10 * scale)), width=2)
        goal_pos = mdef.waypoints[-1] if mdef.waypoints else mdef.start
        draw_goal_platform(surface, to_px(goal_pos), scale)

        # Warp-out rings for contenders that just teleported out of this stage!
        for run, gpos, alpha in res.warp_out_events_on_stage(stage_idx, tick):
            ring_r = max(4, round((14 + (1.0 - alpha) * 26) * scale))
            ring_col = blend(AMBER, (120, 235, 255), alpha)
            aa_circle(surface, ring_col, to_px(gpos), ring_r, width=2)

        # Contenders currently on this stage
        for run in res.contender_runs:
            st = res.stage_state_at_tick(run, tick)
            if st is None or st.stage_index != stage_idx:
                continue
            col = run.contender.color
            if len(st.trail) >= 2:
                pts = [to_px(p) for p in st.trail[::2]]
                if pts[-1] != to_px(st.trail[-1]):
                    pts.append(to_px(st.trail[-1]))
                if len(pts) >= 2:
                    pygame.draw.lines(surface, blend(col, BG, 0.45), False, pts, 2)
            p_px = to_px(st.position)
            body_r = max(4, round(9 * scale))
            if st.status == "teleport_in" and st.teleport_alpha > 0:
                warp_r = max(body_r + 2, round((12 + st.teleport_alpha * 22) * scale))
                aa_circle(surface, (110, 230, 255), p_px, warp_r, width=2)
            body_col = col if st.status != "eliminated" else blend(col, MUTED, 0.55)
            aa_circle(surface, body_col, p_px, body_r)
            hx = p_px[0] + round(math.cos(st.heading) * (body_r + 3))
            hy = p_px[1] + round(math.sin(st.heading) * (body_r + 3))
            aa_line(surface, TEXT, p_px, (hx, hy))

        # Stage label overlay
        _draw_text(surface, fonts["small"], f"Stage {stage_idx + 1}/{len(res.config.maps)}: {mdef.name}", TEXT, (canvas_r.x + 12, canvas_r.y + 8))

        # Right sidebar: Live Teleport Leaderboard
        draw_panel(surface, side_r, fill=SURFACE, border=EDGE, radius=RADIUS_PANEL)
        _draw_text(surface, fonts["section"], "Live Leaderboard", TEXT, (side_r.x + 12, side_r.y + 10))
        _draw_text(surface, fonts["micro"], f"Tick {tick} / {res.max_global_tick}", MUTED, (side_r.right - 104, side_r.y + 14))

        # Sort live by (stages_cleared, stage_index, active, fitness)
        live_rows = []
        for run in res.contender_runs:
            st = res.stage_state_at_tick(run, tick)
            live_rows.append((run, st))
        live_rows.sort(
            key=lambda pair: (
                pair[1].stages_cleared if pair[1] else 0,
                pair[1].stage_index if pair[1] else 0,
                1 if (pair[1] and pair[1].status in ("finished", "racing", "teleport_in")) else 0,
                pair[0].total_fitness,
            ),
            reverse=True,
        )

        ly = side_r.y + 40
        for rank, (run, st) in enumerate(live_rows, 1):
            if ly + 36 > side_r.bottom - 6:
                break
            rr = pygame.Rect(side_r.x + 8, ly, side_r.w - 16, 34)
            pygame.draw.rect(surface, RAISED, rr, border_radius=RADIUS_CONTROL)
            _draw_text(surface, fonts["number_sm"], f"#{rank}", AMBER if rank == 1 else MUTED, (rr.x + 6, rr.y + 9))
            aa_circle(surface, run.contender.color, (rr.x + 34, rr.centery), 4)
            _draw_text(surface, fonts["small"], run.contender.label, TEXT, (rr.x + 44, rr.y + 4), rr.w - 130)
            if st is not None:
                if st.status == "teleport_in":
                    st_lbl, st_col = f"WARP S{st.stage_index+1}!", BLUE
                elif st.status == "finished":
                    st_lbl, st_col = "CLEARED", GREEN
                elif st.status == "eliminated":
                    st_lbl, st_col = f"S{st.stage_index+1} {run.final_outcome[:4].upper()}", CORAL
                else:
                    st_lbl, st_col = f"STAGE {st.stage_index+1}/{len(res.config.maps)}", AMBER
                _draw_pill(surface, (rr.right - 82, rr.y + 7), st_lbl, fonts["micro"], st_col)
                _draw_text(surface, fonts["micro"], f"Cleared {st.stages_cleared}/{len(res.config.maps)}", MUTED, (rr.x + 44, rr.y + 19))
            ly += 38

        # Transport bar
        draw_panel(surface, ctrl_r, fill=SURFACE, border=EDGE, radius=RADIUS_CARD)
        b_play = pygame.Rect(ctrl_r.x + 10, ctrl_r.y + 8, 84, 32)
        b_rst = pygame.Rect(b_play.right + 8, ctrl_r.y + 8, 80, 32)
        b_spd = pygame.Rect(b_rst.right + 8, ctrl_r.y + 8, 72, 32)
        self._rects["g_live_play"] = b_play
        self._rects["g_live_restart"] = b_rst
        self._rects["g_live_speed"] = b_spd
        draw_button(surface, b_play, "Pause" if self.gauntlet_playing else "Play", fonts["small"], icon="pause" if self.gauntlet_playing else "play", hover=b_play.collidepoint(mouse))
        draw_button(surface, b_rst, "Restart", fonts["small"], icon="restart", hover=b_rst.collidepoint(mouse))
        draw_button(surface, b_spd, f"{GAUNTLET_SPEEDS[self.gauntlet_speed_idx]:g}x", fonts["small"], hover=b_spd.collidepoint(mouse))

        scrub = pygame.Rect(b_spd.right + 16, ctrl_r.centery - 5, ctrl_r.right - b_spd.right - 34, 10)
        self._rects["g_live_scrubber"] = scrub
        pygame.draw.rect(surface, BG, scrub, border_radius=5)
        frac = min(1.0, self.gauntlet_tick / max(1, res.max_global_tick))
        fill_r = pygame.Rect(scrub.x, scrub.y, max(6, round(scrub.w * frac)), scrub.h)
        pygame.draw.rect(surface, AMBER, fill_r, border_radius=5)

    def _draw_gauntlet_analytics(self, surface: pygame.Surface, fonts: dict[str, pygame.font.Font], area: pygame.Rect, mouse: tuple[int, int]) -> None:
        res = self.gauntlet_result
        if res is None:
            self.gauntlet_phase = "setup"
            return

        # Action header
        top_r = pygame.Rect(area.x, area.y, area.w, 44)
        draw_panel(surface, top_r, fill=SURFACE, border=EDGE, radius=RADIUS_CARD)
        _draw_text(surface, fonts["section"], f"Gauntlet Final Analytics  ·  {len(res.config.maps)} Map{'s' if len(res.config.maps) != 1 else ''}", TEXT, (top_r.x + 14, top_r.y + 12))

        b_setup = pygame.Rect(top_r.right - 88, top_r.y + 7, 80, 30)
        b_json = pygame.Rect(b_setup.x - 102, top_r.y + 7, 96, 30)
        b_csv = pygame.Rect(b_json.x - 98, top_r.y + 7, 92, 30)
        b_new = pygame.Rect(b_csv.x - 156, top_r.y + 7, 150, 30)
        b_rem = pygame.Rect(b_new.x - 90, top_r.y + 7, 84, 30)
        b_rep = pygame.Rect(b_rem.x - 98, top_r.y + 7, 92, 30)
        self._rects["g_an_setup"] = b_setup
        self._rects["g_an_json"] = b_json
        self._rects["g_an_csv"] = b_csv
        self._rects["g_an_new_series"] = b_new
        self._rects["g_an_rematch"] = b_rem
        self._rects["g_an_replay"] = b_rep
        draw_button(surface, b_rep, "Replay", fonts["micro"], icon="play", hover=b_rep.collidepoint(mouse))
        draw_button(surface, b_rem, "Rematch", fonts["micro"], hover=b_rem.collidepoint(mouse))
        draw_button(surface, b_new, "New Random Series", fonts["micro"], icon="dice", primary=True, hover=b_new.collidepoint(mouse))
        draw_button(surface, b_csv, "Export CSV", fonts["micro"], icon="export", hover=b_csv.collidepoint(mouse))
        draw_button(surface, b_json, "Export JSON", fonts["micro"], icon="export", hover=b_json.collidepoint(mouse))
        draw_button(surface, b_setup, "Setup", fonts["micro"], hover=b_setup.collidepoint(mouse))

        # Top Podium (up to 3 contenders)
        podium_h = 98
        gap = 12
        podium_count = min(3, len(res.contender_runs))
        podium_colors = (AMBER, SECONDARY, CORAL)
        podium_labels = ("1ST PLACE", "2ND PLACE", "3RD PLACE")
        if podium_count > 0:
            pw = (area.w - (podium_count - 1) * gap) // podium_count
            for i in range(podium_count):
                run = res.contender_runs[i]
                pr = pygame.Rect(area.x + i * (pw + gap), top_r.bottom + 10, pw, podium_h)
                draw_panel(surface, pr, fill=SURFACE, border=EDGE, radius=RADIUS_CARD)
                pygame.draw.rect(surface, podium_colors[i], pygame.Rect(pr.x, pr.y, pr.w, 3), border_top_left_radius=RADIUS_CARD, border_top_right_radius=RADIUS_CARD)
                _draw_pill(surface, (pr.x + 12, pr.y + 12), podium_labels[i], fonts["micro"], podium_colors[i])
                _draw_pill(surface, (pr.x + 92, pr.y + 12), run.contender.origin.upper(), fonts["micro"], BLUE if run.contender.origin == "cryo" else MUTED)
                _draw_ray_glyph(surface, (pr.right - 32, pr.centery + 4), 20, run.contender.specimen.genome.ray_angles, run.contender.color)
                _draw_text(surface, fonts["body"], run.contender.label, TEXT, (pr.x + 12, pr.y + 38), pr.w - 76)
                _draw_text(
                    surface,
                    fonts["small"],
                    f"Cleared {run.stages_cleared}/{len(res.config.maps)}  ·  {run.total_steps/60:.2f}s  ·  Fit {run.total_fitness:.0f}",
                    GREEN if run.completed_all else SECONDARY,
                    (pr.x + 12, pr.y + 64),
                    pr.w - 76,
                )

        # Full Standings + Per-Map Matrix
        mat_r = pygame.Rect(area.x, top_r.bottom + podium_h + 20, area.w, area.h - top_r.h - podium_h - 20)
        draw_panel(surface, mat_r, fill=SURFACE, border=EDGE, radius=RADIUS_PANEL)

        n_maps = len(res.config.maps)
        fixed_left = 470
        action_w = 94
        map_col_w = max(72, (mat_r.w - fixed_left - action_w - 28) // max(1, n_maps))

        hy = mat_r.y + 12
        _draw_text(surface, fonts["micro"], "#", MUTED, (mat_r.x + 14, hy))
        _draw_text(surface, fonts["micro"], "Contender", MUTED, (mat_r.x + 42, hy))
        _draw_text(surface, fonts["micro"], "Cleared", MUTED, (mat_r.x + 256, hy))
        _draw_text(surface, fonts["micro"], "Time", MUTED, (mat_r.x + 324, hy))
        _draw_text(surface, fonts["micro"], "Fitness", MUTED, (mat_r.x + 390, hy))
        for m_idx, mdef in enumerate(res.config.maps):
            mx = mat_r.x + fixed_left + m_idx * map_col_w
            _draw_text(surface, fonts["micro"], f"S{m_idx+1} {_fit_text(fonts['micro'], mdef.name, map_col_w - 22)}", MUTED, (mx, hy))
        pygame.draw.line(surface, EDGE, (mat_r.x + 10, hy + 20), (mat_r.right - 10, hy + 20), 1)

        list_r = pygame.Rect(mat_r.x + 6, hy + 24, mat_r.w - 18, mat_r.bottom - hy - 30)
        row_h = 38
        total_h = len(res.contender_runs) * row_h
        max_sc = max(0, total_h - list_r.h)
        self.gauntlet_analytics_scroll = max(0, min(self.gauntlet_analytics_scroll, max_sc))

        prev_clip = surface.get_clip()
        surface.set_clip(list_r)
        for idx, run in enumerate(res.contender_runs):
            ry = list_r.y + idx * row_h - self.gauntlet_analytics_scroll
            if ry + row_h < list_r.y or ry > list_r.bottom:
                continue
            rr = pygame.Rect(list_r.x + 4, ry + 2, list_r.w - 8, row_h - 4)
            pygame.draw.rect(surface, RAISED if idx % 2 == 0 else SURFACE, rr, border_radius=RADIUS_CONTROL)
            _draw_text(surface, fonts["number_sm"], f"{idx + 1}", AMBER if idx == 0 else SECONDARY, (mat_r.x + 14, ry + 10))
            aa_circle(surface, run.contender.color, (mat_r.x + 48, ry + 18), 4)
            _draw_text(surface, fonts["small"], run.contender.label, TEXT, (mat_r.x + 58, ry + 10), 192)
            _draw_text(surface, fonts["number_sm"], f"{run.stages_cleared}/{n_maps}", GREEN if run.completed_all else TEXT, (mat_r.x + 256, ry + 10))
            _draw_text(surface, fonts["number_sm"], f"{run.total_steps/60:.2f}s", SECONDARY, (mat_r.x + 324, ry + 10))
            _draw_text(surface, fonts["number_sm"], f"{run.total_fitness:.0f}", TEXT, (mat_r.x + 390, ry + 10))

            for m_idx in range(n_maps):
                mx = mat_r.x + fixed_left + m_idx * map_col_w
                cell = pygame.Rect(mx, ry + 6, map_col_w - 6, 24)
                if m_idx < len(run.stages):
                    st = run.stages[m_idx]
                    out = st.result.outcome.value
                    if out in ("goal", "goal reached"):
                        ccol, clbl = GREEN, f"GOAL {st.result.steps/60:.1f}s"
                    elif out == "collision":
                        ccol, clbl = CORAL, "COLL"
                    elif out == "out_of_fuel":
                        ccol, clbl = AMBER, "FUEL"
                    else:
                        ccol, clbl = MUTED, "TIME"
                    pygame.draw.rect(surface, blend(ccol, BG, 0.78), cell, border_radius=RADIUS_BADGE)
                    pygame.draw.rect(surface, blend(ccol, BG, 0.45), cell, width=1, border_radius=RADIUS_BADGE)
                    _draw_text(surface, fonts["micro"], _fit_text(fonts["micro"], clbl, cell.w - 8), ccol, (cell.x + 5, cell.y + 5))
                else:
                    pygame.draw.rect(surface, BG, cell, border_radius=RADIUS_BADGE)
                    _draw_text(surface, fonts["micro"], "—", QUIET, (cell.centerx - 4, cell.y + 5))

            if run.contender.origin == "random":
                frozen = run.contender.contender_id in self._frozen_random_ids
                fb = pygame.Rect(rr.right - 88, ry + 6, 82, 24)
                draw_button(surface, fb, "Frozen" if frozen else "Cryofreeze", fonts["micro"], icon="cryo", enabled=not frozen, hover=fb.collidepoint(mouse))
                if not frozen:
                    self._item_rects.append(("g_freeze_random", run.contender.contender_id, fb))
        surface.set_clip(prev_clip)
        if max_sc > 0:
            draw_scrollbar(surface, pygame.Rect(mat_r.right - 10, list_r.y, 4, list_r.h), self.gauntlet_analytics_scroll, list_r.h, total_h)
