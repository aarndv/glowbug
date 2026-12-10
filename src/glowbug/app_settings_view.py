"""Overall application settings modal: customizable keyboard controls & global appearance."""
from __future__ import annotations

from typing import Callable

import pygame

from .controls import (
    CONTROL_CATEGORIES,
    CONTROL_SPECS,
    CONTROL_SPEC_BY_ID,
    ControlSpec,
    KeyBindings,
    display_key_name,
    is_bindable_key,
    key_name_from_code,
)
from .families import (
    active_family_palette,
    family_palette_description,
    family_palette_names,
    family_palette_swatches,
    set_family_palette,
)
from . import icons, theme


_TABS: tuple[str, ...] = ("Controls", "Appearance")
_CATEGORIES: tuple[str, ...] = ("All", *CONTROL_CATEGORIES)
_ROW_HEIGHT = 44
_HEADER_ROW_HEIGHT = 26


class AppSettingsView:
    """Global app settings overlay accessible from the top header bar on any page."""

    def __init__(
        self,
        keybindings: KeyBindings,
        graph_max_generations: int,
        *,
        on_save: Callable[[int], None] | None = None,
        on_palette_changed: Callable[[str], None] | None = None,
    ) -> None:
        self.keybindings = keybindings
        self.graph_max_generations = max(0, int(graph_max_generations))
        self._on_save = on_save
        self._on_palette_changed = on_palette_changed

        self.tab: str = "Controls"
        self.category: str = "All"
        self.scroll: int = 0
        self._max_scroll: int = 0
        self.capturing_action: str | None = None
        self.status_message: str = ""
        self.status_is_error: bool = False

        # Appearance tab state
        self.theme_scroll: int = 0
        self.editing_graph_max: bool = False
        self.graph_max_text: str = str(self.graph_max_generations)
        self.graph_max_replace: bool = False
        self._swatch_cache: dict[str, pygame.Surface] = {}

        # Cached layout rects populated during draw / event handling
        self._panel_rect = pygame.Rect(0, 0, 0, 0)
        self._tab_rects: dict[str, pygame.Rect] = {}
        self._cat_rects: dict[str, pygame.Rect] = {}
        self._list_rect = pygame.Rect(0, 0, 0, 0)
        self._keycap_rects: dict[str, pygame.Rect] = {}
        self._reset_row_rects: dict[str, pygame.Rect] = {}
        self._reset_all_rect = pygame.Rect(0, 0, 0, 0)
        self._done_rect = pygame.Rect(0, 0, 0, 0)
        self._theme_list_rect = pygame.Rect(0, 0, 0, 0)
        self._theme_row_rects: dict[str, pygame.Rect] = {}
        self._graph_max_rect = pygame.Rect(0, 0, 0, 0)

    def _visible_rows(self) -> list[tuple[str, ControlSpec | str]]:
        """Return list of ('header', category_name) or ('spec', ControlSpec) items."""
        rows: list[tuple[str, ControlSpec | str]] = []
        if self.category == "All":
            for cat in CONTROL_CATEGORIES:
                rows.append(("header", cat))
                for spec in CONTROL_SPECS:
                    if spec.category == cat:
                        rows.append(("spec", spec))
        else:
            for spec in CONTROL_SPECS:
                if spec.category == self.category:
                    rows.append(("spec", spec))
        return rows

    def _notify_save(self) -> None:
        if self._on_save is not None:
            self._on_save(self.graph_max_generations)

    def _commit_graph_max(self, commit: bool) -> None:
        if not self.editing_graph_max:
            return
        if commit:
            text = self.graph_max_text.strip()
            try:
                value = int(text) if text else 0
                if value < 0:
                    raise ValueError("Graph max generations must be 0 (all) or positive")
                self.graph_max_generations = value
                self.status_message = "Graph window set to all generations" if value == 0 else f"Graph window set to last {value} generations"
                self.status_is_error = False
                self._notify_save()
            except ValueError as err:
                self.status_message = str(err)
                self.status_is_error = True
        self.editing_graph_max = False
        self.graph_max_replace = False
        self.graph_max_text = str(self.graph_max_generations)
        pygame.key.stop_text_input()

    def _compute_panel(self, size: tuple[int, int]) -> pygame.Rect:
        w, h = size
        pw = min(760, max(540, w - 96))
        ph = min(620, max(440, h - 84))
        return pygame.Rect((w - pw) // 2, (h - ph) // 2, pw, ph)

    def handle_event(self, event: pygame.event.Event, surface_size: tuple[int, int]) -> bool:
        """Process an event. Returns True when the App Settings modal should close."""
        # Active key capture takes priority over all other key handling
        if self.capturing_action is not None:
            if event.type == pygame.KEYDOWN:
                action_id = self.capturing_action
                spec = CONTROL_SPEC_BY_ID[action_id]
                if event.key == pygame.K_ESCAPE:
                    self.capturing_action = None
                    self.status_message = "Rebind cancelled"
                    self.status_is_error = False
                    return False
                if event.key in (pygame.K_BACKSPACE, pygame.K_DELETE):
                    self.keybindings.reset_action(action_id)
                    self.capturing_action = None
                    self.status_message = f"Reset {spec.label} to {display_key_name(spec.default_key)}"
                    self.status_is_error = False
                    self._notify_save()
                    return False
                if not is_bindable_key(event.key):
                    self.status_message = "That key is reserved for navigation — press another key"
                    self.status_is_error = True
                    return False
                key_name = key_name_from_code(event.key)
                if key_name is not None:
                    swapped = self.keybindings.set_binding(action_id, key_name)
                    self.capturing_action = None
                    pretty = display_key_name(key_name)
                    if swapped:
                        self.status_message = f"Bound {spec.label} to {pretty} (swapped with {swapped})"
                    else:
                        self.status_message = f"Bound {spec.label} to {pretty}"
                    self.status_is_error = False
                    self._notify_save()
                return False
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                # Clicking anywhere cancels capture (and if clicking another keycap, switches capture)
                self.capturing_action = None
                for act_id, rect in self._keycap_rects.items():
                    if rect.collidepoint(event.pos):
                        self.capturing_action = act_id
                        self.status_message = f"Press a new key for {CONTROL_SPEC_BY_ID[act_id].label}..."
                        self.status_is_error = False
                        return False
                return False
            return False

        # Appearance tab numeric text input
        if self.editing_graph_max:
            if event.type == pygame.TEXTINPUT:
                digits = "".join(ch for ch in event.text if ch.isdigit())
                if digits:
                    if self.graph_max_replace:
                        self.graph_max_text = digits
                        self.graph_max_replace = False
                    else:
                        self.graph_max_text = (self.graph_max_text + digits)[:6]
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self._commit_graph_max(commit=False)
                    return False
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                    self._commit_graph_max(commit=True)
                    return False
                if event.key == pygame.K_BACKSPACE:
                    self.graph_max_text = "" if self.graph_max_replace else self.graph_max_text[:-1]
                    self.graph_max_replace = False
                    return False
                return False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return True
            return False

        if event.type == pygame.MOUSEWHEEL:
            if self.tab == "Controls":
                self.scroll = max(0, min(self._max_scroll, self.scroll - event.y * 36))
            elif self.tab == "Appearance":
                max_t = max(0, len(family_palette_names()) - 6)
                self.theme_scroll = max(0, min(max_t, self.theme_scroll - event.y))
            return False

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            panel = self._panel_rect if self._panel_rect.width else self._compute_panel(surface_size)
            if self.editing_graph_max and not self._graph_max_rect.collidepoint(pos):
                self._commit_graph_max(commit=True)
            if not panel.collidepoint(pos):
                return True
            if self._done_rect.collidepoint(pos):
                return True
            for tab_name, rect in self._tab_rects.items():
                if rect.collidepoint(pos):
                    self.tab = tab_name
                    self.status_message = ""
                    self.status_is_error = False
                    return False
            if self.tab == "Controls":
                for cat_name, rect in self._cat_rects.items():
                    if rect.collidepoint(pos):
                        self.category = cat_name
                        self.scroll = 0
                        return False
                if self._reset_all_rect.collidepoint(pos) and self.keybindings.has_any_custom():
                    self.keybindings.reset_all()
                    self.status_message = "All controls reset to default bindings"
                    self.status_is_error = False
                    self._notify_save()
                    return False
                if self._list_rect.collidepoint(pos):
                    for act_id, rect in self._reset_row_rects.items():
                        if rect.collidepoint(pos):
                            spec = CONTROL_SPEC_BY_ID[act_id]
                            self.keybindings.reset_action(act_id)
                            self.status_message = f"Reset {spec.label} to {display_key_name(spec.default_key)}"
                            self.status_is_error = False
                            self._notify_save()
                            return False
                    for act_id, rect in self._keycap_rects.items():
                        if rect.collidepoint(pos):
                            self.capturing_action = act_id
                            self.status_message = f"Press a new key for {CONTROL_SPEC_BY_ID[act_id].label}..."
                            self.status_is_error = False
                            return False
            elif self.tab == "Appearance":
                if self._graph_max_rect.collidepoint(pos):
                    self.editing_graph_max = True
                    self.graph_max_text = str(self.graph_max_generations)
                    self.graph_max_replace = True
                    pygame.key.start_text_input()
                    return False
                if self._theme_list_rect.collidepoint(pos):
                    for pal_name, rect in self._theme_row_rects.items():
                        if rect.collidepoint(pos):
                            set_family_palette(pal_name)
                            if self._on_palette_changed is not None:
                                self._on_palette_changed(pal_name)
                            self._notify_save()
                            self.status_message = f"Switched family palette to {pal_name}"
                            self.status_is_error = False
                            return False
        return False

    def _swatch_surface(self, palette_name: str, width: int, height: int) -> pygame.Surface:
        key = f"{palette_name}:{width}x{height}"
        cached = self._swatch_cache.get(key)
        if cached is not None:
            return cached
        surf = pygame.Surface((width, height))
        swatches = family_palette_swatches(palette_name, steps=max(16, width // 2))
        n = len(swatches)
        for x in range(width):
            idx = min(n - 1, int(x * n / max(1, width)))
            pygame.draw.line(surf, swatches[idx], (x, 0), (x, height - 1))
        self._swatch_cache[key] = surf
        return surf

    def draw(self, surface: pygame.Surface, fonts: dict, mouse: tuple[int, int]) -> None:
        from . import app

        surface.blit(app._get_scrim(surface.get_size(), 185), (0, 0))
        panel = self._compute_panel(surface.get_size())
        self._panel_rect = panel
        theme.draw_panel(surface, panel, fill=theme.SURFACE, radius=theme.RADIUS_PANEL, border=theme.EDGE_LIGHT)

        # Header
        app._text(surface, "App settings", (panel.x + 24, panel.y + 18), fonts["title"])
        app._text(
            surface,
            "Global keyboard controls and application preferences",
            (panel.x + 24, panel.y + 46),
            fonts["small"],
            theme.SECONDARY,
        )

        # Segmented tab bar
        track = pygame.Rect(panel.x + 24, panel.y + 74, panel.width - 48, 36)
        theme.draw_segmented_track(surface, track, radius=theme.RADIUS_CARD)
        self._tab_rects = {}
        tab_w = (track.width - 8) // len(_TABS)
        for i, tab_name in enumerate(_TABS):
            t_rect = pygame.Rect(track.x + 4 + i * tab_w, track.y + 4, tab_w, track.height - 8)
            self._tab_rects[tab_name] = t_rect
            theme.draw_segmented_item(
                surface,
                t_rect,
                tab_name,
                fonts["small"],
                active=self.tab == tab_name,
                hover=t_rect.collidepoint(mouse),
                radius=theme.RADIUS_CONTROL,
                draw_icon_fn=icons.draw_icon,
            )

        pygame.draw.line(surface, theme.EDGE, (panel.x + 24, panel.y + 122), (panel.right - 24, panel.y + 122), 1)

        if self.tab == "Controls":
            self._draw_controls_tab(surface, panel, fonts, mouse)
        else:
            self._draw_appearance_tab(surface, panel, fonts, mouse)

        # Footer divider + status + action buttons
        footer_y = panel.bottom - 64
        pygame.draw.line(surface, theme.EDGE, (panel.x + 24, footer_y), (panel.right - 24, footer_y), 1)

        self._done_rect = pygame.Rect(panel.right - 124, panel.bottom - 48, 100, 32)
        theme.draw_button(
            surface,
            self._done_rect,
            "Done",
            fonts["small"],
            primary=True,
            hover=self._done_rect.collidepoint(mouse),
            radius=theme.RADIUS_CONTROL,
        )

        right_edge = self._done_rect.x - 10
        if self.tab == "Controls":
            self._reset_all_rect = pygame.Rect(right_edge - 128, panel.bottom - 48, 128, 32)
            has_custom = self.keybindings.has_any_custom()
            theme.draw_button(
                surface,
                self._reset_all_rect,
                "Reset defaults",
                fonts["small"],
                enabled=has_custom,
                hover=has_custom and self._reset_all_rect.collidepoint(mouse),
                radius=theme.RADIUS_CONTROL,
            )
            right_edge = self._reset_all_rect.x - 12
        else:
            self._reset_all_rect = pygame.Rect(0, 0, 0, 0)

        if self.capturing_action is not None:
            msg = "Press any key to bind · Backspace to reset · Esc to cancel"
            msg_color = theme.AMBER
        elif self.status_message:
            msg = self.status_message
            msg_color = theme.CORAL if self.status_is_error else theme.SECONDARY
        else:
            msg = "Click any keycap to rebind · changes save automatically" if self.tab == "Controls" else "Preferences apply immediately across all pages"
            msg_color = theme.MUTED
        max_msg_w = max(80, right_edge - (panel.x + 24))
        app._text(
            surface,
            app._fitted_text(msg, fonts["small"], max_msg_w),
            (panel.x + 24, panel.bottom - 40),
            fonts["small"],
            msg_color,
        )

    def _draw_controls_tab(self, surface: pygame.Surface, panel: pygame.Rect, fonts: dict, mouse: tuple[int, int]) -> None:
        from . import app

        # Category filter pills
        self._cat_rects = {}
        cx = panel.x + 24
        cy = panel.y + 132
        for cat in _CATEGORIES:
            cw = fonts["small"].size(cat)[0] + 24
            crect = pygame.Rect(cx, cy, cw, 26)
            self._cat_rects[cat] = crect
            is_active = self.category == cat
            theme.draw_button(
                surface,
                crect,
                cat,
                fonts["small"],
                active=is_active,
                ghost=not is_active,
                hover=crect.collidepoint(mouse),
                radius=theme.RADIUS_CONTROL,
            )
            cx += cw + 6

        # Recessed scrollable controls list
        list_rect = pygame.Rect(panel.x + 24, cy + 36, panel.width - 48, panel.bottom - 76 - (cy + 36))
        self._list_rect = list_rect
        pygame.draw.rect(surface, theme.BG, list_rect, border_radius=theme.RADIUS_CARD)
        pygame.draw.rect(surface, theme.EDGE, list_rect, width=1, border_radius=theme.RADIUS_CARD)

        rows = self._visible_rows()
        total_h = 8 + sum(_HEADER_ROW_HEIGHT if kind == "header" else _ROW_HEIGHT for kind, _ in rows)
        self._max_scroll = max(0, total_h - list_rect.height)
        self.scroll = max(0, min(self._max_scroll, self.scroll))

        self._keycap_rects = {}
        self._reset_row_rects = {}

        old_clip = surface.get_clip()
        inner_clip = list_rect.inflate(-4, -4)
        surface.set_clip(inner_clip.clip(old_clip) if old_clip else inner_clip)

        y = list_rect.y + 6 - self.scroll
        for kind, payload in rows:
            if kind == "header":
                if y + _HEADER_ROW_HEIGHT >= list_rect.y and y <= list_rect.bottom:
                    app._text(surface, str(payload).upper(), (list_rect.x + 14, y + 6), fonts["micro"], theme.AMBER)
                y += _HEADER_ROW_HEIGHT
                continue

            assert isinstance(payload, ControlSpec)
            spec = payload
            row_rect = pygame.Rect(list_rect.x + 8, y, list_rect.width - 22, _ROW_HEIGHT - 4)
            if row_rect.bottom >= list_rect.y and row_rect.y <= list_rect.bottom:
                is_capturing = self.capturing_action == spec.action_id
                is_custom = self.keybindings.is_custom(spec.action_id)
                row_hover = list_rect.collidepoint(mouse) and row_rect.collidepoint(mouse)
                if is_capturing:
                    pygame.draw.rect(surface, theme.AMBER_DARK, row_rect, border_radius=theme.RADIUS_CONTROL)
                elif row_hover:
                    pygame.draw.rect(surface, theme.RAISED, row_rect, border_radius=theme.RADIUS_CONTROL)

                keycap_w = 108
                keycap_rect = pygame.Rect(row_rect.right - keycap_w - 6, row_rect.centery - 14, keycap_w, 28)
                self._keycap_rects[spec.action_id] = keycap_rect

                label_limit = keycap_rect.x - (row_rect.x + 10) - 12
                if is_custom:
                    reset_rect = pygame.Rect(keycap_rect.x - 32, row_rect.centery - 13, 26, 26)
                    self._reset_row_rects[spec.action_id] = reset_rect
                    label_limit = reset_rect.x - (row_rect.x + 10) - 10
                    r_hover = list_rect.collidepoint(mouse) and reset_rect.collidepoint(mouse)
                    theme.draw_icon_button(
                        surface,
                        reset_rect,
                        "restart",
                        hover=r_hover,
                        draw_icon_fn=icons.draw_icon,
                    )

                app._text(
                    surface,
                    app._fitted_text(spec.label, fonts["body"], max(80, label_limit)),
                    (row_rect.x + 10, row_rect.y + 4),
                    fonts["body"],
                    theme.TEXT,
                )
                app._text(
                    surface,
                    app._fitted_text(spec.description, fonts["small"], max(80, label_limit)),
                    (row_rect.x + 10, row_rect.y + 22),
                    fonts["small"],
                    theme.MUTED,
                )

                kc_hover = list_rect.collidepoint(mouse) and keycap_rect.collidepoint(mouse)
                kc_label = "Press key..." if is_capturing else self.keybindings.label_for(spec.action_id)
                theme.draw_button(
                    surface,
                    keycap_rect,
                    kc_label,
                    fonts["number_sm"],
                    active=is_capturing or is_custom,
                    hover=kc_hover,
                    radius=theme.RADIUS_CONTROL,
                )
            y += _ROW_HEIGHT

        surface.set_clip(old_clip)
        if self._max_scroll > 0:
            sb_rect = pygame.Rect(list_rect.right - 7, list_rect.y + 6, 4, list_rect.height - 12)
            theme.draw_scrollbar(surface, sb_rect, self.scroll, list_rect.height, total_h)

    def _draw_appearance_tab(self, surface: pygame.Surface, panel: pygame.Rect, fonts: dict, mouse: tuple[int, int]) -> None:
        from . import app

        # Family color palette list
        app._text(surface, "Family color palette", (panel.x + 24, panel.y + 134), fonts["body"], theme.TEXT)
        app._text(
            surface,
            "Applies across the Population Map, Family History, Family Tree, and Specimen Inspector",
            (panel.x + 24, panel.y + 154),
            fonts["small"],
            theme.MUTED,
        )

        list_rect = pygame.Rect(panel.x + 24, panel.y + 180, panel.width - 48, panel.bottom - 148 - (panel.y + 180))
        self._theme_list_rect = list_rect
        pygame.draw.rect(surface, theme.BG, list_rect, border_radius=theme.RADIUS_CARD)
        pygame.draw.rect(surface, theme.EDGE, list_rect, width=1, border_radius=theme.RADIUS_CARD)

        palettes = family_palette_names()
        active_pal = active_family_palette()
        row_h = 46
        visible = max(1, (list_rect.height - 8) // row_h)
        max_scroll = max(0, len(palettes) - visible)
        self.theme_scroll = max(0, min(max_scroll, self.theme_scroll))

        self._theme_row_rects = {}
        for idx in range(self.theme_scroll, min(len(palettes), self.theme_scroll + visible)):
            pal = palettes[idx]
            ry = list_rect.y + 4 + (idx - self.theme_scroll) * row_h
            row_rect = pygame.Rect(list_rect.x + 6, ry, list_rect.width - 18, row_h - 4)
            self._theme_row_rects[pal] = row_rect
            is_sel = pal == active_pal
            hovered = list_rect.collidepoint(mouse) and row_rect.collidepoint(mouse)
            if is_sel:
                pygame.draw.rect(surface, theme.AMBER_DARK, row_rect, border_radius=theme.RADIUS_CONTROL)
                pygame.draw.rect(surface, theme.AMBER, row_rect, width=1, border_radius=theme.RADIUS_CONTROL)
            elif hovered:
                pygame.draw.rect(surface, theme.RAISED, row_rect, border_radius=theme.RADIUS_CONTROL)

            swatch_w = 136
            swatch_rect = pygame.Rect(row_rect.right - swatch_w - 10, row_rect.centery - 7, swatch_w, 14)
            surface.blit(self._swatch_surface(pal, swatch_rect.width, swatch_rect.height), swatch_rect.topleft)
            pygame.draw.rect(surface, theme.EDGE, swatch_rect, width=1)

            text_max_w = max(80, swatch_rect.x - (row_rect.x + 12) - 12)
            app._text(
                surface,
                app._fitted_text(pal, fonts["body"], text_max_w),
                (row_rect.x + 12, row_rect.y + 4),
                fonts["body"],
                theme.AMBER if is_sel else theme.TEXT,
            )
            app._text(
                surface,
                app._fitted_text(family_palette_description(pal), fonts["small"], text_max_w),
                (row_rect.x + 12, row_rect.y + 22),
                fonts["small"],
                theme.MUTED,
            )

        if max_scroll > 0:
            sb_rect = pygame.Rect(list_rect.right - 7, list_rect.y + 6, 4, list_rect.height - 12)
            theme.draw_scrollbar(surface, sb_rect, self.theme_scroll, visible, len(palettes))

        # Graph max generations field
        gm_y = list_rect.bottom + 18
        app._text(surface, "Graph max generations", (panel.x + 24, gm_y), fonts["body"], theme.TEXT)
        app._text(
            surface,
            "Sliding window for Trends charts (0 shows all generations)",
            (panel.x + 24, gm_y + 20),
            fonts["small"],
            theme.MUTED,
        )
        self._graph_max_rect = pygame.Rect(panel.right - 144, gm_y + 4, 120, 32)
        shown = self.graph_max_text if self.editing_graph_max else str(self.graph_max_generations)
        theme.draw_input(
            surface,
            self._graph_max_rect,
            shown,
            fonts["number"],
            editing=self.editing_graph_max,
            hover=self._graph_max_rect.collidepoint(mouse),
        )
