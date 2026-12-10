"""Single-screen overview of one specimen family across all evaluated generations."""
from __future__ import annotations

from math import cos, sin

import pygame

from .families import family_color, short_family_name
from .simulation import Outcome
from . import icons, theme


def _trace_root_family(specimen, by_code: dict[str, object]) -> str:
    cur = specimen
    visited: set[str] = set()
    while cur is not None:
        code = getattr(cur, "codename", "")
        if code:
            if code in visited:
                break
            visited.add(code)
        parents = getattr(cur, "parent_codes", None)
        if not parents:
            break
        parent = by_code.get(parents[0])
        if parent is None:
            break
        cur = parent
    root_name = str(getattr(cur, "family_name", ""))
    if " / " in root_name:
        return root_name.partition(" / ")[0].strip() or root_name
    return root_name


def _build_ancestor_map(population_results: dict[int, list]) -> dict[str, str]:
    by_code: dict[str, object] = {}
    earliest_by_family: dict[str, object] = {}
    for gen in sorted(population_results):
        for result in population_results[gen]:
            code = getattr(result, "codename", "")
            if code:
                by_code[code] = result
            fam = str(getattr(result, "family_name", ""))
            if fam and fam not in earliest_by_family:
                earliest_by_family[fam] = result
    ancestor_map: dict[str, str] = {}
    for fam, spec in earliest_by_family.items():
        if " / " in fam:
            ancestor_map[fam] = fam.partition(" / ")[0].strip() or fam
        else:
            ancestor_map[fam] = _trace_root_family(spec, by_code) or fam
    return ancestor_map


def ancestor_family_name(family_name: str, population_results: dict[int, list] | None = None) -> str:
    """Return the root founder family name, tracing parent links when population history is available."""
    text = str(family_name)
    if " / " in text:
        return text.partition(" / ")[0].strip() or text
    if not population_results:
        return text
    by_code: dict[str, object] = {}
    earliest = None
    for gen in sorted(population_results):
        for result in population_results[gen]:
            code = getattr(result, "codename", "")
            if code:
                by_code[code] = result
            if earliest is None and str(getattr(result, "family_name", "")) == text:
                earliest = result
    if earliest is None:
        return text
    return _trace_root_family(earliest, by_code) or text


class FamilyView:
    """Inspect every member of a family, its best/worst specimens, and lineage stats."""

    def __init__(
        self,
        family_name: str,
        population_results: dict[int, list] | None,
        summaries: list | None = None,
        *,
        include_branches: bool = False,
        on_cryofreeze_group=None,
        on_cryofreeze_specimen=None,
    ) -> None:
        self.family_name = str(family_name)
        self.include_branches = bool(include_branches)
        self.on_cryofreeze_group = on_cryofreeze_group
        self.on_cryofreeze_specimen = on_cryofreeze_specimen
        self._card_cryo_hits: list[tuple[pygame.Rect, object]] = []
        self.population_results = population_results or {}
        self._ancestor_by_family = _build_ancestor_map(self.population_results) if self.population_results else {}
        self.ancestor_name = (
            self._ancestor_by_family.get(self.family_name)
            or ancestor_family_name(self.family_name, self.population_results)
        )
        self._has_branches = any(
            anc == self.ancestor_name and fam != self.ancestor_name
            for fam, anc in self._ancestor_by_family.items()
        )
        self.summaries = list(summaries or ())
        self._summary_by_gen = {item.generation: item for item in self.summaries}
        self.sort_mode = "fitness"  # "fitness" or "generation"
        self.scroll = 0
        self._max_scroll = 0
        self._card_height = 124
        self._gap = 10
        self._cards: list[tuple[pygame.Rect, object]] = []
        self._back_rect = pygame.Rect(0, 0, 0, 0)
        self._cryo_family_rect = pygame.Rect(0, 0, 0, 0)
        self._sort_rect = pygame.Rect(0, 0, 0, 0)
        self._scope_rect = pygame.Rect(0, 0, 0, 0)
        self._best_rect = pygame.Rect(0, 0, 0, 0)
        self._worst_rect = pygame.Rect(0, 0, 0, 0)
        self._grid_rect = pygame.Rect(0, 0, 0, 0)
        self.search = ""
        self.search_active = False
        self._search_rect = pygame.Rect(0, 0, 0, 0)
        self.selected_specimen = None
        self._rebuild_members()

    def _matches(self, result) -> bool:
        if self.include_branches:
            fam = str(result.family_name)
            anc = self._ancestor_by_family.get(fam)
            if anc is None:
                anc = ancestor_family_name(fam, self.population_results)
            return anc == self.ancestor_name
        return result.family_name == self.family_name

    def _rebuild_members(self) -> None:
        self._ordered_cache = None
        members = [
            result
            for gen in sorted(self.population_results)
            for result in self.population_results[gen]
            if self._matches(result)
        ]
        self.members_by_fitness = tuple(sorted(members, key=lambda r: (-r.fitness, r.generation, r.candidate)))
        self.members_by_gen = tuple(sorted(members, key=lambda r: (-r.generation, -r.fitness, r.candidate)))
        self.best = self.members_by_fitness[0] if self.members_by_fitness else None
        self.worst = self.members_by_fitness[-1] if self.members_by_fitness else None

        n = len(members)
        self.count = n
        self.gens = sorted({r.generation for r in members})
        self.successes = sum(r.outcome is Outcome.SUCCESS for r in members)
        self.collisions = sum(r.outcome is Outcome.COLLISION for r in members)
        self.out_of_fuel = sum(r.outcome is Outcome.OUT_OF_FUEL for r in members)
        self.timeouts = sum(r.outcome is Outcome.TIMEOUT for r in members)
        self.mean_rays = (sum(len(r.genome.ray_angles) for r in members) / n) if n else 0.0
        fits = sorted(r.fitness for r in members)
        self.median_fitness = (fits[n // 2] if n % 2 else (fits[n // 2 - 1] + fits[n // 2]) / 2.0) if n else 0.0
        self.retained_count = 0
        self.protected_count = 0
        for r in members:
            summary = self._summary_by_gen.get(r.generation)
            if summary is not None:
                if r.candidate in summary.survivor_candidates:
                    self.retained_count += 1
                if r.candidate in getattr(summary, "protected_candidates", ()):
                    self.protected_count += 1
        self.scroll = 0

    def _ordered_members(self):
        members = self.members_by_fitness if self.sort_mode == "fitness" else self.members_by_gen
        query = self.search.strip().casefold()
        if not query:
            return members
        key = (self.sort_mode, query)
        if self._ordered_cache is None or self._ordered_cache[0] != key:
            matches = tuple(r for r in members if query in
                            f"{r.codename} {r.family_name} G{r.generation:02d}-C{r.candidate:02d} {self._status(r)} {r.outcome.value}".casefold())
            self._ordered_cache = (key, matches)
        return self._ordered_cache[1]

    def _status(self, result) -> str:
        summary = self._summary_by_gen.get(result.generation)
        if summary is None:
            return "Pending"
        if result.candidate in getattr(summary, "protected_candidates", ()):
            return "Protected"
        return "Retained" if result.candidate in summary.survivor_candidates else "Evicted"

    def _column_count(self) -> int:
        width = self._grid_rect.width
        return max(1, (width + self._gap) // (252 + self._gap)) if width else 4

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handle input; return True when the FamilyView should close."""
        self.selected_specimen = None
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self.search_active or self.search:
                    self.search_active = False
                    self.search = ""
                    self.scroll = 0
                    return False
                return True
            if self.search_active:
                if event.key == pygame.K_BACKSPACE:
                    self.search = self.search[:-1]
                elif event.key == pygame.K_RETURN:
                    self.search_active = False
                elif getattr(event, "unicode", "").isprintable():
                    self.search += event.unicode
                self.scroll = 0
                return False
            if event.key == pygame.K_HOME:
                self.scroll = 0
            elif event.key == pygame.K_END:
                self.scroll = self._max_scroll
            elif event.key in (pygame.K_PAGEDOWN, pygame.K_PAGEUP):
                self.scroll = max(0, min(self._max_scroll, self.scroll + self._grid_rect.height * (1 if event.key == pygame.K_PAGEDOWN else -1)))
        elif event.type == pygame.MOUSEWHEEL:
            if self._grid_rect.collidepoint(pygame.mouse.get_pos()):
                self.scroll = max(0, min(self._max_scroll, self.scroll - event.y * (self._card_height + self._gap)))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            self.search_active = self._search_rect.collidepoint(pos)
            if self.search_active:
                return False
            if self._max_scroll and self._grid_rect.collidepoint(pos) and pos[0] >= self._grid_rect.right - 12:
                fraction = (pos[1] - self._grid_rect.y) / max(1, self._grid_rect.height)
                self.scroll = round(self._max_scroll * fraction)
                return False
            if self._back_rect.collidepoint(pos):
                return True
            if self.on_cryofreeze_group is not None and self._cryo_family_rect.width > 0 and self._cryo_family_rect.collidepoint(pos):
                label = f"{self.ancestor_name} Lineage" if self.include_branches else self.family_name
                self.on_cryofreeze_group(self.members_by_fitness, label)
                return False
            if self._sort_rect.collidepoint(pos):
                self.sort_mode = "generation" if self.sort_mode == "fitness" else "fitness"
                self.scroll = 0
                return False
            if self._scope_rect.width > 0 and self._scope_rect.collidepoint(pos):
                self.include_branches = not self.include_branches
                self._rebuild_members()
                return False
            if self.best is not None and self._best_rect.collidepoint(pos):
                self.selected_specimen = self.best
                return False
            if self.worst is not None and self._worst_rect.collidepoint(pos):
                self.selected_specimen = self.worst
                return False
            if self._grid_rect.collidepoint(pos):
                if self.on_cryofreeze_specimen is not None:
                    for crect, cresult in self._card_cryo_hits:
                        if crect.collidepoint(pos):
                            self.on_cryofreeze_specimen(cresult)
                            return False
                for rect, result in self._cards:
                    if rect.collidepoint(pos):
                        self.selected_specimen = result
                        return False
        return False

    def draw(self, surface: pygame.Surface, fonts: dict, mouse: tuple[int, int]) -> None:
        from . import app

        surface.blit(app._get_scrim(surface.get_size(), 185), (0, 0))
        w, h = surface.get_size()
        pad = 24 if (w >= 1120 and h >= 720) else 12
        rect = pygame.Rect(pad, pad, max(1, w - pad * 2), max(1, h - pad * 2))
        theme.draw_panel(surface, rect, fill=theme.SURFACE, radius=theme.RADIUS_PANEL, border=theme.EDGE_LIGHT)

        # Header action buttons (32px flat buttons, laid out right-to-left first so title max_width is exact)
        btn_y = rect.y + 18
        self._back_rect = pygame.Rect(rect.right - 24 - 92, btn_y, 92, theme.CONTROL_HEIGHT)
        self._sort_rect = pygame.Rect(self._back_rect.x - 8 - 138, btn_y, 138, theme.CONTROL_HEIGHT)
        if self.family_name != self.ancestor_name or self.include_branches or self._has_branches:
            self._scope_rect = pygame.Rect(self._sort_rect.x - 8 - 108, btn_y, 108, theme.CONTROL_HEIGHT)
        else:
            self._scope_rect = pygame.Rect(0, 0, 0, 0)

        buttons_left = self._scope_rect.x if self._scope_rect.width > 0 else self._sort_rect.x
        if self.on_cryofreeze_group is not None and self.members_by_fitness:
            self._cryo_family_rect = pygame.Rect(buttons_left - 8 - 134, btn_y, 134, theme.CONTROL_HEIGHT)
            buttons_left = self._cryo_family_rect.x
        else:
            self._cryo_family_rect = pygame.Rect(0, 0, 0, 0)
        title_max_w = max(100, buttons_left - (rect.x + 48) - 16)

        color = family_color(self.ancestor_name if self.include_branches else self.family_name)
        theme.aa_circle(surface, color, (rect.x + 30, rect.y + 30), 7)
        heading = f"{self.ancestor_name} (all branches)" if self.include_branches else self.family_name
        app._text(surface, app._fitted_text(heading, fonts["title"], title_max_w), (rect.x + 48, rect.y + 18), fonts["title"], theme.TEXT)

        sub = f"Ancestor lineage: {self.ancestor_name}" if self.family_name != self.ancestor_name else "Founder lineage"
        if self.gens:
            sub += f" · Active Gen {self.gens[0]}–{self.gens[-1]}"
        app._text(surface, app._fitted_text(sub, fonts["small"], title_max_w), (rect.x + 48, rect.y + 48), fonts["small"], theme.SECONDARY)

        theme.draw_button(
            surface,
            self._back_rect,
            "Back",
            fonts["small"],
            icon="chevron_left",
            hover=self._back_rect.collidepoint(mouse),
        )
        sort_label = "Sort: Fitness" if self.sort_mode == "fitness" else "Sort: Gen"
        theme.draw_button(
            surface,
            self._sort_rect,
            sort_label,
            fonts["small"],
            hover=self._sort_rect.collidepoint(mouse),
        )
        if self._scope_rect.width > 0:
            theme.draw_button(
                surface,
                self._scope_rect,
                "Branches",
                fonts["small"],
                active=self.include_branches,
                hover=self._scope_rect.collidepoint(mouse),
            )
        if self._cryo_family_rect.width > 0:
            theme.draw_button(
                surface,
                self._cryo_family_rect,
                "Cryofreeze",
                fonts["small"],
                icon="cryo",
                hover=self._cryo_family_rect.collidepoint(mouse),
            )

        # KPI strip (4 cards)
        kpi_y = rect.y + 76
        kpi_rect = pygame.Rect(rect.x + 24, kpi_y, rect.width - 48, 72)
        theme.draw_panel(surface, kpi_rect, fill=theme.RAISED, radius=theme.RADIUS_CARD)
        success_rate = f"{self.successes}/{self.count} ({self.successes / self.count:.0%})" if self.count else "—"
        kpis = (
            ("Total members", str(self.count), theme.TEXT),
            ("Best / Median fit", f"{self.best.fitness:.1f} / {self.median_fitness:.1f}" if self.best else "—", theme.AMBER),
            ("Goal reached", success_rate, theme.GREEN if self.successes else theme.SECONDARY),
            ("Mean rays · Retained", f"{self.mean_rays:.1f} · {self.retained_count} ({self.protected_count} prot)", theme.TEXT),
        )
        cell_w = kpi_rect.width // len(kpis)
        for idx, (lbl, val, col) in enumerate(kpis):
            cx = kpi_rect.x + idx * cell_w + 18
            if idx:
                pygame.draw.line(surface, theme.EDGE, (kpi_rect.x + idx * cell_w, kpi_rect.y + 12), (kpi_rect.x + idx * cell_w, kpi_rect.bottom - 12), 1)
            app._text(surface, lbl, (cx, kpi_rect.y + 12), fonts["small"], theme.MUTED)
            app._text(surface, app._fitted_text(val, fonts["section"], cell_w - 28), (cx, kpi_rect.y + 36), fonts["section"], col)

        # Outcome breakdown bar with cleanly rounded outer corners + compact legend
        bar_y = kpi_rect.bottom + 10
        bar = pygame.Rect(rect.x + 24, bar_y, rect.width - 48, 8)
        pygame.draw.rect(surface, theme.BG, bar, border_radius=4)
        if self.count:
            sw = round(bar.width * self.successes / self.count)
            cw = round(bar.width * self.collisions / self.count)
            fw = round(bar.width * self.out_of_fuel / self.count)
            tw = max(0, bar.width - sw - cw - fw)
            segments = [
                (bar.x, sw, theme.GREEN),
                (bar.x + sw, cw, theme.CORAL),
                (bar.x + sw + cw, fw, theme.AMBER),
                (bar.right - tw, tw, theme.MUTED),
            ]
            non_zero = [(sx, width, col) for sx, width, col in segments if width > 0]
            for idx, (sx, width, col) in enumerate(non_zero):
                is_first = idx == 0
                is_last = idx == len(non_zero) - 1
                pygame.draw.rect(
                    surface,
                    col,
                    pygame.Rect(sx, bar.y, width, bar.height),
                    border_top_left_radius=4 if is_first else 0,
                    border_bottom_left_radius=4 if is_first else 0,
                    border_top_right_radius=4 if is_last else 0,
                    border_bottom_right_radius=4 if is_last else 0,
                )

        legend_y = bar.bottom + 6
        lx = rect.x + 24
        for lbl, count, col in (
            ("Goal", self.successes, theme.GREEN),
            ("Collision", self.collisions, theme.CORAL),
            ("Out of fuel", self.out_of_fuel, theme.AMBER),
            ("Timeout", self.timeouts, theme.MUTED),
        ):
            item_txt = f"{lbl} {count}"
            item_w = fonts["micro"].size(item_txt)[0]
            if lx + 12 + item_w > rect.right - 24:
                break
            theme.aa_circle(surface, col, (lx + 4, legend_y + 6), 3)
            app._text(surface, item_txt, (lx + 11, legend_y), fonts["micro"], theme.SECONDARY if count else theme.MUTED)
            lx += 11 + item_w + 16

        # Best & Worst spotlight cards side-by-side
        spot_y = legend_y + 20
        spot_h = 74
        spot_w = (rect.width - 48 - 16) // 2
        self._best_rect = pygame.Rect(rect.x + 24, spot_y, spot_w, spot_h)
        self._worst_rect = pygame.Rect(self._best_rect.right + 16, spot_y, rect.width - 48 - 16 - spot_w, spot_h)
        for box, tag, accent, member in (
            (self._best_rect, "Best member", theme.GREEN, self.best),
            (self._worst_rect, "Worst member", theme.CORAL, self.worst),
        ):
            hov = member is not None and box.collidepoint(mouse)
            theme.draw_panel(
                surface,
                box,
                fill=theme.HOVER if hov else theme.RAISED,
                radius=theme.RADIUS_CARD,
                border=accent if hov else theme.EDGE,
            )
            theme.aa_circle(surface, accent, (box.x + 16, box.y + 18), 4)
            app._text(surface, tag, (box.x + 28, box.y + 10), fonts["micro"], accent)
            if member is None:
                app._text(surface, "No members yet", (box.x + 16, box.y + 38), fonts["small"], theme.MUTED)
            else:
                fit_str = f"{member.fitness:.2f}"
                fit_img = fonts["metric"].render(fit_str, True, accent)
                chevron_x = box.right - 16
                fit_x = chevron_x - 16 - fit_img.get_width()
                text_max_w = max(60, fit_x - (box.x + 16) - 12)
                app._text(
                    surface,
                    app._fitted_text(f"G{member.generation:02d}-{member.candidate:02d} · {member.codename}", fonts["body"], text_max_w),
                    (box.x + 16, box.y + 30),
                    fonts["body"],
                    theme.TEXT,
                )
                meta = f"{member.outcome.value.title()} · {member.steps} steps · {len(member.genome.ray_angles)} rays · fuel {member.fuel_remaining:.1f}"
                app._text(surface, app._fitted_text(meta, fonts["small"], text_max_w), (box.x + 16, box.y + 51), fonts["small"], theme.SECONDARY)
                surface.blit(fit_img, (fit_x, box.centery - fit_img.get_height() // 2))
                icons.draw_icon(surface, "chevron_right", (chevron_x, box.centery), accent if hov else theme.MUTED)

        # Member grid header & scrollable list
        grid_top = spot_y + spot_h + 16
        ordered = self._ordered_members()
        self._search_rect = pygame.Rect(rect.right - 304, grid_top - 4, 280, 28)
        theme.draw_panel(surface, self._search_rect, fill=theme.BG, radius=theme.RADIUS_CONTROL,
                         border=theme.AMBER if self.search_active else theme.EDGE_LIGHT)
        search_text = self.search + ("|" if self.search_active else "") if self.search or self.search_active else "Search name, family, outcome, status"
        app._text(surface, app._fitted_text(search_text, fonts["small"], self._search_rect.width - 20),
                  (self._search_rect.x + 10, self._search_rect.y + 6), fonts["small"], theme.TEXT if self.search else theme.MUTED)
        label = f"Members {len(ordered)} / {self.count} - Click to inspect"
        app._text(surface, app._fitted_text(label, fonts["small"], self._search_rect.x - rect.x - 40), (rect.x + 24, grid_top + 2), fonts["small"], theme.SECONDARY)
        self._grid_rect = pygame.Rect(rect.x + 24, grid_top + 32, rect.width - 48, max(40, rect.bottom - 44 - (grid_top + 32)))
        app._text(surface, "Scroll or PgUp / PgDn - Home / End - Click scroll track to jump", (rect.x + 24, rect.bottom - 30), fonts["micro"], theme.MUTED)
        if not ordered:
            app._center_text(surface, "No matching specimens" if self.search else "No specimens recorded", self._grid_rect, fonts["body"], theme.SECONDARY)
        cols = self._column_count()
        rows = (len(ordered) + cols - 1) // cols
        content_height = rows * (self._card_height + self._gap) - (self._gap if rows else 0)
        self._max_scroll = max(0, content_height - self._grid_rect.height)
        self.scroll = max(0, min(self._max_scroll, self.scroll))
        self._cards = []
        self._card_cryo_hits = []

        old_clip = surface.get_clip()
        surface.set_clip(self._grid_rect)
        grid_w = self._grid_rect.width - (10 if self._max_scroll else 0)
        card_w = (grid_w - (cols - 1) * self._gap) // cols
        stride = self._card_height + self._gap
        first_index = (self.scroll // stride) * cols
        last_index = min(len(ordered), ((self.scroll + self._grid_rect.height - 1) // stride + 1) * cols)
        for index in range(first_index, last_index):
            result = ordered[index]
            row, col = divmod(index, cols)
            card = pygame.Rect(
                self._grid_rect.x + col * (card_w + self._gap),
                self._grid_rect.y + row * (self._card_height + self._gap) - self.scroll,
                card_w,
                self._card_height,
            )
            self._cards.append((card, result))
            if not card.colliderect(self._grid_rect):
                continue
            hov = card.collidepoint(mouse)
            if hov:
                app._draw_tooltip(surface, f"{result.codename} / {result.family_name} / G{result.generation}-C{result.candidate}", card, fonts)
            is_best = result is self.best
            is_worst = result is self.worst and self.count > 1
            m_color = family_color(result.family_name)
            border = theme.AMBER if hov else (theme.GREEN if is_best else (theme.CORAL if is_worst else theme.EDGE))
            theme.draw_panel(surface, card, fill=theme.HOVER if hov else theme.RAISED, radius=theme.RADIUS_CARD, border=border)

            # Mini detector glyph
            center = (card.right - 18, card.y + 20)
            for angle in result.genome.ray_angles:
                theme.aa_line(surface, m_color, center, (round(center[0] + cos(angle) * 10), round(center[1] + sin(angle) * 10)))
            theme.aa_circle(surface, m_color, center, 2)

            theme.aa_circle(surface, m_color, (card.x + 14, card.y + 15), 3)
            if self.on_cryofreeze_specimen is not None:
                cryo_r = pygame.Rect(card.right - 28, card.bottom - 28, 22, 22)
                self._card_cryo_hits.append((cryo_r, result))
                theme.draw_icon_button(surface, cryo_r, "cryo", hover=cryo_r.collidepoint(mouse), radius=theme.RADIUS_BADGE)
            app._text(surface, f"G{result.generation:02d}-C{result.candidate:02d}", (card.x + 23, card.y + 8), fonts["number_sm"], theme.TEXT)
            app._text(surface, app._fitted_text(result.codename, fonts["body"], card.width - 20), (card.x + 10, card.y + 30), fonts["body"], theme.TEXT)
            app._text(surface, f"{result.fitness:.2f} fit", (card.x + 10, card.y + 54), fonts["number"], theme.AMBER if is_best else theme.TEXT)
            out_col = theme.GREEN if result.outcome is Outcome.SUCCESS else (theme.CORAL if result.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL) else theme.SECONDARY)
            app._text(surface, app._fitted_text(f"{result.outcome.value.title()} · {len(result.genome.ray_angles)}r", fonts["small"], card.width - 20), (card.x + 10, card.y + 78), fonts["small"], out_col)
            status = self._status(result)
            st_col = theme.GREEN if status == "Protected" else (theme.AMBER if status == "Retained" else (theme.CORAL if status == "Evicted" else theme.MUTED))
            status_y = card.y + 100
            app._text(surface, status, (card.x + 10, status_y), fonts["micro"], st_col)
            if self.include_branches and result.family_name != self.ancestor_name:
                status_w = fonts["micro"].size(status)[0]
                avail_w = card.width - 20 - status_w - 8
                if avail_w >= 20:
                    b_lbl = app._fitted_text(short_family_name(result.family_name), fonts["micro"], avail_w)
                    b_w = fonts["micro"].size(b_lbl)[0]
                    app._text(surface, b_lbl, (card.right - b_w - 10, status_y), fonts["micro"], theme.MUTED)
        surface.set_clip(old_clip)

        if self._max_scroll:
            track = pygame.Rect(self._grid_rect.right - 4, self._grid_rect.y + 4, 4, self._grid_rect.height - 8)
            theme.draw_scrollbar(surface, track, self.scroll, self._grid_rect.height, content_height)
