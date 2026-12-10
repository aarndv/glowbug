"""Interactive phylogenetic Family Tree view across all evaluated generations."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, sin
import re

import pygame

from .families import family_color, short_family_name
from .family_view import FamilyView
from .simulation import Outcome
from .specimen_inspector import SpecimenInspector
from . import icons, theme


_GEN_CAND_RE = re.compile(r"\bG(\d+)-(\d+)\b")

_FILTER_OPTIONS: tuple[tuple[str, str], ...] = (
    ("all", "All"),
    ("active", "Active"),
    ("wins", "Wins"),
)


@dataclass
class FamilyNode:
    """Aggregated lineage statistics and tree links for one specimen family."""

    name: str
    parent_family: str | None
    origin_gen: int
    last_gen: int
    extant: bool
    is_immigrant: bool
    total_specimens: int
    peak_count: int
    latest_count: int
    best_fitness: float
    best_specimen: object | None
    successes: int
    sample_ray_angles: tuple[float, ...]
    color: tuple[int, int, int]
    children: list[FamilyNode] = field(default_factory=list)
    depth: int = 0


def _choose_tick_step(gen_span: int, px_per_gen: float, min_px: float = 54.0) -> int:
    """Choose a clean integer generation tick spacing for the X axis."""
    if gen_span <= 0 or px_per_gen <= 0:
        return 1
    raw = max(1.0, min_px / px_per_gen)
    for step in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if step >= raw:
            return step
    return max(1, int(round(raw / 1000.0)) * 1000)


def _build_family_tree(
    population_results: dict[int, list] | None,
) -> tuple[list[FamilyNode], dict[str, FamilyNode], list[FamilyNode], int, int]:
    """Reconstruct phylogenetic FamilyNode forest from population history.

    Returns ``(roots, nodes_by_name, dfs_ordered, min_gen, max_gen)``.
    """
    if not population_results:
        return [], {}, [], 1, 1

    non_empty_gens = sorted(gen for gen, items in population_results.items() if items)
    if not non_empty_gens:
        return [], {}, [], 1, 1

    min_gen = int(non_empty_gens[0])
    max_gen = int(non_empty_gens[-1])

    by_code: dict[str, object] = {}
    by_gen_cand: dict[tuple[int, int], object] = {}
    by_family: dict[str, list[object]] = {}

    for gen in non_empty_gens:
        for spec in population_results[gen]:
            code = str(getattr(spec, "codename", "") or "")
            if code:
                by_code[code] = spec
            spec_gen = int(getattr(spec, "generation", gen))
            spec_cand = int(getattr(spec, "candidate", 0))
            by_gen_cand[(spec_gen, spec_cand)] = spec
            fam = str(getattr(spec, "family_name", "") or "").strip() or "Unknown"
            by_family.setdefault(fam, []).append(spec)

    def _lookup_parent(parent_code: str) -> object | None:
        if not parent_code:
            return None
        found = by_code.get(parent_code)
        if found is not None:
            return found
        match = _GEN_CAND_RE.search(parent_code)
        if match:
            return by_gen_cand.get((int(match.group(1)), int(match.group(2))))
        return None

    nodes_by_name: dict[str, FamilyNode] = {}
    family_names = set(by_family.keys())

    for fam, specs in by_family.items():
        specs_chrono = sorted(
            specs,
            key=lambda r: (int(getattr(r, "generation", 0)), int(getattr(r, "candidate", 0))),
        )
        earliest = specs_chrono[0]
        gen_counts: dict[int, int] = {}
        for r in specs_chrono:
            g = int(getattr(r, "generation", 0))
            gen_counts[g] = gen_counts.get(g, 0) + 1

        origin_gen = min(gen_counts)
        last_gen = max(gen_counts)
        peak_count = max(gen_counts.values())
        latest_count = gen_counts.get(max_gen, 0)
        extant = latest_count > 0

        best_specimen = min(
            specs_chrono,
            key=lambda r: (
                -float(getattr(r, "fitness", 0.0)),
                int(getattr(r, "generation", 0)),
                int(getattr(r, "candidate", 0)),
            ),
        )
        best_fitness = float(getattr(best_specimen, "fitness", 0.0))
        successes = sum(getattr(r, "outcome", None) is Outcome.SUCCESS for r in specs_chrono)

        sample_angles: tuple[float, ...] = ()
        for candidate_spec in (best_specimen, earliest):
            genome = getattr(candidate_spec, "genome", None)
            angles = getattr(genome, "ray_angles", None)
            if angles:
                sample_angles = tuple(float(a) for a in angles)
                break

        parent_family: str | None = None
        parent_codes = getattr(earliest, "parent_codes", None)
        if parent_codes:
            p_spec = _lookup_parent(str(parent_codes[0]))
            if p_spec is not None:
                p_fam = str(getattr(p_spec, "family_name", "") or "").strip()
                if p_fam and p_fam != fam and p_fam in family_names:
                    parent_family = p_fam

        if parent_family is None and " / " in fam:
            legacy_parent = fam.partition(" / ")[0].strip()
            if legacy_parent and legacy_parent != fam and legacy_parent in family_names:
                parent_family = legacy_parent

        nodes_by_name[fam] = FamilyNode(
            name=fam,
            parent_family=parent_family,
            origin_gen=origin_gen,
            last_gen=last_gen,
            extant=extant,
            is_immigrant=False,
            total_specimens=len(specs_chrono),
            peak_count=peak_count,
            latest_count=latest_count,
            best_fitness=best_fitness,
            best_specimen=best_specimen,
            successes=successes,
            sample_ray_angles=sample_angles,
            color=family_color(fam),
        )

    # Guard against any cycles in parent_family links.
    for name, node in nodes_by_name.items():
        if node.parent_family is None:
            continue
        visited: set[str] = {name}
        cur = node
        while cur.parent_family is not None:
            p_name = cur.parent_family
            if p_name not in nodes_by_name or p_name in visited:
                cur.parent_family = None
                break
            visited.add(p_name)
            cur = nodes_by_name[p_name]

    # Attach children and mark immigrants.
    roots: list[FamilyNode] = []
    for node in nodes_by_name.values():
        node.is_immigrant = node.parent_family is None and node.origin_gen > 1
        if node.parent_family is not None and node.parent_family in nodes_by_name:
            nodes_by_name[node.parent_family].children.append(node)
        else:
            roots.append(node)

    def _sort_key(n: FamilyNode) -> tuple[int, float, str]:
        return (n.origin_gen, -n.best_fitness, n.name)

    roots.sort(key=_sort_key)
    ordered: list[FamilyNode] = []

    def _dfs(n: FamilyNode, depth: int) -> None:
        n.depth = depth
        ordered.append(n)
        n.children.sort(key=_sort_key)
        for child in n.children:
            _dfs(child, depth + 1)

    for root in roots:
        _dfs(root, 0)

    return roots, nodes_by_name, ordered, min_gen, max_gen


class FamilyTreeView:
    """Interactive full-content-area phylogenetic Family Tree UI."""

    def __init__(
        self,
        population_results: dict[int, list] | None,
        summaries: list | None = None,
        *,
        training_run=None,
        initial_family: str | None = None,
    ) -> None:
        self.population_results: dict[int, list] = population_results or {}
        self.summaries: list = list(summaries or ())
        self._summary_by_gen: dict[int, object] = {
            getattr(item, "generation", -1): item for item in self.summaries
        }
        self.training_run = training_run

        self.filter_mode: str = "all"  # "all", "active", "wins"
        self.search = ""
        self.generation_text = ""
        self.generation_filter: int | None = None
        self.show_ancestors = False
        self._input_focus: str | None = None
        self._replace_input = False
        self._search_rect = pygame.Rect(0, 0, 0, 0)
        self._generation_rect = pygame.Rect(0, 0, 0, 0)
        self._ancestors_rect = pygame.Rect(0, 0, 0, 0)
        self._clear_filters_rect = pygame.Rect(0, 0, 0, 0)
        self._scroll_track = pygame.Rect(0, 0, 0, 0)
        self.selected_family: str | None = initial_family
        self.scroll_y: int = 0
        self._max_scroll_y: int = 0
        self.pan_x: float = 0.0
        self.zoom_x: float = 1.0
        self._row_height: int = 30

        # Detail panel child-branch scroll state
        self._children_scroll: int = 0
        self._children_max_scroll: int = 0

        # Drag state for canvas pan
        self._dragging: bool = False
        self._drag_moved: bool = False
        self._drag_start: tuple[int, int] = (0, 0)
        self._drag_origin_pan_x: float = 0.0
        self._drag_origin_scroll_y: int = 0

        # Nested modals
        self.family_view: FamilyView | None = None
        self.inspector: SpecimenInspector | None = None

        # Cached tree data
        self._roots: list[FamilyNode] = []
        self._nodes_by_name: dict[str, FamilyNode] = {}
        self._all_ordered: list[FamilyNode] = []
        self._visible_nodes: list[FamilyNode] = []
        self._min_gen: int = 1
        self._max_gen: int = 1

        # Cached interactive rects from draw()
        self._back_rect = pygame.Rect(0, 0, 0, 0)
        self._filter_rects: dict[str, pygame.Rect] = {}
        self._zoom_in_rect = pygame.Rect(0, 0, 0, 0)
        self._zoom_out_rect = pygame.Rect(0, 0, 0, 0)
        self._zoom_reset_rect = pygame.Rect(0, 0, 0, 0)
        self._canvas_rect = pygame.Rect(0, 0, 0, 0)
        self._rows_rect = pygame.Rect(0, 0, 0, 0)
        self._timeline_rect = pygame.Rect(0, 0, 0, 0)
        self._row_hits: list[tuple[pygame.Rect, str]] = []
        self._parent_link_rect = pygame.Rect(0, 0, 0, 0)
        self._parent_link_target: str | None = None
        self._children_list_rect = pygame.Rect(0, 0, 0, 0)
        self._child_link_hits: list[tuple[pygame.Rect, str]] = []
        self._view_family_rect = pygame.Rect(0, 0, 0, 0)
        self._view_lineage_rect = pygame.Rect(0, 0, 0, 0)
        self._inspect_best_rect = pygame.Rect(0, 0, 0, 0)
        self._cryo_best_rect = pygame.Rect(0, 0, 0, 0)
        self._cryo_family_rect = pygame.Rect(0, 0, 0, 0)
        self._export_csv_rect = pygame.Rect(0, 0, 0, 0)
        self.on_cryofreeze_specimen = None
        self.on_cryofreeze_group = None
        self.on_export_lineage = None

        self._rebuild_tree()

    def refresh(
        self,
        population_results: dict[int, list] | None,
        summaries: list | None = None,
    ) -> None:
        """Refresh tree data in place while preserving selection, filter, and viewport."""
        self.population_results = population_results or {}
        if summaries is not None:
            self.summaries = list(summaries)
            self._summary_by_gen = {
                getattr(item, "generation", -1): item for item in self.summaries
            }
        self._rebuild_tree()

    def _rebuild_tree(self) -> None:
        (
            self._roots,
            self._nodes_by_name,
            self._all_ordered,
            self._min_gen,
            self._max_gen,
        ) = _build_family_tree(self.population_results)
        self._families_by_generation = {
            gen: {r.family_name for r in results}
            for gen, results in self.population_results.items()
        }
        self._detector_scale = max((max(node.best_specimen.genome.effective_ray_lengths(node.best_specimen.sensor_config.ray_length), default=1.0)
                                   for node in self._all_ordered if node.best_specimen is not None), default=1.0)
        self._rebuild_visible()

    def _rebuild_visible(self) -> None:
        query = self.search.strip().casefold()
        generation_names = self._families_by_generation.get(self.generation_filter, set())
        keep: set[str] = set()
        for node in self._all_ordered:
            match = (self.filter_mode == "all" or
                     (node.extant if self.filter_mode == "active" else node.successes > 0))
            if (match and (not query or query in node.name.casefold())
                    and (self.generation_filter is None or node.name in generation_names)):
                keep.add(node.name)
        self._match_count = len(keep)
        if self.show_ancestors:
            for name in tuple(keep):
                node = self._nodes_by_name[name]
                while node.parent_family and node.parent_family not in keep:
                    node = self._nodes_by_name[node.parent_family]
                    keep.add(node.name)
        self._visible_nodes = [n for n in self._all_ordered if n.name in keep]
        self._row_index_by_name = {node.name: idx for idx, node in enumerate(self._visible_nodes)}

        visible_names = {n.name for n in self._visible_nodes}
        if self.selected_family not in visible_names:
            self.selected_family = self._visible_nodes[0].name if self._visible_nodes else None
            self._children_scroll = 0

    def _selected_node(self) -> FamilyNode | None:
        if self.selected_family is None:
            return None
        return self._nodes_by_name.get(self.selected_family)

    def _select_family(self, name: str, *, ensure_visible: bool = True) -> None:
        if name not in self._nodes_by_name:
            return
        if not any(n.name == name for n in self._visible_nodes):
            self.filter_mode = "all"
            self.search = self.generation_text = ""
            self.generation_filter = None
            self._rebuild_visible()
        self.selected_family = name
        self._children_scroll = 0
        if ensure_visible:
            self._ensure_selected_visible()

    def _ensure_selected_visible(self) -> None:
        if self.selected_family is None or self._rows_rect.height <= 0:
            return
        for idx, node in enumerate(self._visible_nodes):
            if node.name == self.selected_family:
                top = idx * self._row_height
                bottom = top + self._row_height
                if top < self.scroll_y:
                    self.scroll_y = top
                elif bottom > self.scroll_y + self._rows_rect.height - 12:
                    self.scroll_y = max(0, bottom - (self._rows_rect.height - 12))
                maximum = max(0, len(self._visible_nodes) * self._row_height + 12 - self._rows_rect.height)
                self.scroll_y = max(0, min(maximum, self.scroll_y))
                self._reveal_generation(node.origin_gen)
                break

    def _reveal_generation(self, generation: int, *, center: bool = False) -> None:
        if self._timeline_rect.width <= 0:
            return
        px_per_gen, max_pan, left_pad = self._compute_x_scale(self._timeline_rect.width)
        x = left_pad + (generation - self._min_gen) * px_per_gen
        if center or x - self.pan_x < 0 or x - self.pan_x > self._timeline_rect.width:
            self.pan_x = max(0., min(max_pan, x - self._timeline_rect.width / 2))

    def _set_input_focus(self, field: str | None) -> None:
        self._input_focus = field
        self._replace_input = False
        if field is None:
            pygame.key.stop_text_input()
        else:
            pygame.key.start_text_input()

    def _apply_generation_filter(self) -> None:
        self.generation_filter = (max(self._min_gen, min(self._max_gen, int(self.generation_text)))
                                  if self.generation_text else None)
        self.generation_text = str(self.generation_filter) if self.generation_filter is not None else ""
        self.scroll_y = 0
        self._rebuild_visible()
        if self.generation_filter is not None:
            self.zoom_x = max(4., self.zoom_x)
            self._reveal_generation(self.generation_filter, center=True)
        else:
            self._reset_view()

    def _clear_filters(self) -> None:
        self.search = self.generation_text = ""
        self.generation_filter = None
        self.show_ancestors = False
        self.scroll_y = 0
        self._reset_view()
        self._rebuild_visible()

    def _selection_status(self, result) -> str:
        summary = self._summary_by_gen.get(getattr(result, "generation", -1))
        if summary is None:
            return "Not selected yet"
        cand = getattr(result, "candidate", None)
        if cand in getattr(summary, "protected_candidates", ()):
            return "Protected"
        return "Retained" if cand in getattr(summary, "survivor_candidates", ()) else "Evicted"

    def _open_family_view(self, node: FamilyNode, *, include_branches: bool) -> None:
        self.family_view = FamilyView(
            node.name,
            self.population_results,
            self.summaries,
            include_branches=include_branches,
            on_cryofreeze_group=self.on_cryofreeze_group,
            on_cryofreeze_specimen=self.on_cryofreeze_specimen,
        )

    def _open_inspector(self, specimen) -> None:
        if specimen is None:
            return
        self.inspector = SpecimenInspector(
            specimen,
            0,
            self._selection_status(specimen),
            population_results=self.population_results,
            summaries=self.summaries,
            training_run=self.training_run,
            on_cryofreeze=self.on_cryofreeze_specimen,
            on_cryofreeze_group=self.on_cryofreeze_group,
        )

    def _zoom_by(self, factor: float, anchor_x: int | None = None) -> None:
        old_zoom = self.zoom_x
        new_zoom = max(0.5, min(12.0, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-6:
            return
        if anchor_x is not None and self._rows_rect.width > 0:
            rel_x = anchor_x - (self._rows_rect.x + 18)
            world_x = (rel_x + self.pan_x) / old_zoom
            self.pan_x = max(0.0, world_x * new_zoom - rel_x)
        else:
            self.pan_x = max(0.0, self.pan_x * (new_zoom / old_zoom))
        self.zoom_x = new_zoom

    def _reset_view(self) -> None:
        self.zoom_x = 1.0
        self.pan_x = 0.0

    def update(self, elapsed: float) -> None:
        if self.inspector is not None:
            self.inspector.update(elapsed)

    def handle_event(self, event: pygame.event.Event, layout) -> bool:
        """Handle input; return True when FamilyTreeView should close."""
        del layout
        if self.inspector is not None:
            if self.inspector.handle_event(event):
                self.inspector = None
            return False

        if self.family_view is not None:
            if self.family_view.handle_event(event):
                self.family_view = None
            elif self.family_view.selected_specimen is not None:
                spec = self.family_view.selected_specimen
                self.family_view.selected_specimen = None
                self._open_inspector(spec)
            return False

        if event.type == pygame.TEXTINPUT and self._input_focus:
            field = "search" if self._input_focus == "search" else "generation_text"
            value = "" if self._replace_input else getattr(self, field)
            text = event.text if field == "search" else "".join(c for c in event.text if c in "0123456789")
            setattr(self, field, (value + text)[:80 if field == "search" else 6])
            self._replace_input = False
            if field == "search":
                self.scroll_y = 0
                self._rebuild_visible()
            return False

        if event.type == pygame.KEYDOWN:
            if self._input_focus:
                if event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                    field = self._input_focus
                    if field == "generation":
                        self._apply_generation_filter()
                    self._set_input_focus(("generation" if field == "search" else "search") if event.key == pygame.K_TAB else None)
                elif event.key == pygame.K_a and getattr(event, "mod", 0) & pygame.KMOD_CTRL:
                    self._replace_input = True
                elif event.key == pygame.K_BACKSPACE:
                    field = "search" if self._input_focus == "search" else "generation_text"
                    setattr(self, field, "" if self._replace_input else getattr(self, field)[:-1])
                    self._replace_input = False
                    if field == "search":
                        self.scroll_y = 0
                        self._rebuild_visible()
                return False
            if event.key == pygame.K_f and getattr(event, "mod", 0) & pygame.KMOD_CTRL:
                self._set_input_focus("search")
                return False
            if event.key == pygame.K_ESCAPE:
                return True
            if event.key in (pygame.K_HOME, pygame.K_END, pygame.K_PAGEUP, pygame.K_PAGEDOWN) and self._visible_nodes:
                idx = self._row_index_by_name.get(self.selected_family, 0)
                page = max(1, self._rows_rect.height // self._row_height - 1)
                target = (0 if event.key == pygame.K_HOME else len(self._visible_nodes) - 1
                          if event.key == pygame.K_END else idx + (page if event.key == pygame.K_PAGEDOWN else -page))
                self._select_family(self._visible_nodes[max(0, min(len(self._visible_nodes) - 1, target))].name)
                return False
            if event.key in (pygame.K_UP, pygame.K_DOWN) and self._visible_nodes:
                names = [n.name for n in self._visible_nodes]
                try:
                    idx = names.index(self.selected_family) if self.selected_family else 0
                except ValueError:
                    idx = 0
                delta = -1 if event.key == pygame.K_UP else 1
                next_idx = max(0, min(len(names) - 1, idx + delta))
                self._select_family(names[next_idx], ensure_visible=True)
                return False
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                node = self._selected_node()
                if node is not None:
                    self._open_family_view(node, include_branches=False)
                return False
            if event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self._zoom_by(1.25)
                return False
            if event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self._zoom_by(1.0 / 1.25)
                return False
            if event.key in (pygame.K_0, pygame.K_KP0):
                self._reset_view()
                return False

        elif event.type == pygame.MOUSEWHEEL:
            mouse = pygame.mouse.get_pos()
            if self._children_list_rect.collidepoint(mouse) and self._children_max_scroll > 0:
                self._children_scroll = max(
                    0,
                    min(self._children_max_scroll, self._children_scroll - event.y * 28),
                )
                return False
            if self._canvas_rect.collidepoint(mouse):
                mods = pygame.key.get_mods()
                if mods & pygame.KMOD_CTRL:
                    self._zoom_by(1.2 if event.y > 0 else 1.0 / 1.2, anchor_x=mouse[0])
                elif mods & pygame.KMOD_SHIFT or event.x:
                    self.pan_x = max(0., self.pan_x - (event.x or event.y) * 60.)
                else:
                    self.scroll_y = max(
                        0,
                        min(self._max_scroll_y, self.scroll_y - event.y * self._row_height * 2),
                    )
                return False

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            field = ("search" if self._search_rect.collidepoint(pos) else
                     "generation" if self._generation_rect.collidepoint(pos) else None)
            if self._input_focus == "generation" and field != "generation":
                self._apply_generation_filter()
            self._set_input_focus(field)
            if field:
                return False
            if self._clear_filters_rect.collidepoint(pos):
                self._clear_filters()
                return False
            if self._ancestors_rect.collidepoint(pos):
                self.show_ancestors = not self.show_ancestors
                self.scroll_y = 0
                self._rebuild_visible()
                return False
            if self._max_scroll_y and self._scroll_track.inflate(12, 0).collidepoint(pos):
                fraction = (pos[1] - self._scroll_track.y) / max(1, self._scroll_track.height)
                self.scroll_y = round(max(0., min(1., fraction)) * self._max_scroll_y)
                return False
            if self._back_rect.collidepoint(pos):
                return True
            if self.on_export_lineage is not None and self._export_csv_rect.width > 0 and self._export_csv_rect.collidepoint(pos):
                self.on_export_lineage("csv")
                return False
            for mode, frect in self._filter_rects.items():
                if frect.collidepoint(pos):
                    if self.filter_mode != mode:
                        self.filter_mode = mode
                        self.scroll_y = 0
                        self._rebuild_visible()
                    return False
            if self._zoom_in_rect.collidepoint(pos):
                self._zoom_by(1.25)
                return False
            if self._zoom_out_rect.collidepoint(pos):
                self._zoom_by(1.0 / 1.25)
                return False
            if self._zoom_reset_rect.collidepoint(pos):
                self._reset_view()
                return False

            node = self._selected_node()
            if node is not None:
                if self._parent_link_target and self._parent_link_rect.collidepoint(pos):
                    self._select_family(self._parent_link_target, ensure_visible=True)
                    return False
                if self._children_list_rect.collidepoint(pos):
                    for crect, cname in self._child_link_hits:
                        if crect.collidepoint(pos):
                            self._select_family(cname, ensure_visible=True)
                            return False
                if self._view_family_rect.width > 0 and self._view_family_rect.collidepoint(pos):
                    self._open_family_view(node, include_branches=False)
                    return False
                if self._view_lineage_rect.width > 0 and self._view_lineage_rect.collidepoint(pos):
                    self._open_family_view(node, include_branches=True)
                    return False
                if (
                    node.best_specimen is not None
                    and self._inspect_best_rect.width > 0
                    and self._inspect_best_rect.collidepoint(pos)
                ):
                    self._open_inspector(node.best_specimen)
                    return False
                if (
                    self.on_cryofreeze_specimen is not None
                    and node.best_specimen is not None
                    and self._cryo_best_rect.width > 0
                    and self._cryo_best_rect.collidepoint(pos)
                ):
                    self.on_cryofreeze_specimen(node.best_specimen)
                    return False
                if (
                    self.on_cryofreeze_group is not None
                    and self._cryo_family_rect.width > 0
                    and self._cryo_family_rect.collidepoint(pos)
                ):
                    members = [
                        r
                        for gen in sorted(self.population_results)
                        for r in self.population_results[gen]
                        if getattr(r, "family_name", "") == node.name
                    ]
                    if members:
                        self.on_cryofreeze_group(members, node.name)
                    return False

            if self._canvas_rect.collidepoint(pos):
                self._dragging = True
                self._drag_moved = False
                self._drag_start = pos
                self._drag_origin_pan_x = self.pan_x
                self._drag_origin_scroll_y = self.scroll_y
                return False

        elif event.type == pygame.MOUSEMOTION and self._dragging:
            dx = event.pos[0] - self._drag_start[0]
            dy = event.pos[1] - self._drag_start[1]
            if not self._drag_moved and (abs(dx) > 4 or abs(dy) > 4):
                self._drag_moved = True
            if self._drag_moved:
                self.pan_x = max(0.0, self._drag_origin_pan_x - dx)
                self.scroll_y = max(
                    0,
                    min(self._max_scroll_y, int(self._drag_origin_scroll_y - dy)),
                )
            return False

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self._dragging:
            was_moved = self._drag_moved
            self._dragging = False
            self._drag_moved = False
            if not was_moved and self._rows_rect.collidepoint(event.pos):
                for rrect, fname in self._row_hits:
                    if rrect.collidepoint(event.pos):
                        self._select_family(fname, ensure_visible=False)
                        return False

        return False

    def _compute_x_scale(self, plot_width: int) -> tuple[float, float, int]:
        """Return ``(px_per_gen, max_pan_x, left_pad)`` for the timeline plot."""
        left_pad = 18
        right_label_pad = 18
        usable_w = max(80, plot_width - left_pad - right_label_pad)
        gen_span = max(1, self._max_gen - self._min_gen)
        px_per_gen = (usable_w / gen_span) * self.zoom_x
        total_span_w = gen_span * px_per_gen + left_pad + right_label_pad
        max_pan_x = max(0.0, total_span_w - plot_width)
        return px_per_gen, max_pan_x, left_pad

    def draw(
        self,
        surface: pygame.Surface,
        layout,
        fonts: dict,
        mouse: tuple[int, int],
        focus=None,
    ) -> None:
        from .app import _draw_tooltip, _fitted_text, _text

        modal_open = self.family_view is not None or self.inspector is not None
        eff_mouse = (-1, -1) if modal_open else mouse

        rect = layout.content_rect
        theme.draw_panel(surface, rect, fill=theme.SURFACE, radius=theme.RADIUS_PANEL)

        # --- Header bar (right-to-left controls) ---
        btn_y = rect.y + 18
        self._back_rect = pygame.Rect(rect.right - 20 - 88, btn_y, 88, theme.CONTROL_HEIGHT)
        self._zoom_reset_rect = pygame.Rect(self._back_rect.x - 10 - 44, btn_y, 44, theme.CONTROL_HEIGHT)
        self._zoom_in_rect = pygame.Rect(self._zoom_reset_rect.x - 4 - theme.ICON_BTN_SIZE, btn_y, theme.ICON_BTN_SIZE, theme.CONTROL_HEIGHT)
        self._zoom_out_rect = pygame.Rect(self._zoom_in_rect.x - 4 - theme.ICON_BTN_SIZE, btn_y, theme.ICON_BTN_SIZE, theme.CONTROL_HEIGHT)

        seg_item_w = 58
        seg_w = seg_item_w * len(_FILTER_OPTIONS) + 6
        seg_rect = pygame.Rect(self._zoom_out_rect.x - 12 - seg_w, btn_y, seg_w, theme.CONTROL_HEIGHT)
        if self.on_export_lineage is not None:
            self._export_csv_rect = pygame.Rect(seg_rect.x - 10 - 94, btn_y, 94, theme.CONTROL_HEIGHT)
            theme.draw_button(
                surface,
                self._export_csv_rect,
                "Export",
                fonts["small"],
                icon="export",
                hover=self._export_csv_rect.collidepoint(eff_mouse),
            )
            title_right_limit = self._export_csv_rect.x
        else:
            self._export_csv_rect = pygame.Rect(0, 0, 0, 0)
            title_right_limit = seg_rect.x

        # Title & summary stats
        title_x = rect.x + 20
        title_max_w = max(100, title_right_limit - title_x - 16)
        icons.draw_icon(surface, "tree", (title_x + 10, rect.y + 30), theme.AMBER)
        _text(
            surface,
            _fitted_text("Family tree", fonts["title"], max(60, title_max_w - 26)),
            (title_x + 26, rect.y + 16),
            fonts["title"],
            theme.TEXT,
        )

        n_total = len(self._all_ordered)
        n_founders = sum(1 for n in self._roots if not n.is_immigrant)
        n_immigrants = sum(1 for n in self._roots if n.is_immigrant)
        n_active = sum(1 for n in self._all_ordered if n.extant)
        stats_parts = [f"{n_total} families", f"{n_founders} founders", f"{n_active} active"]
        if n_immigrants:
            stats_parts.append(f"{n_immigrants} immigrants")
        if self._all_ordered:
            stats_parts.append(f"G{self._min_gen}–G{self._max_gen}")
        _text(
            surface,
            _fitted_text(" · ".join(stats_parts), fonts["small"], title_max_w),
            (title_x + 26, rect.y + 46),
            fonts["small"],
            theme.SECONDARY,
        )

        # Filter segmented control
        theme.draw_segmented_track(surface, seg_rect, radius=theme.RADIUS_CONTROL + 2)
        self._filter_rects = {}
        for idx, (mode, label_txt) in enumerate(_FILTER_OPTIONS):
            item_rect = pygame.Rect(seg_rect.x + 3 + idx * seg_item_w, seg_rect.y + 3, seg_item_w, seg_rect.height - 6)
            self._filter_rects[mode] = item_rect
            theme.draw_segmented_item(
                surface,
                item_rect,
                label_txt,
                fonts["small"],
                active=self.filter_mode == mode,
                hover=item_rect.collidepoint(eff_mouse),
            )

        # Zoom controls & Back button
        theme.draw_icon_button(
            surface,
            self._zoom_out_rect,
            "zoom_out",
            hover=self._zoom_out_rect.collidepoint(eff_mouse),
            enabled=self.zoom_x > 0.51,
        )
        theme.draw_icon_button(
            surface,
            self._zoom_in_rect,
            "zoom_in",
            hover=self._zoom_in_rect.collidepoint(eff_mouse),
            enabled=self.zoom_x < 11.99,
        )
        theme.draw_button(
            surface,
            self._zoom_reset_rect,
            "Fit",
            fonts["micro"],
            hover=self._zoom_reset_rect.collidepoint(eff_mouse),
            active=abs(self.zoom_x - 1.0) > 0.01 or self.pan_x > 1.0,
        )
        theme.draw_button(
            surface,
            self._back_rect,
            "Back",
            fonts["small"],
            icon="chevron_left",
            hover=self._back_rect.collidepoint(eff_mouse),
            focus=focus == ("training", "family_tree_back"),
        )

        if not modal_open:
            if self._zoom_out_rect.collidepoint(eff_mouse):
                _draw_tooltip(surface, "Zoom out (-)", self._zoom_out_rect, fonts)
            elif self._zoom_in_rect.collidepoint(eff_mouse):
                _draw_tooltip(surface, "Zoom in (+)", self._zoom_in_rect, fonts)
            elif self._zoom_reset_rect.collidepoint(eff_mouse):
                _draw_tooltip(surface, "Fit all generations (0)", self._zoom_reset_rect, fonts)

        divider_y = rect.y + 72
        pygame.draw.line(surface, theme.EDGE, (rect.x + 20, divider_y), (rect.right - 20, divider_y), 1)

        # Search and generation filters stay visible above the scrolling tree.
        toolbar_y = divider_y + 10
        search_w = min(320, max(180, (rect.width - 40) // 3))
        self._search_rect = pygame.Rect(rect.x + 20, toolbar_y, search_w, 32)
        self._generation_rect = pygame.Rect(self._search_rect.right + 10, toolbar_y, 142, 32)
        self._ancestors_rect = pygame.Rect(self._generation_rect.right + 10, toolbar_y, 128, 32)
        self._clear_filters_rect = pygame.Rect(self._ancestors_rect.right + 8, toolbar_y, 62, 32)
        for field, field_rect, value, placeholder in (
            ("search", self._search_rect, self.search, "Search family (Ctrl+F)"),
            ("generation", self._generation_rect, self.generation_text, "all"),
        ):
            focused = self._input_focus == field
            theme.draw_panel(surface, field_rect, fill=theme.BG, radius=theme.RADIUS_CONTROL,
                             border=theme.AMBER if focused else theme.EDGE_LIGHT)
            text = (value + "|") if focused else (value or placeholder)
            if field == "generation":
                text = "At gen: " + text
            _text(surface, _fitted_text(text, fonts["small"], field_rect.width - 20),
                  (field_rect.x + 10, field_rect.y + 8), fonts["small"],
                  theme.TEXT if value or focused else theme.MUTED)
        theme.draw_button(surface, self._ancestors_rect, "Ancestors", fonts["small"],
                          active=self.show_ancestors, hover=self._ancestors_rect.collidepoint(eff_mouse))
        theme.draw_button(surface, self._clear_filters_rect, "Clear", fonts["small"],
                          hover=self._clear_filters_rect.collidepoint(eff_mouse))
        count = f"{self._match_count} / {n_total} families"
        if len(self._visible_nodes) > self._match_count:
            count += f" (+{len(self._visible_nodes) - self._match_count} ancestors)"
        _text(surface, _fitted_text(count, fonts["micro"], rect.right - 20 - self._clear_filters_rect.right - 12),
              (self._clear_filters_rect.right + 12, toolbar_y + 10), fonts["micro"], theme.SECONDARY)
        if not modal_open:
            if self._generation_rect.collidepoint(eff_mouse):
                _draw_tooltip(surface, "Families present at this generation. Enter to apply; blank shows all generations.", self._generation_rect, fonts)
            elif self._ancestors_rect.collidepoint(eff_mouse):
                _draw_tooltip(surface, "Include ancestors of matching families for lineage context", self._ancestors_rect, fonts)
            elif self._search_rect.collidepoint(eff_mouse):
                _draw_tooltip(surface, "Search by family name. Home/End and PgUp/PgDn navigate rows; Shift+wheel pans time.", self._search_rect, fonts)

        # --- Split body: Left ~70% timeline canvas, Right ~30% detail panel ---
        body_y = toolbar_y + 44
        body_h = max(120, rect.bottom - 16 - body_y)
        body_w = max(240, rect.width - 40)
        gap = 14
        detail_w = min(340, max(260, int(body_w * 0.30)))
        if body_w - detail_w - gap < 220:
            detail_w = max(200, body_w // 3)
        canvas_w = max(180, body_w - detail_w - gap)

        self._canvas_rect = pygame.Rect(rect.x + 20, body_y, canvas_w, body_h)
        detail_rect = pygame.Rect(self._canvas_rect.right + gap, body_y, detail_w, body_h)

        self._draw_timeline_canvas(surface, self._canvas_rect, fonts, eff_mouse)
        self._draw_detail_panel(surface, detail_rect, fonts, eff_mouse)

        # --- Nested modals ---
        if self.family_view is not None:
            self.family_view.draw(surface, fonts, (-1, -1) if self.inspector is not None else mouse)
        if self.inspector is not None:
            self.inspector.draw(surface, fonts, mouse)

    def _draw_timeline_canvas(
        self,
        surface: pygame.Surface,
        canvas_rect: pygame.Rect,
        fonts: dict,
        mouse: tuple[int, int],
    ) -> None:
        from .app import _fitted_text, _text

        theme.draw_panel(surface, canvas_rect, fill=theme.BG, radius=theme.RADIUS_CARD, border=theme.EDGE)

        axis_h = 28
        axis_rect = pygame.Rect(canvas_rect.x + 1, canvas_rect.y + 1, canvas_rect.width - 2, axis_h)
        self._rows_rect = pygame.Rect(
            canvas_rect.x + 1,
            axis_rect.bottom,
            canvas_rect.width - 2,
            max(40, canvas_rect.height - axis_h - 2),
        )

        # Top generation ruler background
        pygame.draw.rect(
            surface,
            theme.SURFACE,
            axis_rect,
            border_top_left_radius=theme.RADIUS_CARD - 1,
            border_top_right_radius=theme.RADIUS_CARD - 1,
        )
        pygame.draw.line(surface, theme.EDGE, (axis_rect.x, axis_rect.bottom - 1), (axis_rect.right, axis_rect.bottom - 1), 1)

        label_width = min(256, max(152, self._rows_rect.width // 3))
        timeline_rect = pygame.Rect(self._rows_rect.x + label_width, self._rows_rect.y,
                                    self._rows_rect.width - label_width - 10, self._rows_rect.height)
        self._timeline_rect = timeline_rect
        px_per_gen, max_pan_x, left_pad = self._compute_x_scale(timeline_rect.width)
        self.pan_x = max(0.0, min(max_pan_x, self.pan_x))

        def x_for_gen(g: int) -> int:
            return int(round(timeline_rect.x + left_pad + (g - self._min_gen) * px_per_gen - self.pan_x))

        # Tick marks and vertical gridlines
        gen_span = max(1, self._max_gen - self._min_gen)
        step = _choose_tick_step(gen_span, px_per_gen)
        ticks: list[int] = [self._min_gen]
        first_mult = ((self._min_gen // step) + 1) * step
        g = first_mult
        while g <= self._max_gen:
            if g != self._min_gen:
                ticks.append(g)
            g += step
        if self._max_gen != ticks[-1] and (x_for_gen(self._max_gen) - x_for_gen(ticks[-1])) >= 34:
            ticks.append(self._max_gen)

        old_clip = surface.get_clip()
        surface.set_clip(pygame.Rect(timeline_rect.x, axis_rect.y, timeline_rect.width, axis_rect.height))
        for tick_g in ticks:
            tx = x_for_gen(tick_g)
            if axis_rect.x - 20 <= tx <= axis_rect.right + 20:
                pygame.draw.line(surface, theme.EDGE_LIGHT, (tx, axis_rect.bottom - 5), (tx, axis_rect.bottom - 1), 1)
                lbl = f"G{tick_g}"
                lbl_w = fonts["micro"].size(lbl)[0]
                _text(surface, lbl, (tx - lbl_w // 2, axis_rect.y + 6), fonts["micro"], theme.MUTED)
        surface.set_clip(old_clip)

        # Rows scroll metrics
        content_height = len(self._visible_nodes) * self._row_height + 12
        self._max_scroll_y = max(0, content_height - self._rows_rect.height)
        self.scroll_y = max(0, min(self._max_scroll_y, self.scroll_y))
        self._row_hits = []

        surface.set_clip(self._rows_rect)

        # Vertical gridlines in rows viewport
        grid_col = theme.blend(theme.BG, theme.EDGE, 0.45)
        for tick_g in ticks:
            tx = x_for_gen(tick_g)
            if self._rows_rect.x <= tx <= self._rows_rect.right:
                pygame.draw.line(surface, grid_col, (tx, self._rows_rect.y), (tx, self._rows_rect.bottom), 1)

        if not self._visible_nodes:
            empty_msg = (
                "No families recorded yet."
                if not self._all_ordered
                else "No matching families. Clear search or change the generation."
            )
            _text(
                surface,
                empty_msg,
                (self._rows_rect.x + 20, self._rows_rect.y + 24),
                fonts["body"],
                theme.MUTED,
            )
            surface.set_clip(old_clip)
            return

        row_index_by_name = self._row_index_by_name
        scrollbar_pad = 10 if self._max_scroll_y > 0 else 4

        def row_cy(idx: int) -> int:
            return self._rows_rect.y + 6 + idx * self._row_height - self.scroll_y + self._row_height // 2

        # Pass 1: Row highlights and hit rects
        for idx, node in enumerate(self._visible_nodes):
            ry = self._rows_rect.y + 6 + idx * self._row_height - self.scroll_y
            row_rect = pygame.Rect(
                self._rows_rect.x + 4,
                ry,
                self._rows_rect.width - 4 - scrollbar_pad,
                self._row_height - 2,
            )
            self._row_hits.append((row_rect, node.name))
            if not row_rect.colliderect(self._rows_rect):
                continue

            is_selected = node.name == self.selected_family
            is_hovered = row_rect.collidepoint(mouse)
            if is_selected:
                fill = theme.blend(theme.BG, node.color, 0.16)
                pygame.draw.rect(surface, fill, row_rect, border_radius=theme.RADIUS_BADGE)
                pygame.draw.rect(
                    surface,
                    theme.blend(theme.EDGE, node.color, 0.55),
                    row_rect,
                    width=1,
                    border_radius=theme.RADIUS_BADGE,
                )
                pygame.draw.rect(
                    surface,
                    node.color,
                    pygame.Rect(row_rect.x, row_rect.y + 3, 3, row_rect.height - 6),
                    border_radius=2,
                )
            elif is_hovered:
                pygame.draw.rect(
                    surface,
                    theme.blend(theme.BG, theme.HOVER, 0.6),
                    row_rect,
                    border_radius=theme.RADIUS_BADGE,
                )

        surface.set_clip(timeline_rect)

        # Pass 2: L-shaped phylogenetic connectors
        for idx, node in enumerate(self._visible_nodes):
            if not node.parent_family or node.parent_family not in row_index_by_name:
                continue
            p_idx = row_index_by_name[node.parent_family]
            p_node = self._nodes_by_name[node.parent_family]
            y_parent = row_cy(p_idx)
            y_child = row_cy(idx)
            if max(y_parent, y_child) < self._rows_rect.y - 4 or min(y_parent, y_child) > self._rows_rect.bottom + 4:
                continue

            x_child = x_for_gen(node.origin_gen)
            x_parent_origin = x_for_gen(p_node.origin_gen)
            elbow_offset = min(12, max(5, int(px_per_gen * 0.35))) if node.origin_gen > p_node.origin_gen else 0
            x_branch = max(x_parent_origin, x_child - elbow_offset)

            related = node.name == self.selected_family or node.parent_family == self.selected_family
            conn_col = theme.blend(theme.BG, node.color, 0.72 if related else 0.42)
            line_w = 2 if related else 1

            pygame.draw.line(surface, conn_col, (x_branch, y_parent), (x_branch, y_child), line_w)
            if x_child != x_branch:
                pygame.draw.line(surface, conn_col, (x_branch, y_child), (x_child, y_child), line_w)
            theme.aa_circle(surface, conn_col, (x_branch, y_parent), 2)

        # Pass 3: Lifespan bars, origin nodes, and labels
        for idx, node in enumerate(self._visible_nodes):
            cy = row_cy(idx)
            if cy + self._row_height < self._rows_rect.y or cy - self._row_height > self._rows_rect.bottom:
                continue

            x0 = x_for_gen(node.origin_gen)
            x1 = x_for_gen(node.last_gen)
            is_selected = node.name == self.selected_family
            bar_col = node.color if node.extant else theme.blend(theme.BG, node.color, 0.50)
            bar_h = 6 if node.extant else 4

            if x1 > x0 + 1:
                bar_rect = pygame.Rect(x0, cy - bar_h // 2, max(2, x1 - x0), bar_h)
                pygame.draw.rect(surface, bar_col, bar_rect, border_radius=bar_h // 2)

            # Origin marker: diamond for immigrants, filled dot for founders/branches
            if node.is_immigrant:
                r = 5 if is_selected else 4
                diamond = [(x0, cy - r), (x0 + r, cy), (x0, cy + r), (x0 - r, cy)]
                theme.aa_poly(surface, node.color, diamond)
                if is_selected:
                    theme.aa_circle(surface, theme.TEXT, (x0, cy), 2)
            else:
                theme.aa_circle(surface, bar_col, (x0, cy), 5 if is_selected else 4)
                if is_selected:
                    theme.aa_circle(surface, theme.BG, (x0, cy), 2)

            # Active tip dot
            if node.extant and x1 > x0 + 6:
                theme.aa_circle(surface, node.color, (x1, cy), 3)

        # Stable names and detector thumbnails stay readable while panning.
        surface.set_clip(pygame.Rect(self._rows_rect.x, self._rows_rect.y, label_width, self._rows_rect.height))
        scale = self._ray_scale()
        for idx, node in enumerate(self._visible_nodes):
            cy = row_cy(idx)
            if cy < self._rows_rect.y - self._row_height or cy > self._rows_rect.bottom + self._row_height:
                continue
            label_rect = pygame.Rect(self._rows_rect.x + 4, cy - self._row_height // 2, label_width - 8, self._row_height - 2)
            fill = theme.blend(theme.BG, node.color, 0.16) if node.name == self.selected_family else (theme.HOVER if label_rect.collidepoint(mouse) else theme.BG)
            pygame.draw.rect(surface, fill, label_rect)
            self._draw_detector(surface, node, (label_rect.x + 18, cy), 14, scale)
            lbl_x = label_rect.x + 40
            name = _fitted_text(node.name, fonts["small"], label_rect.right - lbl_x - 6)
            _text(surface, name, (lbl_x, cy - 15), fonts["small"], theme.TEXT if node.extant else theme.SECONDARY)
            meta = f"{node.best_fitness:.0f} fit / {node.successes} wins"
            _text(surface, _fitted_text(meta, fonts["micro"], label_rect.right - lbl_x - 6), (lbl_x, cy + 2), fonts["micro"], theme.MUTED)
            if label_rect.collidepoint(mouse):
                from .app import _draw_tooltip
                _draw_tooltip(surface, node.name, label_rect, fonts)
        surface.set_clip(old_clip)
        _text(surface, "Family / best detector", (axis_rect.x + 10, axis_rect.y + 7), fonts["micro"], theme.SECONDARY)
        pygame.draw.line(surface, theme.EDGE, (timeline_rect.x - 1, canvas_rect.y), (timeline_rect.x - 1, canvas_rect.bottom))

        surface.set_clip(old_clip)

        self._scroll_track = pygame.Rect(0, 0, 0, 0)
        if self._max_scroll_y > 0:
            self._scroll_track = pygame.Rect(
                self._rows_rect.right - 6,
                self._rows_rect.y + 4,
                4,
                self._rows_rect.height - 8,
            )
            theme.draw_scrollbar(surface, self._scroll_track, self.scroll_y, self._rows_rect.height, content_height)

    def _ray_scale(self):
        return self._detector_scale

    @staticmethod
    def _draw_detector(surface, node, center, radius, scale):
        specimen = node.best_specimen
        if specimen is None:
            return
        genome = specimen.genome
        lengths = genome.effective_ray_lengths(specimen.sensor_config.ray_length)
        sensitivities = genome.ray_sensitivities()
        theme.aa_circle(surface, theme.EDGE, center, radius, width=1)
        for angle, length, sensitivity in zip(genome.ray_angles, lengths, sensitivities):
            extent = radius * length / max(1.0, scale)
            end = (round(center[0] + cos(angle) * extent), round(center[1] + sin(angle) * extent))
            color = theme.sensitivity_ray_color(sensitivity)
            theme.aa_line(surface, color, center, end)
            theme.aa_circle(surface, color, end, 1)
        theme.aa_circle(surface, node.color, center, 3)

    def _draw_detail_panel(
        self,
        surface: pygame.Surface,
        panel_rect: pygame.Rect,
        fonts: dict,
        mouse: tuple[int, int],
    ) -> None:
        from .app import _fitted_text, _text

        theme.draw_panel(surface, panel_rect, fill=theme.RAISED, radius=theme.RADIUS_CARD, border=theme.EDGE)

        self._parent_link_rect = pygame.Rect(0, 0, 0, 0)
        self._parent_link_target = None
        self._children_list_rect = pygame.Rect(0, 0, 0, 0)
        self._child_link_hits = []
        self._view_family_rect = pygame.Rect(0, 0, 0, 0)
        self._view_lineage_rect = pygame.Rect(0, 0, 0, 0)
        self._inspect_best_rect = pygame.Rect(0, 0, 0, 0)
        self._cryo_best_rect = pygame.Rect(0, 0, 0, 0)
        self._cryo_family_rect = pygame.Rect(0, 0, 0, 0)
        self._export_csv_rect = pygame.Rect(0, 0, 0, 0)
        self.on_cryofreeze_specimen = None
        self.on_cryofreeze_group = None
        self.on_export_lineage = None

        node = self._selected_node()
        if node is None:
            _text(
                surface,
                "Select a family to inspect",
                (panel_rect.x + 16, panel_rect.y + 20),
                fonts["small"],
                theme.MUTED,
            )
            return

        pad = 14
        inner_x = panel_rect.x + pad
        inner_w = max(80, panel_rect.width - pad * 2)
        y = panel_rect.y + pad

        # Family color dot + full name
        theme.aa_circle(surface, node.color, (inner_x + 7, y + 10), 6)
        _text(
            surface,
            _fitted_text(node.name, fonts["section"], inner_w - 22),
            (inner_x + 20, y),
            fonts["section"],
            theme.TEXT,
        )
        y += 28

        # Status badges
        badges: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = []
        if node.extant:
            badges.append(("Active", theme.GREEN_DARK, theme.GREEN))
        else:
            badges.append(("Extinct", theme.SURFACE, theme.MUTED))
        if node.is_immigrant:
            badges.append(("Immigrant", theme.BLUE_DARK, theme.BLUE))
        elif node.parent_family is None:
            badges.append(("Founder", theme.SURFACE, theme.SECONDARY))
        else:
            badges.append(("Branch", theme.SURFACE, theme.SECONDARY))
        if node.successes > 0:
            badges.append((f"{node.successes} win{'s' if node.successes != 1 else ''}", theme.AMBER_DARK, theme.AMBER))

        bx = inner_x
        for label_txt, fill_col, ink_col in badges:
            bw = fonts["micro"].size(label_txt)[0] + 12
            if bx + bw > inner_x + inner_w:
                break
            theme.draw_badge(
                surface,
                pygame.Rect(bx, y, bw, 18),
                label_txt,
                fonts["micro"],
                fill=fill_col,
                ink=ink_col,
            )
            bx += bw + 6
        y += 26

        # Miniature detector-ray morphology diagram
        morph_h = 86
        morph_rect = pygame.Rect(inner_x, y, inner_w, morph_h)
        theme.draw_panel(surface, morph_rect, fill=theme.BG, radius=theme.RADIUS_CARD, border=theme.EDGE)
        _text(
            surface,
            f"Best detector ({len(node.sample_ray_angles)} rays)",
            (morph_rect.x + 10, morph_rect.y + 8),
            fonts["micro"],
            theme.MUTED,
        )
        center = (morph_rect.x + 42, morph_rect.y + 54)
        self._draw_detector(surface, node, center, 28, self._ray_scale())
        specimen = node.best_specimen
        if specimen is not None:
            lengths = specimen.genome.effective_ray_lengths(specimen.sensor_config.ray_length)
            length_text = f"{min(lengths, default=0):g}-{max(lengths, default=0):g} px"
            _text(surface, length_text, (morph_rect.x + 82, morph_rect.y + 30), fonts["small"], theme.TEXT)
            _text(surface, "Sensitivity", (morph_rect.x + 82, morph_rect.y + 46), fonts["micro"], theme.MUTED)
            legend_x = morph_rect.x + 82
            legend_y = morph_rect.y + 66
            for i in range(52):
                pygame.draw.line(surface, theme.sensitivity_ray_color(i / 51), (legend_x + i, legend_y), (legend_x + i, legend_y + 5))
            _text(surface, "Low / High", (legend_x + 58, legend_y - 4), fonts["micro"], theme.SECONDARY)
        y = morph_rect.bottom + 12

        # Compact 2x3 metrics grid
        lifespan = f"G{node.origin_gen}–G{node.last_gen}" if node.last_gen != node.origin_gen else f"G{node.origin_gen}"
        stats = (
            ("Lifespan", lifespan, theme.TEXT),
            ("Best fitness", f"{node.best_fitness:.2f}", theme.AMBER),
            ("Specimens", str(node.total_specimens), theme.TEXT),
            ("Peak / Latest", f"{node.peak_count} / {node.latest_count}", theme.TEXT),
            ("Goal wins", str(node.successes), theme.GREEN if node.successes else theme.SECONDARY),
            ("Branches", str(len(node.children)), theme.TEXT),
        )
        col_w = (inner_w - 8) // 2
        row_step = 36
        for idx, (lbl, val, col) in enumerate(stats):
            r_idx, c_idx = divmod(idx, 2)
            sx = inner_x + c_idx * (col_w + 8)
            sy = y + r_idx * row_step
            _text(surface, lbl, (sx, sy), fonts["micro"], theme.MUTED)
            _text(surface, _fitted_text(val, fonts["number_sm"], col_w), (sx, sy + 13), fonts["number_sm"], col)
        y += 3 * row_step + 4

        # Reserve bottom area for action buttons
        has_lineage = bool(node.children) or (node.parent_family is not None)
        has_cryo = (self.on_cryofreeze_specimen is not None or self.on_cryofreeze_group is not None)
        btn_h = theme.CONTROL_HEIGHT
        btn_gap = 8
        # Layout: row 1 = View family / lineage, row 2 = Cryofreeze best / family (if enabled), bottom row = Inspect best
        rows_count = 3 if has_cryo else 2
        actions_h = btn_h * rows_count + btn_gap * (rows_count - 1)
        actions_top = panel_rect.bottom - pad - actions_h

        pygame.draw.line(surface, theme.EDGE, (inner_x, y), (inner_x + inner_w, y), 1)
        y += 8

        # Clickable parent link
        if node.parent_family and node.parent_family in self._nodes_by_name and y + 44 < actions_top:
            parent_node = self._nodes_by_name[node.parent_family]
            _text(surface, "Parent family", (inner_x, y), fonts["micro"], theme.MUTED)
            y += 15
            p_rect = pygame.Rect(inner_x, y, inner_w, 26)
            self._parent_link_rect = p_rect
            self._parent_link_target = parent_node.name
            p_hov = p_rect.collidepoint(mouse)
            theme.draw_panel(
                surface,
                p_rect,
                fill=theme.HOVER if p_hov else theme.SURFACE,
                radius=theme.RADIUS_CONTROL,
                border=theme.EDGE_LIGHT if p_hov else theme.EDGE,
            )
            theme.aa_circle(surface, parent_node.color, (p_rect.x + 12, p_rect.centery), 4)
            _text(
                surface,
                _fitted_text(parent_node.name, fonts["small"], p_rect.width - 38),
                (p_rect.x + 22, p_rect.centery - fonts["small"].get_height() // 2),
                fonts["small"],
                theme.TEXT,
            )
            icons.draw_icon(surface, "chevron_right", (p_rect.right - 12, p_rect.centery), theme.SECONDARY if p_hov else theme.MUTED)
            y = p_rect.bottom + 10

        # Clickable direct child branches list
        avail_children_h = actions_top - y - 10
        if node.children and avail_children_h >= 40:
            _text(surface, f"Child branches ({len(node.children)})", (inner_x, y), fonts["micro"], theme.MUTED)
            y += 15
            list_h = max(24, actions_top - y - 10)
            self._children_list_rect = pygame.Rect(inner_x, y, inner_w, list_h)

            c_row_h = 26
            c_gap = 4
            c_pitch = c_row_h + c_gap
            c_total_h = len(node.children) * c_pitch - c_gap
            self._children_max_scroll = max(0, c_total_h - list_h)
            self._children_scroll = max(0, min(self._children_max_scroll, self._children_scroll))

            old_clip = surface.get_clip()
            surface.set_clip(self._children_list_rect)
            row_w = inner_w - (8 if self._children_max_scroll > 0 else 0)
            for idx, child in enumerate(node.children):
                cy_top = self._children_list_rect.y + idx * c_pitch - self._children_scroll
                crect = pygame.Rect(inner_x, cy_top, row_w, c_row_h)
                self._child_link_hits.append((crect, child.name))
                if not crect.colliderect(self._children_list_rect):
                    continue
                chov = crect.collidepoint(mouse)
                theme.draw_panel(
                    surface,
                    crect,
                    fill=theme.HOVER if chov else theme.SURFACE,
                    radius=theme.RADIUS_CONTROL,
                    border=theme.EDGE_LIGHT if chov else theme.EDGE,
                )
                theme.aa_circle(surface, child.color, (crect.x + 11, crect.centery), 4)
                gen_tag = f"G{child.origin_gen}"
                gen_w = fonts["micro"].size(gen_tag)[0]
                _text(
                    surface,
                    _fitted_text(short_family_name(child.name), fonts["small"], crect.width - gen_w - 44),
                    (crect.x + 21, crect.centery - fonts["small"].get_height() // 2),
                    fonts["small"],
                    theme.TEXT if child.extant else theme.SECONDARY,
                )
                _text(
                    surface,
                    gen_tag,
                    (crect.right - gen_w - 22, crect.centery - fonts["micro"].get_height() // 2),
                    fonts["micro"],
                    theme.MUTED,
                )
                icons.draw_icon(surface, "chevron_right", (crect.right - 11, crect.centery), theme.SECONDARY if chov else theme.MUTED)
            surface.set_clip(old_clip)

            if self._children_max_scroll > 0:
                track = pygame.Rect(
                    self._children_list_rect.right - 4,
                    self._children_list_rect.y + 2,
                    4,
                    self._children_list_rect.height - 4,
                )
                theme.draw_scrollbar(surface, track, self._children_scroll, list_h, c_total_h)
        else:
            self._children_max_scroll = 0
            self._children_scroll = 0

        # Action buttons at bottom of detail panel
        if has_lineage:
            half_w = (inner_w - btn_gap) // 2
            self._view_family_rect = pygame.Rect(inner_x, actions_top, half_w, btn_h)
            self._view_lineage_rect = pygame.Rect(inner_x + half_w + btn_gap, actions_top, inner_w - half_w - btn_gap, btn_h)
            theme.draw_button(
                surface,
                self._view_family_rect,
                "View family",
                fonts["small"],
                hover=self._view_family_rect.collidepoint(mouse),
            )
            theme.draw_button(
                surface,
                self._view_lineage_rect,
                "View lineage",
                fonts["small"],
                hover=self._view_lineage_rect.collidepoint(mouse),
            )
        else:
            self._view_family_rect = pygame.Rect(inner_x, actions_top, inner_w, btn_h)
            self._view_lineage_rect = pygame.Rect(0, 0, 0, 0)
            theme.draw_button(
                surface,
                self._view_family_rect,
                "View family",
                fonts["small"],
                hover=self._view_family_rect.collidepoint(mouse),
            )

        next_y = actions_top + btn_h + btn_gap
        if has_cryo:
            half_w = (inner_w - btn_gap) // 2
            self._cryo_best_rect = pygame.Rect(inner_x, next_y, half_w, btn_h)
            self._cryo_family_rect = pygame.Rect(inner_x + half_w + btn_gap, next_y, inner_w - half_w - btn_gap, btn_h)
            theme.draw_button(
                surface,
                self._cryo_best_rect,
                "Cryo best",
                fonts["micro"],
                icon="cryo",
                hover=self._cryo_best_rect.collidepoint(mouse),
                enabled=node.best_specimen is not None,
            )
            theme.draw_button(
                surface,
                self._cryo_family_rect,
                "Cryo family",
                fonts["micro"],
                icon="cryo",
                hover=self._cryo_family_rect.collidepoint(mouse),
                enabled=node.total_specimens > 0,
            )
            next_y += btn_h + btn_gap
        else:
            self._cryo_best_rect = pygame.Rect(0, 0, 0, 0)
            self._cryo_family_rect = pygame.Rect(0, 0, 0, 0)

        self._inspect_best_rect = pygame.Rect(inner_x, next_y, inner_w, btn_h)
        theme.draw_button(
            surface,
            self._inspect_best_rect,
            "Inspect best",
            fonts["small"],
            primary=True,
            hover=self._inspect_best_rect.collidepoint(mouse),
            enabled=node.best_specimen is not None,
        )
