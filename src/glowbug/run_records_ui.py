"""Run snapshots, portable JSON records, and background replay verification."""
from __future__ import annotations

from queue import Empty, Queue
from threading import Thread
from tkinter import Tk, TclError, filedialog

import pygame

from . import run_records
from .families import family_color
from .icons import draw_icon
from .simulation import Outcome
from .theme import (
    AMBER,
    AMBER_DARK,
    BG,
    BLUE,
    BLUE_DARK,
    CONTROL_HEIGHT,
    CORAL,
    EDGE,
    EDGE_LIGHT,
    GREEN,
    HOVER,
    MUTED,
    RADIUS_BADGE,
    RADIUS_CARD,
    RADIUS_CONTROL,
    RADIUS_PANEL,
    RAISED,
    SECONDARY,
    SURFACE,
    TEXT,
    aa_circle,
    draw_badge,
    draw_button,
    draw_panel,
    draw_scrollbar,
)


def _generation_curves(record) -> list[tuple[int, float, float, float]]:
    """Aggregate (generation, best_fitness, peak_progress, success_rate) from a RunRecord."""
    results = record.results.get("evolved") or ()
    if not results:
        results = tuple(item for group in record.results.values() for item in group)
    by_gen: dict[int, list] = {}
    for res in results:
        by_gen.setdefault(res.generation, []).append(res)
    curves: list[tuple[int, float, float, float]] = []
    for gen in sorted(by_gen):
        items = by_gen[gen]
        best_fit = max(item.fitness for item in items)
        peak_prog = max(
            1.0 if item.outcome is Outcome.SUCCESS else float(getattr(item, "peak_goal_progress", item.progress_score / 1000.0))
            for item in items
        )
        succ_rate = sum(1 for item in items if item.outcome is Outcome.SUCCESS) / max(1, len(items))
        curves.append((gen, best_fit, max(0.0, min(1.0, peak_prog)), succ_rate))
    return curves


def _config_diff_summary(cfg_a, cfg_b) -> str:
    """Return a compact human-readable diff between two TrainingConfig objects."""
    diffs: list[str] = []
    checks = (
        ("map", cfg_a.map_definition.name, cfg_b.map_definition.name, str),
        ("brain", getattr(cfg_a, "brain_type", "linear"), getattr(cfg_b, "brain_type", "linear"), str),
        ("seed", cfg_a.seed, cfg_b.seed, str),
        ("pop", cfg_a.population_size, cfg_b.population_size, str),
        ("gens", cfg_a.generation_limit, cfg_b.generation_limit, str),
        ("steps", cfg_a.step_limit, cfg_b.step_limit, str),
        ("kill", cfg_a.kill_percentage, cfg_b.kill_percentage, lambda v: f"{v:g}%"),
        ("mut", cfg_a.mutation_percentage, cfg_b.mutation_percentage, lambda v: f"{v:g}%"),
        ("geo", getattr(cfg_a, "geodesic_shaping", False), getattr(cfg_b, "geodesic_shaping", False), lambda v: "on" if v else "off"),
        ("adapt", getattr(cfg_a, "adaptive_mutation", False), getattr(cfg_b, "adaptive_mutation", False), lambda v: "on" if v else "off"),
        ("jitter", getattr(cfg_a, "spawn_jitter_deg", 0.0), getattr(cfg_b, "spawn_jitter_deg", 0.0), lambda v: f"{v:g}°"),
        ("fuel_cap", cfg_a.fuel_config.capacity, cfg_b.fuel_config.capacity, lambda v: f"{v:g}"),
        ("move_cost", cfg_a.fuel_config.movement_cost, cfg_b.fuel_config.movement_cost, lambda v: f"{v:g}"),
        ("ray_len", cfg_a.sensor_config.ray_length, cfg_b.sensor_config.ray_length, lambda v: f"{v:g}"),
    )
    for label, va, vb, fmt in checks:
        if va != vb:
            diffs.append(f"{label} {fmt(va)}→{fmt(vb)}")
    if not diffs:
        return "Config diff: identical parameters"
    return "Config diff: " + " · ".join(diffs)


class RunRecordsView:
    ACTIONS = ("capture_training", "capture_compare", "import", "export", "replay", "verify")

    def __init__(self):
        self.records = []
        self.selected_record = self.selected_result = 0
        self.record_scroll = self.result_scroll = 0
        self.list_focus = "outcomes"
        self.message = "Capture completed outcomes or import a run JSON file."
        self.verify_queue = Queue()
        self.verifying = False
        self._verify_thread = None
        self._verify_status: tuple[str, str] | None = None
        self.pinned_record_index: int | None = None
        self.compare_ab_open: bool = False

    @staticmethod
    def _compute_layout(layout):
        r = layout.content_rect
        pad = 24
        x = r.x + pad
        y = r.y + 114

        # Top action bar: Capture group | divider | File I/O group | divider | A/B Compare group
        cap_w = min(156, max(124, (r.width - 140) // 6))
        io_w = min(104, max(82, (r.width - 140) // 9))
        ab_w = min(126, max(96, (r.width - 140) // 8))
        gap = 8
        group_gap = 18

        cap_train = pygame.Rect(x, y, cap_w, CONTROL_HEIGHT)
        cap_comp = pygame.Rect(cap_train.right + gap, y, cap_w, CONTROL_HEIGHT)
        divider_x = cap_comp.right + group_gap // 2
        imp_rect = pygame.Rect(cap_comp.right + group_gap, y, io_w, CONTROL_HEIGHT)
        exp_rect = pygame.Rect(imp_rect.right + gap, y, io_w, CONTROL_HEIGHT)
        divider2_x = exp_rect.right + group_gap // 2
        pin_rect = pygame.Rect(exp_rect.right + group_gap, y, ab_w, CONTROL_HEIGHT)
        compare_rect = pygame.Rect(pin_rect.right + gap, y, ab_w, CONTROL_HEIGHT)

        # Three-column body: Records | Completed outcomes | Detail card
        body_y = y + CONTROL_HEIGHT + 36
        footer_h = 34
        body_h = max(140, r.bottom - footer_h - body_y)
        col_gap = 14
        usable_w = max(360, r.width - pad * 2 - col_gap * 2)
        left_w = round(usable_w * 0.30)
        mid_w = round(usable_w * 0.38)
        right_w = max(180, usable_w - left_w - mid_w)

        records_rect = pygame.Rect(x, body_y, left_w, body_h)
        outcomes_rect = pygame.Rect(records_rect.right + col_gap, body_y, mid_w, body_h)
        detail_rect = pygame.Rect(outcomes_rect.right + col_gap, body_y, right_w, body_h)
        ab_overlay_rect = pygame.Rect(outcomes_rect.x, body_y, detail_rect.right - outcomes_rect.x, body_h)

        # Docked Replay + Verify actions inside the bottom of the right-hand detail card
        btn_pad = 14
        btn_gap = 8
        btn_y = detail_rect.bottom - CONTROL_HEIGHT - btn_pad
        inner_w = max(120, detail_rect.width - btn_pad * 2)
        replay_w = (inner_w - btn_gap) // 2
        verify_w = inner_w - btn_gap - replay_w
        replay_rect = pygame.Rect(detail_rect.x + btn_pad, btn_y, replay_w, CONTROL_HEIGHT)
        verify_rect = pygame.Rect(replay_rect.right + btn_gap, btn_y, verify_w, CONTROL_HEIGHT)

        rects = {
            "capture_training": cap_train,
            "capture_compare": cap_comp,
            "import": imp_rect,
            "export": exp_rect,
            "pin_ab": pin_rect,
            "compare_ab": compare_rect,
            "replay": replay_rect,
            "verify": verify_rect,
            "records": records_rect,
            "outcomes": outcomes_rect,
            "ab_overlay": ab_overlay_rect,
        }
        return rects, detail_rect, (divider_x, divider2_x)

    @classmethod
    def _rects(cls, layout):
        return cls._compute_layout(layout)[0]

    def update(self):
        while True:
            try:
                success, label, detail = self.verify_queue.get_nowait()
            except Empty:
                return
            self.verifying = False
            if success:
                self._verify_status = ("ok", f"{label}: outcome, fitness, trajectory & fuel match")
                self.message = f"Verified {label}: outcome, fitness, trajectory and fuel match."
            else:
                self._verify_status = ("fail", f"{label}: {detail}")
                self.message = f"Verification failed for {label}: {detail}"

    def _entries(self):
        if not self.records:
            return []
        self.selected_record = max(0, min(self.selected_record, len(self.records) - 1))
        record = self.records[self.selected_record]
        return [(group, result) for group in ("evolved", "random")
                for result in sorted(record.results.get(group, ()), key=lambda item: (item.generation, item.candidate))]

    def selected(self):
        if not self.records:
            return None
        entries = self._entries()
        record = self.records[self.selected_record]
        if not entries:
            return record, None, None
        self.selected_result = max(0, min(self.selected_result, len(entries) - 1))
        group, result = entries[self.selected_result]
        return record, group, result

    def capture(self, state, comparison):
        if state is not None:
            if state.run is None:
                self.message = "No Training run is available to capture."
                return
            config = state.run.config
            groups = {"evolved": [item for g in sorted(state.population_results) for item in state.population_results[g]], "random": []}
            kind, status = "training", state.status
        else:
            if comparison.config is None:
                self.message = "No Compare batch is available to capture."
                return
            config, kind, status = comparison.config, "comparison", comparison.status
            groups = {group: list(values) for group, values in comparison.results.items()}
        if not any(groups.values()):
            self.message = "No completed outcomes are available to capture."
            return
        if kind == "training" and status == "budget_complete" and len(groups["evolved"]) == config.population_size * config.generation_limit:
            status = "completed"
        status = status if status in ("completed", "error") else "stopped"
        name = f"{kind.title()} - seed {config.seed}" + (" (partial)" if status != "completed" else "")
        try:
            record = run_records.make_record(name, kind, config, groups, status)
        except (TypeError, ValueError) as error:
            self.message = f"Could not capture run: {error}"
            return
        self.records.insert(0, record)
        if self.pinned_record_index is not None:
            self.pinned_record_index += 1
        self.selected_record = self.selected_result = self.record_scroll = self.result_scroll = 0
        self.message = f"Captured {sum(map(len, groups.values()))} outcomes. Export this snapshot to keep it after closing."

    @staticmethod
    def _pick_file(save=False):
        root = Tk()
        root.withdraw()
        try:
            options = dict(parent=root, filetypes=(("Glowbug run JSON", "*.json"), ("All files", "*.*")))
            return (filedialog.asksaveasfilename(title="Export Glowbug run", defaultextension=".json", **options)
                    if save else filedialog.askopenfilename(title="Import Glowbug run", **options))
        finally:
            root.destroy()

    def import_record(self):
        try:
            path = self._pick_file()
            if not path:
                return
            record = run_records.load_run_record(path)
        except (OSError, ValueError, TclError) as error:
            self.message = f"Could not import run: {error}"
            return
        self.records.append(record)
        self.selected_record, self.selected_result = len(self.records) - 1, 0
        self.record_scroll, self.result_scroll = self.selected_record, 0
        self.message = f"Imported {record.name}. Select an outcome to replay or verify."

    def export_record(self):
        selected = self.selected()
        if selected is None:
            self.message = "Select a run record to export."
            return
        try:
            path = self._pick_file(save=True)
            if not path:
                return
            run_records.save_run_record(selected[0], path)
        except (OSError, ValueError, TclError) as error:
            self.message = f"Could not export run: {error}"
            return
        self.message = f"Exported {selected[0].name}."

    def verify_selected(self):
        selected = self.selected()
        if selected is None or selected[2] is None:
            self.message = "Select a completed outcome to verify."
            return
        if self.verifying:
            return
        result = selected[2]
        self.verifying = True
        self.message = f"Verifying G{result.generation} #{result.candidate} in the background..."
        def worker():
            try:
                run_records.verify_episode(result)
            except Exception as error:
                self.verify_queue.put((False, result.codename, str(error)))
            else:
                self.verify_queue.put((True, result.codename, ""))
        self._verify_thread = Thread(target=worker, name="glowbug-run-verify", daemon=True)
        self._verify_thread.start()

    def activate(self, action, state, comparison):
        if action == "capture_training": self.capture(state, comparison)
        elif action == "capture_compare": self.capture(None, comparison)
        elif action == "import": self.import_record()
        elif action == "export": self.export_record()
        elif action == "verify": self.verify_selected()
        elif action == "replay":
            selected = self.selected()
            if selected and selected[2]:
                return selected[2]
            self.message = "Select a completed outcome to replay."
        return None

    def handle_event(self, event, layout):
        rects = self._rects(layout)
        entries = self._entries()
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                self.list_focus = "records" if event.key == pygame.K_LEFT else "outcomes"
            elif event.key in (pygame.K_UP, pygame.K_DOWN):
                delta = 1 if event.key == pygame.K_DOWN else -1
                if self.list_focus == "outcomes" and entries:
                    self.selected_result = max(0, min(len(entries) - 1, self.selected_result + delta))
                    visible = max(1, (rects["outcomes"].height - 12) // 32)
                    self.result_scroll = max(min(self.result_scroll, self.selected_result), self.selected_result - visible + 1)
                elif self.records:
                    self.selected_record = max(0, min(len(self.records) - 1, self.selected_record + delta))
                    self.selected_result = self.result_scroll = 0
                    visible = max(1, (rects["records"].height - 12) // 38)
                    self.record_scroll = max(min(self.record_scroll, self.selected_record), self.selected_record - visible + 1)
        elif event.type == pygame.MOUSEWHEEL:
            key = "record_scroll" if rects["records"].collidepoint(pygame.mouse.get_pos()) else "result_scroll"
            setattr(self, key, max(0, getattr(self, key) - event.y * 3))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if rects["pin_ab"].collidepoint(event.pos):
                if not self.records:
                    self.message = "Capture or import a run first to pin for A/B comparison."
                    return None
                self.selected_record = max(0, min(self.selected_record, len(self.records) - 1))
                if self.pinned_record_index == self.selected_record:
                    self.pinned_record_index = None
                    self.compare_ab_open = False
                    self.message = "Unpinned Run A."
                else:
                    self.pinned_record_index = self.selected_record
                    rec = self.records[self.pinned_record_index]
                    self.message = f"Pinned '{rec.name}' as Run A. Select another run and click Compare A/B."
                return None
            if rects["compare_ab"].collidepoint(event.pos):
                if self.compare_ab_open:
                    self.compare_ab_open = False
                    return None
                if len(self.records) < 2:
                    self.message = "Capture or import at least two runs to use Compare A/B."
                    return None
                self.selected_record = max(0, min(self.selected_record, len(self.records) - 1))
                if self.pinned_record_index is None or not (0 <= self.pinned_record_index < len(self.records)):
                    self.pinned_record_index = 0 if self.selected_record != 0 else 1
                if self.pinned_record_index == self.selected_record:
                    self.message = "Select a second run (different from pinned Run A) to compare."
                    return None
                self.compare_ab_open = True
                return None
            for action in self.ACTIONS:
                if self.compare_ab_open and action in ("replay", "verify"):
                    continue
                if rects[action].collidepoint(event.pos): return action
            if rects["records"].collidepoint(event.pos):
                self.list_focus = "records"
                index = self.record_scroll + max(0, (event.pos[1] - rects["records"].y - 6) // 38)
                if index < len(self.records): self.selected_record, self.selected_result, self.result_scroll = index, 0, 0
            elif not self.compare_ab_open and rects["outcomes"].collidepoint(event.pos) and entries:
                self.list_focus = "outcomes"
                index = self.result_scroll + max(0, (event.pos[1] - rects["outcomes"].y - 6) // 32)
                self.selected_result = min(index, len(entries) - 1)
        return None

    def draw(self, surface, layout, fonts, mouse, focus):
        from . import app

        r = layout.content_rect
        draw_panel(surface, r, fill=SURFACE, radius=RADIUS_PANEL)

        def text(value, pos, color=SECONDARY, width=None, font="small"):
            width = r.width - 48 if width is None else width
            app._text(surface, app._fitted_text(str(value), fonts[font], width), pos, fonts[font], color)

        x = r.x + 24
        text("Run records", (x, r.y + 18), TEXT, font="title")
        text("Snapshots stay in memory. Export JSON to keep a run after closing Glowbug.", (x, r.y + 50), MUTED)
        text(self.message, (x, r.y + 74), AMBER if self.verifying else SECONDARY)

        rects, detail_rect, dividers = self._compute_layout(layout)
        divider_x, divider2_x = dividers
        selected = self.selected()

        # --- Top action bar: Capture group | divider | File I/O group | divider | A/B Compare group ---
        top_buttons = (
            ("capture_training", "Capture Training", "capture", True),
            ("capture_compare", "Capture Compare", "capture", True),
            ("import", "Import", "import", True),
            ("export", "Export", "export", selected is not None),
        )
        for key, label, icon, enabled in top_buttons:
            rect = rects[key]
            draw_button(
                surface,
                rect,
                label,
                fonts["small"],
                icon=icon,
                hover=enabled and rect.collidepoint(mouse),
                enabled=enabled,
                focus=(focus == ("runs", key)),
                radius=RADIUS_CONTROL,
                draw_icon_fn=draw_icon,
            )
        top_y = rects["capture_training"].y
        pygame.draw.line(surface, EDGE, (divider_x, top_y + 4), (divider_x, top_y + CONTROL_HEIGHT - 4), 1)
        pygame.draw.line(surface, EDGE, (divider2_x, top_y + 4), (divider2_x, top_y + CONTROL_HEIGHT - 4), 1)

        has_records = bool(self.records)
        is_pinned_sel = has_records and self.pinned_record_index == self.selected_record
        pin_rect = rects["pin_ab"]
        draw_button(
            surface,
            pin_rect,
            "Unpin A" if is_pinned_sel else "Pin for A/B",
            fonts["small"],
            active=is_pinned_sel,
            hover=has_records and pin_rect.collidepoint(mouse),
            enabled=has_records,
            radius=RADIUS_CONTROL,
            draw_icon_fn=draw_icon,
        )
        can_compare_ab = (
            self.compare_ab_open
            or (len(self.records) >= 2 and (self.pinned_record_index is None or self.pinned_record_index != self.selected_record))
        )
        cmp_rect = rects["compare_ab"]
        draw_button(
            surface,
            cmp_rect,
            "Compare A/B",
            fonts["small"],
            icon="compare",
            active=self.compare_ab_open,
            hover=can_compare_ab and cmp_rect.collidepoint(mouse),
            enabled=can_compare_ab,
            radius=RADIUS_CONTROL,
            draw_icon_fn=draw_icon,
        )

        # Validate A/B state
        ab_active = (
            self.compare_ab_open
            and self.pinned_record_index is not None
            and 0 <= self.pinned_record_index < len(self.records)
            and 0 <= self.selected_record < len(self.records)
        )

        # --- Records list pane ---
        left, middle = rects["records"], rects["outcomes"]
        text("Records", (left.x, left.y - 24), TEXT, width=left.width, font="section")
        draw_panel(surface, left, fill=RAISED, radius=RADIUS_CARD, border=EDGE_LIGHT if self.list_focus == "records" else EDGE)

        clip = surface.get_clip()

        # Records list
        visible_rec = max(1, (left.height - 12) // 38)
        self.record_scroll = max(0, min(self.record_scroll, max(0, len(self.records) - visible_rec)))
        rec_has_scroll = len(self.records) > visible_rec
        rec_rpad = 14 if rec_has_scroll else 8
        surface.set_clip(left.inflate(-8, -8))
        if not self.records:
            text("No records yet", (left.x + 12, left.y + 14), MUTED, left.width - 24)
        for offset, record in enumerate(self.records[self.record_scroll:self.record_scroll + visible_rec]):
            index, y = self.record_scroll + offset, left.y + 6 + offset * 38
            if index == self.selected_record:
                pygame.draw.rect(
                    surface,
                    HOVER,
                    (left.x + 4, y, left.width - rec_rpad - 2, 34),
                    border_radius=RADIUS_CONTROL,
                )
            is_a = index == self.pinned_record_index
            is_b = ab_active and index == self.selected_record and not is_a
            badge_w = 24 if (is_a or is_b) else 0
            text(record.name, (left.x + 10, y + 3), TEXT, left.width - rec_rpad - 14 - badge_w)
            text(
                f"{record.kind.title()} · {sum(map(len, record.results.values()))} outcomes · {record.status}",
                (left.x + 10, y + 19),
                MUTED,
                left.width - rec_rpad - 14 - badge_w,
            )
            if is_a or is_b:
                brect = pygame.Rect(left.right - rec_rpad - 22, y + 7, 18, 18)
                draw_badge(
                    surface,
                    brect,
                    "A" if is_a else "B",
                    fonts["micro"],
                    fill=AMBER_DARK if is_a else BLUE_DARK,
                    ink=AMBER if is_a else BLUE,
                    border=AMBER if is_a else BLUE,
                    radius=RADIUS_BADGE,
                )
        surface.set_clip(clip)
        if rec_has_scroll:
            draw_scrollbar(
                surface,
                pygame.Rect(left.right - 8, left.y + 6, 4, left.height - 12),
                self.record_scroll,
                visible_rec,
                len(self.records),
            )

        if ab_active:
            ab_rect = rects["ab_overlay"]
            run_a = self.records[self.pinned_record_index]
            run_b = self.records[self.selected_record]
            self._draw_ab_comparison(surface, ab_rect, fonts, run_a, run_b)
            text("Click any other record on the left to swap Run B · Click Compare A/B again to return to outcomes.", (x, r.bottom - 24), MUTED)
            return

        # --- Completed outcomes list pane ---
        text("Completed outcomes", (middle.x, middle.y - 24), TEXT, width=middle.width, font="section")
        draw_panel(surface, middle, fill=RAISED, radius=RADIUS_CARD, border=EDGE_LIGHT if self.list_focus == "outcomes" else EDGE)

        # Completed outcomes list
        entries = self._entries()
        visible_res = max(1, (middle.height - 12) // 32)
        self.result_scroll = max(0, min(self.result_scroll, max(0, len(entries) - visible_res)))
        res_has_scroll = len(entries) > visible_res
        res_rpad = 14 if res_has_scroll else 8
        surface.set_clip(middle.inflate(-8, -8))
        if not entries:
            text("Select a record with completed results", (middle.x + 12, middle.y + 14), MUTED, middle.width - 24)
        for offset, (group, result) in enumerate(entries[self.result_scroll:self.result_scroll + visible_res]):
            index, y = self.result_scroll + offset, middle.y + 6 + offset * 32
            if index == self.selected_result:
                pygame.draw.rect(
                    surface,
                    HOVER,
                    (middle.x + 4, y, middle.width - res_rpad - 2, 28),
                    border_radius=RADIUS_CONTROL,
                )
            color = MUTED if group == "random" else family_color(result.family_name)
            aa_circle(surface, color, (middle.x + 14, y + 14), 4)
            text(
                f"{group.title()} · G{result.generation} #{result.candidate} · {result.outcome.value} · {result.fitness:.1f}",
                (middle.x + 26, y + 6),
                TEXT,
                middle.width - res_rpad - 30,
            )
        surface.set_clip(clip)
        if res_has_scroll:
            draw_scrollbar(
                surface,
                pygame.Rect(middle.right - 8, middle.y + 6, 4, middle.height - 12),
                self.result_scroll,
                visible_res,
                len(entries),
            )

        # --- Right-hand detail card with structured sections & docked Replay/Verify ---
        text("Details", (detail_rect.x, detail_rect.y - 24), TEXT, width=detail_rect.width, font="section")
        draw_panel(surface, detail_rect, fill=RAISED, radius=RADIUS_CARD)
        info_x = detail_rect.x + 14
        info_w = max(80, detail_rect.width - 28)
        replay_rect = rects["replay"]
        verify_rect = rects["verify"]

        detail_clip = pygame.Rect(
            detail_rect.x + 6,
            detail_rect.y + 6,
            detail_rect.width - 12,
            max(0, replay_rect.y - detail_rect.y - 14),
        )
        surface.set_clip(detail_clip)
        if selected:
            record, group, result = selected
            dy = detail_rect.y + 12

            # Section 1: Run metadata
            text(record.name, (info_x, dy), TEXT, info_w, "section")
            dy += fonts["section"].get_height() + 6
            cfg = record.config
            meta_lines = (
                (f"{record.kind.title()} · {record.status}", SECONDARY),
                (record.created_at[:19], MUTED),
                (f"Map: {cfg.map_definition.name}", SECONDARY),
                (f"Seed {cfg.seed} · {cfg.evaluation_backend}", MUTED),
                (f"{cfg.population_size} × {cfg.generation_limit} · {cfg.step_limit} steps", MUTED),
            )
            for line, color in meta_lines:
                text(line, (info_x, dy), color, info_w)
                dy += 20

            # Section 2: Selected outcome
            dy += 6
            pygame.draw.line(surface, EDGE, (info_x, dy), (detail_rect.right - 14, dy), 1)
            dy += 10
            text("Selected outcome", (info_x, dy), MUTED, info_w)
            dy += 20
            if result:
                outcome_lines = [
                    (result.codename, TEXT),
                    (f"{group.title()} · {result.outcome.value}", SECONDARY),
                    (f"{result.steps} steps · fitness {result.fitness:.2f}", TEXT),
                    (f"Progress {result.progress_score} · {result.evaluation_backend}", MUTED),
                    (result.fitness_version, MUTED),
                ]
                if result.baseline_action_seed is not None:
                    outcome_lines.append((f"Action seed: {result.baseline_action_seed}", MUTED))
                for line, color in outcome_lines:
                    text(line, (info_x, dy), color, info_w)
                    dy += 20
            else:
                text("No completed outcomes in this record.", (info_x, dy), MUTED, info_w)
                dy += 20

            # Section 3: Verification status
            dy += 6
            pygame.draw.line(surface, EDGE, (info_x, dy), (detail_rect.right - 14, dy), 1)
            dy += 10
            text("Verification", (info_x, dy), MUTED, info_w)
            dy += 20
            if self.verifying:
                text("Verifying in background…", (info_x, dy), AMBER, info_w)
            elif self._verify_status is not None:
                v_state, v_text = self._verify_status
                text(v_text, (info_x, dy), GREEN if v_state == "ok" else CORAL, info_w)
            else:
                text("Ready to verify selected outcome.", (info_x, dy), MUTED, info_w)
        else:
            text("No record selected", (info_x, detail_rect.y + 14), TEXT, info_w, "section")
            text("Capture a Training or Compare run, or import a JSON record.", (info_x, detail_rect.y + 42), MUTED, info_w)
        surface.set_clip(clip)

        # Docked Replay & Verify buttons
        has_result = selected is not None and selected[2] is not None
        draw_button(
            surface,
            replay_rect,
            "Replay",
            fonts["small"],
            icon="replay",
            primary=has_result,
            hover=has_result and replay_rect.collidepoint(mouse),
            enabled=has_result,
            focus=(focus == ("runs", "replay")),
            radius=RADIUS_CONTROL,
            draw_icon_fn=draw_icon,
        )
        can_verify = has_result and not self.verifying
        draw_button(
            surface,
            verify_rect,
            "Verify",
            fonts["small"],
            icon="verify",
            hover=can_verify and verify_rect.collidepoint(mouse),
            enabled=can_verify,
            focus=(focus == ("runs", "verify")),
            radius=RADIUS_CONTROL,
            draw_icon_fn=draw_icon,
        )

        text("Left/Right chooses a list · Up/Down selects · Replay uses the saved map and settings.", (x, r.bottom - 24), MUTED)

    def _draw_ab_comparison(self, surface, rect: pygame.Rect, fonts, run_a, run_b) -> None:
        from . import app

        small = fonts["small"]
        micro = fonts["micro"]
        num = fonts["number_sm"]
        app._text(surface, "A/B Comparison overlay", (rect.x, rect.y - 24), fonts["section"], TEXT)
        draw_panel(surface, rect, fill=RAISED, radius=RADIUS_CARD, border=EDGE_LIGHT)

        pad = 14
        x = rect.x + pad
        w = max(120, rect.width - pad * 2)
        y = rect.y + 12

        # Run A vs Run B legend header
        half_w = (w - 16) // 2
        aa_circle(surface, AMBER, (x + 5, y + 8), 4)
        app._text(surface, app._fitted_text(f"A: {run_a.name}", small, max(40, half_w - 16)), (x + 15, y), small, AMBER)
        bx = x + half_w + 16
        aa_circle(surface, BLUE, (bx + 5, y + 8), 4)
        app._text(surface, app._fitted_text(f"B: {run_b.name}", small, max(40, half_w - 16)), (bx + 15, y), small, BLUE)
        y += small.get_height() + 6

        # Compact config-diff line
        diff_txt = _config_diff_summary(run_a.config, run_b.config)
        diff_rect = pygame.Rect(x, y, w, 24)
        pygame.draw.rect(surface, BG, diff_rect, border_radius=RADIUS_CONTROL)
        pygame.draw.rect(surface, EDGE, diff_rect, 1, border_radius=RADIUS_CONTROL)
        app._text(
            surface,
            app._fitted_text(diff_txt, micro, w - 16),
            (diff_rect.x + 8, diff_rect.centery - micro.get_height() // 2),
            micro,
            SECONDARY,
        )
        y += 32

        curves_a = _generation_curves(run_a)
        curves_b = _generation_curves(run_b)
        if not curves_a and not curves_b:
            app._center_text(surface, "No generation data available in these runs.", pygame.Rect(x, y, w, max(40, rect.bottom - y - 14)), small, MUTED)
            return

        footer_h = 26
        charts_h = max(120, rect.bottom - pad - footer_h - y)
        gap = 12
        top_h = max(60, (charts_h - gap) // 2)
        bot_h = max(60, charts_h - gap - top_h)

        # Top wide chart: Best Fitness
        fit_rect = pygame.Rect(x, y, w, top_h)
        self._draw_ab_chart(
            surface, fit_rect, fonts, "Best Fitness",
            [(g, v) for g, v, _, _ in curves_a],
            [(g, v) for g, v, _, _ in curves_b],
            is_percent=False,
        )

        # Bottom two side-by-side charts: Corridor Progress % & Goal Success Rate %
        bot_y = fit_rect.bottom + gap
        sub_w = (w - gap) // 2
        prog_rect = pygame.Rect(x, bot_y, sub_w, bot_h)
        succ_rect = pygame.Rect(prog_rect.right + gap, bot_y, w - gap - sub_w, bot_h)
        self._draw_ab_chart(
            surface, prog_rect, fonts, "Corridor Progress %",
            [(g, v) for g, _, v, _ in curves_a],
            [(g, v) for g, _, v, _ in curves_b],
            is_percent=True,
        )
        self._draw_ab_chart(
            surface, succ_rect, fonts, "Goal Success Rate %",
            [(g, v) for g, _, _, v in curves_a],
            [(g, v) for g, _, _, v in curves_b],
            is_percent=True,
        )

        # Summary delta footer
        fy = rect.bottom - pad - footer_h + 6
        best_a = max((v for _, v, _, _ in curves_a), default=0.0)
        best_b = max((v for _, v, _, _ in curves_b), default=0.0)
        prog_a = max((v for _, _, v, _ in curves_a), default=0.0)
        prog_b = max((v for _, _, v, _ in curves_b), default=0.0)
        succ_a = curves_a[-1][3] if curves_a else 0.0
        succ_b = curves_b[-1][3] if curves_b else 0.0
        summary = (
            f"Peak Fit: A {best_a:.1f} vs B {best_b:.1f} ({best_b - best_a:+.1f})  ·  "
            f"Peak Prog: A {prog_a:.0%} vs B {prog_b:.0%}  ·  "
            f"Final Goal%: A {succ_a:.0%} vs B {succ_b:.0%}"
        )
        app._text(surface, app._fitted_text(summary, num, w), (x, fy), num, SECONDARY)

    @staticmethod
    def _draw_ab_chart(
        surface,
        rect: pygame.Rect,
        fonts,
        title: str,
        series_a: list[tuple[int, float]],
        series_b: list[tuple[int, float]],
        *,
        is_percent: bool,
    ) -> None:
        from . import app

        draw_panel(surface, rect, fill=BG, radius=RADIUS_CONTROL, border=EDGE)
        small = fonts["small"]
        num = fonts["number_sm"]
        app._text(surface, title, (rect.x + 10, rect.y + 6), small, TEXT)
        all_gens = [g for g, _ in series_a] + [g for g, _ in series_b]
        if not all_gens:
            plot = pygame.Rect(rect.x + 44, rect.y + 26, max(20, rect.width - 56), max(20, rect.height - 44))
            app._center_text(surface, "No data", plot, small, MUTED)
            return
        min_g, max_g = min(all_gens), max(all_gens)
        span_g = max(1, max_g - min_g)

        if is_percent:
            maximum = 1.0
        else:
            maximum = app._chart_maximum(v for _, v in (*series_a, *series_b))

        ticks = [
            (frac, f"{frac:.0%}" if is_percent else app._format_axis_value(maximum * frac))
            for frac in (0.0, 0.5, 1.0)
        ]
        max_lw = max(num.size(lbl)[0] for _, lbl in ticks)
        left_pad = max(44, max_lw + 16)
        right_pad = 12
        plot = pygame.Rect(rect.x + left_pad, rect.y + 26, max(20, rect.width - left_pad - right_pad), max(20, rect.height - 44))

        label_h = num.get_height()
        for frac, lbl in ticks:
            gy = round(plot.bottom - 1 - (plot.height - 1) * frac)
            pygame.draw.line(surface, EDGE, (plot.x, gy), (plot.right, gy), 1)
            lw = num.size(lbl)[0]
            ly = max(plot.y, min(plot.bottom - label_h, gy - label_h // 2))
            app._text(surface, lbl, (plot.x - 6 - lw, ly), num, MUTED)

        for series, color in ((series_a, AMBER), (series_b, BLUE)):
            if not series:
                continue
            pts = []
            for gen, val in series:
                fx = (gen - min_g) / span_g if max_g > min_g else 0.5
                fy = max(0.0, min(1.0, val / maximum)) if maximum > 0 else 0.0
                px = plot.x + round(fx * (plot.width - 1))
                py = plot.bottom - 1 - round(fy * (plot.height - 1))
                pts.append((px, py))
            if len(pts) > 1:
                pygame.draw.lines(surface, color, False, pts, 2)
            if len(pts) <= 40:
                for pt in pts:
                    pygame.draw.circle(surface, color, pt, 2)

        app._text(surface, f"G{min_g}", (plot.x, plot.bottom + 2), num, MUTED)
        if max_g > min_g:
            end_lbl = f"G{max_g}"
            app._text(surface, end_lbl, (plot.right - num.size(end_lbl)[0], plot.bottom + 2), num, MUTED)
