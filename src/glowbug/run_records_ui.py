"""Run snapshots, portable JSON records, and background replay verification."""
from __future__ import annotations

from queue import Empty, Queue
from threading import Thread
from tkinter import Tk, TclError, filedialog

import pygame

from . import run_records
from .families import family_color
from .icons import draw_icon
from .theme import (
    AMBER,
    CONTROL_HEIGHT,
    CORAL,
    EDGE,
    EDGE_LIGHT,
    GREEN,
    HOVER,
    MUTED,
    RADIUS_CARD,
    RADIUS_CONTROL,
    RADIUS_PANEL,
    RAISED,
    SECONDARY,
    SURFACE,
    TEXT,
    aa_circle,
    draw_button,
    draw_panel,
    draw_scrollbar,
)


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

    @staticmethod
    def _compute_layout(layout):
        r = layout.content_rect
        pad = 24
        x = r.x + pad
        y = r.y + 114

        # Top action bar: Capture group | divider | File I/O group
        cap_w = min(168, max(136, (r.width - 120) // 5))
        io_w = min(116, max(92, (r.width - 120) // 7))
        gap = 8
        group_gap = 20

        cap_train = pygame.Rect(x, y, cap_w, CONTROL_HEIGHT)
        cap_comp = pygame.Rect(cap_train.right + gap, y, cap_w, CONTROL_HEIGHT)
        divider_x = cap_comp.right + group_gap // 2
        imp_rect = pygame.Rect(cap_comp.right + group_gap, y, io_w, CONTROL_HEIGHT)
        exp_rect = pygame.Rect(imp_rect.right + gap, y, io_w, CONTROL_HEIGHT)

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
            "replay": replay_rect,
            "verify": verify_rect,
            "records": records_rect,
            "outcomes": outcomes_rect,
        }
        return rects, detail_rect, divider_x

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
            for action in self.ACTIONS:
                if rects[action].collidepoint(event.pos): return action
            if rects["records"].collidepoint(event.pos):
                self.list_focus = "records"
                index = self.record_scroll + max(0, (event.pos[1] - rects["records"].y - 6) // 38)
                if index < len(self.records): self.selected_record, self.selected_result, self.result_scroll = index, 0, 0
            elif rects["outcomes"].collidepoint(event.pos) and entries:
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

        rects, detail_rect, divider_x = self._compute_layout(layout)
        selected = self.selected()

        # --- Top action bar: Capture group | divider | File I/O group ---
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

        # --- Records & Completed outcomes list panes ---
        left, middle = rects["records"], rects["outcomes"]
        for label, box, list_key in (("Records", left, "records"), ("Completed outcomes", middle, "outcomes")):
            text(label, (box.x, box.y - 24), TEXT, width=box.width, font="section")
            border_color = EDGE_LIGHT if self.list_focus == list_key else EDGE
            draw_panel(surface, box, fill=RAISED, radius=RADIUS_CARD, border=border_color)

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
            text(record.name, (left.x + 10, y + 3), TEXT, left.width - rec_rpad - 14)
            text(
                f"{record.kind.title()} · {sum(map(len, record.results.values()))} outcomes · {record.status}",
                (left.x + 10, y + 19),
                MUTED,
                left.width - rec_rpad - 14,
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
