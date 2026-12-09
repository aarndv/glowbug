"""Run snapshots, portable JSON records, and background replay verification."""
from __future__ import annotations

from queue import Empty, Queue
from threading import Thread
from tkinter import Tk, TclError, filedialog

import pygame

from . import run_records
from .families import family_color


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

    @staticmethod
    def _rects(layout):
        r = layout.content_rect
        y = r.y + 122
        action_gap = 8
        action_width = (r.width - 48 - action_gap * (len(RunRecordsView.ACTIONS) - 1)) // len(RunRecordsView.ACTIONS)
        actions = {
            key: pygame.Rect(r.x + 24 + index * (action_width + action_gap), y,
                             action_width, 34)
            for index, key in enumerate(RunRecordsView.ACTIONS)
        }
        left_width = round((r.width - 64) * .31)
        return {
            **actions,
            "records": pygame.Rect(r.x + 24, y + 70, left_width, r.height - 216),
            "outcomes": pygame.Rect(r.x + 40 + left_width, y + 70, round((r.width - 64) * .39), r.height - 216),
        }

    def update(self):
        while True:
            try:
                success, label, detail = self.verify_queue.get_nowait()
            except Empty:
                return
            self.verifying = False
            self.message = f"Verified {label}: outcome, fitness, trajectory and fuel match." if success else f"Verification failed for {label}: {detail}"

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
        app._panel(surface, r)
        def text(value, pos, color=app.SECONDARY, width=None, font="small"):
            width = r.width - 48 if width is None else width
            app._text(surface, app._fitted_text(str(value), fonts[font], width), pos, fonts[font], color)
        text("Run records", (r.x + 24, r.y + 18), app.TEXT, font="title")
        text("Snapshots stay in memory. Export JSON to keep a run after closing Glowbug.", (r.x + 24, r.y + 52), app.MUTED)
        text(self.message, (r.x + 24, r.y + 78))
        rects = self._rects(layout)
        selected = self.selected()
        labels = ("Capture Training", "Capture Compare", "Import JSON", "Export selected", "Replay outcome", "Verify replay")
        for key, label in zip(self.ACTIONS, labels):
            enabled = key not in ("export", "replay", "verify") or (selected is not None and (key == "export" or selected[2] is not None) and (key != "verify" or not self.verifying))
            button_focus = ("training", key) if focus == ("runs", key) else None
            icon = "play" if key == "replay" else ("save" if key == "export" else None)
            app._draw_control_button(surface, rects[key], label, fonts, mouse, button_focus, key, enabled=enabled, primary=(key == "replay"), icon=icon)
        left, middle = rects["records"], rects["outcomes"]
        for label, box in (("Records", left), ("Completed outcomes", middle)):
            text(label, (box.x, box.y - 26), app.TEXT, font="section")
            app._panel(surface, box, fill=app.RAISED, radius=8)
            if self.list_focus == ("records" if box is left else "outcomes"):
                pygame.draw.rect(surface, app.EDGE_LIGHT, box, 1, border_radius=8)
        clip = surface.get_clip()
        surface.set_clip(left.inflate(-8, -8))
        visible = max(1, (left.height - 12) // 38)
        self.record_scroll = min(self.record_scroll, max(0, len(self.records) - visible))
        if not self.records: text("No records yet", (left.x + 12, left.y + 14), app.MUTED)
        for offset, record in enumerate(self.records[self.record_scroll:self.record_scroll + visible]):
            index, y = self.record_scroll + offset, left.y + 6 + offset * 38
            if index == self.selected_record:
                pygame.draw.rect(surface, app.HOVER, (left.x + 4, y, left.width - 8, 34), border_radius=5)
            text(record.name, (left.x + 10, y + 3), app.TEXT, left.width - 20)
            text(f"{record.kind.title()} · {sum(map(len, record.results.values()))} outcomes · {record.status}", (left.x + 10, y + 19), app.MUTED, left.width - 20)
        surface.set_clip(middle.inflate(-8, -8))
        entries = self._entries()
        visible = max(1, (middle.height - 12) // 32)
        self.result_scroll = min(self.result_scroll, max(0, len(entries) - visible))
        if not entries: text("Select a record with completed results", (middle.x + 12, middle.y + 14), app.MUTED)
        for offset, (group, result) in enumerate(entries[self.result_scroll:self.result_scroll + visible]):
            index, y = self.result_scroll + offset, middle.y + 6 + offset * 32
            if index == self.selected_result:
                pygame.draw.rect(surface, app.HOVER, (middle.x + 4, y, middle.width - 8, 28), border_radius=5)
            color = app.MUTED if group == "random" else family_color(result.family_name)
            app._aa_circle(surface, color, (middle.x + 14, y + 14), 4)
            text(f"{group.title()} · G{result.generation} #{result.candidate} · {result.outcome.value} · {result.fitness:.1f}", (middle.x + 26, y + 6), app.TEXT, middle.width - 36)
        surface.set_clip(clip)
        info_x = middle.right + 20
        width = r.right - 24 - info_x
        if selected:
            record, group, result = selected
            text(record.name, (info_x, left.y), app.TEXT, width, "section")
            cfg = record.config
            lines = [f"{record.kind.title()} | {record.status}", record.created_at[:19],
                     f"Map: {cfg.map_definition.name}", f"Run seed: {cfg.seed}",
                     f"Requested backend: {cfg.evaluation_backend}",
                     f"{cfg.population_size} x {cfg.generation_limit} | {cfg.step_limit} steps"]
            if result:
                lines += [f"Evaluated on: {result.evaluation_backend}", result.fitness_version,
                          result.codename, f"{group.title()} | {result.outcome.value}",
                          f"{result.steps} steps | fitness {result.fitness:.2f}",
                          f"Progress score: {result.progress_score}"]
                if result.baseline_action_seed is not None: lines += [f"Action seed: {result.baseline_action_seed}"]
            for i, line in enumerate(lines):
                text(line, (info_x, left.y + 32 + i * 23), width=width)
        text("Left/Right chooses a list; Up/Down selects. Replay uses the saved map and settings.", (r.x + 24, r.bottom - 18), app.MUTED)
