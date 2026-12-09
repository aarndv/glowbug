"""UI state and presentation for equal-budget comparison batches."""

from __future__ import annotations

from dataclasses import dataclass, field

import pygame

from .icons import draw_icon
from .theme import (
    AMBER,
    CONTROL_HEIGHT,
    EDGE,
    HOVER,
    MUTED,
    RADIUS_CARD,
    RADIUS_CONTROL,
    RADIUS_PANEL,
    RAISED,
    SECONDARY,
    SURFACE,
    TEXT,
    blend,
    draw_button,
    draw_panel,
    draw_scrollbar,
    draw_segmented_item,
    draw_segmented_track,
)
from .training import EpisodeResult, TrainingConfig


@dataclass
class CompareViewState:
    run: object | None = None
    status: str = "ready"
    detail: str = "Uses the current Training settings and map. Configure them in Training before starting."
    results: dict[str, list[EpisodeResult]] = field(default_factory=lambda: {"evolved": [], "random": []})
    config: TrainingConfig | None = None
    start_requested: bool = False
    selected_group: str = "evolved"
    selected_index: int = 0
    scroll: int = 0
    backend_detail: str = ""

    @property
    def active(self) -> bool:
        return bool(self.run is not None and self.run.running)

    def start(self, config: TrainingConfig) -> None:
        from .comparison import ComparisonRun
        if self.active:
            return
        self.config = config
        self.results = {"evolved": [], "random": []}
        self.selected_group, self.selected_index, self.scroll = "evolved", 0, 0
        self.status = "running"
        self.backend_detail = ""
        self.detail = "Starting equal episode batches. Completed outcomes are retained."
        self.run = ComparisonRun(config)
        self.run.start()

    def update(self) -> None:
        if self.run is None:
            return
        for kind, payload in self.run.drain_events():
            if kind == "started":
                self.config = payload
            elif kind == "episode":
                group, result = payload
                self.results[group].append(result)
                self.selected_group = group if not self.results[self.selected_group] else self.selected_group
                self.selected_index = min(self.selected_index, max(0, len(self.results[self.selected_group]) - 1))
            elif kind == "generation":
                continue
            elif kind == "backend":
                requested, actual, message = payload
                self.backend_detail = f"Evolved: {actual}; random baseline: cpu. {message}"
            elif kind == "finished":
                self.status = str(payload)
                self.detail = ("Stopped. Completed episodes are retained; totals may differ for a partial pair."
                               if self.status == "stopped" else "Batch completed. Select an episode below to replay it.")
            elif kind == "error":
                self.status, self.detail = "error", str(payload)

    def handle_event(self, event, layout) -> EpisodeResult | None:
        rects = self._rects(layout)
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_UP, pygame.K_DOWN):
                items = self.results[self.selected_group]
                if items:
                    self.selected_index = max(0, min(len(items) - 1, self.selected_index + (1 if event.key == pygame.K_DOWN else -1)))
                    visible = max(1, (rects["list"].height - 12) // 32)
                    self.scroll = min(self.scroll, self.selected_index)
                    self.scroll = max(self.scroll, self.selected_index - visible + 1)
            elif event.key == pygame.K_PAGEUP:
                self.scroll = max(0, self.scroll - 8)
            elif event.key == pygame.K_PAGEDOWN:
                self.scroll += 8
        elif event.type == pygame.MOUSEWHEEL:
            self.scroll = max(0, self.scroll - event.y * 3)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            action = next((key for key, rect in rects.items() if rect.collidepoint(event.pos)), None)
            if action == "list":
                visible = max(1, (rects["list"].height - 12) // 32)
                index = self.scroll + max(0, (event.pos[1] - rects["list"].y - 6) // 32)
                self.selected_index = min(index, max(0, len(self.results[self.selected_group]) - 1))
                self.scroll = max(0, min(self.scroll, max(0, len(self.results[self.selected_group]) - visible)))
            elif action:
                return self._activate(action)
        return None

    def _activate(self, action):
        if action == "start":
            if not self.active:
                self.start_requested = True
        elif action == "stop" and self.active:
            self.run.stop()
            self.status, self.detail = "stopping", "Stopping the batch; completed results are being kept."
        elif action in ("evolved", "random"):
            self.selected_group, self.selected_index, self.scroll = action, 0, 0
        elif action == "replay":
            values = self.results[self.selected_group]
            return values[self.selected_index] if values else None
        return None

    @staticmethod
    def _compute_layout(layout):
        r = layout.content_rect
        compact = r.height < 640
        pad = 24
        x = r.x + pad
        text_width = max(200, r.width - pad * 2)

        actions_y = r.y + (108 if compact else 114)
        start_rect = pygame.Rect(x, actions_y, 158, CONTROL_HEIGHT)
        stop_rect = pygame.Rect(start_rect.right + 8, actions_y, 128, CONTROL_HEIGHT)

        table_y = start_rect.bottom + (12 if compact else 16)
        row_h = 26 if compact else 30
        header_h = 30 if compact else 34
        table_h = header_h + 5 * row_h + 8
        table_rect = pygame.Rect(x, table_y, text_width, table_h)

        seg_y = table_rect.bottom + (10 if compact else 14)
        seg_w = min(308, text_width)
        seg_track = pygame.Rect(x, seg_y, seg_w, 34)
        seg_item_w = (seg_track.width - 8) // 2
        evolved_rect = pygame.Rect(seg_track.x + 3, seg_track.y + 3, seg_item_w, 28)
        random_rect = pygame.Rect(evolved_rect.right + 2, seg_track.y + 3, seg_track.width - 8 - seg_item_w, 28)

        list_y = seg_track.bottom + (8 if compact else 10)
        footer_h = 34
        list_h = max(112, r.bottom - footer_h - list_y)
        roster_width = round((r.width - 64) * 0.59)
        list_rect = pygame.Rect(x, list_y, roster_width, list_h)

        detail_x = list_rect.right + 16
        detail_w = max(180, r.right - pad - detail_x)
        detail_rect = pygame.Rect(detail_x, list_y, detail_w, list_h)

        replay_rect = pygame.Rect(
            detail_rect.x + 16,
            detail_rect.bottom - CONTROL_HEIGHT - 14,
            max(120, detail_rect.width - 32),
            CONTROL_HEIGHT,
        )

        rects = {
            "start": start_rect,
            "stop": stop_rect,
            "evolved": evolved_rect,
            "random": random_rect,
            "list": list_rect,
            "replay": replay_rect,
        }
        return rects, table_rect, seg_track, detail_rect, compact

    @classmethod
    def _rects(cls, layout):
        return cls._compute_layout(layout)[0]

    def draw(self, surface, layout, fonts, mouse, focus) -> None:
        from . import app
        from .training import baseline_seed

        r = layout.content_rect
        draw_panel(surface, r, fill=SURFACE, radius=RADIUS_PANEL)
        x, y = r.x + 24, r.y + 18
        text_width = r.width - 48

        def text(value, pos, color=SECONDARY, width=text_width, font="small"):
            app._text(surface, app._fitted_text(value, fonts[font], width), pos, fonts[font], color)

        text("Compare", (x, y), TEXT, font="title")
        cfg = self.config
        total = cfg.population_size * cfg.generation_limit if cfg else None
        setting = (
            f"{total:,} episodes/group · {cfg.step_limit:,} steps/episode · {total * cfg.step_limit:,} maximum steps/group"
            if cfg else "Configure population, generations, seed, fuel, detectors, and map in Training, then start a batch."
        )
        text(setting, (x, y + 32))
        seeds = (
            f"Run seed {cfg.seed} · Baseline action stream {baseline_seed(cfg.seed)} · {cfg.map_definition.name}"
            if cfg else "Both groups use the same episode rules. Each baseline matches its evolved partner's detectors."
        )
        text(seeds, (x, y + 52), MUTED)
        text(self.detail, (x, y + 72), AMBER if self.active else SECONDARY)

        rects, table, seg_track, detail_rect, compact = self._compute_layout(layout)
        for key, label, icon in (("start", "Start new batch", "play"), ("stop", "Stop batch", "stop")):
            enabled = (key == "start" and not self.active) or (key == "stop" and self.active)
            draw_button(
                surface,
                rects[key],
                label,
                fonts["small"],
                icon=icon,
                primary=(key == "start"),
                danger=(key == "stop"),
                hover=enabled and rects[key].collidepoint(mouse),
                enabled=enabled,
                focus=(focus == ("compare", key)),
                radius=RADIUS_CONTROL,
                draw_icon_fn=draw_icon,
            )

        if cfg:
            fuel, detectors = cfg.fuel_config, cfg.sensor_config
            meta_x = rects["stop"].right + 16
            meta_w = max(80, r.right - 24 - meta_x)
            text(
                f"Fuel {fuel.start_amount:g}/{fuel.capacity:g} · {fuel.movement_cost:g}/px · recharge x{fuel.recharge_multiplier:g}, {fuel.charge_range:g}px · walls {'on' if fuel.recharge_at_walls else 'off'}",
                (meta_x, rects["start"].y),
                MUTED,
                width=meta_w,
            )
            text(
                f"Detectors {detectors.min_rays}-{detectors.max_rays}, {detectors.ray_length:g}px, {detectors.fuel_per_ray_second:g}/s · purge {cfg.kill_percentage:g}% · protect {cfg.protect_top} · mutate {cfg.mutation_percentage:g}%",
                (meta_x, rects["start"].y + 18),
                MUTED,
                width=meta_w,
            )

        # --- Summary comparison table ---
        draw_panel(surface, table, fill=RAISED, radius=RADIUS_CARD)
        col = (table.x + 16, table.x + round(table.width * 0.40), table.x + round(table.width * 0.70))
        header_h = 30 if compact else 34
        row_h = 26 if compact else 30
        header_ty = table.y + (header_h - fonts["small"].get_height()) // 2
        for px, label in zip(col, ("Metric", "Evolved", "Random movement")):
            text(label, (px, header_ty), MUTED, width=table.width * 0.28)
        pygame.draw.line(surface, EDGE, (table.x + 12, table.y + header_h), (table.right - 12, table.y + header_h), 1)

        summaries = [self._summary(k) for k in ("evolved", "random")]
        rows = (
            ("Completed episodes", "completed"),
            ("Successes / success rate", "success"),
            ("Best / median fitness", "fitness"),
            ("Mean steps to goal (successes)", "steps"),
            ("Collision / out of fuel / timeout", "failures"),
        )
        row_divider = blend(RAISED, EDGE, 0.7)
        num_font_key = "number_sm" if "number_sm" in fonts else "small"
        for i, (label, key) in enumerate(rows):
            row_top = table.y + header_h + i * row_h
            if i > 0:
                pygame.draw.line(surface, row_divider, (table.x + 12, row_top), (table.right - 12, row_top), 1)
            label_y = row_top + (row_h - fonts["small"].get_height()) // 2
            num_y = row_top + (row_h - fonts[num_font_key].get_height()) // 2
            text(label, (col[0], label_y), SECONDARY, width=table.width * 0.36, font="small")
            for px, summary in zip(col[1:], summaries):
                text(summary[key], (px, num_y), TEXT, width=table.width * 0.28, font=num_font_key)

        # --- Segmented control above episode list ---
        draw_segmented_track(surface, seg_track, radius=RADIUS_CARD)
        for key, label in (
            ("evolved", f"Evolved ({len(self.results['evolved'])})"),
            ("random", f"Random ({len(self.results['random'])})"),
        ):
            draw_segmented_item(
                surface,
                rects[key],
                label,
                fonts["small"],
                active=(self.selected_group == key),
                hover=rects[key].collidepoint(mouse),
                focus=(focus == ("compare", key)),
                radius=RADIUS_CONTROL,
                draw_icon_fn=draw_icon,
            )
        hint_x = seg_track.right + 16
        hint_w = max(80, r.right - 24 - hint_x)
        text(
            self.backend_detail or "Select a sample · Up/Down or scroll",
            (hint_x, seg_track.centery - fonts["small"].get_height() // 2),
            MUTED,
            width=hint_w,
        )

        # --- Episode list ---
        list_rect = rects["list"]
        draw_panel(surface, list_rect, fill=SURFACE, radius=RADIUS_CARD)
        vals = self.results[self.selected_group]
        visible = max(1, (list_rect.height - 12) // 32)
        self.scroll = max(0, min(self.scroll, max(0, len(vals) - visible)))
        has_scroll = len(vals) > visible
        row_right_pad = 14 if has_scroll else 8
        previous_clip = surface.get_clip()
        surface.set_clip(list_rect.inflate(-8, -8))
        if not vals:
            text("No completed episodes yet.", (list_rect.x + 12, list_rect.y + 14), MUTED)
        for i, item in enumerate(vals[self.scroll:self.scroll + visible]):
            idx, yy = self.scroll + i, list_rect.y + 6 + i * 32
            if idx == self.selected_index:
                pygame.draw.rect(
                    surface,
                    HOVER,
                    pygame.Rect(list_rect.x + 5, yy, list_rect.width - row_right_pad - 3, 28),
                    border_radius=RADIUS_CONTROL,
                )
            label = f"G{item.generation} #{item.candidate} · {item.outcome.value} · {item.steps} steps · {item.fitness:.1f} fitness"
            text(label, (list_rect.x + 12, yy + 6), TEXT, width=list_rect.width - row_right_pad - 16)
        surface.set_clip(previous_clip)
        if has_scroll:
            draw_scrollbar(
                surface,
                pygame.Rect(list_rect.right - 8, list_rect.y + 6, 4, list_rect.height - 12),
                self.scroll,
                visible,
                len(vals),
            )

        # --- Right-hand sample detail card with docked Replay CTA ---
        draw_panel(surface, detail_rect, fill=RAISED, radius=RADIUS_CARD)
        detail_inner_x = detail_rect.x + 16
        detail_inner_w = max(80, detail_rect.width - 32)
        replay_rect = rects["replay"]
        detail_clip = pygame.Rect(
            detail_rect.x + 8,
            detail_rect.y + 8,
            detail_rect.width - 16,
            max(0, replay_rect.y - detail_rect.y - 16),
        )
        surface.set_clip(detail_clip)
        if vals:
            selected = vals[self.selected_index]
            dy = detail_rect.y + 14
            text(f"Selected sample · G{selected.generation} #{selected.candidate}", (detail_inner_x, dy), TEXT, width=detail_inner_w, font="section")
            dy += fonts["section"].get_height() + 8
            pygame.draw.line(surface, EDGE, (detail_inner_x, dy), (detail_rect.right - 16, dy), 1)
            dy += 10
            detail_lines = (
                (f"Action seed {selected.baseline_action_seed}" if selected.baseline_action_seed is not None else selected.codename, SECONDARY),
                (f"Outcome: {selected.outcome.value} · {selected.steps} steps · {selected.fitness:.1f} fitness", TEXT),
                (f"{len(selected.genome.ray_angles)} detectors · {selected.sensor_config.ray_length:g} px · fuel {selected.fuel_remaining:.1f}", MUTED),
            )
            for value, color in detail_lines:
                text(value, (detail_inner_x, dy), color, width=detail_inner_w)
                dy += 22
        else:
            text("Sample details", (detail_inner_x, detail_rect.y + 14), TEXT, width=detail_inner_w, font="section")
            text("Completed outcomes remain available after Stop.", (detail_inner_x, detail_rect.y + 42), MUTED, width=detail_inner_w)
        surface.set_clip(previous_clip)

        draw_button(
            surface,
            replay_rect,
            "Replay selected",
            fonts["small"],
            icon="replay",
            primary=bool(vals),
            hover=bool(vals) and replay_rect.collidepoint(mouse),
            enabled=bool(vals),
            focus=(focus == ("compare", "replay")),
            radius=RADIUS_CONTROL,
            draw_icon_fn=draw_icon,
        )

        text("Rates use completed episodes. Single episodes are samples; results describe this map and configuration.", (x, r.bottom - 26), MUTED)

    def _summary(self, group):
        from .comparison import summarize_results
        s = summarize_results(self.results[group])
        return {
            "completed": f"{s.completed}",
            "success": "—" if s.success_count is None else f"{s.success_count} / {s.success_rate:.0%}",
            "fitness": "—" if s.best_fitness is None else f"{s.best_fitness:.1f} / {s.median_fitness:.1f}",
            "steps": "—" if s.mean_steps_to_goal is None else f"{s.mean_steps_to_goal:.1f}",
            "failures": "—" if s.collision_count is None else f"{s.collision_count} / {s.out_of_fuel_count} / {s.timeout_count}",
        }
