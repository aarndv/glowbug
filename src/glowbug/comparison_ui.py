"""UI state and presentation for equal-budget comparison batches."""

from __future__ import annotations

from dataclasses import dataclass, field

import pygame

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
    def _rects(layout):
        r = layout.content_rect
        roster_width = round((r.width - 64) * .59)
        return {
            "start": pygame.Rect(r.x + 24, r.y + 116, 152, 36),
            "stop": pygame.Rect(r.x + 188, r.y + 116, 132, 36),
            "evolved": pygame.Rect(r.x + 24, r.y + 396, 144, 32),
            "random": pygame.Rect(r.x + 176, r.y + 396, 144, 32),
            "list": pygame.Rect(r.x + 24, r.y + 440, roster_width, r.height - 492),
            "replay": pygame.Rect(r.right - 180, r.bottom - 92, 156, 36),
        }

    def draw(self, surface, layout, fonts, mouse, focus) -> None:
        from . import app
        from .training import baseline_seed

        r = layout.content_rect
        app._panel(surface, r)
        x, y = r.x + 24, r.y + 18
        text_width = r.width - 48

        def text(value, pos, color=app.SECONDARY, width=text_width, font="small"):
            app._text(surface, app._fitted_text(value, fonts[font], width), pos, fonts[font], color)

        text("Compare", (x, y), app.TEXT, font="title")
        cfg = self.config
        total = cfg.population_size * cfg.generation_limit if cfg else None
        setting = (f"{total:,} episodes/group | {cfg.step_limit:,} steps/episode | {total * cfg.step_limit:,} maximum steps/group"
                   if cfg else "Configure population, generations, seed, fuel, detectors, and map in Training, then start a batch.")
        text(setting, (x, y + 34))
        seeds = (f"Run seed {cfg.seed} | Baseline action stream {baseline_seed(cfg.seed)} | {cfg.map_definition.name}"
                 if cfg else "Both groups use the same episode rules. Each baseline matches its evolved partner's detectors.")
        text(seeds, (x, y + 56), app.MUTED)
        text(self.detail, (x, y + 78), app.AMBER if self.active else app.SECONDARY)
        rects = self._rects(layout)
        for key, label, icon in (("start", "Start new batch", "play"), ("stop", "Stop batch", "stop")):
            enabled = (key == "start" and not self.active) or (key == "stop" and self.active)
            self._button(
                surface, rects[key], label, fonts["micro"] if key == "start" else fonts["small"],
                mouse, enabled, focus, key, app, primary=(key == "start"), danger=(key == "stop"), icon=icon,
            )
        if cfg:
            fuel, detectors = cfg.fuel_config, cfg.sensor_config
            text(f"Fuel {fuel.start_amount:g}/{fuel.capacity:g} | {fuel.movement_cost:g}/px | recharge x{fuel.recharge_multiplier:g}, {fuel.charge_range:g}px | walls {'on' if fuel.recharge_at_walls else 'off'}",
                 (x + 340, r.y + 116), app.MUTED, width=text_width - 340)
            text(f"Detectors {detectors.min_rays}-{detectors.max_rays}, {detectors.ray_length:g}px, {detectors.fuel_per_ray_second:g}/s | purge {cfg.kill_percentage:g}% | protect {cfg.protect_top} | mutate {cfg.mutation_percentage:g}%",
                 (x + 340, r.y + 138), app.MUTED, width=text_width - 340)

        table = pygame.Rect(x, r.y + 168, text_width, 212)
        app._panel(surface, table, fill=app.RAISED, radius=8)
        col = (table.x + 16, table.x + round(table.width * .39), table.x + round(table.width * .70))
        for px, label in zip(col, ("Metric", "Evolved", "Random movement")):
            text(label, (px, table.y + 12), width=table.width * .28)
        summaries = [self._summary(k) for k in ("evolved", "random")]
        rows = (("Completed episodes", "completed"), ("Successes / success rate", "success"),
                ("Best / median fitness", "fitness"), ("Mean steps to goal (successes)", "steps"),
                ("Collision / out of fuel / timeout", "failures"))
        for i, (label, key) in enumerate(rows):
            yy = table.y + 44 + i * 32
            text(label, (col[0], yy), width=table.width * .36)
            for px, summary in zip(col[1:], summaries):
                text(summary[key], (px, yy), app.TEXT, width=table.width * .28)

        for key, label in (("evolved", f"Evolved ({len(self.results['evolved'])})"), ("random", f"Random ({len(self.results['random'])})")):
            self._button(surface, rects[key], label, fonts["small"], mouse, True, focus, key, app, selected=self.selected_group == key)
        text(self.backend_detail or "Select a sample | Up/Down or scroll", (x + 336, r.y + 405), app.MUTED, width=text_width - 336)
        list_rect = rects["list"]
        app._panel(surface, list_rect, fill=app.SURFACE, radius=8)
        vals = self.results[self.selected_group]
        visible = max(1, (list_rect.height - 12) // 32)
        self.scroll = max(0, min(self.scroll, max(0, len(vals) - visible)))
        previous_clip = surface.get_clip()
        surface.set_clip(list_rect.inflate(-8, -8))
        if not vals:
            text("No completed episodes yet.", (list_rect.x + 12, list_rect.y + 14), app.MUTED)
        for i, item in enumerate(vals[self.scroll:self.scroll + visible]):
            idx, yy = self.scroll + i, list_rect.y + 6 + i * 32
            if idx == self.selected_index:
                pygame.draw.rect(surface, app.HOVER, pygame.Rect(list_rect.x + 5, yy, list_rect.width - 10, 28), border_radius=5)
            label = f"G{item.generation} #{item.candidate} | {item.outcome.value} | {item.steps} steps | {item.fitness:.1f} fitness"
            text(label, (list_rect.x + 12, yy + 5), app.TEXT, width=list_rect.width - 24)
        surface.set_clip(previous_clip)

        detail_x = list_rect.right + 16
        detail_width = r.right - 24 - detail_x
        if vals:
            selected = vals[self.selected_index]
            text(f"Selected sample: G{selected.generation} #{selected.candidate}", (detail_x, list_rect.y + 4), app.TEXT, width=detail_width)
            detail_lines = ((f"Action seed {selected.baseline_action_seed}" if selected.baseline_action_seed is not None
                             else selected.codename),
                            f"{len(selected.genome.ray_angles)} detectors | {selected.sensor_config.ray_length:g} px | fuel {selected.fuel_remaining:.1f}")
            for i, value in enumerate(detail_lines):
                text(value, (detail_x, list_rect.y + 30 + i * 22), width=detail_width)
        else:
            text("Completed outcomes remain available after Stop.", (detail_x, list_rect.y + 4), width=detail_width)
        self._button(surface, rects["replay"], "Replay selected", fonts["small"], mouse, bool(vals), focus, "replay", app, primary=bool(vals), icon="play")
        text("Rates use completed episodes. Single episodes are samples; results describe this map and configuration.", (x, r.bottom - 32), app.MUTED)

    def _summary(self, group):
        from .comparison import summarize_results
        s = summarize_results(self.results[group])
        return {"completed": f"{s.completed}", "success": "—" if s.success_count is None else f"{s.success_count} / {s.success_rate:.0%}", "fitness": "—" if s.best_fitness is None else f"{s.best_fitness:.1f} / {s.median_fitness:.1f}", "steps": "—" if s.mean_steps_to_goal is None else f"{s.mean_steps_to_goal:.1f}", "failures": "—" if s.collision_count is None else f"{s.collision_count} / {s.out_of_fuel_count} / {s.timeout_count}"}

    @staticmethod
    def _button(surface, rect, label, font, mouse, enabled, focus, key, app, selected=False, primary=False, danger=False, icon=None):
        hovering = enabled and rect.collidepoint(mouse)
        if not enabled:
            fill, border, ink = app.SURFACE, app.EDGE, app.QUIET
        elif primary:
            fill = (255, 200, 92) if hovering else app.AMBER
            border, ink = fill, app.BG
        elif danger:
            fill = (82, 38, 42) if hovering else app.CORAL_DARK
            border, ink = app.CORAL, app.TEXT
        elif selected:
            fill, border, ink = app.AMBER_DARK, app.AMBER, app.TEXT
        else:
            fill = app.HOVER if hovering else app.RAISED
            border = app.EDGE_LIGHT if hovering else app.EDGE
            ink = app.TEXT if hovering else app.SECONDARY
        pygame.draw.rect(surface, fill, rect, border_radius=8)
        pygame.draw.rect(surface, border, rect, 1, border_radius=8)
        if icon:
            img = font.render(label, True, ink)
            total_w = 14 + 6 + img.get_width()
            sx = rect.centerx - total_w // 2
            app._draw_icon(surface, icon, (sx + 7, rect.centery), ink)
            surface.blit(img, (sx + 20, rect.centery - img.get_height() // 2))
        else:
            app._center_text(surface, label, rect, font, ink)
