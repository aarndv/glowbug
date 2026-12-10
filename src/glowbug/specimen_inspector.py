"""Episode inspector with lineage navigation and optional God mode editing."""
from __future__ import annotations

from bisect import bisect_right
from math import cos, hypot, isfinite, pi, sin
import re
from types import SimpleNamespace

import pygame

from .fitness import FitnessBreakdown, fitness_breakdown
from .geometry import Circle, Polygon, RayResult, Rect, _ray_shape_distance, shape_clearance
from .families import family_color
from .family_view import FamilyView, ancestor_family_name
from .neural_view import NeuralNetworkView
from .simulation import (
    AGENT_RADIUS,
    AGENT_SPEED,
    FIXED_STEP,
    FOOD_LABEL,
    MAX_CHARGE_PER_SECOND,
    MIN_AGENT_SPEED,
    Outcome,
    SensorReading,
)
from .training import (
    EpisodeResult,
    PolicyGenome,
    ReactivePolicy,
    brain_weight_count,
    is_valid_weight_count,
    legacy_brain_weight_count,
)
from .goal import GOAL_LABEL, PLATFORM_RADIUS
from .goal_drawing import draw_goal_platform
from . import theme


_GEN_CAND_RE = re.compile(r"\bG(\d+)-(\d+)\b")
FOOD_COLOR = (64, 212, 168)


def _weight_labels(n: int, brain_type: str, legacy: bool) -> list[str]:
    """Generate readable per-weight labels for linear, mlp, and recurrent genomes."""
    if legacy:
        if brain_type == "linear":
            return ["Turn bias", *(f"Turn R{i + 1}" for i in range(n)), "Speed bias", *(f"Speed R{i + 1}" for i in range(n))]
        if brain_type == "mlp":
            labels = [f"Hidden H{k + 1} bias" for k in range(8)]
            for r in range(n):
                labels.extend(f"Input R{r + 1} → H{k + 1}" for k in range(8))
            labels.extend(f"Input Fuel → H{k + 1}" for k in range(8))
            labels.append("Output Turn bias")
            labels.extend(f"Output H{k + 1} → Turn" for k in range(8))
            labels.append("Output Speed bias")
            labels.extend(f"Output H{k + 1} → Speed" for k in range(8))
            return labels
        labels = [f"Hidden H{k + 1} bias" for k in range(6)]
        for r in range(n):
            labels.extend(f"Input R{r + 1} → H{k + 1}" for k in range(6))
        labels.extend(f"Input Fuel → H{k + 1}" for k in range(6))
        for k in range(6):
            labels.extend(f"Recurrent H{j + 1} → H{k + 1}" for j in range(6))
        labels.append("Output Turn bias")
        labels.extend(f"Output H{k + 1} → Turn" for k in range(6))
        labels.append("Output Speed bias")
        labels.extend(f"Output H{k + 1} → Speed" for k in range(6))
        return labels

    channels = ("obs", "goal", "food")
    props = ("Fuel", "Charge", "Speed")
    if brain_type == "linear":
        labels = ["Turn bias"]
        for r in range(n):
            labels.extend(f"Turn R{r + 1} {ch}" for ch in channels)
        labels.extend(f"Turn {p}" for p in props)
        labels.append("Speed bias")
        for r in range(n):
            labels.extend(f"Speed R{r + 1} {ch}" for ch in channels)
        labels.extend(f"Speed {p}" for p in props)
        return labels
    if brain_type == "mlp":
        labels = [f"Hidden H{k + 1} bias" for k in range(8)]
        for r in range(n):
            for ch in channels:
                labels.extend(f"Input R{r + 1} {ch} → H{k + 1}" for k in range(8))
        for p in props:
            labels.extend(f"Input {p} → H{k + 1}" for k in range(8))
        labels.append("Output Turn bias")
        labels.extend(f"Output H{k + 1} → Turn" for k in range(8))
        labels.append("Output Speed bias")
        labels.extend(f"Output H{k + 1} → Speed" for k in range(8))
        return labels
    labels = [f"Hidden H{k + 1} bias" for k in range(6)]
    for r in range(n):
        for ch in channels:
            labels.extend(f"Input R{r + 1} {ch} → H{k + 1}" for k in range(6))
    for p in props:
        labels.extend(f"Input {p} → H{k + 1}" for k in range(6))
    for k in range(6):
        labels.extend(f"Recurrent H{j + 1} → H{k + 1}" for j in range(6))
    labels.append("Output Turn bias")
    labels.extend(f"Output H{k + 1} → Turn" for k in range(6))
    labels.append("Output Speed bias")
    labels.extend(f"Output H{k + 1} → Speed" for k in range(6))
    return labels


def _resize_weights(weights: list[float], old_n: int, new_n: int, brain_type: str, legacy: bool) -> list[float]:
    """Resize a flat weight vector when adding/removing a detector ray."""
    if new_n == old_n:
        return list(weights)
    growing = new_n > old_n
    if legacy:
        if brain_type == "linear":
            tb, tw = weights[0], list(weights[1:1 + old_n])
            sb, sw = weights[1 + old_n], list(weights[2 + old_n:2 + 2 * old_n])
            if growing:
                tw.append(0.0); sw.append(0.0)
            else:
                tw.pop(); sw.pop()
            return [tb, *tw, sb, *sw]
        h = 8 if brain_type == "mlp" else 6
        head = list(weights[:h])
        ray_block = list(weights[h:h + old_n * h])
        tail = list(weights[h + old_n * h:])
        if growing:
            ray_block.extend([0.0] * h)
        else:
            del ray_block[-h:]
        return head + ray_block + tail

    if brain_type == "linear":
        stride = 3 * old_n + 4
        tb = weights[0]
        t_rays = list(weights[1:1 + 3 * old_n])
        t_prop = list(weights[1 + 3 * old_n:stride])
        sb = weights[stride]
        s_rays = list(weights[stride + 1:stride + 1 + 3 * old_n])
        s_prop = list(weights[stride + 1 + 3 * old_n:stride * 2])
        if growing:
            t_rays.extend([0.0, 0.0, 0.0])
            s_rays.extend([0.0, 0.0, 0.0])
        else:
            del t_rays[-3:]
            del s_rays[-3:]
        return [tb, *t_rays, *t_prop, sb, *s_rays, *s_prop]

    h = 8 if brain_type == "mlp" else 6
    per_ray = 3 * h
    head = list(weights[:h])
    ray_block = list(weights[h:h + old_n * per_ray])
    tail = list(weights[h + old_n * per_ray:])
    if growing:
        ray_block.extend([0.0] * per_ray)
    else:
        del ray_block[-per_ray:]
    return head + ray_block + tail


def _breakdown_for_result(r: EpisodeResult) -> FitnessBreakdown:
    """Compute a FitnessBreakdown for a recorded EpisodeResult via fitness.fitness_breakdown."""
    path = r.path if r.path else (r.map_definition.start,)
    ep = SimpleNamespace(
        course=r.map_definition.course,
        path=path,
        path_steps=r.path_steps if len(r.path_steps) == len(path) else tuple(range(len(path))),
        position=path[-1],
        steps=r.steps,
        step_limit=r.step_limit,
        outcome=r.outcome,
        progress=r.progress_score / 1000.0,
        fuel=r.fuel_remaining,
        fuel_config=r.fuel_config,
        map_definition=r.map_definition,
        food_unique_count=getattr(r, "food_unique_count", 0),
        peak_goal_overlap=getattr(r, "peak_goal_overlap", 0.0),
        peak_goal_progress=getattr(r, "peak_goal_progress", 0.0),
    )
    try:
        return fitness_breakdown(
            ep,
            version=getattr(r, "fitness_version", "ray-forage-survival-v8"),
            geodesic_shaping=bool(getattr(r, "geodesic_shaping", False)),
        )
    except Exception:
        return FitnessBreakdown(
            total=r.fitness,
            unique_cells=0,
            coverage=0.0,
            exploration=0.0,
            displacement=0.0,
            useful_movement=0.0,
            survival=1.0,
            failure_penalty=0.0,
            success_bonus=r.fitness if r.outcome is Outcome.SUCCESS else 0.0,
        )


def _activation_color(val: float) -> tuple[int, int, int]:
    """Map a tanh activation in [-1, +1] smoothly from blue (-1) through slate (0) to amber (+1)."""
    clamped = max(-1.0, min(1.0, float(val)))
    if clamped >= 0.0:
        return theme.blend(theme.RAISED, theme.AMBER, clamped)
    return theme.blend(theme.RAISED, theme.BLUE, -clamped)


class SpecimenInspector:
    """Inspect and replay an EpisodeResult with live fuel HUD, parent links, and family view."""

    def __init__(
        self,
        result: EpisodeResult,
        step: float = 0.0,
        selection_status: str = "Not selected yet",
        population_results: dict[int, list] | None = None,
        summaries: list | None = None,
        training_run=None,
        *,
        on_cryofreeze=None,
        on_cryofreeze_group=None,
    ) -> None:
        self.population_results = population_results or {}
        self.summaries = list(summaries or ())
        self.training_run = training_run
        self.on_cryofreeze = on_cryofreeze
        self.on_cryofreeze_group = on_cryofreeze_group
        self._cryo_btn = pygame.Rect(0, 0, 0, 0)
        self._edit_open = False
        self._edit_values: list[str] = []
        self._edit_labels: list[str] = []
        self._edit_focus = 0
        self._edit_error = ""
        self._edit_scroll = 0
        self._edit_viewport = pygame.Rect(0, 0, 0, 0)
        self._edit_scroll_max = 0
        self._edit_replace = True
        self._edit_original_angles: tuple[float, ...] = ()
        self._edit_original_angle_values: tuple[str, ...] = ()
        self._edit_brain_type: str = "linear"
        self._edit_ray_count: int = 0
        self._edit_legacy: bool = False
        self._edit_rects: list[pygame.Rect] = []
        self._right_tab: str = "brain"
        self._right_tab_rects: dict[str, pygame.Rect] = {}
        self._inspect_policy: ReactivePolicy | None = None
        self._fitness_breakdown: FitnessBreakdown | None = None
        self._toolbar_rects: dict[str, pygame.Rect] = {}
        self._feedback = ""
        self._feedback_until = 0
        self._edit_cancel = pygame.Rect(0, 0, 0, 0)
        self._edit_save = pygame.Rect(0, 0, 0, 0)
        self._edit_add = pygame.Rect(0, 0, 0, 0)
        self._edit_remove = pygame.Rect(0, 0, 0, 0)
        self._summary_by_gen = {item.generation: item for item in self.summaries}
        self._by_codename: dict[str, EpisodeResult] = {}
        self._by_gen_cand: dict[tuple[int, int], EpisodeResult] = {}
        for gen, items in self.population_results.items():
            for item in items:
                self._by_codename[item.codename] = item
                self._by_gen_cand[(item.generation, item.candidate)] = item

        self._history: list[tuple[EpisodeResult, float, str]] = []
        self.family_view: FamilyView | None = None
        self.neural_view: NeuralNetworkView | None = None
        self._expand_brain_btn = pygame.Rect(0, 0, 0, 0)
        self._brain_diag_rect = pygame.Rect(0, 0, 0, 0)
        self.paused = True
        self.speed = 1.0
        self.zoom = 1.0
        self._buttons: dict[str, pygame.Rect] = {}
        self._parent_links: list[tuple[pygame.Rect, EpisodeResult]] = []
        self._family_btn = pygame.Rect(0, 0, 0, 0)
        self._ancestor_btn = pygame.Rect(0, 0, 0, 0)
        self._back_btn = pygame.Rect(0, 0, 0, 0)
        self._dragging = False
        self._drag_y = 0
        self._viewport = pygame.Rect(0, 0, 0, 0)
        self._detail_rect = pygame.Rect(0, 0, 0, 0)
        self._close_rect = pygame.Rect(0, 0, 0, 0)
        self._zoom_in_rect = pygame.Rect(0, 0, 0, 0)
        self._zoom_out_rect = pygame.Rect(0, 0, 0, 0)
        self._load_specimen(result, step, selection_status)

    def _selection_for(self, result: EpisodeResult) -> str:
        summary = self._summary_by_gen.get(result.generation)
        if summary is None:
            return "Not selected yet"
        if result.candidate in getattr(summary, "protected_candidates", ()):
            return "Protected"
        return "Selected as parent" if result.candidate in summary.survivor_candidates else "Purged from parent pool"

    def _resolve_parent(self, parent_code: str) -> EpisodeResult | None:
        found = self._by_codename.get(parent_code)
        if found is not None:
            return found
        match = _GEN_CAND_RE.search(parent_code)
        if match:
            return self._by_gen_cand.get((int(match.group(1)), int(match.group(2))))
        return None

    def _load_specimen(self, result: EpisodeResult, step: float, selection_status: str) -> None:
        self.result = result
        self.neural_view = None
        self.elapsed = max(0.0, min(float(step), float(result.steps)))
        self.selection_status = str(selection_status)
        self.detail_scroll = 0
        self._cached_elapsed: float | None = None
        self._cached_frame = None
        self._food_collection_steps: tuple[tuple[float, ...], ...] | None = None
        self._ancestor_name = ancestor_family_name(result.family_name, self.population_results)
        self._fitness_breakdown = _breakdown_for_result(result)
        self._inspect_policy = None
        if result.baseline_action_seed is None:
            n_rays = len(result.genome.ray_angles)
            btype = getattr(result.genome, "brain_type", "linear")
            if n_rays > 0 and is_valid_weight_count(len(result.genome.weights), n_rays, btype):
                try:
                    self._inspect_policy = ReactivePolicy(result.genome, result.sensor_config)
                except ValueError:
                    self._inspect_policy = None
        self._static_rows = self._build_static_rows(result, self.selection_status)

    def _build_static_rows(self, r: EpisodeResult, selection_status: str) -> list[tuple[str, str | None]]:
        rows: list[tuple[str, str | None]] = [
            ("Final result", None),
            ("Selection", selection_status),
            ("Outcome", f"Timeout · {r.step_limit} steps" if r.outcome is Outcome.TIMEOUT else r.outcome.value.title()),
            ("Duration", f"{r.steps} / {r.step_limit} steps ({r.steps / 60:.2f}s)"),
            ("Fitness", f"{r.fitness:.4f}"),
        ]
        if r.goal_platform_enabled:
            rows.append(("Best goal overlap", f"{r.peak_goal_overlap:.1%}"))
        rows.extend([
            ("Progress score", str(r.progress_score)),
            ("End fuel", f"{r.fuel_remaining:.2f} / {r.fuel_config.capacity:g}"),
            ("Fuel consumed", f"{r.fuel_consumed:.2f} (detectors {r.detector_fuel_consumed:.2f})"),
            ("Fuel recharged", f"{r.fuel_recharged:.2f}"),
        ])
        if getattr(r.map_definition, "food_nodes", ()):
            rows.append((
                "Food foraged",
                f"{getattr(r, 'food_unique_count', 0)}/{len(r.map_definition.food_nodes)} nodes (+{getattr(r, 'food_fuel_gained', 0.0):.1f} fuel)",
            ))
        rows.extend([
            ("Configuration", None),
            ("Brain", f"{getattr(r.genome, 'brain_type', 'linear').upper()} · {len(r.genome.weights)} weights"),
            ("Generation / ID", f"Gen {r.generation} · Candidate #{r.candidate} · Seed {r.seed}"),
            ("Map", r.map_definition.name),
            ("Fuel rules", f"start {r.fuel_config.start_amount:g} · cap {r.fuel_config.capacity:g} · move {r.fuel_config.movement_cost:g} · ×{r.fuel_config.recharge_multiplier:g} · walls {'on' if r.fuel_config.recharge_at_walls else 'off'}"),
            (
                "Sensor rules",
                f"{len(r.genome.ray_angles)} rays ({r.sensor_config.min_rays}–{r.sensor_config.max_rays}) · "
                + (
                    f"{r.sensor_config.ray_length_bounds()[0]:.0f}–{r.sensor_config.ray_length_bounds()[1]:.0f}px (±{r.sensor_config.ray_length_jitter_pct:g}%)"
                    if r.sensor_config.randomize_ray_lengths
                    else f"{r.sensor_config.ray_length:g}px"
                )
                + f" · {r.sensor_config.fuel_per_ray_second:g}/s",
            ),
        ])
        backend = getattr(r, "evaluation_backend", None)
        fitness_version = getattr(r, "fitness_version", None)
        if backend is not None:
            rows.append(("Backend", f"{backend} · {fitness_version or ''}"))
        rows.append(("Policy weights", None))
        rows.extend((f"w{i}", f"{v:.5f}") for i, v in enumerate(r.genome.weights))
        return rows

    def _active_food_mask_at(self, step: float) -> tuple[bool, ...]:
        """Estimate which map FoodNodes are still active (uncollected) at `step`."""
        r = self.result
        nodes = getattr(r.map_definition, "food_nodes", ())
        if not nodes:
            return ()
        path = r.path
        psteps = r.path_steps
        if not path or not psteps:
            return tuple(True for _ in nodes)
        if self._food_collection_steps is None:
            # Index pickups once per specimen. Binary searches then support
            # forward playback, scrubbing and restart without rescanning paths.
            pickups: list[list[float]] = [[] for _ in nodes]
            collected_until = [0.0] * len(nodes)
            for (px, py), st in zip(path, psteps):
                for n_idx, node in enumerate(nodes):
                    until = collected_until[n_idx]
                    if until < 0.0 or st < until:
                        continue
                    if hypot(px - node.x, py - node.y) <= AGENT_RADIUS + node.radius:
                        pickups[n_idx].append(float(st))
                        collected_until[n_idx] = st + node.respawn_steps if node.respawn_steps > 0 else -1.0
            self._food_collection_steps = tuple(tuple(times) for times in pickups)
        active = []
        for node, times in zip(nodes, self._food_collection_steps):
            index = bisect_right(times, step) - 1
            active.append(index < 0 or (node.respawn_steps > 0 and step >= times[index] + node.respawn_steps))
        return tuple(active)

    def _frame_data(self):
        """Compute interpolated state, full split-channel ray readings, food mask, and live brain activations."""
        if self._cached_elapsed == self.elapsed and self._cached_frame is not None:
            return self._cached_frame
        pos, heading, fuel, est_speed = self._state()
        r = self.result
        course = r.map_definition.course
        eff_lengths = r.genome.effective_ray_lengths(r.sensor_config.ray_length)
        goal_pos = r.map_definition.waypoints[-1] if (r.goal_platform_enabled and r.map_definition.waypoints) else None
        goal_circle = Circle(*goal_pos, PLATFORM_RADIUS) if goal_pos is not None else None
        food_nodes = getattr(r.map_definition, "food_nodes", ())
        food_active = self._active_food_mask_at(self.elapsed)
        active_food_circles = tuple(
            Circle(node.x, node.y, node.radius)
            for node, is_act in zip(food_nodes, food_active)
            if is_act
        )

        readings: list[SensorReading] = []
        for r_idx, rel in enumerate(r.genome.ray_angles):
            ray_length = eff_lengths[r_idx]
            world_angle = heading + rel
            direction = (cos(world_angle), sin(world_angle))
            obs_hit = course.raycast(pos, world_angle, ray_length)
            obs_dist = obs_hit.distance
            obs_prox = max(0.0, min(1.0, (ray_length - obs_dist) / ray_length)) if obs_dist is not None else 0.0
            limit = obs_dist if obs_dist is not None else ray_length

            goal_dist: float | None = None
            goal_prox = 0.0
            if goal_circle is not None:
                if hypot(pos[0] - goal_circle.cx, pos[1] - goal_circle.cy) <= PLATFORM_RADIUS:
                    gd: float | None = 0.0
                else:
                    gd = _ray_shape_distance(pos, direction, goal_circle)
                if gd is not None and gd <= limit:
                    goal_dist = gd
                    goal_prox = max(0.0, min(1.0, (ray_length - gd) / ray_length))

            food_dist: float | None = None
            food_prox = 0.0
            if active_food_circles:
                for fc in active_food_circles:
                    if hypot(pos[0] - fc.cx, pos[1] - fc.cy) <= fc.radius:
                        fd: float | None = 0.0
                    else:
                        fd = _ray_shape_distance(pos, direction, fc)
                    if fd is not None and fd <= limit and (food_dist is None or fd < food_dist):
                        food_dist = fd
                if food_dist is not None:
                    food_prox = max(0.0, min(1.0, (ray_length - food_dist) / ray_length))

            best_result = obs_hit
            best_dist = obs_dist
            hit_kind = "none" if obs_dist is None else ("boundary" if obs_hit.hit_label == "boundary" else "obstacle")
            if goal_dist is not None and (best_dist is None or goal_dist < best_dist):
                best_dist = goal_dist
                best_result = RayResult(
                    (pos[0] + direction[0] * goal_dist, pos[1] + direction[1] * goal_dist),
                    goal_dist,
                    GOAL_LABEL,
                )
                hit_kind = "goal"
            if food_dist is not None and (best_dist is None or food_dist < best_dist):
                best_dist = food_dist
                best_result = RayResult(
                    (pos[0] + direction[0] * food_dist, pos[1] + direction[1] * food_dist),
                    food_dist,
                    FOOD_LABEL,
                )
                hit_kind = "food"

            readings.append(SensorReading(
                angle=world_angle,
                result=best_result,
                obstacle_proximity=obs_prox,
                goal_proximity=goal_prox,
                food_proximity=food_prox,
                hit_kind=hit_kind,
            ))
        readings_tuple = tuple(readings)

        # Compute live recharge rate for HUD & proprioception
        clearance = min((shape_clearance(pos, obs) - AGENT_RADIUS for _, obs in course.obstacles), default=float("inf"))
        if r.fuel_config.recharge_at_walls:
            b = course.bounds
            wall_c = min(pos[0] - b.left, b.right - pos[0], pos[1] - b.top, b.bottom - pos[1]) - AGENT_RADIUS
            clearance = min(clearance, wall_c)
        dead = self.elapsed >= r.steps and r.outcome in (Outcome.COLLISION, Outcome.OUT_OF_FUEL)
        charge_rate = (
            MAX_CHARGE_PER_SECOND * r.fuel_config.recharge_multiplier * (1.0 - clearance / r.fuel_config.charge_range)
            if (not dead and 0.0 < clearance < r.fuel_config.charge_range) else 0.0
        )

        activations = None
        if self._inspect_policy is not None:
            cap = max(1e-6, r.fuel_config.capacity)
            fuel_frac = max(0.0, min(1.0, fuel / cap))
            charge_norm = max(0.0, min(1.0, charge_rate / 15.0))
            speed_frac = max(0.0, min(1.0, (est_speed - MIN_AGENT_SPEED) / max(1e-6, AGENT_SPEED - MIN_AGENT_SPEED)))
            try:
                activations = self._inspect_policy.inspect_activations(readings_tuple, fuel_frac, charge_norm, speed_frac)
            except Exception:
                activations = None

        self._cached_elapsed = self.elapsed
        self._cached_frame = (pos, heading, fuel, readings_tuple, charge_rate, est_speed, food_active, activations)
        return self._cached_frame

    def update(self, elapsed: float) -> None:
        if self.family_view is not None:
            return
        if not self.paused and self.result.steps > 0:
            self.elapsed = min(float(self.result.steps), self.elapsed + max(0.0, elapsed) * 60.0 * self.speed)
            if self.elapsed >= self.result.steps:
                self.paused = True

    def handle_event(self, event: pygame.event.Event) -> bool:
        if self._edit_open:
            return self._handle_edit_event(event)
        if self.family_view is not None:
            if self.family_view.handle_event(event):
                self.family_view = None
            elif self.family_view.selected_specimen is not None:
                chosen = self.family_view.selected_specimen
                self.family_view = None
                self._navigate_to(chosen)
            return False
        if self.neural_view is not None:
            if self.neural_view.handle_event(event):
                self.neural_view = None
            return False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self._history:
                    self._navigate_back()
                    return False
                return True
            if event.key == pygame.K_SPACE:
                if self.elapsed >= self.result.steps:
                    self.elapsed = 0.0
                self.paused = not self.paused
            elif event.key == pygame.K_RIGHT:
                self.elapsed = min(float(self.result.steps), self.elapsed + 1.0)
                self.paused = True
            elif event.key == pygame.K_LEFT:
                self.elapsed = max(0.0, self.elapsed - 1.0)
                self.paused = True
            elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                self.zoom = min(4.0, self.zoom * 1.2)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.zoom = max(0.5, self.zoom / 1.2)
            elif event.key == pygame.K_LEFTBRACKET:
                self.speed = max(0.125, self.speed / 2)
            elif event.key == pygame.K_RIGHTBRACKET:
                self.speed = min(64.0, self.speed * 2)
        elif event.type == pygame.MOUSEWHEEL:
            position = pygame.mouse.get_pos()
            if self._detail_rect.collidepoint(position):
                self.detail_scroll = max(0, self.detail_scroll - event.y * 40)
            elif self._viewport.collidepoint(position):
                self.zoom = max(0.5, min(4.0, self.zoom * (1.12 ** event.y)))
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                pos = event.pos
                if self._history and self._back_btn.collidepoint(pos):
                    self._navigate_back()
                    return False
                if self._close_rect.collidepoint(pos):
                    return True
                if self.on_cryofreeze is not None and self._cryo_btn.width > 0 and self._cryo_btn.collidepoint(pos):
                    self.on_cryofreeze(self.result)
                    self._feedback = "Cryofrozen into Cryo Vault"
                    self._feedback_until = pygame.time.get_ticks() + 2600
                    return False
                for key, button in self._toolbar_rects.items():
                    if button.collidepoint(pos):
                        self._toolbar_action(key)
                        return False
                for tab_key, tab_rect in self._right_tab_rects.items():
                    if tab_rect.collidepoint(pos):
                        if self._right_tab != tab_key:
                            self._right_tab = tab_key
                            self.detail_scroll = 0
                        return False
                if self._family_btn.width > 0 and self._family_btn.collidepoint(pos):
                    fam = getattr(self.result, "family_name", "")
                    if fam:
                        self.family_view = FamilyView(
                        fam, self.population_results, self.summaries,
                        include_branches=False,
                        on_cryofreeze_group=self.on_cryofreeze_group,
                        on_cryofreeze_specimen=self.on_cryofreeze,
                    )
                    return False
                if self._ancestor_btn.width > 0 and self._ancestor_btn.collidepoint(pos):
                    fam = getattr(self.result, "family_name", "")
                    if fam:
                        self.family_view = FamilyView(
                        self._ancestor_name, self.population_results, self.summaries,
                        include_branches=True,
                        on_cryofreeze_group=self.on_cryofreeze_group,
                        on_cryofreeze_specimen=self.on_cryofreeze,
                    )
                    return False
                for link_rect, parent_res in self._parent_links:
                    if link_rect.collidepoint(pos):
                        self._navigate_to(parent_res)
                        return False
                target = next((key for key, rect in self._buttons.items() if rect.collidepoint(pos)), None)
                if target == "play":
                    if self.elapsed >= self.result.steps:
                        self.elapsed = 0.0
                    self.paused = not self.paused
                elif target == "restart":
                    self.elapsed = 0.0
                    self.paused = True
                elif target == "step":
                    self.elapsed = min(float(self.result.steps), self.elapsed + 1.0)
                    self.paused = True
                elif target == "slower":
                    self.speed = max(0.125, self.speed / 2)
                elif target == "faster":
                    self.speed = min(64.0, self.speed * 2)
                if target is not None:
                    return False
                if self._right_tab == "brain" and self._detail_rect.collidepoint(pos):
                    if (
                        (self._expand_brain_btn.width > 0 and self._expand_brain_btn.collidepoint(pos))
                        or (self._brain_diag_rect.width > 0 and self._brain_diag_rect.collidepoint(pos))
                    ):
                        self.neural_view = NeuralNetworkView(self)
                        return False
                if self._zoom_in_rect.collidepoint(pos):
                    self.zoom = min(4.0, self.zoom * 1.2)
                elif self._zoom_out_rect.collidepoint(pos):
                    self.zoom = max(0.5, self.zoom / 1.2)
                elif self._detail_rect.collidepoint(pos):
                    self._dragging, self._drag_y = True, pos[1]
            elif event.button == 4:
                if self._viewport.collidepoint(event.pos):
                    self.zoom = min(4.0, self.zoom * 1.12)
                elif self._detail_rect.collidepoint(event.pos):
                    self.detail_scroll = max(0, self.detail_scroll - 36)
            elif event.button == 5:
                if self._viewport.collidepoint(event.pos):
                    self.zoom = max(0.5, self.zoom / 1.12)
                elif self._detail_rect.collidepoint(event.pos):
                    self.detail_scroll += 36
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._dragging = False
        elif event.type == pygame.MOUSEMOTION and self._dragging:
            delta = event.pos[1] - self._drag_y
            self._drag_y = event.pos[1]
            if self._detail_rect.collidepoint(event.pos):
                self.detail_scroll = max(0, self.detail_scroll - delta)
        return False

    def _navigate_to(self, target: EpisodeResult) -> None:
        self._history.append((self.result, self.elapsed, self.selection_status))
        self.paused = True
        self._load_specimen(target, 0.0, self._selection_for(target))

    def _god_enabled(self) -> bool:
        return bool(self.training_run is not None and getattr(self.training_run, "god_mode", False))

    def _can_edit(self) -> bool:
        return bool(self._god_enabled() and self.training_run.can_edit_specimen(self.result.generation))

    def _toolbar_action(self, action: str) -> None:
        if action == "edit":
            if self._can_edit():
                self._begin_edit()
            else:
                self._feedback = "Editing is available only while God mode is paused on the current generation"
        else:
            try:
                if action == "purge":
                    self.training_run.purge_specimen(self.result.generation, self.result.candidate)
                    self._feedback = "Specimen excluded from parent selection"
                elif action == "force":
                    self.training_run.force_parent(self.result.generation, self.result.candidate)
                    self._feedback = "Specimen forced into parent selection"
                elif action == "family":
                    self.training_run.purge_family(self.result.generation, self.result.family_name)
                    self._feedback = f"Family {self.result.family_name} excluded from parent selection"
            except ValueError as exc:
                self._feedback = str(exc)

    def _begin_edit(self) -> None:
        genome = self.result.genome
        n = len(genome.ray_angles)
        btype = getattr(genome, "brain_type", "linear")
        legacy = (
            len(genome.weights) == legacy_brain_weight_count(n, btype)
            and len(genome.weights) != brain_weight_count(n, btype)
        )
        self._edit_brain_type = btype
        self._edit_ray_count = n
        self._edit_legacy = legacy
        self._edit_labels = [f"Detector {i + 1} angle (deg)" for i in range(n)]
        self._edit_values = [repr(angle * 180 / pi) for angle in genome.ray_angles]
        self._edit_original_angles = genome.ray_angles
        self._edit_original_angle_values = tuple(self._edit_values)
        self._edit_labels += _weight_labels(n, btype, legacy)
        self._edit_values += [repr(value) for value in genome.weights]
        self._edit_focus = 0
        self._edit_replace = True
        self._edit_scroll = 0
        self._edit_error = ""
        self._edit_open = True
        pygame.key.start_text_input()

    def _handle_edit_event(self, event) -> bool:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self._edit_open = False
                pygame.key.stop_text_input()
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._commit_edit()
            elif event.key == pygame.K_TAB and self._edit_values:
                step = -1 if event.mod & pygame.KMOD_SHIFT else 1
                self._edit_focus = (self._edit_focus + step) % len(self._edit_values)
                self._edit_replace = True
                self._ensure_edit_focus_visible()
            elif event.key == pygame.K_BACKSPACE:
                self._edit_values[self._edit_focus] = "" if self._edit_replace else self._edit_values[self._edit_focus][:-1]
                self._edit_replace = False
            elif event.key == pygame.K_a and (event.mod & pygame.KMOD_CTRL):
                self._edit_replace = True
        elif event.type == pygame.TEXTINPUT:
            value = event.text
            if all(char in "0123456789.-+eE" for char in value):
                if self._edit_replace:
                    self._edit_values[self._edit_focus] = ""
                self._edit_values[self._edit_focus] += value
                self._edit_replace = False
        elif event.type == pygame.MOUSEWHEEL and self._edit_viewport.collidepoint(pygame.mouse.get_pos()):
            self._edit_scroll = max(0, min(self._edit_scroll_max, self._edit_scroll - event.y * 50))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._edit_add.collidepoint(event.pos):
                self._adjust_detector_count(1)
            elif self._edit_remove.collidepoint(event.pos):
                self._adjust_detector_count(-1)
            elif self._edit_cancel.collidepoint(event.pos):
                self._edit_open = False
                pygame.key.stop_text_input()
            elif self._edit_save.collidepoint(event.pos):
                self._commit_edit()
            elif self._edit_viewport.collidepoint(event.pos):
                for index, rect in enumerate(self._edit_rects):
                    if rect.collidepoint(event.pos):
                        self._edit_focus = index
                        self._edit_replace = True
                        self._ensure_edit_focus_visible()
                        break
        return False

    def _adjust_detector_count(self, delta: int) -> None:
        n = self._edited_detector_count()
        config = self.result.sensor_config
        new_n = max(config.min_rays, min(config.max_rays, n + delta))
        if new_n == n:
            return
        angles = [self._safe_float(value, 0.0) for value in self._edit_values[:n]]
        weights = [self._safe_float(value, 0.0) for value in self._edit_values[n:]]
        if new_n > n:
            angles.append(0.0)
        else:
            angles.pop()
        resized_weights = _resize_weights(weights, n, new_n, self._edit_brain_type, self._edit_legacy)
        self._edit_ray_count = new_n
        self._edit_labels = [f"Detector {i + 1} angle (deg)" for i in range(new_n)]
        self._edit_values = [repr(value) for value in angles]
        self._edit_labels += _weight_labels(new_n, self._edit_brain_type, self._edit_legacy)
        self._edit_values += [repr(value) for value in resized_weights]
        self._edit_focus = min(self._edit_focus, len(self._edit_values) - 1)
        self._ensure_edit_focus_visible()

    def _edited_detector_count(self) -> int:
        return self._edit_ray_count

    def _ensure_edit_focus_visible(self) -> None:
        if not self._edit_values or not self._edit_viewport.height:
            return
        rows = (len(self._edit_values) + 1) // 2
        row = self._edit_focus % rows
        top, bottom = row * 28, row * 28 + 24
        if top < self._edit_scroll:
            self._edit_scroll = top
        elif bottom > self._edit_scroll + self._edit_viewport.height:
            self._edit_scroll = bottom - self._edit_viewport.height
        self._edit_scroll = max(0, min(self._edit_scroll_max, self._edit_scroll))

    @staticmethod
    def _safe_float(value, default):
        try:
            parsed = float(value)
            return parsed if isfinite(parsed) else default
        except (TypeError, ValueError):
            return default

    def _commit_edit(self) -> None:
        try:
            parsed = [float(value) for value in self._edit_values]
            if not all(isfinite(value) for value in parsed):
                raise ValueError("Enter finite numbers for every trait")
            n = self._edited_detector_count()
            angles = parsed[:n]
            if any(not -360.0 <= value <= 360.0 for value in angles):
                raise ValueError("Detector angles must be between -360 and 360 degrees")
            weights = parsed[n:]
            expected = (
                legacy_brain_weight_count(n, self._edit_brain_type)
                if self._edit_legacy
                else brain_weight_count(n, self._edit_brain_type)
            )
            if len(weights) != expected:
                raise ValueError(f"Expected {expected} weights for {self._edit_brain_type} with {n} rays, got {len(weights)}")
            if any(not -4.0 <= value <= 4.0 for value in weights):
                raise ValueError("Policy weights must be between -4 and 4")
            normalized_angles = tuple(
                self._edit_original_angles[i] if i < len(self._edit_original_angles)
                and self._edit_values[i] == self._edit_original_angle_values[i]
                else (value * pi / 180.0) % (2.0 * pi)
                for i, value in enumerate(angles)
            )
            preserved_lengths = (
                self.result.genome.ray_lengths
                if len(self.result.genome.ray_lengths) == len(normalized_angles)
                else ()
            )
            self.training_run.edit_specimen(
                self.result.generation, self.result.candidate,
                PolicyGenome(tuple(weights), normalized_angles, brain_type=self._edit_brain_type, ray_lengths=preserved_lengths),
            )
            self._edit_open = False
            pygame.key.stop_text_input()
            self._feedback = "Trait changes queued for authoritative reevaluation"
        except ValueError as exc:
            self._edit_error = str(exc)


    def _navigate_back(self) -> None:
        prev_res, prev_elapsed, prev_status = self._history.pop()
        self.paused = True
        self._load_specimen(prev_res, prev_elapsed, prev_status)

    def draw(self, surface: pygame.Surface, fonts: dict, mouse: tuple) -> None:
        from . import app

        if self.family_view is not None:
            self.family_view.draw(surface, fonts, mouse)
            return
        if self.neural_view is not None:
            self.neural_view.draw(surface, fonts, mouse)
            return

        surface.blit(app._get_scrim(surface.get_size(), 170), (0, 0))
        w, h = surface.get_size()
        rect = pygame.Rect(10, 10, max(1, w - 20), max(1, h - 20)) if (w < 1120 or h < 720) else pygame.Rect(24, 24, w - 48, h - 48)
        theme.draw_panel(surface, rect, fill=theme.BG, radius=theme.RADIUS_PANEL, border=theme.EDGE_LIGHT)

        title_font = fonts["title"]
        small_font = fonts["small"]
        num_font = fonts["number_sm"]
        pad = 22
        header_h = 62

        family_name = getattr(self.result, "family_name", "")
        is_baseline = (self.result.baseline_action_seed is not None) or not family_name
        identity_color = theme.MUTED if is_baseline else family_color(family_name)

        self._close_rect = pygame.Rect(rect.right - pad - theme.ICON_BTN_SIZE, rect.y + 15, theme.ICON_BTN_SIZE, theme.ICON_BTN_SIZE)
        close_hover = self._close_rect.collidepoint(mouse)
        theme.draw_icon_button(surface, self._close_rect, "close", hover=close_hover)
        right_edge = self._close_rect.x
        if self.on_cryofreeze is not None:
            self._cryo_btn = pygame.Rect(self._close_rect.x - 10 - 118, rect.y + 15, 118, theme.CONTROL_HEIGHT)
            theme.draw_button(
                surface,
                self._cryo_btn,
                "Cryofreeze",
                small_font,
                icon="cryo",
                hover=self._cryo_btn.collidepoint(mouse),
            )
            right_edge = self._cryo_btn.x
        else:
            self._cryo_btn = pygame.Rect(0, 0, 0, 0)

        title_x = rect.x + pad
        if self._history:
            self._back_btn = pygame.Rect(rect.x + pad, rect.y + 15, 84, theme.CONTROL_HEIGHT)
            theme.draw_button(
                surface,
                self._back_btn,
                "Back",
                small_font,
                icon="chevron_left",
                hover=self._back_btn.collidepoint(mouse),
            )
            title_x = self._back_btn.right + 14
        else:
            self._back_btn = pygame.Rect(0, 0, 0, 0)

        theme.aa_circle(surface, identity_color, (title_x + 6, rect.y + 31), 6)
        title_width = max(80, right_edge - (title_x + 20) - 12)
        app._text(surface, app._fitted_text(self.result.codename, title_font, title_width), (title_x + 20, rect.y + 18), title_font, theme.TEXT)

        content_top = rect.y + header_h
        content_bottom = rect.bottom - 54
        content_h = max(120, content_bottom - content_top)
        left_w = int((rect.width - 3 * pad) * 0.60)
        left = pygame.Rect(rect.x + pad, content_top, left_w, content_h)
        right = pygame.Rect(left.right + pad, content_top, rect.right - pad - (left.right + pad), content_h)

        self._viewport = pygame.Rect(left.x, left.y, left.width, max(120, left.height - 54))
        theme.draw_panel(surface, left, fill=theme.SURFACE, radius=theme.RADIUS_CARD)
        theme.draw_panel(surface, right, fill=theme.SURFACE, radius=theme.RADIUS_CARD)

        pos, heading, fuel, readings, charge_rate, est_speed, food_active, activations = self._frame_data()
        self._draw_course(surface, self._viewport, fonts, pos, heading, fuel, readings, charge_rate, food_active)

        # Playback & zoom toolbar in a flat BG transport strip under viewport
        btn_s = theme.ICON_BTN_SIZE
        strip_y = left.bottom - 45
        strip_h = btn_s + 4
        btn_y = strip_y + 2
        cx = left.x + 12 + 4
        self._zoom_out_rect = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        self._zoom_in_rect = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 6
        divider_x = cx
        cx += 7

        self._buttons = {}
        self._buttons["play"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        self._buttons["restart"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        self._buttons["step"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 6
        self._buttons["slower"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        speed_rect = pygame.Rect(cx, btn_y, 46, btn_s)
        cx += 46 + 2
        self._buttons["faster"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 4

        strip_rect = pygame.Rect(left.x + 12, strip_y, cx - (left.x + 12), strip_h)
        theme.draw_panel(surface, strip_rect, fill=theme.BG, radius=theme.RADIUS_CARD)
        pygame.draw.line(surface, theme.EDGE, (divider_x, strip_rect.y + 6), (divider_x, strip_rect.bottom - 6), 1)

        theme.draw_icon_button(surface, self._zoom_out_rect, "zoom_out", hover=self._zoom_out_rect.collidepoint(mouse))
        theme.draw_icon_button(surface, self._zoom_in_rect, "zoom_in", hover=self._zoom_in_rect.collidepoint(mouse))

        for key, icon_name in (
            ("play", "play" if self.paused else "pause"),
            ("restart", "restart"),
            ("step", "step_forward"),
            ("slower", "slower"),
            ("faster", "faster"),
        ):
            button = self._buttons[key]
            theme.draw_icon_button(
                surface,
                button,
                icon_name,
                hover=button.collidepoint(mouse),
                active=(key == "play" and not self.paused),
            )
        app._center_text(surface, f"{self.speed:g}×", speed_rect, num_font, theme.SECONDARY)
        step_str = f"Step {int(self.elapsed)} / {self.result.steps}"
        step_img = num_font.render(step_str, True, theme.SECONDARY)
        surface.blit(step_img, (left.right - 14 - step_img.get_width(), strip_rect.centery - step_img.get_height() // 2))

        # Right panel: pinned Lineage & Family card, compact 2-tab pill, scrollable content below
        lineage_bottom = self._draw_lineage_card(surface, right, fonts, mouse, is_baseline, family_name)
        tab_y = lineage_bottom + 8
        tab_track = pygame.Rect(right.x + 12, tab_y, right.width - 24, 30)
        theme.draw_segmented_track(surface, tab_track, radius=theme.RADIUS_CONTROL)
        self._right_tab_rects = {}
        half_w = (tab_track.width - 8) // 2
        for idx, (tab_key, tab_lbl) in enumerate((("brain", "Brain & Score"), ("telemetry", "Telemetry"))):
            trect = pygame.Rect(
                tab_track.x + 3 + idx * (half_w + 2),
                tab_track.y + 3,
                half_w if idx == 0 else tab_track.right - 3 - (tab_track.x + 3 + half_w + 2),
                tab_track.height - 6,
            )
            self._right_tab_rects[tab_key] = trect
            theme.draw_segmented_item(
                surface,
                trect,
                tab_lbl,
                small_font,
                active=(self._right_tab == tab_key),
                hover=trect.collidepoint(mouse),
                radius=theme.RADIUS_BADGE,
            )
        self._detail_rect = pygame.Rect(right.x, tab_track.bottom + 6, right.width, max(60, right.bottom - (tab_track.bottom + 6)))
        if self._right_tab == "brain":
            self._draw_brain_and_score(
                surface, self._detail_rect, fonts, mouse, pos, heading, fuel, readings, charge_rate, est_speed, activations
            )
        else:
            self._expand_brain_btn = pygame.Rect(0, 0, 0, 0)
            self._brain_diag_rect = pygame.Rect(0, 0, 0, 0)
            self._draw_details(surface, self._detail_rect, fonts, pos, heading, fuel, readings)

        pygame.draw.line(surface, theme.EDGE, (rect.x + pad, content_bottom + 10), (rect.right - pad, content_bottom + 10), 1)
        if not self._god_enabled():
            footer = "Space: play/pause  ·  Left / Right: step  ·  [ / ]: speed  ·  Wheel: zoom / scroll  ·  Click parents or family to navigate"
            app._text(surface, app._fitted_text(footer, small_font, rect.width - pad * 2), (rect.x + pad, rect.bottom - 32), small_font, theme.MUTED)

        self._toolbar_rects = {}
        if self._god_enabled():
            current = self.result.generation == getattr(self.training_run, "_population_generation", None)
            x = rect.x + pad
            btn_y = rect.bottom - 42
            for key, label, width, icon, is_danger in (
                ("purge", "Purge specimen", 148, "trash", True),
                ("force", "Force parent", 116, None, False),
                ("family", "Purge family", 128, "trash", True),
                ("edit", "Edit traits", 112, "edit", False),
            ):
                button = pygame.Rect(x, btn_y, width, theme.CONTROL_HEIGHT)
                self._toolbar_rects[key] = button
                enabled = current and (self._can_edit() if key == "edit" else True)
                theme.draw_button(
                    surface,
                    button,
                    label,
                    small_font,
                    icon=icon,
                    danger=is_danger,
                    hover=button.collidepoint(mouse),
                    enabled=enabled,
                )
                x = button.right + 8
            feedback = self._feedback or ("Current generation controls" if current else "Historical specimens are read only")
            fb_x = x + 6
            fb_w = max(0, rect.right - pad - fb_x)
            if fb_w > 24:
                fb_y = btn_y + (theme.CONTROL_HEIGHT - small_font.get_height()) // 2
                app._text(surface, app._fitted_text(feedback, small_font, fb_w), (fb_x, fb_y), small_font, theme.MUTED)

        if close_hover and not self._edit_open:
            app._draw_tooltip(surface, "Close (Esc)", self._close_rect, fonts)
        if self._edit_open:
            self._draw_edit_modal(surface, fonts, mouse)

    def _draw_edit_modal(self, surface, fonts, mouse):
        from . import app
        w, h = surface.get_size()
        surface.blit(app._get_scrim((w, h), 190), (0, 0))
        rows = (len(self._edit_values) + 1) // 2
        row_pitch = 28
        input_h = 24
        footer_h = 72
        modal_h = min(h - 36, 76 + rows * row_pitch + footer_h)
        modal_w = min(w - 32, 740)
        modal = pygame.Rect((w - modal_w) // 2, (h - modal_h) // 2, modal_w, modal_h)
        theme.draw_panel(surface, modal, fill=theme.BG, radius=theme.RADIUS_PANEL, border=theme.EDGE_LIGHT)

        edited_count = self._edited_detector_count()
        weight_count = max(0, len(self._edit_values) - edited_count)
        app._text(surface, "Edit evolvable traits", (modal.x + 20, modal.y + 14), fonts["section"], theme.TEXT)
        sub_txt = f"Brain: {self._edit_brain_type.upper()} · {weight_count} weights · Angles -360..360° · Weights -4..4"
        app._text(surface, app._fitted_text(sub_txt, fonts["small"], modal.width - 180), (modal.x + 20, modal.y + 42), fonts["small"], theme.MUTED)
        self._edit_add = pygame.Rect(modal.right - 20 - 28, modal.y + 14, 28, 28)
        self._edit_remove = pygame.Rect(self._edit_add.x - 4 - 28, modal.y + 14, 28, 28)
        det_label = f"Detectors: {edited_count}"
        det_img = fonts["small"].render(det_label, True, theme.SECONDARY)
        surface.blit(det_img, (self._edit_remove.x - 10 - det_img.get_width(), self._edit_remove.centery - det_img.get_height() // 2))
        theme.draw_icon_button(
            surface,
            self._edit_remove,
            "minus",
            hover=self._edit_remove.collidepoint(mouse),
            enabled=edited_count > self.result.sensor_config.min_rays,
        )
        theme.draw_icon_button(
            surface,
            self._edit_add,
            "plus",
            hover=self._edit_add.collidepoint(mouse),
            enabled=edited_count < self.result.sensor_config.max_rays,
        )

        self._edit_rects = []
        gap = 20
        col_w = (modal.width - 40 - gap) // 2
        content_y = modal.y + 70
        self._edit_viewport = pygame.Rect(modal.x + 14, content_y, modal.width - 28, max(40, modal.bottom - footer_h - content_y))
        total_content_h = rows * row_pitch
        self._edit_scroll_max = max(0, total_content_h - self._edit_viewport.height)
        self._edit_scroll = max(0, min(self._edit_scroll, self._edit_scroll_max))
        old_clip = surface.get_clip()
        surface.set_clip(self._edit_viewport)
        for index, (label, value) in enumerate(zip(self._edit_labels, self._edit_values)):
            col, row = divmod(index, rows)
            x, y = modal.x + 20 + col * (col_w + gap), content_y + row * row_pitch - self._edit_scroll
            app._text(surface, app._fitted_text(label, fonts["small"], col_w - 94), (x, y + 4), fonts["small"], theme.MUTED)
            field = pygame.Rect(x + col_w - 88, y, 88, input_h)
            self._edit_rects.append(field)
            focused = index == self._edit_focus
            if focused and not self._edit_replace:
                shown = value
            else:
                try:
                    shown = f"{float(value):.6g}"
                except ValueError:
                    shown = value
            theme.draw_input(
                surface,
                field,
                shown,
                fonts["number_sm"],
                editing=focused,
                hover=field.collidepoint(mouse),
                padding_x=8,
            )
        surface.set_clip(old_clip)
        if self._edit_scroll_max:
            track = pygame.Rect(modal.right - 10, self._edit_viewport.y + 2, 4, self._edit_viewport.height - 4)
            theme.draw_scrollbar(surface, track, self._edit_scroll, self._edit_viewport.height, total_content_h)

        # Dedicated footer separated by hairline: error row above, scroll hint + actions below
        footer_top = modal.bottom - footer_h
        pygame.draw.line(surface, theme.EDGE, (modal.x + 20, footer_top + 4), (modal.right - 20, footer_top + 4), 1)
        if self._edit_error:
            app._text(surface, app._fitted_text(self._edit_error, fonts["small"], modal.width - 40), (modal.x + 20, footer_top + 10), fonts["small"], theme.CORAL)

        self._edit_save = pygame.Rect(modal.right - 20 - 92, modal.bottom - 40, 92, theme.CONTROL_HEIGHT)
        self._edit_cancel = pygame.Rect(self._edit_save.x - 8 - 88, modal.bottom - 40, 88, theme.CONTROL_HEIGHT)
        if self._edit_scroll_max:
            hint_w = max(40, self._edit_cancel.x - (modal.x + 20) - 12)
            hint_y = self._edit_cancel.centery - fonts["micro"].get_height() // 2
            app._text(surface, app._fitted_text("Scroll or Tab to reach every field", fonts["micro"], hint_w), (modal.x + 20, hint_y), fonts["micro"], theme.MUTED)
        theme.draw_button(surface, self._edit_cancel, "Cancel", fonts["small"], hover=self._edit_cancel.collidepoint(mouse))
        theme.draw_button(surface, self._edit_save, "Apply", fonts["small"], primary=True, hover=self._edit_save.collidepoint(mouse))

    def _draw_lineage_card(self, surface, right: pygame.Rect, fonts, mouse, is_baseline: bool, family_name: str) -> int:
        from . import app

        self._parent_links = []
        self._family_btn = pygame.Rect(0, 0, 0, 0)
        self._ancestor_btn = pygame.Rect(0, 0, 0, 0)

        card_x = right.x + 12
        card_w = right.width - 24
        y = right.y + 12
        ancestor = self._ancestor_name if not is_baseline else ""
        is_branched = bool(ancestor and ancestor != family_name)
        parents = self.result.parent_codes or ()
        card_h = 114 + (32 if parents else 22)
        card = pygame.Rect(card_x, y, card_w, card_h)
        theme.draw_panel(surface, card, fill=theme.RAISED, radius=theme.RADIUS_CARD)

        # Current Family (prominent)
        app._text(surface, "Current family", (card.x + 14, card.y + 10), fonts["small"], theme.MUTED)
        if is_baseline:
            app._text(surface, "Baseline / unassigned", (card.x + 14, card.y + 28), fonts["section"], theme.SECONDARY)
        else:
            fam_col = family_color(family_name)
            theme.aa_circle(surface, fam_col, (card.x + 20, card.y + 39), 5)
            btn_w = 104
            app._text(surface, app._fitted_text(family_name, fonts["section"], card.width - btn_w - 48), (card.x + 32, card.y + 29), fonts["section"], theme.TEXT)
            if self.population_results:
                self._family_btn = pygame.Rect(card.right - btn_w - 12, card.y + 24, btn_w, 28)
                theme.draw_button(
                    surface,
                    self._family_btn,
                    "View family",
                    fonts["small"],
                    hover=self._family_btn.collidepoint(mouse),
                    radius=theme.RADIUS_CONTROL,
                )

        # Ancestor Family (prominent)
        anc_y = card.y + 62
        app._text(surface, "Ancestor family", (card.x + 14, anc_y), fonts["small"], theme.MUTED)
        if is_baseline:
            app._text(surface, "—", (card.x + 14, anc_y + 18), fonts["body"], theme.MUTED)
        else:
            anc_col = family_color(ancestor)
            theme.aa_circle(surface, anc_col, (card.x + 20, anc_y + 27), 4)
            btn_w = 104
            app._text(surface, app._fitted_text(ancestor, fonts["body"], card.width - btn_w - 48), (card.x + 32, anc_y + 18), fonts["body"], theme.TEXT if is_branched else theme.SECONDARY)
            if is_branched and self.population_results:
                self._ancestor_btn = pygame.Rect(card.right - btn_w - 12, anc_y + 12, btn_w, 28)
                theme.draw_button(
                    surface,
                    self._ancestor_btn,
                    "View lineage",
                    fonts["small"],
                    hover=self._ancestor_btn.collidepoint(mouse),
                    radius=theme.RADIUS_CONTROL,
                )
            else:
                tag_w = fonts["micro"].size("Founder")[0] + 14
                tag = pygame.Rect(card.right - tag_w - 12, anc_y + 17, tag_w, 19)
                theme.draw_badge(surface, tag, "Founder", fonts["micro"], fill=theme.SURFACE, ink=theme.MUTED, border=theme.EDGE)

        # Clickable Parent pointers
        par_y = card.y + 108
        pygame.draw.line(surface, theme.EDGE, (card.x + 12, par_y - 4), (card.right - 12, par_y - 4), 1)
        app._text(surface, "Parents", (card.x + 14, par_y + 4), fonts["small"], theme.MUTED)
        if not parents:
            app._text(surface, "Founder (no parents)", (card.x + 76, par_y + 4), fonts["small"], theme.SECONDARY)
        else:
            px = card.x + 74
            max_x = card.right - 12
            for pcode in parents:
                target = self._resolve_parent(pcode)
                match = _GEN_CAND_RE.search(pcode)
                short_lbl = f"G{match.group(1)}-{match.group(2)}" if match else pcode[:14]
                pill_w = min(max_x - px, fonts["number_sm"].size(short_lbl)[0] + (24 if target else 14))
                if pill_w < 34:
                    break
                pill = pygame.Rect(px, par_y + 1, pill_w, 22)
                if target is not None:
                    hov = pill.collidepoint(mouse)
                    pcol = family_color(target.family_name)
                    pygame.draw.rect(surface, theme.HOVER if hov else theme.RAISED, pill, border_radius=theme.RADIUS_CONTROL)
                    pygame.draw.rect(surface, theme.AMBER if hov else theme.EDGE_LIGHT, pill, 1, border_radius=theme.RADIUS_CONTROL)
                    theme.aa_circle(surface, pcol, (pill.x + 9, pill.centery), 3)
                    app._text(surface, short_lbl, (pill.x + 17, pill.y + 4), fonts["number_sm"], theme.AMBER if hov else theme.TEXT)
                    self._parent_links.append((pill, target))
                else:
                    pygame.draw.rect(surface, theme.SURFACE, pill, border_radius=theme.RADIUS_CONTROL)
                    app._center_text(surface, short_lbl, pill, fonts["number_sm"], theme.MUTED)
                px += pill_w + 6

        return card.bottom

    def _draw_course(self, surface, viewport, fonts, pos, heading, fuel, readings, charge_rate, food_active=()):
        from . import app

        result = self.result
        identity_color = theme.MUTED if result.baseline_action_seed is not None else family_color(result.family_name)
        definition = result.map_definition
        course = definition.course
        old_clip = surface.get_clip()
        surface.set_clip(viewport)
        pygame.draw.rect(surface, theme.COURSE, viewport, border_radius=theme.RADIUS_CARD)
        eff_lengths = result.genome.effective_ray_lengths(result.sensor_config.ray_length)
        max_ray_len = max(eff_lengths, default=result.sensor_config.ray_length)
        diameter = 2 * (max_ray_len + 30)
        scale = min((viewport.width - 48) / diameter, (viewport.height - 92) / diameter) * self.zoom
        ox = viewport.centerx - pos[0] * scale
        oy = viewport.centery - pos[1] * scale

        def p(point):
            return int(ox + point[0] * scale), int(oy + point[1] * scale)

        b = course.bounds
        brect = pygame.Rect(p((b.x, b.y)), (max(1, int(b.width * scale)), max(1, int(b.height * scale))))
        pygame.draw.rect(surface, theme.COURSE, brect)
        pygame.draw.rect(surface, theme.EDGE_LIGHT, brect, 2)
        if result.goal_platform_enabled and definition.waypoints:
            draw_goal_platform(surface, p(definition.waypoints[-1]), scale)
        obstacle_colors = getattr(definition, "obstacle_colors", ()) or ()
        for index, (name, shape) in enumerate(course.obstacles):
            color = obstacle_colors[index] if index < len(obstacle_colors) and obstacle_colors[index] is not None else theme.OBSTACLE
            if isinstance(shape, Rect):
                pygame.draw.rect(surface, color, pygame.Rect(p((shape.x, shape.y)), (max(1, int(shape.width * scale)), max(1, int(shape.height * scale)))))
            elif isinstance(shape, Circle):
                pygame.draw.circle(surface, color, p((shape.cx, shape.cy)), max(1, int(shape.radius * scale)))
            elif isinstance(shape, Polygon):
                pygame.draw.polygon(surface, color, [p(v) for v in shape.vertices])

        # Render active and collected FoodNodes
        food_nodes = getattr(definition, "food_nodes", ())
        for idx, node in enumerate(food_nodes):
            fp = p((node.x, node.y))
            r_px = max(4, int(round(node.radius * scale)))
            is_act = food_active[idx] if idx < len(food_active) else True
            if is_act:
                aura_r = r_px + max(3, int(round(4 * scale)))
                aura = pygame.Surface((aura_r * 2 + 2, aura_r * 2 + 2), pygame.SRCALPHA)
                pygame.draw.circle(aura, (*FOOD_COLOR, 48), (aura_r + 1, aura_r + 1), aura_r)
                surface.blit(aura, (fp[0] - aura_r - 1, fp[1] - aura_r - 1))
                theme.aa_circle(surface, FOOD_COLOR, fp, aura_r, width=1)
                theme.aa_circle(surface, theme.blend(theme.COURSE, FOOD_COLOR, 0.38), fp, r_px)
                theme.aa_circle(surface, FOOD_COLOR, fp, r_px, width=1)
                theme.aa_circle(surface, theme.AMBER, fp, max(2, r_px // 2))
                lbl = f"+{int(round(node.energy))}"
                app._text(surface, lbl, (fp[0] + aura_r + 3, fp[1] - fonts["micro"].get_height() // 2), fonts["micro"], FOOD_COLOR)
            else:
                theme.aa_circle(surface, theme.EDGE_LIGHT, fp, r_px, width=1)
                theme.aa_circle(surface, theme.QUIET, fp, max(2, r_px // 3), width=1)

        for point in definition.waypoints:
            theme.aa_circle(surface, theme.AMBER, p(point), max(3, int(4 * scale)))
        path = result.path
        if len(path) > 1:
            pygame.draw.lines(surface, identity_color, False, [p(point) for point in path], max(1, int(2 * scale)))
        center = p(pos)
        sensitivities = result.genome.ray_sensitivities()
        for r_idx, reading in enumerate(readings):
            hit = reading.result
            end_pt = p(hit.end)
            s = sensitivities[r_idx] if r_idx < len(sensitivities) else 0.5
            beam_col = theme.sensitivity_ray_color(s, hit=hit.hit)
            width = 2 if s >= 0.55 else 1
            if width >= 2:
                pygame.draw.line(surface, beam_col, center, end_pt, width)
            else:
                theme.aa_line(surface, beam_col, center, end_pt)
            if hit.hit:
                if reading.hit_kind == "goal" or hit.hit_label == GOAL_LABEL:
                    dot_col = theme.AMBER
                elif reading.hit_kind == "food" or hit.hit_label == FOOD_LABEL:
                    dot_col = FOOD_COLOR
                else:
                    dot_col = theme.CORAL
                theme.aa_circle(surface, theme.BG, end_pt, 4)
                theme.aa_circle(surface, dot_col, end_pt, 3)
        radius = max(7, int(12 * scale))
        theme.aa_circle(surface, theme.BG, center, radius + 2)
        theme.aa_circle(surface, identity_color, center, radius)
        tip = p((pos[0] + cos(heading) * 16, pos[1] + sin(heading) * 16))
        pygame.draw.line(surface, theme.BG, center, tip, max(2, int(2 * scale)))

        # Prominent live Fuel + Telemetry HUD strip at the bottom of the course viewport
        hud = pygame.Rect(viewport.x + 12, viewport.bottom - 52, viewport.width - 24, 40)
        theme.draw_panel(surface, hud, fill=theme.BG, radius=theme.RADIUS_CARD)
        cap = max(1e-6, result.fuel_config.capacity)
        pct = max(0.0, min(1.0, fuel / cap))
        fuel_color = theme.GREEN if pct > 0.25 else theme.CORAL
        fuel_label = f"Fuel {fuel:.1f}/{result.fuel_config.capacity:g} ({pct:.0%})"
        fuel_img = fonts["number_sm"].render(fuel_label, True, theme.TEXT)
        surface.blit(fuel_img, (hud.x + 12, hud.y + 6))
        left_info_right = hud.x + 12 + fuel_img.get_width()
        if charge_rate > 0.0:
            chg_txt = f"+{charge_rate:.1f}/s"
            chg_img = fonts["number_sm"].render(chg_txt, True, theme.GREEN)
            chg_x = left_info_right + 10
            surface.blit(chg_img, (chg_x, hud.y + 6))
            left_info_right = chg_x + chg_img.get_width()
        gauge = pygame.Rect(hud.x + 12, hud.y + 25, min(220, hud.width // 2 - 24), 7)
        pygame.draw.rect(surface, theme.SURFACE, gauge, border_radius=4)
        fill_w = round(gauge.width * pct)
        if fill_w:
            pygame.draw.rect(surface, fuel_color, pygame.Rect(gauge.x, gauge.y, fill_w, gauge.height), border_radius=4)

        left_hud_right = max(gauge.right, left_info_right)
        telem_max_w = max(40, hud.right - 12 - left_hud_right - 16)
        telem = f"Pos {pos[0]:.1f}, {pos[1]:.1f}  ·  Hdg {heading * 180 / pi:.1f}°  ·  {len(readings)} rays"
        telem_img = fonts["number_sm"].render(app._fitted_text(telem, fonts["number_sm"], telem_max_w), True, theme.SECONDARY)
        surface.blit(telem_img, (hud.right - 12 - telem_img.get_width(), hud.centery - telem_img.get_height() // 2))
        surface.set_clip(old_clip)

    def _state(self):
        r = self.result
        if not r.path:
            return (r.map_definition.start, 0.0, r.fuel_config.start_amount, 0.0)
        index = max(0, min(len(r.path) - 1, bisect_right(r.path_steps, self.elapsed) - 1))
        position = r.path[index]
        heading = r.path_headings[min(index, len(r.path_headings) - 1)]
        fuel = r.path_fuel[min(index, len(r.path_fuel) - 1)]
        est_speed = 0.0
        if index + 1 < len(r.path) and index + 1 < len(r.path_steps):
            a, b = r.path_steps[index], r.path_steps[index + 1]
            t = max(0.0, min(1.0, (self.elapsed - a) / (b - a))) if b > a else 0.0
            nxt = r.path[index + 1]
            dx, dy = nxt[0] - position[0], nxt[1] - position[1]
            position = (position[0] + dx * t, position[1] + dy * t)
            heading = r.path_headings[index] + (r.path_headings[index + 1] - r.path_headings[index]) * t
            fuel = r.path_fuel[index] + (r.path_fuel[index + 1] - r.path_fuel[index]) * t
            if b > a:
                est_speed = min(AGENT_SPEED, hypot(dx, dy) / ((b - a) * FIXED_STEP))
        elif index > 0 and index < len(r.path_steps):
            a, b = r.path_steps[index - 1], r.path_steps[index]
            if b > a:
                prev = r.path[index - 1]
                est_speed = min(AGENT_SPEED, hypot(position[0] - prev[0], position[1] - prev[1]) / ((b - a) * FIXED_STEP))
        return position, heading, fuel, est_speed

    def _draw_brain_and_score(self, surface, rect, fonts, mouse, pos, heading, fuel, readings, charge_rate, est_speed, activations):
        from . import app

        r = self.result
        small = fonts["small"]
        micro = fonts["micro"]
        num = fonts["number_sm"]
        bd = self._fitness_breakdown

        old_clip = surface.get_clip()
        clip_rect = rect.inflate(-10, -6)
        surface.set_clip(clip_rect)
        pad_x = rect.x + 12
        inner_w = max(80, rect.width - 24)
        y = rect.y + 6 - self.detail_scroll

        # --- Section 1: Fitness Breakdown Stacked Bar & Rows ---
        app._text(surface, "FITNESS BREAKDOWN", (pad_x, y), micro, theme.AMBER)
        tot_str = f"{r.fitness:.1f}"
        tot_w = num.size(tot_str)[0]
        app._text(surface, tot_str, (pad_x + inner_w - tot_w, y - 2), num, theme.TEXT)
        y += 18

        is_success = r.outcome is Outcome.SUCCESS
        if bd is not None:
            if is_success:
                segments = [
                    ("Goal base", max(0.0, bd.success_bonus), theme.GREEN),
                    ("Speed", max(0.0, bd.speed_bonus), theme.AMBER),
                    ("Fuel", max(0.0, bd.fuel_bonus), theme.BLUE),
                    ("Food", max(0.0, bd.food_bonus), FOOD_COLOR),
                ]
            else:
                segments = [
                    ("Geodesic", max(0.0, bd.geodesic_bonus), theme.BLUE),
                    ("Goal overlap", max(0.0, bd.goal_overlap_bonus), theme.GREEN),
                    ("Exploration", max(0.0, bd.exploration_bonus if bd.exploration_bonus > 0 else bd.exploration), theme.AMBER),
                    ("Food", max(0.0, bd.food_bonus), FOOD_COLOR),
                ]
            seg_total = sum(v for _, v, _ in segments)
            bar_rect = pygame.Rect(pad_x, y, inner_w, 12)
            pygame.draw.rect(surface, theme.BG, bar_rect, border_radius=4)
            if seg_total > 1e-6:
                bx = bar_rect.x
                non_zero = [(lbl, v, col) for lbl, v, col in segments if v > 1e-6]
                for idx, (_, val, col) in enumerate(non_zero):
                    sw = (bar_rect.right - bx) if idx == len(non_zero) - 1 else max(2, round(bar_rect.width * (val / seg_total)))
                    sw = min(sw, bar_rect.right - bx)
                    if sw > 0:
                        pygame.draw.rect(
                            surface, col, pygame.Rect(bx, bar_rect.y, sw, bar_rect.height),
                            border_top_left_radius=4 if idx == 0 else 0,
                            border_bottom_left_radius=4 if idx == 0 else 0,
                            border_top_right_radius=4 if idx == len(non_zero) - 1 else 0,
                            border_bottom_right_radius=4 if idx == len(non_zero) - 1 else 0,
                        )
                        bx += sw
            pygame.draw.rect(surface, theme.EDGE, bar_rect, 1, border_radius=4)
            y += 18

            speed_fuel = bd.speed_bonus + bd.fuel_bonus
            outcome_tag = (
                "Goal" if r.outcome is Outcome.SUCCESS
                else "Collision" if r.outcome is Outcome.COLLISION
                else "Fuel" if r.outcome is Outcome.OUT_OF_FUEL
                else "Timeout"
            )
            mult_col = theme.GREEN if bd.survival_multiplier >= 0.99 else (theme.CORAL if r.outcome is Outcome.COLLISION else theme.AMBER)
            rows = [
                ("Geodesic", f"+{bd.geodesic_bonus:.1f}", theme.BLUE),
                ("Goal overlap", f"+{bd.goal_overlap_bonus:.1f}" if not is_success else f"+{bd.success_bonus:.0f} (goal)", theme.GREEN),
                ("Exploration", f"+{bd.exploration_bonus if bd.exploration_bonus > 0 else bd.exploration:.1f}", theme.AMBER),
                ("Food", f"+{bd.food_bonus:.1f}", FOOD_COLOR),
                ("Speed & Fuel", f"+{speed_fuel:.1f}" if speed_fuel > 0 else "—", theme.BLUE if speed_fuel > 0 else theme.MUTED),
                ("Survival mult.", f"{bd.survival_multiplier:.2f}× {outcome_tag}", mult_col),
            ]
            col_w = (inner_w - 10) // 2
            for idx, (lbl, val_str, col) in enumerate(rows):
                r_idx, c_idx = divmod(idx, 2)
                rx = pad_x + c_idx * (col_w + 10)
                ry = y + r_idx * 19
                theme.aa_circle(surface, col, (rx + 4, ry + 7), 3)
                vw = num.size(val_str)[0]
                app._text(surface, app._fitted_text(lbl, small, max(24, col_w - vw - 14)), (rx + 12, ry), small, theme.MUTED)
                app._text(surface, val_str, (rx + col_w - vw, ry + 1), num, col if lbl == "Survival mult." else theme.TEXT)
            y += 3 * 19 + 8

        pygame.draw.line(surface, theme.EDGE, (pad_x, y), (pad_x + inner_w, y), 1)
        y += 10

        # --- Section 2: Live Brain Visualizer ---
        btype = getattr(r.genome, "brain_type", "linear")
        can_expand = bool(activations is not None and btype in ("mlp", "recurrent") and activations.get("hidden"))
        app._text(surface, f"LIVE BRAIN · {btype.upper()}", (pad_x, y + 3), micro, theme.AMBER)
        if can_expand:
            exp_w = 84
            exp_rect = pygame.Rect(pad_x + inner_w - exp_w, y - 3, exp_w, 24)
            clipped_exp = exp_rect.clip(clip_rect)
            self._expand_brain_btn = clipped_exp
            theme.draw_button(
                surface,
                exp_rect,
                "Expand",
                micro,
                icon="expand",
                hover=clipped_exp.width > 0 and clipped_exp.collidepoint(mouse),
                radius=theme.RADIUS_BADGE,
            )
            y += 24
        else:
            self._expand_brain_btn = pygame.Rect(0, 0, 0, 0)
            y += 18

        # Proprioception pills: Fuel %, Charge +X/s, Speed %
        cap = max(1e-6, r.fuel_config.capacity)
        fuel_pct = max(0.0, min(1.0, fuel / cap))
        spd_val = float(activations["speed"]) if activations is not None else est_speed
        spd_pct = max(0.0, min(1.0, (spd_val - MIN_AGENT_SPEED) / max(1e-6, AGENT_SPEED - MIN_AGENT_SPEED)))
        pills = (
            (f"Fuel {fuel_pct:.0%}", theme.GREEN if fuel_pct > 0.25 else theme.CORAL),
            (f"Chg +{charge_rate:.1f}/s" if charge_rate > 0.05 else "Chg 0/s", theme.GREEN if charge_rate > 0.05 else theme.MUTED),
            (f"Spd {spd_pct:.0%}", theme.BLUE),
        )
        pill_gap = 6
        pill_w = (inner_w - pill_gap * 2) // 3
        for idx, (ptxt, pcol) in enumerate(pills):
            prect = pygame.Rect(pad_x + idx * (pill_w + pill_gap), y, pill_w, 22)
            pygame.draw.rect(surface, theme.BG, prect, border_radius=theme.RADIUS_BADGE)
            pygame.draw.rect(surface, theme.EDGE, prect, 1, border_radius=theme.RADIUS_BADGE)
            app._center_text(surface, app._fitted_text(ptxt, micro, pill_w - 6), prect, micro, pcol)
        y += 28

        # Live Output Meters: Steer (-1..+1 centered) and Speed (15..210 px/s)
        steering = float(activations["steering"]) if activations is not None else 0.0
        speed_out = float(activations["speed"]) if activations is not None else est_speed

        # Steer meter
        app._text(surface, "Steer", (pad_x, y), small, theme.MUTED)
        st_txt = f"{steering:+.2f}"
        app._text(surface, st_txt, (pad_x + inner_w - num.size(st_txt)[0], y), num, theme.TEXT)
        bar_x = pad_x + 48
        bar_w = max(40, inner_w - 48 - 54)
        st_bar = pygame.Rect(bar_x, y + 4, bar_w, 8)
        pygame.draw.rect(surface, theme.BG, st_bar, border_radius=4)
        mid_x = st_bar.centerx
        fill_px = round(abs(steering) * (st_bar.width / 2.0))
        if fill_px > 0:
            if steering >= 0:
                pygame.draw.rect(surface, theme.AMBER, pygame.Rect(mid_x, st_bar.y, min(fill_px, st_bar.right - mid_x), st_bar.height), border_radius=3)
            else:
                pygame.draw.rect(surface, theme.BLUE, pygame.Rect(max(st_bar.x, mid_x - fill_px), st_bar.y, min(fill_px, mid_x - st_bar.x), st_bar.height), border_radius=3)
        pygame.draw.line(surface, theme.EDGE_LIGHT, (mid_x, st_bar.y - 1), (mid_x, st_bar.bottom), 1)
        pygame.draw.rect(surface, theme.EDGE, st_bar, 1, border_radius=4)
        y += 20

        # Speed meter
        app._text(surface, "Speed", (pad_x, y), small, theme.MUTED)
        sp_txt = f"{speed_out:.0f}px/s"
        app._text(surface, sp_txt, (pad_x + inner_w - num.size(sp_txt)[0], y), num, theme.TEXT)
        sp_bar = pygame.Rect(bar_x, y + 4, bar_w, 8)
        pygame.draw.rect(surface, theme.BG, sp_bar, border_radius=4)
        sp_frac = max(0.0, min(1.0, (speed_out - MIN_AGENT_SPEED) / max(1e-6, AGENT_SPEED - MIN_AGENT_SPEED)))
        sp_fill = round(sp_bar.width * sp_frac)
        if sp_fill > 0:
            pygame.draw.rect(surface, theme.GREEN, pygame.Rect(sp_bar.x, sp_bar.y, sp_fill, sp_bar.height), border_radius=4)
        pygame.draw.rect(surface, theme.EDGE, sp_bar, 1, border_radius=4)
        y += 24

        # Brain diagram canvas
        diag_h = 196
        diag_rect = pygame.Rect(pad_x, y, inner_w, diag_h)
        clipped_diag = diag_rect.clip(clip_rect) if can_expand else pygame.Rect(0, 0, 0, 0)
        self._brain_diag_rect = clipped_diag
        diag_hover = can_expand and clipped_diag.width > 0 and clipped_diag.collidepoint(mouse)
        theme.draw_panel(
            surface,
            diag_rect,
            fill=theme.BG,
            radius=theme.RADIUS_CARD,
            border=theme.AMBER if diag_hover else theme.EDGE,
        )
        if activations is None:
            app._center_text(surface, "Random baseline — no neural weights", diag_rect, small, theme.MUTED)
        elif btype == "linear":
            self._draw_linear_polar(surface, diag_rect, fonts, readings, activations)
        else:
            self._draw_neural_diagram(surface, diag_rect, fonts, readings, activations)
        y += diag_h + 10

        surface.set_clip(old_clip)
        total_h = (y + self.detail_scroll) - rect.y
        max_scroll = max(0, total_h - rect.height + 8)
        self.detail_scroll = min(max_scroll, self.detail_scroll)
        if max_scroll:
            track = pygame.Rect(rect.right - 6, rect.y + 8, 4, rect.height - 16)
            theme.draw_scrollbar(surface, track, self.detail_scroll, rect.height, rect.height + max_scroll)

    def _draw_linear_polar(self, surface, rect: pygame.Rect, fonts, readings, activations) -> None:
        from . import app

        r = self.result
        w = r.genome.weights
        angles = r.genome.ray_angles
        n = len(angles)
        legacy = bool(activations.get("legacy", False))
        cx, cy = rect.centerx, rect.centery + 4
        ring_r = max(32, min(rect.width // 2 - 28, rect.height // 2 - 22))
        theme.aa_circle(surface, theme.EDGE, (cx, cy), ring_r, width=1)
        theme.aa_circle(surface, theme.SURFACE, (cx, cy), ring_r // 2, width=1)
        app._text(surface, "FWD", (cx - fonts["micro"].size("FWD")[0] // 2, rect.y + 5), fonts["micro"], theme.MUTED)
        app._text(surface, "L", (cx - ring_r - 14, cy - 6), fonts["micro"], theme.BLUE)
        app._text(surface, "R", (cx + ring_r + 7, cy - 6), fonts["micro"], theme.AMBER)

        # Compute per-ray turn influence magnitude/sign
        for idx, rel in enumerate(angles):
            if legacy:
                tw = w[1 + idx] if 1 + idx < len(w) else 0.0
            else:
                ti = 1 + idx * 3
                tw = (w[ti] + w[ti + 1] + w[ti + 2]) / 3.0 if ti + 2 < len(w) else 0.0
            # Forward = up (-pi/2)
            draw_angle = rel - pi / 2.0
            mag = min(1.0, abs(tw) / 2.0)
            spoke_r = int(ring_r * (0.35 + 0.65 * mag))
            ex = cx + int(round(cos(draw_angle) * spoke_r))
            ey = cy + int(round(sin(draw_angle) * spoke_r))
            col = theme.AMBER if tw >= 0 else theme.BLUE
            spoke_col = theme.blend(theme.EDGE_LIGHT, col, 0.25 + 0.75 * mag)
            pygame.draw.line(surface, spoke_col, (cx, cy), (ex, ey), 2 if mag > 0.35 else 1)

            # Live hit dot at the outer ring
            rx = cx + int(round(cos(draw_angle) * ring_r))
            ry = cy + int(round(sin(draw_angle) * ring_r))
            reading = readings[idx] if idx < len(readings) else None
            if reading is not None and reading.result.hit:
                if reading.hit_kind == "goal":
                    dot_col = theme.GREEN
                elif reading.hit_kind == "food":
                    dot_col = FOOD_COLOR
                else:
                    dot_col = theme.CORAL
                theme.aa_circle(surface, dot_col, (rx, ry), 4)
            else:
                theme.aa_circle(surface, theme.EDGE_LIGHT, (rx, ry), 2)
        theme.aa_circle(surface, theme.TEXT, (cx, cy), 4)

    def _draw_neural_diagram(self, surface, rect: pygame.Rect, fonts, readings, activations) -> None:
        from . import app

        r = self.result
        w = r.genome.weights
        n = len(r.genome.ray_angles)
        btype = str(activations.get("brain_type", "mlp"))
        legacy = bool(activations.get("legacy", False))
        hidden = activations.get("hidden", ())
        h_count = len(hidden)
        obs_vals = activations.get("ray_obs", ())
        goal_vals = activations.get("ray_goal", ())
        food_vals = activations.get("ray_food", ())
        prop = activations.get("proprioception", (0.0, 0.0, 0.0))
        steering = float(activations.get("steering", 0.0))
        speed_out = float(activations.get("speed", MIN_AGENT_SPEED))
        spd_norm = max(-1.0, min(1.0, (speed_out - MIN_AGENT_SPEED) / max(1e-6, AGENT_SPEED - MIN_AGENT_SPEED) * 2.0 - 1.0))

        micro = fonts["micro"]
        pad_top = rect.y + 18
        pad_bot = rect.bottom - 10
        usable_h = max(40, pad_bot - pad_top)

        col_in_x = rect.x + 50
        col_hid_x = rect.centerx + 4
        col_out_x = rect.right - 52

        # Column headers
        app._text(surface, "Inputs", (col_in_x - 18, rect.y + 4), micro, theme.MUTED)
        app._text(surface, f"Hidden ({h_count})", (col_hid_x - 26, rect.y + 4), micro, theme.MUTED)
        app._text(surface, "Out", (col_out_x - 10, rect.y + 4), micro, theme.MUTED)

        # Build compact input nodes: Obs, Goal, Food summaries + Fuel, Chg, Spd
        max_obs = max(obs_vals, default=0.0)
        max_goal = max(goal_vals, default=0.0)
        max_food = max(food_vals, default=0.0)
        in_nodes = [
            ("Obs", max_obs, theme.CORAL),
            ("Goal", max_goal, theme.GREEN),
            ("Food", max_food, FOOD_COLOR),
            ("Fuel", prop[0], theme.AMBER),
            ("Chg", prop[1], theme.GREEN),
            ("Spd", prop[2], theme.BLUE),
        ]
        in_pos = [
            (col_in_x, pad_top + int(round((i + 0.5) * usable_h / len(in_nodes))))
            for i in range(len(in_nodes))
        ]
        hid_pos = [
            (col_hid_x, pad_top + int(round((k + 0.5) * usable_h / max(1, h_count))))
            for k in range(h_count)
        ]
        out_pos = [
            (col_out_x, pad_top + int(round(0.32 * usable_h))),
            (col_out_x, pad_top + int(round(0.68 * usable_h))),
        ]

        # Draw strongest input -> hidden connections
        if not legacy and h_count > 0:
            wp = h_count + (3 * h_count) * n
            # Channel aggregate weights from obs/goal/food + proprioception
            in_edges: list[tuple[float, tuple[int, int], tuple[int, int], float]] = []
            for k in range(h_count):
                # Aggregate active ray channel contributions to hidden k
                c_obs = c_goal = c_food = 0.0
                for ri in range(n):
                    b0 = h_count + (ri * 3) * h_count
                    if b0 + 2 * h_count + k < len(w):
                        c_obs += w[b0 + k] * (obs_vals[ri] if ri < len(obs_vals) else 0.0)
                        c_goal += w[b0 + h_count + k] * (goal_vals[ri] if ri < len(goal_vals) else 0.0)
                        c_food += w[b0 + 2 * h_count + k] * (food_vals[ri] if ri < len(food_vals) else 0.0)
                for idx_c, contrib in enumerate((c_obs, c_goal, c_food)):
                    if abs(contrib) > 0.05:
                        in_edges.append((abs(contrib), in_pos[idx_c], hid_pos[k], contrib))
                for pi_idx in range(3):
                    wi = wp + pi_idx * h_count + k
                    if wi < len(w):
                        contrib = w[wi] * prop[pi_idx]
                        if abs(contrib) > 0.05:
                            in_edges.append((abs(contrib), in_pos[3 + pi_idx], hid_pos[k], contrib))
            in_edges.sort(key=lambda item: item[0], reverse=True)
            for mag, p0, p1, signed in in_edges[:18]:
                t = min(1.0, mag / 1.5)
                col = theme.blend(theme.SURFACE, theme.AMBER if signed >= 0 else theme.BLUE, 0.25 + 0.75 * t)
                pygame.draw.line(surface, col, p0, p1, 2 if t > 0.6 else 1)

        # Draw strongest hidden -> output connections
        if h_count > 0:
            if legacy:
                out_base = (8 + n * 8 + 8) if btype == "mlp" else (6 + n * 6 + 6 + 36)
            else:
                out_base = (8 + 24 * n + 24) if btype == "mlp" else (6 + 18 * n + 18 + 36)
            out_edges: list[tuple[float, tuple[int, int], tuple[int, int], float]] = []
            for k in range(h_count):
                hv = hidden[k]
                t_idx = out_base + 1 + k
                s_idx = out_base + h_count + 2 + k
                if t_idx < len(w):
                    c_t = w[t_idx] * hv
                    if abs(c_t) > 0.03:
                        out_edges.append((abs(c_t), hid_pos[k], out_pos[0], c_t))
                if s_idx < len(w):
                    c_s = w[s_idx] * hv
                    if abs(c_s) > 0.03:
                        out_edges.append((abs(c_s), hid_pos[k], out_pos[1], c_s))
            out_edges.sort(key=lambda item: item[0], reverse=True)
            for mag, p0, p1, signed in out_edges[:14]:
                t = min(1.0, mag / 1.2)
                col = theme.blend(theme.SURFACE, theme.AMBER if signed >= 0 else theme.BLUE, 0.25 + 0.75 * t)
                pygame.draw.line(surface, col, p0, p1, 2 if t > 0.55 else 1)

        # Draw Input nodes
        for (lbl, val, accent), (nx, ny) in zip(in_nodes, in_pos):
            fill = theme.blend(theme.RAISED, accent, max(0.0, min(1.0, val)))
            theme.aa_circle(surface, fill, (nx, ny), 6)
            theme.aa_circle(surface, accent if val > 0.05 else theme.EDGE_LIGHT, (nx, ny), 6, width=1)
            lw = micro.size(lbl)[0]
            app._text(surface, lbl, (nx - 10 - lw, ny - micro.get_height() // 2), micro, theme.SECONDARY)

        # Draw Hidden tanh neurons (colored blue <-> amber by live activation)
        for k, (nx, ny) in enumerate(hid_pos):
            hv = hidden[k]
            fill = _activation_color(hv)
            theme.aa_circle(surface, fill, (nx, ny), 7)
            theme.aa_circle(surface, theme.EDGE_LIGHT, (nx, ny), 7, width=1)
            if btype == "recurrent":
                # Recurrent self-loop badge arc above-right of the neuron
                loop_rect = pygame.Rect(nx + 4, ny - 10, 10, 10)
                pygame.draw.arc(surface, theme.AMBER if abs(hv) > 0.25 else theme.MUTED, loop_rect, -0.5, 4.2, 1)

        # Draw Output nodes
        for (lbl, val), (nx, ny) in zip((("Steer", steering), ("Speed", spd_norm)), out_pos):
            fill = _activation_color(val)
            theme.aa_circle(surface, fill, (nx, ny), 8)
            theme.aa_circle(surface, theme.TEXT, (nx, ny), 8, width=1)
            app._text(surface, lbl, (nx + 12, ny - micro.get_height() // 2), micro, theme.TEXT)

    def _draw_details(self, surface, rect, fonts, pos, heading, fuel, readings):
        from . import app

        r = self.result
        small = fonts["small"]
        num = fonts["number_sm"]
        live_rows: list[tuple[str, str | None]] = [
            ("Current state", None),
            ("Fuel", f"{fuel:.2f} / {r.fuel_config.capacity:g} ({fuel / max(1e-6, r.fuel_config.capacity):.0%})"),
            ("Step", f"{self.elapsed:.1f} / {r.steps}"),
            ("Position", f"{pos[0]:.1f}, {pos[1]:.1f}"),
            ("Heading", f"{heading * 180 / pi:.1f}°"),
            ("Ray readings", None),
        ]
        eff_lengths = r.genome.effective_ray_lengths(r.sensor_config.ray_length)
        for i, (angle, reading) in enumerate(zip(r.genome.ray_angles, readings)):
            hit = reading.result
            ray_len = eff_lengths[i] if i < len(eff_lengths) else r.sensor_config.ray_length
            val = f"{hit.hit_label or 'hit'} · {hit.distance:.1f}/{ray_len:.0f}px" if hit.hit else f"clear · {ray_len:.0f}px"
            live_rows.append((f"R{i + 1:02d} ({angle * 180 / pi:.0f}°)", val))

        rows = live_rows + self._static_rows
        old_clip = surface.get_clip()
        clip_rect = rect.inflate(-12, -8)
        surface.set_clip(clip_rect)
        y = rect.y + 8 - self.detail_scroll
        label_w = int(rect.width * 0.38)
        value_x = rect.x + int(rect.width * 0.42)
        value_w = rect.right - 16 - value_x
        row_h = 22
        head_h = 28

        for label, value in rows:
            if value is None:
                if y + head_h >= rect.y and y < rect.bottom:
                    app._text(surface, label, (rect.x + 14, y + 6), fonts["micro"], theme.AMBER)
                y += head_h
            else:
                if y + row_h >= rect.y and y < rect.bottom:
                    app._text(surface, app._fitted_text(label, small, label_w), (rect.x + 14, y + 2), small, theme.MUTED)
                    app._text(surface, app._fitted_text(value, num, value_w), (value_x, y + 3), num, theme.TEXT)
                y += row_h
        surface.set_clip(old_clip)

        total_h = (y + self.detail_scroll) - rect.y
        max_scroll = max(0, total_h - rect.height + 12)
        self.detail_scroll = min(max_scroll, self.detail_scroll)
        if max_scroll:
            track = pygame.Rect(rect.right - 6, rect.y + 8, 4, rect.height - 16)
            theme.draw_scrollbar(surface, track, self.detail_scroll, rect.height, rect.height + max_scroll)
