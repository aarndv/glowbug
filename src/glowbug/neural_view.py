"""Expanded full-screen inspector for neural network hidden layers."""
from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import TYPE_CHECKING

import pygame

from .families import family_color
from .goal import GOAL_LABEL
from .simulation import AGENT_SPEED, MIN_AGENT_SPEED
from . import theme

if TYPE_CHECKING:
    from .specimen_inspector import SpecimenInspector

FOOD_COLOR = (64, 212, 168)


@dataclass(frozen=True)
class _InputChannel:
    """One scalar input feeding the hidden layer."""

    group_idx: int
    label: str
    channel: str  # "obs", "goal", "food", "ray", "prop"
    value: float
    accent: tuple[int, int, int]
    weights: tuple[float, ...]  # length == h_count


@dataclass(frozen=True)
class _InputNode:
    """One visual node in the Input column (a ray or a proprioception channel)."""

    label: str
    sublabel: str
    value: float
    accent: tuple[int, int, int]
    channel_indices: tuple[int, ...]


@dataclass(frozen=True)
class _NetworkSnapshot:
    brain_type: str
    legacy: bool
    h_count: int
    input_nodes: tuple[_InputNode, ...]
    channels: tuple[_InputChannel, ...]
    hidden_biases: tuple[float, ...]
    hidden_activations: tuple[float, ...]
    prev_hidden: tuple[float, ...]
    recurrent_weights: tuple[tuple[float, ...], ...]  # [k][j]: H_j(t-1) -> H_k(t)
    turn_bias: float
    turn_weights: tuple[float, ...]
    speed_bias: float
    speed_weights: tuple[float, ...]
    steering: float
    speed: float
    speed_norm: float


def _activation_color(val: float) -> tuple[int, int, int]:
    """Map a value in [-1, +1] smoothly from blue (-1) through slate (0) to amber (+1)."""
    clamped = max(-1.0, min(1.0, float(val)))
    if clamped >= 0.0:
        return theme.blend(theme.RAISED, theme.AMBER, clamped)
    return theme.blend(theme.RAISED, theme.BLUE, -clamped)


def _extract_snapshot(inspector: SpecimenInspector, readings, activations: dict) -> _NetworkSnapshot | None:
    """Unpack flat genome weights and live activations into structured layer data."""
    r = inspector.result
    w = r.genome.weights
    angles = r.genome.ray_angles
    n = len(angles)
    btype = str(activations.get("brain_type", getattr(r.genome, "brain_type", "mlp")))
    if btype not in ("mlp", "recurrent"):
        return None
    legacy = bool(activations.get("legacy", False))
    hidden = tuple(float(v) for v in activations.get("hidden", ()))
    h_count = len(hidden)
    if h_count == 0:
        return None

    obs_vals = tuple(float(v) for v in activations.get("ray_obs", ()))
    goal_vals = tuple(float(v) for v in activations.get("ray_goal", ()))
    food_vals = tuple(float(v) for v in activations.get("ray_food", ()))
    prop = tuple(float(v) for v in activations.get("proprioception", (0.0, 0.0, 0.0)))
    prev_hidden = tuple(float(v) for v in activations.get("prev_hidden", ()))
    if btype == "recurrent" and len(prev_hidden) < h_count:
        prev_hidden = prev_hidden + (0.0,) * (h_count - len(prev_hidden))

    steering = float(activations.get("steering", 0.0))
    speed_out = float(activations.get("speed", MIN_AGENT_SPEED))
    spd_norm = max(-1.0, min(1.0, (speed_out - MIN_AGENT_SPEED) / max(1e-6, AGENT_SPEED - MIN_AGENT_SPEED) * 2.0 - 1.0))

    hidden_biases = tuple(float(w[k]) if k < len(w) else 0.0 for k in range(h_count))
    input_nodes: list[_InputNode] = []
    channels: list[_InputChannel] = []

    if legacy:
        eff_lengths = r.genome.effective_ray_lengths(r.sensor_config.ray_length)
        for ri in range(n):
            deg = (angles[ri] * 180.0 / pi) % 360.0
            if deg > 180.0:
                deg -= 360.0
            reading = readings[ri] if ri < len(readings) else None
            ray_len = eff_lengths[ri] if ri < len(eff_lengths) else r.sensor_config.ray_length
            if reading is not None and reading.result.distance is not None:
                prox = max(0.0, min(1.0, (ray_len - reading.result.distance) / ray_len))
                is_goal = reading.result.hit_label == GOAL_LABEL
                signed = -prox if is_goal else prox
                accent = theme.GREEN if is_goal else theme.CORAL
            else:
                signed = 0.0
                accent = theme.EDGE_LIGHT
            base = h_count + ri * h_count
            c_weights = tuple(float(w[base + k]) if base + k < len(w) else 0.0 for k in range(h_count))
            c_idx = len(channels)
            channels.append(_InputChannel(ri, f"R{ri + 1} ({deg:+.0f}°)", "ray", signed, accent, c_weights))
            input_nodes.append(_InputNode(f"R{ri + 1}", f"{deg:+.0f}°", abs(signed), accent, (c_idx,)))

        wf = h_count + n * h_count
        f_weights = tuple(float(w[wf + k]) if wf + k < len(w) else 0.0 for k in range(h_count))
        c_idx = len(channels)
        channels.append(_InputChannel(len(input_nodes), "Fuel", "prop", prop[0], theme.AMBER, f_weights))
        input_nodes.append(_InputNode("Fuel", f"{prop[0]:.0%}", prop[0], theme.AMBER, (c_idx,)))

        if btype == "recurrent":
            wrec = wf + h_count
            rec_weights = tuple(
                tuple(float(w[wrec + k * h_count + j]) if wrec + k * h_count + j < len(w) else 0.0 for j in range(h_count))
                for k in range(h_count)
            )
            out_base = wrec + h_count * h_count
        else:
            rec_weights = ()
            out_base = wf + h_count
    else:
        for ri in range(n):
            deg = (angles[ri] * 180.0 / pi) % 360.0
            if deg > 180.0:
                deg -= 360.0
            o = obs_vals[ri] if ri < len(obs_vals) else 0.0
            g = goal_vals[ri] if ri < len(goal_vals) else 0.0
            f = food_vals[ri] if ri < len(food_vals) else 0.0
            b0 = h_count + (ri * 3) * h_count
            w_obs = tuple(float(w[b0 + k]) if b0 + k < len(w) else 0.0 for k in range(h_count))
            w_goal = tuple(float(w[b0 + h_count + k]) if b0 + h_count + k < len(w) else 0.0 for k in range(h_count))
            w_food = tuple(float(w[b0 + 2 * h_count + k]) if b0 + 2 * h_count + k < len(w) else 0.0 for k in range(h_count))
            c0 = len(channels)
            channels.append(_InputChannel(ri, f"R{ri + 1} ({deg:+.0f}°) obs", "obs", o, theme.CORAL, w_obs))
            channels.append(_InputChannel(ri, f"R{ri + 1} ({deg:+.0f}°) goal", "goal", g, theme.GREEN, w_goal))
            channels.append(_InputChannel(ri, f"R{ri + 1} ({deg:+.0f}°) food", "food", f, FOOD_COLOR, w_food))
            peak = max(o, g, f)
            if g >= o and g >= f and g > 0.01:
                accent = theme.GREEN
            elif f >= o and f > 0.01:
                accent = FOOD_COLOR
            elif o > 0.01:
                accent = theme.CORAL
            else:
                accent = theme.EDGE_LIGHT
            input_nodes.append(_InputNode(f"R{ri + 1}", f"{deg:+.0f}°", peak, accent, (c0, c0 + 1, c0 + 2)))

        wp = h_count + (3 * h_count) * n
        prop_specs = (
            ("Fuel", f"{prop[0]:.0%}", prop[0], theme.AMBER),
            ("Charge", f"{prop[1]:.0%}", prop[1], theme.GREEN),
            ("Speed", f"{prop[2]:.0%}", prop[2], theme.BLUE),
        )
        for pi_idx, (plbl, psub, pval, pcol) in enumerate(prop_specs):
            p_base = wp + pi_idx * h_count
            p_weights = tuple(float(w[p_base + k]) if p_base + k < len(w) else 0.0 for k in range(h_count))
            c_idx = len(channels)
            node_idx = len(input_nodes)
            channels.append(_InputChannel(node_idx, plbl, "prop", pval, pcol, p_weights))
            input_nodes.append(_InputNode(plbl, psub, pval, pcol, (c_idx,)))

        if btype == "recurrent":
            wrec = wp + 3 * h_count
            rec_weights = tuple(
                tuple(float(w[wrec + k * h_count + j]) if wrec + k * h_count + j < len(w) else 0.0 for j in range(h_count))
                for k in range(h_count)
            )
            out_base = wrec + h_count * h_count
        else:
            rec_weights = ()
            out_base = wp + 3 * h_count

    turn_bias = float(w[out_base]) if out_base < len(w) else 0.0
    turn_weights = tuple(
        float(w[out_base + 1 + k]) if out_base + 1 + k < len(w) else 0.0 for k in range(h_count)
    )
    speed_bias = float(w[out_base + h_count + 1]) if out_base + h_count + 1 < len(w) else 0.0
    speed_weights = tuple(
        float(w[out_base + h_count + 2 + k]) if out_base + h_count + 2 + k < len(w) else 0.0 for k in range(h_count)
    )

    return _NetworkSnapshot(
        brain_type=btype,
        legacy=legacy,
        h_count=h_count,
        input_nodes=tuple(input_nodes),
        channels=tuple(channels),
        hidden_biases=hidden_biases,
        hidden_activations=hidden,
        prev_hidden=prev_hidden,
        recurrent_weights=rec_weights,
        turn_bias=turn_bias,
        turn_weights=turn_weights,
        speed_bias=speed_bias,
        speed_weights=speed_weights,
        steering=steering,
        speed=speed_out,
        speed_norm=spd_norm,
    )


class NeuralNetworkView:
    """Dedicated full-screen view expanding the hidden layer(s) of a specimen's neural network."""

    def __init__(self, inspector: SpecimenInspector) -> None:
        self.inspector = inspector
        self.edge_mode: str = "signal"  # "signal" (live w*x) or "weights" (learned w)
        self.selected_hidden: int = 0
        self.focus_kind: str = "hidden"  # "hidden", "input", "output", or "all"
        self.focus_index: int = 0
        self.detail_scroll: int = 0
        self._detail_scroll_max: int = 0
        self._dragging: bool = False
        self._drag_y: int = 0

        # Interactive hit targets populated on draw()
        self._back_rect = pygame.Rect(0, 0, 0, 0)
        self._close_rect = pygame.Rect(0, 0, 0, 0)
        self._mode_rects: dict[str, pygame.Rect] = {}
        self._transport_rects: dict[str, pygame.Rect] = {}
        self._graph_rect = pygame.Rect(0, 0, 0, 0)
        self._detail_rect = pygame.Rect(0, 0, 0, 0)
        self._input_hits: list[pygame.Rect] = []
        self._hidden_hits: list[pygame.Rect] = []
        self._output_hits: list[pygame.Rect] = []
        self._neuron_tab_hits: list[pygame.Rect] = []

    def _h_count(self) -> int:
        btype = getattr(self.inspector.result.genome, "brain_type", "mlp")
        return 6 if btype == "recurrent" else 8

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handle input; return True when the expanded screen should close."""
        ins = self.inspector
        h_count = max(1, self._h_count())

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return True
            if event.key == pygame.K_SPACE:
                if ins.elapsed >= ins.result.steps:
                    ins.elapsed = 0.0
                ins.paused = not ins.paused
            elif event.key == pygame.K_RIGHT:
                ins.elapsed = min(float(ins.result.steps), ins.elapsed + 1.0)
                ins.paused = True
            elif event.key == pygame.K_LEFT:
                ins.elapsed = max(0.0, ins.elapsed - 1.0)
                ins.paused = True
            elif event.key == pygame.K_LEFTBRACKET:
                ins.speed = max(0.125, ins.speed / 2)
            elif event.key == pygame.K_RIGHTBRACKET:
                ins.speed = min(64.0, ins.speed * 2)
            elif event.key == pygame.K_UP:
                self.selected_hidden = (self.selected_hidden - 1) % h_count
                self.focus_kind = "hidden"
                self.focus_index = self.selected_hidden
                self.detail_scroll = 0
            elif event.key == pygame.K_DOWN:
                self.selected_hidden = (self.selected_hidden + 1) % h_count
                self.focus_kind = "hidden"
                self.focus_index = self.selected_hidden
                self.detail_scroll = 0
            elif event.key == pygame.K_m:
                self.edge_mode = "weights" if self.edge_mode == "signal" else "signal"
            return False

        if event.type == pygame.MOUSEWHEEL:
            pos = pygame.mouse.get_pos()
            if self._detail_rect.collidepoint(pos):
                self.detail_scroll = max(0, min(self._detail_scroll_max, self.detail_scroll - event.y * 36))
            return False

        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                pos = event.pos
                if self._back_rect.collidepoint(pos) or self._close_rect.collidepoint(pos):
                    return True
                for mode_key, mrect in self._mode_rects.items():
                    if mrect.collidepoint(pos):
                        self.edge_mode = mode_key
                        return False
                for key, trect in self._transport_rects.items():
                    if trect.collidepoint(pos):
                        if key == "play":
                            if ins.elapsed >= ins.result.steps:
                                ins.elapsed = 0.0
                            ins.paused = not ins.paused
                        elif key == "restart":
                            ins.elapsed = 0.0
                            ins.paused = True
                        elif key == "step":
                            ins.elapsed = min(float(ins.result.steps), ins.elapsed + 1.0)
                            ins.paused = True
                        elif key == "slower":
                            ins.speed = max(0.125, ins.speed / 2)
                        elif key == "faster":
                            ins.speed = min(64.0, ins.speed * 2)
                        return False
                for idx, nrect in enumerate(self._neuron_tab_hits):
                    if nrect.collidepoint(pos):
                        self.selected_hidden = idx
                        self.focus_kind = "hidden"
                        self.focus_index = idx
                        self.detail_scroll = 0
                        return False
                for idx, hrect in enumerate(self._hidden_hits):
                    if hrect.collidepoint(pos):
                        self.selected_hidden = idx
                        self.focus_kind = "hidden"
                        self.focus_index = idx
                        self.detail_scroll = 0
                        return False
                for idx, irect in enumerate(self._input_hits):
                    if irect.collidepoint(pos):
                        self.focus_kind = "input"
                        self.focus_index = idx
                        return False
                for idx, orect in enumerate(self._output_hits):
                    if orect.collidepoint(pos):
                        self.focus_kind = "output"
                        self.focus_index = idx
                        return False
                if self._graph_rect.collidepoint(pos):
                    self.focus_kind = "all"
                    return False
                if self._detail_rect.collidepoint(pos):
                    self._dragging = True
                    self._drag_y = pos[1]
            elif event.button == 4 and self._detail_rect.collidepoint(event.pos):
                self.detail_scroll = max(0, self.detail_scroll - 36)
            elif event.button == 5 and self._detail_rect.collidepoint(event.pos):
                self.detail_scroll = min(self._detail_scroll_max, self.detail_scroll + 36)
            return False

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._dragging = False
        elif event.type == pygame.MOUSEMOTION and self._dragging:
            delta = event.pos[1] - self._drag_y
            self._drag_y = event.pos[1]
            self.detail_scroll = max(0, min(self._detail_scroll_max, self.detail_scroll - delta))
        return False

    def draw(self, surface: pygame.Surface, fonts: dict, mouse: tuple[int, int]) -> None:
        from . import app

        ins = self.inspector
        r = ins.result
        _, _, _, readings, _, _, _, activations = ins._frame_data()
        snap = _extract_snapshot(ins, readings, activations) if activations is not None else None

        surface.blit(app._get_scrim(surface.get_size(), 185), (0, 0))
        w, h = surface.get_size()
        pad = 24 if (w >= 1120 and h >= 720) else 10
        rect = pygame.Rect(pad, pad, max(1, w - pad * 2), max(1, h - pad * 2))
        theme.draw_panel(surface, rect, fill=theme.BG, radius=theme.RADIUS_PANEL, border=theme.EDGE_LIGHT)

        title_font = fonts["title"]
        small_font = fonts["small"]
        micro_font = fonts["micro"]
        num_font = fonts["number_sm"]
        inner_pad = 22
        header_h = 64

        # Header: Back button on left, title + architecture subtitle, edge mode toggle + Close on right
        btn_y = rect.y + 16
        self._back_rect = pygame.Rect(rect.x + inner_pad, btn_y, 84, theme.CONTROL_HEIGHT)
        theme.draw_button(
            surface,
            self._back_rect,
            "Back",
            small_font,
            icon="chevron_left",
            hover=self._back_rect.collidepoint(mouse),
        )

        self._close_rect = pygame.Rect(rect.right - inner_pad - theme.ICON_BTN_SIZE, btn_y, theme.ICON_BTN_SIZE, theme.ICON_BTN_SIZE)
        close_hover = self._close_rect.collidepoint(mouse)
        theme.draw_icon_button(surface, self._close_rect, "close", hover=close_hover)

        # Edge display mode segmented control: Live Signal vs Weights
        seg_w = 194
        seg_rect = pygame.Rect(self._close_rect.x - 12 - seg_w, btn_y + 1, seg_w, 30)
        theme.draw_segmented_track(surface, seg_rect, radius=theme.RADIUS_CONTROL)
        self._mode_rects = {}
        half_w = (seg_rect.width - 8) // 2
        for idx, (mkey, mlbl) in enumerate((("signal", "Live Signal"), ("weights", "Weights"))):
            mrect = pygame.Rect(
                seg_rect.x + 3 + idx * (half_w + 2),
                seg_rect.y + 3,
                half_w if idx == 0 else seg_rect.right - 3 - (seg_rect.x + 3 + half_w + 2),
                seg_rect.height - 6,
            )
            self._mode_rects[mkey] = mrect
            theme.draw_segmented_item(
                surface,
                mrect,
                mlbl,
                small_font,
                active=(self.edge_mode == mkey),
                hover=mrect.collidepoint(mouse),
                radius=theme.RADIUS_BADGE,
            )

        family_name = getattr(r, "family_name", "")
        is_baseline = (r.baseline_action_seed is not None) or not family_name
        identity_color = theme.MUTED if is_baseline else family_color(family_name)

        title_x = self._back_rect.right + 16
        title_max_w = max(80, seg_rect.x - (title_x + 20) - 16)
        theme.aa_circle(surface, identity_color, (title_x + 6, rect.y + 27), 6)
        heading = f"{r.codename} · Hidden Layers"
        app._text(surface, app._fitted_text(heading, title_font, title_max_w), (title_x + 20, rect.y + 13), title_font, theme.TEXT)

        btype = getattr(r.genome, "brain_type", "mlp").upper()
        h_cnt = snap.h_count if snap is not None else self._h_count()
        sub = f"{btype} · {h_cnt} hidden neurons (tanh) · {len(r.genome.ray_angles)} rays · {len(r.genome.weights)} weights"
        if snap is not None and snap.legacy:
            sub += " · legacy"
        app._text(surface, app._fitted_text(sub, small_font, title_max_w), (title_x + 20, rect.y + 42), small_font, theme.MUTED)

        # Body area
        body_top = rect.y + header_h + 4
        footer_h = 54
        body_bottom = rect.bottom - footer_h
        body_h = max(160, body_bottom - body_top)
        left_w = int((rect.width - inner_pad * 3) * 0.64)
        left_rect = pygame.Rect(rect.x + inner_pad, body_top, left_w, body_h)
        right_rect = pygame.Rect(left_rect.right + inner_pad, body_top, rect.right - inner_pad - (left_rect.right + inner_pad), body_h)
        self._graph_rect = left_rect

        theme.draw_panel(surface, left_rect, fill=theme.SURFACE, radius=theme.RADIUS_CARD)
        theme.draw_panel(surface, right_rect, fill=theme.SURFACE, radius=theme.RADIUS_CARD)

        if snap is None:
            self._input_hits = []
            self._hidden_hits = []
            self._output_hits = []
            self._neuron_tab_hits = []
            app._center_text(surface, "No hidden layers available for this specimen", left_rect, small_font, theme.MUTED)
        else:
            self.selected_hidden = max(0, min(snap.h_count - 1, self.selected_hidden))
            if self.focus_kind == "hidden":
                self.focus_index = self.selected_hidden
            self._draw_network_graph(surface, left_rect, fonts, mouse, snap)
            self._draw_neuron_inspector(surface, right_rect, fonts, mouse, snap)

        # Footer: transport controls + legend + shortcut hints
        pygame.draw.line(surface, theme.EDGE, (rect.x + inner_pad, body_bottom + 8), (rect.right - inner_pad, body_bottom + 8), 1)
        self._draw_footer(surface, rect, body_bottom + 12, inner_pad, fonts, mouse)

        if close_hover:
            app._draw_tooltip(surface, "Back to specimen (Esc)", self._close_rect, fonts)

    def _draw_network_graph(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        fonts: dict,
        mouse: tuple[int, int],
        snap: _NetworkSnapshot,
    ) -> None:
        from . import app

        micro = fonts["micro"]
        small = fonts["small"]
        num = fonts["number_sm"]

        old_clip = surface.get_clip()
        surface.set_clip(rect.inflate(-2, -2))

        header_y = rect.y + 12
        pad_top = rect.y + 38
        pad_bot = rect.bottom - 16
        usable_h = max(80, pad_bot - pad_top)

        # Column X coordinates
        col_in_x = rect.x + max(96, int(rect.width * 0.16))
        col_hid_x = rect.x + int(rect.width * 0.54)
        col_out_x = rect.right - max(96, int(rect.width * 0.15))

        # Column headers
        in_hdr = f"INPUTS ({len(snap.input_nodes)})"
        hid_hdr = f"HIDDEN LAYER · {snap.brain_type.upper()} ({snap.h_count})"
        out_hdr = "OUTPUTS (2)"
        app._text(surface, in_hdr, (col_in_x - micro.size(in_hdr)[0] // 2, header_y), micro, theme.MUTED)
        app._text(surface, hid_hdr, (col_hid_x - micro.size(hid_hdr)[0] // 2, header_y), micro, theme.AMBER)
        app._text(surface, out_hdr, (col_out_x - micro.size(out_hdr)[0] // 2, header_y), micro, theme.MUTED)

        # Compute node positions & hit rects first so we know hover state before drawing edges
        n_in = len(snap.input_nodes)
        in_pos: list[tuple[int, int]] = []
        self._input_hits = []
        for idx in range(n_in):
            ny = pad_top + int(round((idx + 0.5) * usable_h / max(1, n_in)))
            in_pos.append((col_in_x, ny))
            row_h = max(16, min(28, usable_h // max(1, n_in)))
            self._input_hits.append(pygame.Rect(rect.x + 10, ny - row_h // 2, col_in_x - rect.x + 10, row_h))

        hid_card_w = max(124, min(168, int(rect.width * 0.24)))
        hid_slot_h = usable_h / max(1, snap.h_count)
        hid_card_h = max(34, min(56, int(hid_slot_h - 8)))
        hid_pos: list[tuple[int, int]] = []
        self._hidden_hits = []
        for k in range(snap.h_count):
            ny = pad_top + int(round((k + 0.5) * hid_slot_h))
            hid_pos.append((col_hid_x, ny))
            self._hidden_hits.append(pygame.Rect(col_hid_x - hid_card_w // 2, ny - hid_card_h // 2, hid_card_w, hid_card_h))

        out_card_w = max(100, min(136, rect.right - col_out_x + 44))
        out_card_h = 54
        out_pos = [
            (col_out_x, pad_top + int(round(0.32 * usable_h))),
            (col_out_x, pad_top + int(round(0.68 * usable_h))),
        ]
        self._output_hits = [
            pygame.Rect(ox - out_card_w // 2, oy - out_card_h // 2, out_card_w, out_card_h)
            for ox, oy in out_pos
        ]

        # Determine active highlight target (hover previews; otherwise locked focus)
        active_kind = self.focus_kind
        active_idx = self.focus_index
        for idx, hrect in enumerate(self._hidden_hits):
            if hrect.collidepoint(mouse):
                active_kind, active_idx = "hidden", idx
                break
        else:
            for idx, irect in enumerate(self._input_hits):
                if irect.collidepoint(mouse):
                    active_kind, active_idx = "input", idx
                    break
            else:
                for idx, orect in enumerate(self._output_hits):
                    if orect.collidepoint(mouse):
                        active_kind, active_idx = "output", idx
                        break

        # --- Draw Input -> Hidden edges ---
        in_edges: list[tuple[bool, float, tuple[int, int], tuple[int, int], float]] = []
        for i_idx, inode in enumerate(snap.input_nodes):
            p0 = (in_pos[i_idx][0] + 7, in_pos[i_idx][1])
            for k in range(snap.h_count):
                p1 = (self._hidden_hits[k].left, hid_pos[k][1])
                if self.edge_mode == "signal":
                    val = sum(snap.channels[ci].weights[k] * snap.channels[ci].value for ci in inode.channel_indices)
                    norm_ref = 1.4
                    thresh = 0.02
                else:
                    # Aggregate strongest signed weight across the input node's channels
                    best_w = 0.0
                    for ci in inode.channel_indices:
                        cw = snap.channels[ci].weights[k]
                        if abs(cw) > abs(best_w):
                            best_w = cw
                    val = best_w
                    norm_ref = 2.5
                    thresh = 0.08
                if abs(val) < thresh:
                    continue
                is_hi = (
                    active_kind == "all"
                    or (active_kind == "hidden" and active_idx == k)
                    or (active_kind == "input" and active_idx == i_idx)
                )
                in_edges.append((is_hi, min(1.0, abs(val) / norm_ref), p0, p1, val))

        # Draw dimmed edges first, then highlighted edges on top
        in_edges.sort(key=lambda item: (item[0], item[1]))
        for is_hi, t, p0, p1, signed in in_edges:
            accent = theme.AMBER if signed >= 0 else theme.BLUE
            if is_hi:
                col = theme.blend(theme.SURFACE, accent, 0.30 + 0.70 * t)
                width = 3 if t > 0.72 else (2 if t > 0.32 else 1)
            else:
                col = theme.blend(theme.SURFACE, accent, 0.07 + 0.12 * t)
                width = 1
            if width == 1:
                theme.aa_line(surface, col, p0, p1)
            else:
                pygame.draw.line(surface, col, p0, p1, width)

        # --- Draw Recurrent Hidden -> Hidden arcs (when brain_type == "recurrent") ---
        if snap.brain_type == "recurrent" and snap.recurrent_weights:
            arc_x_base = self._hidden_hits[0].right + 4
            for k in range(snap.h_count):
                for j in range(snap.h_count):
                    rw = snap.recurrent_weights[k][j]
                    val = rw * snap.prev_hidden[j] if self.edge_mode == "signal" else rw
                    thresh = 0.02 if self.edge_mode == "signal" else 0.12
                    if abs(val) < thresh:
                        continue
                    is_hi = active_kind == "all" or (active_kind == "hidden" and (active_idx == k or active_idx == j))
                    if not is_hi:
                        continue
                    t = min(1.0, abs(val) / (1.2 if self.edge_mode == "signal" else 2.5))
                    accent = theme.AMBER if val >= 0 else theme.BLUE
                    col = theme.blend(theme.SURFACE, accent, 0.35 + 0.65 * t)
                    if k == j:
                        # Crisp self-loop pill on the top-right corner of the hidden card
                        hrect = self._hidden_hits[k]
                        loop_r = pygame.Rect(hrect.right - 6, hrect.top - 7, 16, 16)
                        pygame.draw.arc(surface, col, loop_r, -0.8, 4.1, 2 if t > 0.45 else 1)
                    else:
                        # Subtle vertical bracket arc on the right side of the hidden column
                        y0 = hid_pos[j][1]
                        y1 = hid_pos[k][1]
                        top_y, bot_y = min(y0, y1), max(y0, y1)
                        span = max(12, bot_y - top_y)
                        arc_w = min(44, 14 + abs(k - j) * 6)
                        arc_rect = pygame.Rect(arc_x_base - arc_w // 2, top_y, arc_w, span)
                        pygame.draw.arc(surface, col, arc_rect, -pi / 2.0, pi / 2.0, 2 if t > 0.5 else 1)

        # --- Draw Hidden -> Output edges ---
        out_edges: list[tuple[bool, float, tuple[int, int], tuple[int, int], float]] = []
        for k in range(snap.h_count):
            hv = snap.hidden_activations[k]
            p0 = (self._hidden_hits[k].right, hid_pos[k][1])
            for o_idx, ow in enumerate((snap.turn_weights[k], snap.speed_weights[k])):
                p1 = (self._output_hits[o_idx].left, out_pos[o_idx][1])
                val = ow * hv if self.edge_mode == "signal" else ow
                thresh = 0.015 if self.edge_mode == "signal" else 0.06
                if abs(val) < thresh:
                    continue
                is_hi = (
                    active_kind == "all"
                    or (active_kind == "hidden" and active_idx == k)
                    or (active_kind == "output" and active_idx == o_idx)
                )
                norm_ref = 1.2 if self.edge_mode == "signal" else 2.5
                out_edges.append((is_hi, min(1.0, abs(val) / norm_ref), p0, p1, val))

        out_edges.sort(key=lambda item: (item[0], item[1]))
        for is_hi, t, p0, p1, signed in out_edges:
            accent = theme.AMBER if signed >= 0 else theme.BLUE
            if is_hi:
                col = theme.blend(theme.SURFACE, accent, 0.32 + 0.68 * t)
                width = 3 if t > 0.65 else (2 if t > 0.28 else 1)
            else:
                col = theme.blend(theme.SURFACE, accent, 0.08 + 0.14 * t)
                width = 1
            if width == 1:
                theme.aa_line(surface, col, p0, p1)
            else:
                pygame.draw.line(surface, col, p0, p1, width)

        # --- Draw Input Nodes ---
        compact_in = n_in > 16
        dot_r = 4 if compact_in else 6
        for idx, (inode, (nx, ny), irect) in enumerate(zip(snap.input_nodes, in_pos, self._input_hits)):
            is_sel = (active_kind == "input" and active_idx == idx)
            if is_sel:
                pygame.draw.rect(surface, theme.RAISED, irect, border_radius=theme.RADIUS_BADGE)
                pygame.draw.rect(surface, theme.EDGE_LIGHT, irect, 1, border_radius=theme.RADIUS_BADGE)
            fill = theme.blend(theme.RAISED, inode.accent, max(0.0, min(1.0, inode.value)))
            theme.aa_circle(surface, fill, (nx, ny), dot_r)
            border_col = theme.TEXT if is_sel else (inode.accent if inode.value > 0.05 else theme.EDGE_LIGHT)
            theme.aa_circle(surface, border_col, (nx, ny), dot_r, width=1)
            lbl = f"{inode.label} {inode.sublabel}" if not compact_in else inode.label
            lw = micro.size(lbl)[0]
            app._text(
                surface,
                app._fitted_text(lbl, micro, max(24, nx - rect.x - 18)),
                (max(rect.x + 12, nx - dot_r - 7 - lw), ny - micro.get_height() // 2),
                micro,
                theme.TEXT if (is_sel or inode.value > 0.05) else theme.SECONDARY,
            )

        # --- Draw Hidden Layer Neuron Cards ---
        for k, (hrect, hv, hb) in enumerate(zip(self._hidden_hits, snap.hidden_activations, snap.hidden_biases)):
            is_sel = (k == self.selected_hidden and self.focus_kind == "hidden")
            is_hov = hrect.collidepoint(mouse)
            fill = theme.ACTIVE if is_sel else (theme.HOVER if is_hov else theme.RAISED)
            border = theme.AMBER if is_sel else (theme.EDGE_LIGHT if is_hov else theme.EDGE)
            theme.draw_panel(surface, hrect, fill=fill, radius=theme.RADIUS_CONTROL, border=border)

            # Activation dot on left of card
            dot_cx = hrect.x + 15
            dot_cy = hrect.centery
            act_col = _activation_color(hv)
            theme.aa_circle(surface, act_col, (dot_cx, dot_cy), 8)
            theme.aa_circle(surface, theme.TEXT if is_sel else theme.EDGE_LIGHT, (dot_cx, dot_cy), 8, width=1)

            # Neuron ID + activation value
            top_y = hrect.y + (5 if hrect.height >= 44 else 3)
            id_txt = f"H{k + 1}"
            app._text(surface, id_txt, (hrect.x + 29, top_y), small, theme.AMBER if is_sel else theme.TEXT)
            val_txt = f"{hv:+.2f}"
            vw = num.size(val_txt)[0]
            app._text(surface, val_txt, (hrect.right - 8 - vw, top_y), num, theme.TEXT if abs(hv) > 0.25 else theme.SECONDARY)

            # Bipolar activation bar inside card
            bar_x = hrect.x + 29
            bar_w = max(24, hrect.right - 8 - bar_x)
            bar_y = hrect.bottom - (13 if hrect.height >= 44 else 9)
            bar_rect = pygame.Rect(bar_x, bar_y, bar_w, 5)
            pygame.draw.rect(surface, theme.BG, bar_rect, border_radius=2)
            mid_x = bar_rect.centerx
            fill_px = round(abs(hv) * (bar_rect.width / 2.0))
            if fill_px > 0:
                if hv >= 0:
                    pygame.draw.rect(surface, theme.AMBER, pygame.Rect(mid_x, bar_rect.y, min(fill_px, bar_rect.right - mid_x), bar_rect.height), border_radius=2)
                else:
                    pygame.draw.rect(surface, theme.BLUE, pygame.Rect(max(bar_rect.x, mid_x - fill_px), bar_rect.y, min(fill_px, mid_x - bar_rect.x), bar_rect.height), border_radius=2)
            pygame.draw.line(surface, theme.EDGE_LIGHT, (mid_x, bar_rect.y - 1), (mid_x, bar_rect.bottom), 1)

            if hrect.height >= 50:
                b_txt = f"b {hb:+.2f}"
                app._text(surface, b_txt, (hrect.x + 29 + small.size(id_txt)[0] + 6, top_y + 2), micro, theme.MUTED)

        # --- Draw Output Cards ---
        out_specs = (
            ("Steer", f"{snap.steering:+.2f}", snap.steering, snap.turn_bias, True),
            ("Speed", f"{snap.speed:.0f}px/s", snap.speed_norm, snap.speed_bias, False),
        )
        for o_idx, ((olbl, oval_txt, onorm, obias, bipolar), orect) in enumerate(zip(out_specs, self._output_hits)):
            is_sel = (active_kind == "output" and active_idx == o_idx)
            is_hov = orect.collidepoint(mouse)
            fill = theme.ACTIVE if is_sel else (theme.HOVER if is_hov else theme.RAISED)
            border = theme.AMBER if is_sel else (theme.EDGE_LIGHT if is_hov else theme.EDGE)
            theme.draw_panel(surface, orect, fill=fill, radius=theme.RADIUS_CONTROL, border=border)

            app._text(surface, olbl, (orect.x + 10, orect.y + 7), small, theme.TEXT)
            vw = num.size(oval_txt)[0]
            app._text(surface, oval_txt, (orect.right - 10 - vw, orect.y + 7), num, theme.AMBER if o_idx == 0 else theme.GREEN)
            app._text(surface, f"bias {obias:+.2f}", (orect.x + 10, orect.y + 24), micro, theme.MUTED)

            bar = pygame.Rect(orect.x + 10, orect.bottom - 12, orect.width - 20, 5)
            pygame.draw.rect(surface, theme.BG, bar, border_radius=2)
            if bipolar:
                mid_x = bar.centerx
                fp = round(abs(onorm) * (bar.width / 2.0))
                if fp > 0:
                    if onorm >= 0:
                        pygame.draw.rect(surface, theme.AMBER, pygame.Rect(mid_x, bar.y, min(fp, bar.right - mid_x), bar.height), border_radius=2)
                    else:
                        pygame.draw.rect(surface, theme.BLUE, pygame.Rect(max(bar.x, mid_x - fp), bar.y, min(fp, mid_x - bar.x), bar.height), border_radius=2)
                pygame.draw.line(surface, theme.EDGE_LIGHT, (mid_x, bar.y - 1), (mid_x, bar.bottom), 1)
            else:
                frac = max(0.0, min(1.0, (onorm + 1.0) * 0.5))
                fp = round(bar.width * frac)
                if fp > 0:
                    pygame.draw.rect(surface, theme.GREEN, pygame.Rect(bar.x, bar.y, fp, bar.height), border_radius=2)

        surface.set_clip(old_clip)

    def _draw_neuron_inspector(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        fonts: dict,
        mouse: tuple[int, int],
        snap: _NetworkSnapshot,
    ) -> None:
        from . import app

        small = fonts["small"]
        micro = fonts["micro"]
        num = fonts["number_sm"]
        section = fonts["section"]

        pad = 14
        inner_w = max(80, rect.width - pad * 2)
        k = self.selected_hidden

        # Top neuron selector pill strip (H1 .. H8 / H6)
        strip_y = rect.y + 12
        strip_rect = pygame.Rect(rect.x + pad, strip_y, inner_w, 30)
        theme.draw_segmented_track(surface, strip_rect, radius=theme.RADIUS_CONTROL)
        self._neuron_tab_hits = []
        cell_w = (strip_rect.width - 6 - 2 * (snap.h_count - 1)) // max(1, snap.h_count)
        for idx in range(snap.h_count):
            tx = strip_rect.x + 3 + idx * (cell_w + 2)
            tw = (strip_rect.right - 3 - tx) if idx == snap.h_count - 1 else cell_w
            trect = pygame.Rect(tx, strip_rect.y + 3, max(16, tw), strip_rect.height - 6)
            self._neuron_tab_hits.append(trect)
            theme.draw_segmented_item(
                surface,
                trect,
                f"H{idx + 1}",
                micro,
                active=(idx == k),
                hover=trect.collidepoint(mouse),
                radius=theme.RADIUS_BADGE,
            )

        # Compute pre-activation sum z and contributions for hidden neuron k
        hv = snap.hidden_activations[k]
        hb = snap.hidden_biases[k]
        contribs: list[tuple[str, float, float, float, tuple[int, int, int]]] = []
        z_sum = hb
        for ch in snap.channels:
            cw = ch.weights[k]
            cval = cw * ch.value
            z_sum += cval
            contribs.append((ch.label, ch.value, cw, cval, ch.accent))
        if snap.brain_type == "recurrent" and snap.recurrent_weights:
            for j in range(snap.h_count):
                rw = snap.recurrent_weights[k][j]
                pval = snap.prev_hidden[j]
                cval = rw * pval
                z_sum += cval
                contribs.append((f"Rec H{j + 1} (t-1)", pval, rw, cval, theme.AMBER if rw >= 0 else theme.BLUE))

        # Summary card for selected neuron H{k+1}
        card_y = strip_rect.bottom + 10
        card_h = 112
        card = pygame.Rect(rect.x + pad, card_y, inner_w, card_h)
        theme.draw_panel(surface, card, fill=theme.RAISED, radius=theme.RADIUS_CARD)

        theme.aa_circle(surface, _activation_color(hv), (card.x + 18, card.y + 22), 7)
        theme.aa_circle(surface, theme.EDGE_LIGHT, (card.x + 18, card.y + 22), 7, width=1)
        app._text(surface, f"Hidden Neuron H{k + 1}", (card.x + 32, card.y + 12), section, theme.TEXT)
        act_str = f"tanh = {hv:+.3f}"
        app._text(surface, act_str, (card.right - 12 - num.size(act_str)[0], card.y + 14), num, theme.AMBER if hv >= 0 else theme.BLUE)

        # Equation metadata row: z, bias
        eq_txt = f"Pre-act z = {z_sum:+.3f}  ·  Bias b = {hb:+.3f}"
        app._text(surface, app._fitted_text(eq_txt, micro, card.width - 24), (card.x + 12, card.y + 39), micro, theme.SECONDARY)

        # Activation bipolar bar
        abar = pygame.Rect(card.x + 12, card.y + 58, card.width - 24, 8)
        pygame.draw.rect(surface, theme.BG, abar, border_radius=4)
        mid_x = abar.centerx
        fp = round(abs(hv) * (abar.width / 2.0))
        if fp > 0:
            if hv >= 0:
                pygame.draw.rect(surface, theme.AMBER, pygame.Rect(mid_x, abar.y, min(fp, abar.right - mid_x), abar.height), border_radius=3)
            else:
                pygame.draw.rect(surface, theme.BLUE, pygame.Rect(max(abar.x, mid_x - fp), abar.y, min(fp, mid_x - abar.x), abar.height), border_radius=3)
        pygame.draw.line(surface, theme.EDGE_LIGHT, (mid_x, abar.y - 1), (mid_x, abar.bottom), 1)
        pygame.draw.rect(surface, theme.EDGE, abar, 1, border_radius=4)

        # Outgoing weights to Steer and Speed
        tw = snap.turn_weights[k]
        sw = snap.speed_weights[k]
        out_y = card.y + 76
        pygame.draw.line(surface, theme.EDGE, (card.x + 12, out_y - 3), (card.right - 12, out_y - 3), 1)
        half = (card.width - 28) // 2
        steer_txt = f"→ Steer  w {tw:+.2f}  ({tw * hv:+.2f})"
        speed_txt = f"→ Speed  w {sw:+.2f}  ({sw * hv:+.2f})"
        app._text(surface, app._fitted_text(steer_txt, micro, half), (card.x + 12, out_y + 6), micro, theme.AMBER if tw * hv >= 0 else theme.BLUE)
        app._text(surface, app._fitted_text(speed_txt, micro, half), (card.x + 16 + half, out_y + 6), micro, theme.AMBER if sw * hv >= 0 else theme.BLUE)

        # Scrollable input contributions breakdown
        list_top = card.bottom + 12
        hdr_label = "TOP INPUT SIGNALS (w·x)" if self.edge_mode == "signal" else "INPUT WEIGHTS (w)"
        app._text(surface, hdr_label, (rect.x + pad, list_top), micro, theme.AMBER)
        col_hdr = "in / w / w·x"
        app._text(surface, col_hdr, (rect.right - pad - micro.size(col_hdr)[0], list_top), micro, theme.MUTED)

        self._detail_rect = pygame.Rect(rect.x + 4, list_top + 18, rect.width - 8, max(40, rect.bottom - (list_top + 24)))
        if self.edge_mode == "signal":
            contribs.sort(key=lambda item: (abs(item[3]), abs(item[2])), reverse=True)
        else:
            contribs.sort(key=lambda item: abs(item[2]), reverse=True)

        row_h = 26
        total_h = len(contribs) * row_h + 8
        self._detail_scroll_max = max(0, total_h - self._detail_rect.height)
        self.detail_scroll = max(0, min(self._detail_scroll_max, self.detail_scroll))

        old_clip = surface.get_clip()
        surface.set_clip(self._detail_rect)
        y = self._detail_rect.y + 2 - self.detail_scroll
        rx = rect.x + pad
        rw = inner_w - (8 if self._detail_scroll_max else 0)
        peak_scale = max((abs(c[3]) if self.edge_mode == "signal" else abs(c[2]) for c in contribs), default=1.0)
        peak_scale = max(0.5, peak_scale)

        for lbl, xval, wval, cval, accent in contribs:
            if y + row_h >= self._detail_rect.y and y <= self._detail_rect.bottom:
                theme.aa_circle(surface, accent if abs(xval) > 0.01 else theme.EDGE_LIGHT, (rx + 4, y + 9), 3)
                metric_str = f"{xval:.2f} · {wval:+.2f} → {cval:+.2f}"
                mw = micro.size(metric_str)[0]
                lbl_w = max(32, rw - mw - 18)
                app._text(surface, app._fitted_text(lbl, small, lbl_w), (rx + 12, y + 1), small, theme.TEXT if abs(cval) > 0.05 else theme.SECONDARY)
                val_col = theme.AMBER if cval > 0.02 else (theme.BLUE if cval < -0.02 else theme.MUTED)
                app._text(surface, metric_str, (rx + rw - mw, y + 3), micro, val_col)

                # Thin signed contribution bar under the row
                bar_rect = pygame.Rect(rx + 12, y + 19, max(20, rw - 12), 3)
                pygame.draw.rect(surface, theme.BG, bar_rect, border_radius=1)
                metric = cval if self.edge_mode == "signal" else wval
                mag = min(1.0, abs(metric) / peak_scale)
                bx_mid = bar_rect.centerx
                bfill = round(mag * (bar_rect.width / 2.0))
                if bfill > 0:
                    bcol = theme.AMBER if metric >= 0 else theme.BLUE
                    if metric >= 0:
                        pygame.draw.rect(surface, bcol, pygame.Rect(bx_mid, bar_rect.y, min(bfill, bar_rect.right - bx_mid), bar_rect.height))
                    else:
                        pygame.draw.rect(surface, bcol, pygame.Rect(max(bar_rect.x, bx_mid - bfill), bar_rect.y, min(bfill, bx_mid - bar_rect.x), bar_rect.height))
            y += row_h

        surface.set_clip(old_clip)
        if self._detail_scroll_max:
            track = pygame.Rect(rect.right - 8, self._detail_rect.y + 2, 4, self._detail_rect.height - 4)
            theme.draw_scrollbar(surface, track, self.detail_scroll, self._detail_rect.height, total_h)

    def _draw_footer(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        top_y: int,
        pad: int,
        fonts: dict,
        mouse: tuple[int, int],
    ) -> None:
        from . import app

        ins = self.inspector
        num = fonts["number_sm"]
        micro = fonts["micro"]
        btn_s = theme.ICON_BTN_SIZE
        strip_h = btn_s + 4
        btn_y = top_y + 2

        cx = rect.x + pad + 4
        self._transport_rects = {}
        self._transport_rects["play"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        self._transport_rects["restart"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        self._transport_rects["step"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 6
        self._transport_rects["slower"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 2
        speed_rect = pygame.Rect(cx, btn_y, 46, btn_s)
        cx += 46 + 2
        self._transport_rects["faster"] = pygame.Rect(cx, btn_y, btn_s, btn_s)
        cx += btn_s + 4

        strip_rect = pygame.Rect(rect.x + pad, top_y, cx - (rect.x + pad), strip_h)
        theme.draw_panel(surface, strip_rect, fill=theme.SURFACE, radius=theme.RADIUS_CARD)

        for key, icon_name in (
            ("play", "play" if ins.paused else "pause"),
            ("restart", "restart"),
            ("step", "step_forward"),
            ("slower", "slower"),
            ("faster", "faster"),
        ):
            button = self._transport_rects[key]
            theme.draw_icon_button(
                surface,
                button,
                icon_name,
                hover=button.collidepoint(mouse),
                active=(key == "play" and not ins.paused),
            )
        app._center_text(surface, f"{ins.speed:g}×", speed_rect, num, theme.SECONDARY)

        step_str = f"Step {int(ins.elapsed)} / {ins.result.steps}"
        step_img = num.render(step_str, True, theme.SECONDARY)
        step_x = strip_rect.right + 14
        surface.blit(step_img, (step_x, strip_rect.centery - step_img.get_height() // 2))

        # Right-aligned legend & shortcut hint
        hint = "Amber (+) · Blue (−)  ·  Up/Down: neuron  ·  M: signal/weights  ·  Space: play  ·  Esc: back"
        hint_left = step_x + step_img.get_width() + 18
        hint_max_w = max(0, rect.right - pad - hint_left)
        if hint_max_w > 60:
            fitted = app._fitted_text(hint, micro, hint_max_w)
            hw = micro.size(fitted)[0]
            app._text(surface, fitted, (rect.right - pad - hw, strip_rect.centery - micro.get_height() // 2), micro, theme.MUTED)
