"""Native file controls for portable populations and individual specimens."""
from __future__ import annotations

from pathlib import Path
from dataclasses import replace
import tkinter as tk
from tkinter import filedialog

import pygame

from . import theme

_dialog_root = None


def _root():
    global _dialog_root
    if _dialog_root is None:
        _dialog_root = tk.Tk()
        _dialog_root.withdraw()
        _dialog_root.attributes("-topmost", True)
    return _dialog_root


def _pick(kind, save=False, name=None):
    suffix = ".glowgen.json" if kind == "generation" else ".glowspec.json"
    options = dict(parent=_root(), title=f"{'Save' if save else 'Import'} {kind}",
                   filetypes=((f"Glowbug {kind}", f"*{suffix}"), ("JSON", "*.json")))
    if save:
        return filedialog.asksaveasfilename(**options, defaultextension=suffix,
                                          initialfile=(name or kind) + suffix)
    return filedialog.askopenfilename(**options)


def _inspector(state):
    review = state.generation_review
    return state.inspector or (review.inspector if review else None)


def _surface_size(layout):
    display = pygame.display.get_surface()
    if display is not None:
        return display.get_size()
    return (layout.content_rect.right + 24, layout.content_rect.bottom + 24)


def _rects(layout, surface_size=None):
    sw, sh = surface_size if surface_size is not None else _surface_size(layout)
    pw = min(620, max(380, sw - 32))
    ph = min(396, max(360, sh - 32))
    panel = pygame.Rect((sw - pw) // 2, (sh - ph) // 2, pw, ph)
    pad = 24
    inner_w = panel.width - pad * 2
    btn_gap = 12
    half_w = (inner_w - btn_gap) // 2
    btn_h = theme.CONTROL_HEIGHT
    icon_s = theme.ICON_BTN_SIZE
    return {
        "open": pygame.Rect(layout.content_rect.right - 24 - 96, layout.content_rect.y + 16, 96, btn_h),
        "import_direct": pygame.Rect(layout.content_rect.right - 24 - 96 - 8 - 100, layout.content_rect.y + 16, 100, btn_h),
        "panel": panel,
        "close_x": pygame.Rect(panel.right - pad - icon_s, panel.y + 16, icon_s, icon_s),
        "export_generation": pygame.Rect(panel.x + pad, panel.y + 84, half_w, btn_h),
        "import_generation": pygame.Rect(panel.x + pad + half_w + btn_gap, panel.y + 84, inner_w - half_w - btn_gap, btn_h),
        "previous": pygame.Rect(panel.x + pad, panel.y + 174, icon_s, icon_s),
        "next": pygame.Rect(panel.right - pad - icon_s, panel.y + 174, icon_s, icon_s),
        "export_specimen": pygame.Rect(panel.x + pad, panel.y + 218, half_w, btn_h),
        "import_specimen": pygame.Rect(panel.x + pad + half_w + btn_gap, panel.y + 218, inner_w - half_w - btn_gap, btn_h),
        "close": pygame.Rect(panel.right - pad - 92, panel.bottom - 48, 92, btn_h),
    }


def _open_rect(layout, state, surface_size=None):
    rect = _rects(layout, surface_size)["open"]
    if state.generation_review is not None:
        # Sits cleanly to the left of GenerationReviewView's Purged + Back buttons.
        rect.x = layout.content_rect.right - 332
        rect.y = layout.content_rect.y + 18
    return rect


def _blocking_overlay(state) -> bool:
    return bool(
        state.fuel_settings_open
        or state.seed_save_open
        or state.seed_dropdown_open
        or getattr(state, "preset_dropdown_open", False)
        or getattr(state, "family_tree", None) is not None
        or getattr(state, "graph_explorer", None) is not None
        or getattr(state, "app_settings", None) is not None
    )


def draw_library_controls(surface, layout, fonts, mouse, state, *, focus=None):
    from .app import _text, _get_scrim, _fitted_text, _draw_tooltip, _discard_tooltips

    surface_size = surface.get_size()
    rects = _rects(layout, surface_size)
    # Inspectors and full-screen/modal overlays already have their own headers; keep them unobscured.
    if _inspector(state) is None and not _blocking_overlay(state):
        open_rect = _open_rect(layout, state, surface_size)
        open_hover = open_rect.collidepoint(mouse)
        theme.draw_button(
            surface,
            open_rect,
            "Files",
            fonts["small"],
            icon="files",
            hover=open_hover,
            focus=focus == ("training", "generation_files"),
        )
        if open_hover and not getattr(state, "library_open", False):
            _draw_tooltip(surface, "Generation and specimen files (Ctrl+S)", open_rect, fonts)
        if state.generation_review is None:
            import_rect = rects["import_direct"]
            import_enabled = _enabled("import_generation", state)
            import_hover = import_rect.collidepoint(mouse)
            theme.draw_button(
                surface,
                import_rect,
                "Import",
                fonts["small"],
                icon="import",
                hover=import_hover,
                enabled=import_enabled,
                focus=focus == ("training", "import_generation"),
            )
            if (import_hover or focus == ("training", "import_generation")) and not getattr(state, "library_open", False):
                _draw_tooltip(surface, "Import a saved population onto the current map", import_rect, fonts)
    if not getattr(state, "library_open", False):
        return
    _discard_tooltips()
    surface.blit(_get_scrim(surface_size), (0, 0))
    panel = rects["panel"]
    pad = 24
    theme.draw_panel(surface, panel, fill=theme.SURFACE, radius=theme.RADIUS_PANEL, border=theme.EDGE_LIGHT)
    _text(surface, "Generation files", (panel.x + pad, panel.y + 18), fonts["title"], theme.TEXT)
    _text(surface, "Portable genomes, map, settings and lineage", (panel.x + pad, panel.y + 50), fonts["small"], theme.SECONDARY)

    kb_focus = getattr(state, "library_focus", "close") if getattr(state, "library_keyboard_focus", False) else None

    close_x_rect = rects["close_x"]
    close_x_hover = close_x_rect.collidepoint(mouse)
    theme.draw_icon_button(surface, close_x_rect, "close", hover=close_x_hover)

    for key, label, icon, primary in (
        ("export_generation", f"Save generation {state.view_generation}", "export", True),
        ("import_generation", "Import with saved map", "import", False),
        ("export_specimen", "Save specimen", "save", True),
        ("import_specimen", "Replace from file", "load", False),
        ("close", "Done", None, False),
    ):
        btn_rect = rects[key]
        theme.draw_button(
            surface,
            btn_rect,
            label,
            fonts["small"],
            icon=icon,
            primary=primary,
            hover=btn_rect.collidepoint(mouse),
            enabled=_enabled(key, state),
            focus=(kb_focus == key),
        )

    # Crisp 1px hairline divider between Generation section and Specimen section
    pygame.draw.line(surface, theme.EDGE, (panel.x + pad, panel.y + 132), (panel.right - pad, panel.y + 132), 1)
    _text(surface, "Specimen in current unfinished generation", (panel.x + pad, panel.y + 146), fonts["small"], theme.MUTED)

    for key, icon_name in (("previous", "chevron_left"), ("next", "chevron_right")):
        btn_rect = rects[key]
        theme.draw_icon_button(
            surface,
            btn_rect,
            icon_name,
            hover=btn_rect.collidepoint(mouse),
            enabled=_enabled(key, state),
            focus=(kb_focus == key),
        )

    identity = _candidate_label(state)
    id_max_w = max(60, rects["next"].x - rects["previous"].right - 20)
    id_y = rects["previous"].centery - fonts["body"].get_height() // 2
    _text(surface, _fitted_text(identity, fonts["body"], id_max_w), (rects["previous"].right + 10, id_y), fonts["body"], theme.TEXT)

    message = getattr(state, "library_message", "") or "Import a generation while stopped; it starts from its saved genomes."
    # Allow up to 3 wrapped lines so default help text and errors never truncate.
    msg_max_w = panel.width - pad * 2
    words, lines, line = message.split(), [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if fonts["small"].size(trial)[0] > msg_max_w and line:
            lines.append(line)
            line = word
        else:
            line = trial
    if line:
        lines.append(line)
    for index, text_line in enumerate(lines[:3]):
        line_y = panel.y + 266 + 18 * index
        line_w = rects["close"].x - (panel.x + pad) - 12 if line_y + 16 > rects["close"].y else msg_max_w
        _text(surface, _fitted_text(text_line, fonts["small"], max(40, line_w)), (panel.x + pad, line_y), fonts["small"], theme.SECONDARY)


def handle_library_event(event, layout, state, *, comparison_active=False):
    state.library_import_blocked = comparison_active
    if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL,
                      pygame.WINDOWLEAVE, pygame.WINDOWFOCUSLOST):
        state.library_keyboard_focus = False
    if event.type in (pygame.QUIT, pygame.VIDEORESIZE):
        return False
    rects = _rects(layout)
    opened = getattr(state, "library_open", False)
    if not opened:
        if _blocking_overlay(state):
            return False
        if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and _inspector(state) is None and state.generation_review is None
                and rects["import_direct"].collidepoint(event.pos)):
            if _enabled("import_generation", state):
                activate_library_action("import_generation_current_map", state)
            return True
        if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and _inspector(state) is None
                and _open_rect(layout, state).collidepoint(event.pos)):
            activate_library_action("open", state)
            return True
        # File controls remain accessible in the generation review and inspector.
        if event.type == pygame.KEYDOWN and event.key == pygame.K_s and event.mod & pygame.KMOD_CTRL:
            activate_library_action("open", state)
            return True
        return False
    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
        state.library_open = False
    elif event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
        state.library_keyboard_focus = True
        keys = [key for key in rects if key not in ("panel", "open", "import_direct", "close_x") and _enabled(key, state)]
        current = getattr(state, "library_focus", "close")
        index = keys.index(current) if current in keys else -1
        state.library_focus = keys[(index + (-1 if event.mod & pygame.KMOD_SHIFT else 1)) % len(keys)]
    elif event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
        target = getattr(state, "library_focus", "close")
        if _enabled(target, state):
            activate_library_action(target, state)
    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        if rects["close_x"].collidepoint(event.pos):
            activate_library_action("close", state)
            return True
        for key, rect in rects.items():
            if key not in ("panel", "open", "import_direct", "close_x") and rect.collidepoint(event.pos) and _enabled(key, state):
                state.library_focus = key
                activate_library_action(key, state)
                break
    return True


def _snapshot(state):
    from .generation_io import generation_from_run
    if state.run is None:
        raise ValueError("Start a run or import a generation first")
    return generation_from_run(state.run)


def _editable(state):
    return state.run is not None and bool(getattr(state.run, "can_edit_current_generation", False))


def _unfinished(state):
    try:
        snapshot = _snapshot(state)
        return (state.view_generation == snapshot.generation
                and not any(s.generation == snapshot.generation for s in state.summaries))
    except (ValueError, RuntimeError):
        return False


def _enabled(key, state):
    if key == "import_generation":
        return (not getattr(state, "library_import_blocked", False)
                and state.status in ("ready", "completed", "stopped", "error", "budget_complete"))
    if key == "import_specimen":
        return _unfinished(state) and _editable(state)
    if key in ("previous", "next", "export_specimen"):
        return _unfinished(state)
    if key == "export_generation":
        return state.run is not None
    return True


def _candidate_label(state):
    try:
        snapshot = _snapshot(state)
        candidate = max(1, min(getattr(state, "library_candidate", state.selected_candidate), len(snapshot.specimens)))
        specimen = snapshot.specimens[candidate - 1]
        return f"{candidate}/{len(snapshot.specimens)}  {specimen.codename}"
    except (ValueError, RuntimeError):
        return "No generation available"


def activate_library_action(target, state):
    from .generation_io import (Specimen, create_training_run, load_generation, load_specimen,
                                replace_specimen, save_generation, save_specimen)
    if target == "open":
        state.library_open = True
        state.library_focus = "close"
        state.library_keyboard_focus = False
        inspector = _inspector(state)
        review = state.generation_review
        state.library_candidate = (inspector.result.candidate if inspector else
                                   review.results[review.focus_index].candidate if review and review.results else
                                   state.selected_candidate)
        state.library_message = (
            "Specimen saves and replacements are available only before this generation finishes. "
            "Pause in God mode before replacing a specimen."
        )
        return
    if target == "close":
        state.library_open = False
        return
    try:
        if target in ("import_generation", "import_generation_current_map"):
            if not _enabled("import_generation", state):
                raise ValueError("Stop training and comparison before importing a generation")
            path = _pick("generation")
            if not path:
                return
            snapshot = load_generation(path)
            if target == "import_generation_current_map":
                snapshot = replace(snapshot, config=replace(snapshot.config, map_definition=state.map_definition))
            run = create_training_run(snapshot)
            # An exhausted worker stays alive to support extension. Stop it only
            # after the selected file has passed validation.
            if state.run is not None and state.run.running:
                state.run.stop()
                state.run._thread.join(timeout=2)
                if state.run.running:
                    raise ValueError("Previous run is still stopping; try again shortly")
            _install_import(state, snapshot, run)
            state.library_open = False
            return
        snapshot = _snapshot(state)
        candidate = max(1, min(getattr(state, "library_candidate", 1), len(snapshot.specimens)))
        if target in ("previous", "next"):
            delta = -1 if target == "previous" else 1
            state.library_candidate = (candidate - 1 + delta) % len(snapshot.specimens) + 1
            return
        if target == "export_generation":
            if state.view_generation != snapshot.generation:
                from .generation_io import GenerationSnapshot, GenerationSpecimen
                results = sorted(state.population_results.get(state.view_generation, ()), key=lambda r: r.candidate)
                if len(results) != snapshot.config.population_size:
                    raise ValueError("The viewed generation has no complete population to save")
                snapshot = GenerationSnapshot(snapshot.config, state.view_generation, tuple(
                    GenerationSpecimen(r.candidate, r.genome, r.family_name, r.codename, r.parent_codes)
                    for r in results))
            path = _pick("generation", save=True, name=f"generation-{snapshot.generation}")
            if path:
                save_generation(snapshot, path)
                state.library_message = f"Saved {Path(path).name}"
        elif target == "export_specimen":
            if not _unfinished(state):
                raise ValueError("This generation has finished; specimen saving is locked")
            item = snapshot.specimens[candidate - 1]
            path = _pick("specimen", save=True, name=f"specimen-{candidate}")
            if path:
                # Recheck after the native dialog: evaluation may have advanced.
                current = _snapshot(state)
                if not _unfinished(state) or current.generation != snapshot.generation:
                    raise ValueError("The generation finished while the file picker was open")
                save_specimen(Specimen(item.genome, item.family_name, item.codename, item.parent_codes), path)
                state.library_message = f"Saved {Path(path).name}"
        elif target == "import_specimen":
            path = _pick("specimen")
            if path:
                incoming = load_specimen(path)
                if not _unfinished(state) or not _editable(state) or _snapshot(state).generation != snapshot.generation:
                    raise ValueError("The generation finished while the file picker was open")
                replacement = replace_specimen(snapshot, candidate, incoming).specimens[candidate - 1]
                state.run.replace_current_specimen(candidate, replacement)
                state.library_message = f"Replaced specimen {candidate} from {Path(path).name}"
    except (OSError, ValueError, RuntimeError, tk.TclError) as exc:
        state.library_message = str(exc)


def _install_import(state, snapshot, run):
    from .app import _population_trail_cache, _chart_surface_cache
    from .family_history import FamilyHistory
    config = snapshot.config
    for key in ("seed", "population_size", "generation_limit", "fuel_config", "map_definition",
                "kill_percentage", "protect_top", "mutation_percentage", "step_limit", "sensor_config", "evaluation_backend"):
        setattr(state, key, getattr(config, key))
    state.seed_text = str(config.seed)
    state.seed_mode = "manual"
    state.seed_label = "Imported generation"
    state.seed_used = True
    state.run = run
    state.summaries.clear()
    state.population_results.clear()
    state.best_episode = None
    state.inspector = state.generation_review = None
    state.current_generation = state.view_generation = snapshot.generation
    state.current_candidate = state.episodes_completed = 0
    state.budget_complete = False
    state.generation_waiting = False
    state.generations_completed = snapshot.generation - 1
    state.selected_candidate = 1
    state.playback_position = 0.0
    state.population_scroll = state.family_scroll = 0
    state.family_history = FamilyHistory()
    state.population_view = state.all_specimens = True
    state.follow_generations = False
    state.error = None
    state.backend_status = ""
    _population_trail_cache.clear()
    _chart_surface_cache.clear()
    # Pause imported populations before their first evaluation so every slot can
    # be inspected or replaced. The existing God mode controls start evaluation.
    state.god_mode = True
    run.set_god_mode(True)
    state.playback_playing = False
    state.status = "running"
    state.status_detail = f"Imported generation {snapshot.generation} on {config.map_definition.name}; choose Next generation to evaluate"
    run.start()
