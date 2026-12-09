"""Native file controls for portable populations and individual specimens."""
from __future__ import annotations

from pathlib import Path
from dataclasses import replace
import tkinter as tk
from tkinter import filedialog

import pygame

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


def _rects(layout):
    panel = pygame.Rect(0, 0, 620, 380)
    panel.center = layout.content_rect.center
    return {
        "open": pygame.Rect(layout.content_rect.right - 196, layout.content_rect.y + 16, 172, 34),
        "import_direct": pygame.Rect(layout.content_rect.right - 388, layout.content_rect.y + 16, 180, 34),
        "panel": panel,
        "export_generation": pygame.Rect(panel.x + 24, panel.y + 88, 278, 36),
        "import_generation": pygame.Rect(panel.x + 318, panel.y + 88, 278, 36),
        "previous": pygame.Rect(panel.x + 24, panel.y + 178, 36, 32),
        "next": pygame.Rect(panel.right - 60, panel.y + 178, 36, 32),
        "export_specimen": pygame.Rect(panel.x + 24, panel.y + 228, 278, 36),
        "import_specimen": pygame.Rect(panel.x + 318, panel.y + 228, 278, 36),
        "close": pygame.Rect(panel.right - 120, panel.bottom - 48, 96, 32),
    }


def _open_rect(layout, state):
    rect = _rects(layout)["open"]
    if state.generation_review is not None:
        rect.x = layout.content_rect.right - 548
        rect.y = layout.content_rect.y + 20
    return rect


def draw_library_controls(surface, layout, fonts, mouse, state, *, focus=None):
    from .app import (_draw_control_button, _text, _panel, _get_scrim,
                      _fitted_text, TEXT, SECONDARY, MUTED)

    rects = _rects(layout)
    # Inspectors already have a full-window header; keep their controls unobscured.
    blocking_overlay = state.fuel_settings_open or state.seed_save_open or state.seed_dropdown_open
    if _inspector(state) is None and not blocking_overlay:
        _draw_control_button(surface, _open_rect(layout, state), "Generation files", fonts, mouse, None, "generation_files")
        if state.generation_review is None:
            _draw_control_button(surface, rects["import_direct"], "Import generation", fonts, mouse, focus,
                                 "import_generation", enabled=_enabled("import_generation", state))
            if rects["import_direct"].collidepoint(mouse) or focus == ("training", "import_generation"):
                from .app import _draw_tooltip
                _draw_tooltip(surface, "Import a saved population onto the current map", rects["import_direct"], fonts)
    if not getattr(state, "library_open", False):
        return
    from .app import _discard_tooltips
    _discard_tooltips()
    surface.blit(_get_scrim(surface.get_size()), (0, 0))
    panel = rects["panel"]
    _panel(surface, panel)
    _text(surface, "Generation files", (panel.x + 24, panel.y + 20), fonts["title"], TEXT)
    _text(surface, "Portable genomes, map, settings and lineage", (panel.x + 24, panel.y + 54), fonts["small"], SECONDARY)
    for key, label in (("export_generation", f"Save generation {state.view_generation}"), ("import_generation", "Import with saved map"),
                       ("export_specimen", "Save specimen"), ("import_specimen", "Replace from file"),
                       ("previous", "<"), ("next", ">"), ("close", "Close")):
        enabled = _enabled(key, state)
        focus = (("training", getattr(state, "library_focus", "close"))
                 if getattr(state, "library_keyboard_focus", False) else None)
        _draw_control_button(surface, rects[key], label, fonts, mouse, focus, key, enabled=enabled)
    _text(surface, "Specimen in current unfinished generation", (panel.x + 24, panel.y + 146), fonts["small"], MUTED)
    identity = _candidate_label(state)
    _text(surface, _fitted_text(identity, fonts["body"], panel.width - 160),
          (panel.x + 80, panel.y + 184), fonts["body"], TEXT)
    message = getattr(state, "library_message", "") or "Import a generation while stopped; it starts from its saved genomes."
    # Two lines leave room for useful filesystem or validation errors.
    words, lines, line = message.split(), [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if fonts["small"].size(trial)[0] > panel.width - 48 and line:
            lines.append(line)
            line = word
        else:
            line = trial
    lines.append(line)
    for index, line in enumerate(lines[:2]):
        _text(surface, line, (panel.x + 24, panel.y + 280 + 18 * index), fonts["small"], SECONDARY)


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
        keys = [key for key in rects if key not in ("panel", "open", "import_direct") and _enabled(key, state)]
        current = getattr(state, "library_focus", "close")
        index = keys.index(current) if current in keys else -1
        state.library_focus = keys[(index + (-1 if event.mod & pygame.KMOD_SHIFT else 1)) % len(keys)]
    elif event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
        target = getattr(state, "library_focus", "close")
        if _enabled(target, state):
            activate_library_action(target, state)
    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        for key, rect in rects.items():
            if key not in ("panel", "open", "import_direct") and rect.collidepoint(event.pos) and _enabled(key, state):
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
