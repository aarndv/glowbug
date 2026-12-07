# Glowbug

Glowbug is a local desktop experiment that makes evolutionary learning visible. Small agents use ray sensors to navigate an obstacle course; visitors can inspect training batches, replay behavior, and compare evolved policies with random movement.

## V1

The first version targets Python/Pygame and one built-in course. Visitors can configure batches, inspect a metrics dashboard, pause or step through episodes, and export/import versioned run records. User-drawn courses are a possible future expansion.

## Status

The Slice 1 Python/Pygame prototype and Slice 1.5 UI shell are implemented. Training, comparison, and run-record screens are previews; their workflows remain planned.

## Run locally

Requires Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m glowbug
```

The window starts with the scripted route. Press `1` for that route, `2` for a collision demonstration, `3` for a timeout demonstration, `R` to restart the selected scenario, or `Esc` to quit.

## Product requirements

See the [Glowbug PRD](docs/prd.md) for the finalized v1 scope, requirements, acceptance criteria, and delivery milestones.

The [vertical task slices](docs/tasks.md) break the PRD into end-to-end implementation increments across simulation, presentation, evaluation, and run data.

The earlier [raytest playground](https://github.com/aarndv/raytest) informs the ray geometry and visual feel. It is not a dependency.
