# Glowbug

Glowbug is a local desktop experiment that makes evolutionary learning visible. Small agents use ray sensors and recharge by skimming obstacles or, when enabled, the course border walls without touching them; visitors can inspect training generations, replay behavior, and compare evolved policies with random movement.

## V1

The first version targets Python/Pygame with one built-in course and editable maps. Visitors can inspect generations, replay specimens, draw basic obstacle shapes, and save/load maps as JSON. Visitors can also compare evolved and random movement batches; versioned run records are upcoming.

## Status

Slices 1–5 cover the course, controls, seeded training, editable JSON maps, and equal-budget batch comparison. Run Records remains a preview pending Slice 6.

## Run locally

Requires Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m glowbug
```

The window starts with the scripted route. Press `1`, `2`, or `3` to select a scenario; `Space` to pause/resume; `N` to advance one fixed step; `[` or `]` to adjust speed; `R` to restart; and `Esc` to quit. The on-screen Speed control cycles through 0.125x through 64x.

In the Training tab, enter any positive population and generation count, then start or stop a run. The charts show fitness and generation fuel spent, regained, and remaining. In the population view, play all specimens together or click a grid card to focus its rays and fuel while dimming the others. Use All specimens to return to the shared view; individual playback and generation navigation remain available. Replay best opens the strongest completed policy in the course view.

## Product requirements

Seeds are random for each new run by default. The disk icon beside the seed saves it with a name; the adjacent dropdown reloads saved seeds and can switch back to **Random each run**. The headerless CSV uses one `name,seed` record per line and lives at `%LOCALAPPDATA%\Glowbug\seeds.csv` on Windows. Reusing a name replaces that entry. Names containing commas or quotes use standard CSV escaping.

Population and generation counts have no application maximum (both must be positive whole numbers). Population and course playback support 0.125x, 0.25x, 0.5x, 1x, 2x, 4x, 8x, 16x, 32x, and 64x. The specimen inspector's [ / ] controls also reach 64x.

Use **Run settings > Fuel** to toggle charging from the course border walls (on by default). Border charging follows the same range and rate as obstacle charging, measured from the specimen's edge; contact does not recharge. You can also set starting fuel, capacity, movement cost, recharge multiplier, and charging range. The Evolution section sets **Cull bottom %** (default 95%) and **Mutation %** (default 0%). Mutation percentage is the per-trait chance that a child gene or detector angle changes; at 0%, evolution uses selection and crossover without mutations. At least one parent is retained; only retained specimens supply the next generation. Selecting a specimen shows its fuel amount, capacity, percentage, and recharge rate above the map.

The **Detectors** section sets ray length, minimum/maximum detector count, and sensing fuel cost per detector per second. Initial counts and angles are random; both can evolve. Family codenames identify related specimens, and grid cards show their detector count.

Click **...** on a specimen card for a zoomed inspector with rays, playback controls, fuel and detector readings, lineage, configuration, and policy details. Close it to return to the same population viewing time.

**Run settings > Evolution > Step limit** controls episode duration. The default 900 steps is 15 seconds of simulated time. Timeouts can occur with fuel remaining; replay preserves the limit used for evaluation.

Use **Run settings > Presets** to name and save the current configuration, or click a saved preset to load it. Presets include population, generation count, seed mode, evolution and mutation rates, fuel, and detector settings. They are stored locally in `run-presets.json` beside the seed library; saving the same name replaces that preset.

Fitness and fuel chart axes scale to the observed data, with a zero baseline and readable tick values, so small values remain visible.

**Start run** opens the population map and plays every generation in order at the selected viewing speed, even when background training finishes sooner. Pause, slow down, or manually browse generations to inspect their paths.

Configure population, generations, seed mode/value, step limit, evolution, fuel, and detectors in Training before starting Compare. Compare captures the applied map and settings as an immutable snapshot and runs population × generations episodes in each group under the same simulation, action, fuel, detector, collision, and evaluator rules. Random movement uses its own action seed; random mode draws a fresh seed for each comparison, while selecting a seed repeats that baseline sequence. Side-by-side aggregates include per-episode selection and replay. Stopping preserves completed results. A single episode is a sample, not evidence of superiority. Training and Compare cannot run at the same time.

In **Maps**, drag to draw rectangles, circles, triangles, or diamonds. Use Select to move objects, and Start/Goal/Waypoint tools to change the route. **Save JSON** and **Load JSON** open native device file pickers. **Use map** applies a validated draft to the course and the next training run. Replays retain the map used when they were evaluated.

See the [Glowbug PRD](docs/prd.md) for the finalized v1 scope, requirements, acceptance criteria, and delivery milestones.

The [vertical task slices](docs/tasks.md) break the PRD into end-to-end implementation increments across simulation, presentation, evaluation, and run data.

The earlier [raytest playground](https://github.com/aarndv/raytest) informs the ray geometry and visual feel. It is not a dependency.
