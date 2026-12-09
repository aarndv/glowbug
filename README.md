# Glowbug

Glowbug is a local desktop experiment that makes evolutionary learning visible. Small agents use ray sensors and recharge by skimming obstacles or, when enabled, the course border walls without touching them; visitors can inspect training generations, replay behavior, and compare evolved policies with random movement.

## V1

The first version targets Python/Pygame with one built-in course and editable maps. Visitors can inspect generations, replay specimens, draw basic obstacle shapes, and save/load maps as JSON. Visitors can also compare evolved and random movement batches and save, import, and replay versioned run records.

## Status

Slices 1–6 cover the course, controls, seeded training, editable JSON maps, equal-budget batch comparison, and versioned run records. Family tree exploration and release packaging remain outstanding.

## Run locally

Requires Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .
.\run.ps1
```

After the initial setup, use `.\run.ps1` each time. It recompiles all Python files in `src` to bytecode before launching Glowbug, and stops if compilation fails. The launcher uses the project's `.venv` and works when invoked from another directory.

The window starts with the scripted route. Press `1`, `2`, or `3` to select a scenario; `Space` to pause/resume; `N` to advance one fixed step; `[` or `]` to adjust speed; `R` to restart; and `Esc` to quit. The on-screen Speed control cycles through 0.125x through 64x.

In the Training tab, enter any positive population and generation count, then start or stop a run. The charts show fitness and generation fuel spent, regained, and remaining. In the population view, play all specimens together or click a grid card to focus its rays and fuel while dimming the others. Use All specimens to return to the shared view; individual playback and generation navigation remain available. Replay best opens the strongest completed policy in the course view.

When a run reaches its generation limit, **Extend by** adds to that limit and continues the same population and random streams. The field stays disabled until the current budget is complete. Extensions can be repeated.

**Import generation** on the Training screen loads a saved population onto the currently selected map. Apply a new map in Maps first, then import the population to evaluate it on that course. The imported population keeps its saved genomes, lineage and training configuration, with the currently selected map substituted.

**Generation files** opens portable population saves (also available with `Ctrl+S` from a generation review or specimen inspector). Importing from this file library also restores the map stored in the save. Generation files use versioned `.glowgen.json`; individual specimens use `.glowspec.json`. JSON keeps these files inspectable and portable without executable serialization. A generation includes its genomes, family identities, parent links, map and training settings. Import restarts evaluation of that generation from its saved genomes and pauses in God mode first. It is a population starting point, rather than an archive of earlier replay history or a continuation halfway through an episode. Use **Runs** for replay archives. Save or replace individual specimens only while their current generation remains unfinished; file pickers allow overwriting existing saves.

**God mode** can be toggled during a run. It pauses automatic generation advance and exposes manual generation controls, specimen purge, forced parents, family purge, and genome editing in the specimen inspector. Computer selection still supplies the default choices. Overrides apply to the current generation before breeding; historical results remain available for review.

The **Fitness trends** view includes a live outcome line graph for **Goal reached**, **Collisions**, **Out of fuel**, and **Timeouts**, counted per completed generation. Hover for values. Fitness, outcomes, family shares and fuel appear together in a two-column dashboard. Chart images refresh at most ten times per second when their data changes; hover feedback remains independent of chart rebuilding and evaluation is not capped to the chart refresh rate. Each graph has an eye control in its pane header to hide or restore its plot; hidden plots do no chart work. The graph follows the most recent generations using **Settings > Themes > Graph max generations** (0 shows the full history).

## Product requirements

Seeds are random for each new run by default. The disk icon beside the seed saves it with a name; the adjacent dropdown reloads saved seeds and can switch back to **Random each run**. The headerless CSV uses one `name,seed` record per line and lives at `%LOCALAPPDATA%\Glowbug\seeds.csv` on Windows. Reusing a name replaces that entry. Names containing commas or quotes use standard CSV escaping.

New population playback starts at **1x**. Browsing or skipping generations preserves the current play/pause state.

Population and generation counts have no application maximum (both must be positive whole numbers). Population and course playback support 0.125x, 0.25x, 0.5x, 1x, 2x, 4x, 8x, 16x, 32x, and 64x. The specimen inspector's [ / ] controls also reach 64x.

Use **Run settings > Fuel** to toggle charging from the course border walls (on by default). Border charging follows the same range and rate as obstacle charging, measured from the specimen's edge; contact does not recharge. You can also set starting fuel, capacity, movement cost, recharge multiplier, and charging range. The Evolution section sets **Purge %** (default 95%), **Protect top X contenders** (default 0), and **Mutation %** (default 20%). Mutation percentage is the per-trait chance that a child gene or detector angle changes; at 0%, evolution uses selection and crossover without mutations. Purge uses rank-weighted random sampling without replacement: lower fitness increases eviction chance, equal fitness gives equal odds, and every unprotected specimen can be evicted. The requested purge count is rounded down and capped to keep all protected contenders and at least one survivor. Only survivors supply the next generation. Selecting a specimen shows its fuel amount, capacity, percentage, and recharge rate above the map.

The **Detectors** section sets ray length, minimum/maximum detector count, and sensing fuel cost per detector per second. Initial counts and angles are random; both can evolve. Family names use a stable, readable founder-family prefix with generation, member, and branch labels. Family colors stay consistent across the map, grid, inspector, and saved records. A family tree view is not included.

Click **...** on a specimen card for a zoomed inspector with rays, playback controls, fuel and detector readings, lineage, configuration, and policy details. Close it to return to the same population viewing time.

**Run settings > Evolution > Step limit** controls episode duration. The default 900 steps is 15 seconds of simulated time. Timeouts can occur with fuel remaining; replay preserves the limit used for evaluation.

Use **Run settings > Presets** to name and save the current configuration, or click a saved preset to load it. Presets include population, generation count, seed mode, evolution and mutation rates, fuel, and detector settings. They are stored locally in `run-presets.json` beside the seed library; saving the same name replaces that preset.

Fitness and fuel chart axes scale to the observed data, with a zero baseline and readable tick values, so small values remain visible.

**Start run** opens the population map and plays every generation in order at the selected viewing speed, even when background training finishes sooner. Pause, slow down, or manually browse generations to inspect their paths.

Configure population, generations, seed mode/value, step limit, evolution, fuel, and detectors in Training before starting Compare. Compare captures the applied map and settings as an immutable snapshot and runs population × generations episodes in each group under the same simulation, action, fuel, detector, collision, and evaluator rules. Random movement uses its own action seed; random mode draws a fresh seed for each comparison, while selecting a seed repeats that baseline sequence. Side-by-side aggregates include per-episode selection and replay. Stopping preserves completed results. A single episode is a sample, not evidence of superiority. Training and Compare cannot run at the same time.

In **Maps**, drag to draw rectangles, circles, triangles, or diamonds. Use Select to move objects, and Start/Goal/Waypoint tools to change the route. **Save JSON** and **Load JSON** open native device file pickers. **Use map** applies a validated draft to the course and the next training run. Replays retain the map used when they were evaluated.

**Free draw** closes a drawn outline into an obstacle. **Fill** changes obstacle colors; **Undo** and **Redo** let you revise the draft. **Auto route** replaces the intermediate waypoints while retaining the start and goal. It searches an agent-sized clearance grid with a penalty near walls and obstacles, then rounds and resamples the path with collision checks. This approximates the middle of a curved corridor instead of connecting start and goal with an unchecked straight line. A disconnected course reports an error and keeps the draft route. Very narrow passages below the grid resolution may require manual waypoints.

The **Runs** tab captures training and comparison snapshots. Import and export versioned JSON through native file pickers; records retain map and configuration, algorithm and fitness versions, seeds and policies, outcomes, lineage, family colors, and GPU action traces used for replay. A record supports individual episode replay and an explicit background Verify replay. Structural validation rejects malformed or incompatible records without silently substituting values. New runs use `ray-goal-priority-v7`: full body containment wins and scores 5,000 plus up to 2,000 for completion speed. Failed attempts score below 600: partial goal coverage earns up to 500, with a reduced exploration contribution. Peak coverage is counted once, so waiting or circling does not accumulate goal points. The platform is a passable 36 px radius pad; rays distinguish its visible surface from obstacles, and walls can occlude it. No goal-direction vector or waypoint snapping steers specimens. Older records retain their original physics and fitness versions.

Optional GPU acceleration can be requested under **Run settings > Evolution > CPU/GPU**. Install the optional dependencies with `python -m pip install -e '.[gpu]'` (PyOpenCL and NumPy). CPU fallback is available, and the selected backend is shown. GPU evaluation keeps map, genomes, and simulation state on the device. Sensing, policy inference, movement, swept collision, recharge, detector fuel, and terminal outcomes run in chunks on the GPU; bounded traces return between chunks for playback, stop handling, and saved records. Small populations may still underuse the GPU. CPU and GPU runs are not promised to be bit-identical, and no speedup claim is made without measurement.

See the [Glowbug PRD](docs/prd.md) for the finalized v1 scope, requirements, acceptance criteria, and delivery milestones.

The [vertical task slices](docs/tasks.md) break the PRD into end-to-end implementation increments across simulation, presentation, evaluation, and run data.

The earlier [raytest playground](https://github.com/aarndv/raytest) informs the ray geometry and visual feel. It is not a dependency.

The population view includes a family composition color bar for the viewed generation. **Review generation** opens a compact fitness-sorted specimen grid with at least eight columns and family-colored cards showing actual Protected, Retained, and Evicted results; click a card for the detailed inspector. Closing the inspector returns to the same review position.

Mutation is enabled at 20% per trait for new runs, with larger weight and detector-angle changes, occasional weight resets, and detector-count changes of up to three. An explicit 0% setting still disables mutation. Parent selection first chooses a surviving family uniformly, then favors fitter members within it, giving surviving small families a fair share of offspring without changing the purge draw.

Families now share a reference detector layout. A changed detector count or a substantial angular change creates a related `R` branch with a distinct name/color. Crossover of identical parents at 0% mutation preserves their detector layout. The compact review has a **Purged only** toggle (keyboard `P`); Fitness trends shows a family-colored **100% stacked area chart** by completed generation, with hover details. The fuel chart remains available through **Show fuel**.
