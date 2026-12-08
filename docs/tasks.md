# Glowbug v1 Vertical Task Slices

This backlog breaks the [PRD](prd.md) into end-to-end increments. Each slice should leave a usable, reviewable result across the domains it touches. Avoid completing all simulation, UI, or persistence work as isolated phases before connecting them.

## Slice 1 — Watch an agent complete the course

**Status:** Implemented as the first Python/Pygame prototype.

**Outcome:** A visitor can launch the desktop app and watch a deterministic scripted agent sense and traverse the fixed course to a terminal outcome.

**Domains crossed:** course geometry, ray sensing, movement/collision, episode evaluation, Pygame presentation, user-facing status.

**Acceptance:**

- The fixed course, start, goal, obstacles, agent, and sensor rays are visible.
- The scripted route reaches the goal; collision and timeout outcomes can also be demonstrated.
- Ray readings use the nearest obstacle or boundary and show an explicit no-hit state.
- The episode ends at the configured limit or a terminal event and displays its reason and step count.
- Movement cannot pass through an obstacle between simulation steps.

## Slice 1.5 — Polish the app shell and preview future views

**Status:** Implemented as UI/UX scaffolding; future workflows remain inactive.

**Outcome:** The prototype has a coherent navigation and visual system that explains the current scripted demo and previews where later training, comparison, and run-record workflows will live.

**Domains crossed:** Pygame layout and interaction, scenario selection, explanatory copy, future-view information architecture, accessibility and visual hierarchy.

**Acceptance:**

- The course view clearly distinguishes live episode status, step budget, ray hits/no-hits, and the fixed scripted route.
- The interface says that the scripted agent follows waypoints and that its visible rays do not control its movement.
- Visitors can select and restart the three existing demos with visible mouse controls or keyboard shortcuts.
- The layout adapts to a resizable laptop window; navigation and scenario controls can be reached with the keyboard and show a visible focus state.
- Training, Compare, and Run Records destinations are navigable previews with empty states; they show no fabricated metrics and do not claim that future workflows are functional.
- Text, state labels, and adequate contrast communicate meaning without color alone.
- This slice changes presentation and interaction only; it does not add training, comparison, persistence, or new simulation behavior.

## Slice 2 — Pause, step, and inspect an episode

**Status:** Implemented in Python/Pygame.

**Outcome:** A visitor can control an episode and understand what the agent sensed and did at a chosen step.

**Domains crossed:** simulation snapshots, observation/action inspection, Pygame controls, trajectory display, score/outcome presentation.

**Acceptance:**

- The visitor can pause/resume with Space or the visible control, and advance exactly one fixed simulation step with N or the Step control.
- The visitor can restart with R and change playback speed from 0.125x through 64x using controls or [ and ].
- The current sensor values, position, traveled path, next waypoint action and target, step count, outcome, and progress score are visible.
- The 0–1000 score reports course progress for the moving demos and stays at zero for the stationary timeout demo; it is not the training fitness used in later slices.
- Playback speed changes wall-clock time only. For the same scenario and number of simulation steps, position, path, outcome, and score are identical.
- Controls and status remain understandable without relying on color alone and are reachable with keyboard focus.

## Slice 3 — Train one seeded evolution run

**Status:** Implemented in Python/Pygame.

**Outcome:** A visitor can configure and start a bounded evolution run, watch generations progress, stop without losing completed work, and replay the best evaluated ray-based policy.

**Domains crossed:** reactive policy, seeded evolution, deterministic evaluation, run configuration, worker-thread orchestration, generation dashboard, best-policy replay.

**Acceptance:**

- Population and generation counts accept any positive whole number without application maximums. Defaults remain population 16 and 8 generations. Each new run gets a fresh random seed unless a saved or custom seed is selected; the default episode limit is 900 simulation steps and is editable in Run settings > Evolution.
- The evolved policy uses local ray readings, distinguishing visible goal platform from obstacles, to choose steering and speed. Policies receive no target vector, map coordinates, or fuel input. Intermediate route points remain for scripted demos and legacy replay.
- The dashboard updates completed episodes and shows completed generations, best and median fitness trends, and per-generation goal/collision/out-of-fuel/timeout counts and distribution.
- The dashboard can browse completed generations one by one, animate candidates sequentially at adjustable speed, and show the full population in a scrollable grid beside the enlarged map. Selecting a specimen highlights its path and evolved ray detectors while dimming other paths.
- An All specimens mode animates the generation on one simulation clock. Selecting a grid card focuses that specimen at the current playback time and displays its fuel; All specimens restores the group view.
- Generation charts show average fuel spent, accepted recharge, and remaining fuel for every completed generation. The generation summary also reports total fuel spent and regained across its population.
- The grid reports each specimen's alive/dead outcome; collisions and fuel depletion kill a specimen. After generation playback, it marks retained parents and culled candidates using the configured cull percentage (default 95%; at least one parent).
- Each specimen starts with 100 fuel, spends 0.025 fuel per pixel moved, and recharges inside 90 px of an obstacle surface without contact. Border-wall charging uses the same rate and range, is enabled by default, and can be turned off in Run settings > Fuel. Charging rises linearly to 30 fuel per second at zero clearance. The map shows the selected specimen's fuel during playback.
- Run settings configure starting amount, capacity, movement cost per pixel, recharge multiplier, charging range, and the border-wall charging toggle before a run. Defaults preserve the values above. Reducing capacity also caps starting fuel. Replays preserve the run's configuration; selection shows a fixed fuel amount/capacity gauge and recharge rate above the map.
- The deterministic evaluator uses `ray-only-route-progress-v4`: specimens steer and set speed from ray readings only. Map waypoints define the ordered route and fitness but are not movement inputs. Successes outrank unfinished episodes, faster successes rank higher, and collisions and fuel depletion use explicit penalties.
- A visitor can replay the best completed policy in the course view with its rays, path, actions, and state visible.
- Stopping retains every completed episode and the last complete generation; an interrupted episode is not counted as complete.
- Run settings > Evolution includes an uncapped positive Step limit. The chosen limit is stored with each specimen and preserved for replay; reaching it produces timeout even if fuel remains.
- Start run opens all-specimen playback automatically. Each generation plays to its final simulation step at the selected speed, then advances in order; background evaluation cannot skip the viewed generation.
- Run settings include Purge % (0-100; default 95) and Protect top X contenders (default 0). A separate seeded stream samples evictions without replacement with worst-to-best rank weights N..1 and equal weights for fitness ties. Protected contenders are excluded; every other candidate remains eligible. The actual survivor draw is shown and reused for breeding, with at least one parent.
- Run settings include Mutation % (0-100; default 0). The value is the per-trait chance of mutating a child gene, detector angle, or detector count; at 0%, breeding uses selection and crossover without mutation. Named presets preserve this setting.
- Fitness and fuel charts scale the y-axis to observed values with headroom, readable ticks, and a zero baseline; empty and all-zero data use a safe fallback.
- Run settings > Presets saves and loads named configurations containing population, generation count, seed behavior/value, culling, mutation rate, step limit, fuel, and detector settings. A versioned local JSON library replaces matching names case-insensitively and validates data before applying it.
- The same seed and settings reproduce the same generation summaries and selected best policy. Evaluation runs off the UI thread, and playback speed does not affect training results.

### Slice 3 extension - Named seed library

- The save icon beside the seed opens a naming dialog; the adjacent dropdown reloads the library and selects a saved seed or Random each run.
- The library is a UTF-8 CSV with no header: one name and numeric seed per line. Quoted names support commas and quotes; embedded newlines are rejected.
- Reusing a name replaces its entry case-insensitively. CSV errors are shown without discarding the existing library.
- A new seed is generated for each new random-mode run. Explicitly selected seeds remain selected for reproducibility.

### Slice 3 extension - Evolving detectors and families

- Run settings has Evolution, Fuel, and Detectors sections. Detectors configure length, initial/evolution count bounds, and fuel cost per detector per second.
- Founders have random counts and directions; descendants can add/remove detectors and mutate their angles and corresponding policy weights.
- More active detectors consume more fuel, including when stationary. Evaluation and replay preserve sensing configuration and morphology.
- Grid cards show family codenames and detector counts; related descendants share a family and record immediate parent codes. Selected specimens show every actual detector direction and the run's configured range.
- Each specimen card has an ellipsis button opening a zoomed inspector with its rays, independent playback, scrollable readings, family/parent identity, recorded outcome and fitness, fuel totals, run configuration, and complete detector angles/policy weights. Closing returns to the same population viewing time.
- Generation charts include detector fuel use and mean detector count.

## Slice 4 - Edit and exchange maps

**Status:** Implemented in Python/Pygame.

**Outcome:** A visitor can change the course, save it as JSON anywhere on the device, load it later, and train specimens on the same geometry.

**Domains crossed:** shape geometry, ray sensing, swept collision, proximity charging, map editing, native file dialogs, JSON validation, training and replay configuration.

**Acceptance:**

- The Maps tab offers rectangles, circles, triangles, and diamonds with drag-to-draw, selection, dragging, and deletion.
- Start, goal, and intermediate route points can be placed and moved; a blank map and the built-in course are available.
- Save JSON and Load JSON use device file pickers. Cancellation preserves the draft; malformed, unsupported, or invalid maps explain the error without replacing it.
- JSON has an explicit schema version and stores canvas, course bounds, obstacles, start, and ordered waypoints.
- Shapes use their actual geometry for rendering, ray hits, swept collision, and charging clearance.
- Applying a map updates the course and the next training run. Evaluated specimens retain their original map so replay and old population views remain faithful.
- Unsaved draft replacement asks before discarding edits. A map cannot be applied while training is active.
- No automatic reachability guarantee is made for custom maps.

## Slice 5 — Compare equal-budget batches

**Status:** Implemented in Python/Pygame.

**Outcome:** A visitor can compare evolution with random movement across declared, equal-budget batches and understand the results.

**Domains crossed:** batch orchestration, independent random streams, shared evaluator, baseline policy, aggregate metrics, dashboard visualization.

**Acceptance:**

- The visitor configures population, generations, seed behavior/value, step limit, evolution, fuel, and detectors in Training before starting Compare. Training and Compare do not run concurrently.
- Compare captures the applied map and current Training settings in an immutable snapshot. It evaluates population × generations episodes per group, using the same step, action, fuel, detector, collision, and evaluator rules for evolved and random movement.
- Each comparison reports its episode count and step/action budgets. The dashboard shows completed count, success count/rate, best and median fitness, steps to goal, and collision/timeout counts or rates side by side.
- The evolved run seed and an independent random-baseline action seed are visible. Random mode draws a fresh baseline action seed for a comparison; selecting a seed repeats that baseline sequence.
- Results preserve per-episode outcomes for selection and replay, including failures and successful examples.
- Stopping preserves completed results; an unfinished episode is not presented as completed.
- A single episode is labeled as a sample; aggregate results are not described as proof of general navigation ability.

## Slice 6 — Replay and exchange a run record

**Status:** Implemented for run snapshots, records, replay verification, family naming/colors, and optional GPU acceleration. Family tree exploration and release packaging remain outstanding.

**Outcome:** A visitor can save a run, reopen it later, and verify that its recorded results match replay.

**Domains crossed:** versioned run schema, serialization/validation, policy and seed retention, evaluator, replay controls, error presentation.

**Acceptance:**

- A run can be exported to and imported from versioned JSON.
- The Runs tab captures training and comparison snapshots. Native file pickers import and export versioned JSON containing map/configuration, algorithm and fitness versions, seeds, policies, outcomes, lineage, family colors, selected backend, and GPU action traces for replay.
- Imported records receive structural validation before replay. Malformed or incompatible records produce a clear explanation and are never silently substituted.
- Visitors can replay an individual episode and explicitly start background Verify replay against the recorded outcome, steps, and fitness.
- Import/export does not discard completed results or silently replace a policy or configuration.
- Readable family names use a stable founder-family prefix with generation/member/branch identifiers. Family colors are consistent across map, grid, inspector, and records; no family tree view is included.
- Optional GPU acceleration is selectable in Run settings > Evolution > CPU/GPU. PyOpenCL and NumPy are optional (`python -m pip install -e '.[gpu]'`); CPU fallback remains available and the actual backend is visible. GPU evaluation keeps state, map, and genomes resident and runs sensing, policy inference, movement, swept collision, recharge/fuel, and terminal outcomes in bounded multi-step chunks. CPU work assembles records and playback traces. No unmeasured speedup or bit-identical CPU/GPU result is promised. Policy inputs remain rays alone.
- Fitness version `ray-only-exploration-v5` removes incomplete next-waypoint-distance shaping. For incomplete episodes, coverage is unique 30 px grid cells whose path points are at least one agent radius from obstacles, excluding the spawn cell and capped at 12% of arena cells; coverage contributes up to 800 points. Final straight-line displacement from spawn contributes up to 100 points, normalized by 35% of the arena diagonal. Collision multiplies that subtotal by 0.85, out-of-fuel by 0.90, and timeout has no multiplier penalty; totals cap at 999. There is no bonus for time alive, unused fuel, or recharging. Success remains 2,000 to 3,000 based on speed and always outranks failure. Replays retain v4 `ray-only-route-progress-v4` where applicable. Grid coverage is a coarse arena-relative proxy, and final displacement cannot distinguish routes with different path shapes or effort.

## Slice 7 — Package and release the desktop demonstration

**Outcome:** A new user can obtain Glowbug, launch it locally, complete the default demonstration, and understand its limits.

**Domains crossed:** desktop packaging, setup/run instructions, default configuration, performance measurement, first-use experience, release notes.

**Acceptance:**

- The application and instructions are publicly available for the supported desktop environment.
- A first-time user can identify the course, rays, score, batch outcomes, baseline, and failure states without help.
- The default demonstration completes within one minute on the selected typical laptop target while the interface remains responsive.
- The release documents supported runtime/platform, default batch budget, known limitations, and how to export/import run records.
- The experience makes no claims beyond the fixed course and tested configuration.

## Remaining future work - Explore family lineages

**Status:** The stable family naming and colors are implemented; family tree exploration remains outstanding.

**Outcome:** Visitors can recognize related specimens by name and color and explore their ancestry in a family tree view or tab.

**Domains crossed:** lineage IDs and parent relationships, naming, family color assignment, population grid/map presentation, tree navigation, run persistence.

**Acceptance:**

- Naming reveals family membership and descendant branches across generations.
- Stable IDs and explicit parent links support a family tree view or dedicated tab.
- Families receive distinct colors that remain consistent across generations and views.
- Specimen grid cells visibly carry their family color; population maps, inspectors, and family trees use the same assignment.
- Selection and life/death/culling states remain clear alongside family colors.
- Saved run records preserve lineage, names, and color assignments.

## Suggested delivery order

Deliver slices in order because each proves behavior needed by the next. Keep each slice small enough to demonstrate end to end; split a slice only when the split still produces a usable result across its relevant domains. Map editing now precedes batch comparison. Slices 5 and 6 are implemented; family tree exploration and Slice 7 release packaging remain.

## Population inspection extension

- A family composition bar identifies current-generation families with stable colors and counts.
- Review generation opens a separate fitness-sorted specimen grid using actual eviction/protection decisions, and each card opens the detailed inspector.
- Closing an inspector restores review position; pending generation summaries do not imply completed eviction decisions.

## Goal and family learning extension

- Render and ray-sense a passable goal platform; reward peak body-area overlap and finish when fully contained. Preserve historical recorded physics and fitness.
- Enable stronger mutation by default, balance parent draws across surviving families, fix identical-parent detector crossover, and split substantially changed detector layouts into named/color family branches.
- Add a purged-only review toggle and a 100% stacked family-share area chart to Fitness trends.
