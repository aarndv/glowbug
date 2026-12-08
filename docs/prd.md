# Glowbug Product Requirements Document

**Status:** Finalized v1 scope  
**Last updated:** 2026-12-08

## Product summary

Glowbug is a local desktop experiment that makes evolutionary learning visible. Small agents use ray sensors and proximity charging near obstacles or optionally at the course border walls to navigate a fixed course. Visitors can inspect specimens one at a time, follow fuel use and survival across generations, replay behavior, and compare evolved behavior with random movement under equal episode rules.

Glowbug is an educational demonstration of one bounded experiment. It must show failures as clearly as successes and must not imply that one course or run proves general navigation ability.

## Audience and problem

The primary audience is curious visitors who want to understand what an agent senses, how it moves, and how repeated trials perform. The maker is a secondary audience who needs to inspect the experiment, reproduce runs, and compare results fairly.

Evolution can be difficult to understand from code or a final score alone. Glowbug connects sensor rays and actions to outcomes, then summarizes those outcomes across generations and batches so visitors can see what improved, what failed, and how results compare with a random baseline.

## Goals

- Make the course, start, goal, sensors, agent actions, score, and outcome understandable without technical setup.
- Make fuel strategy visible: movement spends fuel; approaching an obstacle or enabled border wall safely recharges it, with faster charging at closer clearance.
- Let visitors configure and run bounded training batches locally.
- Show progress and meaningful aggregate metrics across generations and episodes.
- Allow visitors to pause, step, and inspect agents, then replay completed behavior.
- Compare evolution with random movement using the same course, evaluator, episode count, and step limits.
- Make runs reproducible and portable through versioned JSON records.
- Complete the default demonstration within one minute on the selected typical laptop target, while keeping the interface responsive.

## V1 scope

### Course and simulation

- One built-in 2D obstacle course with a documented, reachable route, plus editable maps with a visible start, goal, and optional ordered waypoints.
- A Maps workspace supports rectangles, circles, triangles, and diamonds; visitors can place, move, or delete obstacles and route points.
- Maps save/load as versioned JSON through native file pickers at locations selected on the device. Invalid JSON or geometry leaves the current map intact and explains the problem. Custom-map reachability is the visitor's responsibility.
- Bounded ray-distance observations to the nearest obstacle or boundary, with an explicit no-hit value.
- Bounded movement actions and collision handling that prevents an agent from passing through obstacles between simulation steps.
- Fixed simulation steps and finite episode limits. Every episode ends in an explicit success, collision, or timeout outcome.
- A stable course version and run configuration so results can be interpreted and reproduced.

### Training and controls

- Population and generation counts are positive whole numbers with no application maximum. Every episode uses a positive, visitor-configurable step limit (default 900); no application maximum is imposed. Each run records its seed. Separate seeded random streams are used for population creation, variation, and baseline actions.
- Visitors can start and stop a batch, pause and resume its visualization, step through an episode, and inspect an agent’s observations, action, and state.
- Stopping a batch preserves all completed episodes and the last complete generation.
- Training results do not depend on animation speed or display refresh rate.
- Visitors can name, save, and load run-setting presets containing population, generation count, seed behavior/value, culling, step limit, fuel, and detector configuration. The versioned local JSON preset library validates settings before applying them and replaces existing names case-insensitively.
- Start run opens the population map and plays complete generations in order at the selected viewing speed. Faster background evaluation does not skip visible generations.
- Visitors can set Purge % (0-100; default 95) and Protect top X contenders (default 0). A separate seeded stream samples evictions without replacement using worst-to-best rank weights N through 1; equal-fitness ties share the mean rank weight. Every unprotected specimen can be evicted. The draw removes floor(N x percentage / 100), capped to preserve protected contenders and at least one parent. Protection is clamped to population size. Summaries and breeding reuse the same draw. Purging is separate from collision and fuel death.

### Seed library and playback speed

- New runs use fresh random seeds by default. A selected saved or custom seed is reused until the visitor switches back to random mode.
- A save icon beside the seed opens a naming dialog. The adjacent dropdown reads a local UTF-8 CSV library containing one name,seed record per line without a header. Names use standard CSV quoting and cannot contain newlines; saving an existing name replaces that entry.
- Course, population, and specimen-inspector playback offer 0.125x, 0.25x, 0.5x, 1x, 2x, 4x, 8x, 16x, 32x, and 64x.

### Evolvable detectors and specimen identity

- Each founder starts with a seeded random number of detectors and random angles around its body. Default count bounds are 4-16; visitors can configure both bounds between 1 and 32.
- Detector count and body-relative angles are inherited and can mutate, together with steering and speed weights. Added or removed detectors carry matching policy weights.
- Visitors configure ray length before a run (default 155 px, maximum 1,000 px). Length is shared by detectors in that run.
- Every detector consumes fuel continuously while its specimen is active: detector count multiplied by the configurable fuel-per-detector-per-second factor (default 0.01). Movement fuel cost remains additional. Generation fuel charts report detector cost separately.
- Founders receive seeded random family names and unique generation/specimen codes. Descendants retain a family only while their detector layout remains similar to its reference; substantial changes create a related branch. Immediate parent codes preserve ancestry. Displayed names do not change simulation random streams.
- Family naming uses a stable, readable founder-family prefix with generation, member, and branch identifiers. A helper assigns family colors consistently across maps, grids, inspectors, and saved run records. This scope does not include a family tree view.
- Run settings > Evolution offers CPU/GPU selection for optional acceleration. Install GPU dependencies with `python -m pip install -e '.[gpu]'` (PyOpenCL and NumPy). CPU fallback remains available and the actual backend is visible. GPU work includes sensing, inference, movement, swept collision, fuel/recharge, and terminal outcomes with resident device state and bounded multi-step dispatches. Genomes and map buffers upload once per evaluation tile. The CPU assembles completed records and playback traces; it does not simulate each evaluation step. No speedup claim is made without measurement, and CPU/GPU results are not promised bit-identical. The policy receives ray readings alone.

### Dashboard and comparison

The dashboard summarizes the active or completed batch and makes failed outcomes visible. It includes:

- Episodes and generations completed, plus the configured limits.
- Success count and rate.
- Best and median fitness by generation and across the batch.
- Fitness and fuel chart y-axes adapt to observed values, maintaining a zero baseline and readable tick labels so small current values are not flattened by fixed axis minimums.
- Steps to goal for successful episodes.
- Collision and timeout counts/rates.
- Evolved and random-baseline results side by side, including their episode counts and step budgets.

Before starting Compare, visitors configure population, generations, seed behavior/value, step limit, evolution, fuel, and detectors in Training. Compare snapshots those settings and the applied map immutably, then evaluates population × generations episodes in each group. Both groups use the same step, action, fuel, detector, collision, and evaluator rules. Training and Compare cannot run concurrently. The comparison makes the episode and step/action budgets explicit and identifies the evolved seed and independent random-baseline action seed. Random mode draws a fresh baseline seed for each comparison; selecting a seed repeats the baseline sequence.

Visitors can select and replay individual comparison episodes. Stopping preserves completed results; incomplete episodes are not counted as completed. A single episode is labeled as an example, not evidence of superiority. Results describe this course and configuration and do not imply general navigation ability.

### Replay and run records

- Visitors can replay any completed episode and the best completed policy, with path and sensor rays visible.
- An ellipsis action on each population card opens a zoomed specimen inspector with ray sensing, independent playback, current fuel/state, final outcome and fitness, parent lineage, recorded run settings, and detector/policy parameters. The population viewing clock pauses while the inspector is open and resumes from the same point when closed.
- Replay reports terminal outcome, steps, and fitness and matches the corresponding headless evaluation.
- The Runs tab captures training and comparison snapshots. Native file pickers import and export versioned JSON records containing the map, configuration, algorithm and fitness versions, seeds and policies, episode outcomes, summaries, lineage, family-color assignments, selected backend, and GPU action traces for replay.
- A visitor can replay an individual recorded episode and explicitly launch background Verify replay.
- Structural validation rejects malformed or incompatible records with a clear error; Glowbug does not silently substitute a different policy, configuration, or result.
- The same seeds, course, configuration, algorithm version, supported build, and backend reproduce the recorded metrics and outcomes; CPU and GPU results are not promised bit-identical.

### Presentation and distribution

- The visual style is a clear explanatory diagram with a playful touch. Essential states and outcomes are labeled in text and are not distinguished by color alone.
- V1 is a Python/Pygame desktop application. It is distributed publicly with a downloadable app or clear run instructions. It is not a browser app.

## Out of scope for v1

- Freehand shapes, arbitrary map dimensions, rotation tools, and automatic route finding.
- Multiple built-in courses, accounts, cloud training, online sharing, and leaderboards.
- A general-purpose machine-learning framework or claims of general navigation capability.
- Automatic cloud persistence or server-side training.

## Fitness and evaluation rules

The evaluator runs without graphics or animation timing and returns a trajectory, terminal outcome, fuel trace, step count, course-progress score, and fitness. Historical v4 records use `ray-only-route-progress-v4`. Historical v5 training used `ray-only-exploration-v5`, which removes incomplete next-waypoint-distance shaping. For incomplete episodes, it sums up to 800 points for unique spatial coverage and 100 points for final displacement, then applies outcome multipliers. Coverage uses unique 30 px grid cells for path points at least one agent radius from obstacles, excludes the spawn cell, and caps meaningful coverage at 12% of arena cells. The displacement fraction is final straight-line distance from spawn normalized by 35% of the arena diagonal, capped at 1. Collision multiplies the subtotal by 0.85; out-of-fuel multiplies by 0.90; timeout has no penalty multiplier. Incomplete fitness is capped at 999. No reward is added for time alive, unused fuel, or recharging. Success scores from 2,000 to 3,000 based on completion speed, so every success outranks every failure and faster successful goal completion ranks higher. Repeat loops, parking, fuel hoarding, and recharge farming must not improve reward.

V5 coverage is a coarse, arena-relative proxy: a 30 px grid cannot distinguish all nearby trajectories, and the 12% cap stops rewarding additional coverage after its threshold. Final displacement ignores route shape and effort, so two paths ending at the same point receive the same displacement component. Run records preserve the fitness version; v4 scoring remains supported for historical replay.

The policy still receives only its ray readings. Waypoints define the route and success condition but do not provide steering direction or other policy inputs. The retained v4 scoring rules are:

- Progress is the fraction of the ordered fixed-course waypoint route completed, from 0 to 1. The displayed progress score is the rounded fraction multiplied by 1,000.
- A successful episode scores `2,000 + 1,000 × (step limit − steps) / step limit`, so every success outranks every incomplete episode and faster successes rank higher.
- Fuel starts at 100 and is capped at 100. Movement spends 0.025 fuel per pixel. Within 90 px of an obstacle's surface, after accounting for specimen radius, an agent recharges at `30 × (1 − clearance / 90)` fuel per second. Border-wall charging uses the same rate and range, is enabled by default, and can be turned off in Run settings > Fuel. Contact never recharges; collision ends the episode.
- For v4, waypoints define the ordered route, success condition, and progress score. Charging over a fixed step uses the average of the start and end proximity rates.
- Before starting a run, visitors can configure starting fuel, fuel capacity, movement cost per pixel, recharge multiplier, charging range, and whether border walls recharge. Starting fuel must be between zero and capacity; capacity and charging range must be positive; cost and multiplier can be zero. These values are stored with evaluated specimens and reused on replay. The values in the preceding rules are defaults; recharge rate scales by the configured multiplier.
- Collision fitness is `max(0, 1,000 × progress − 100)`; running out of fuel is `max(0, 1,000 × progress − 150)`; timeout fitness is `1,000 × progress`.
- Equal-fitness candidates keep their original order in generation summaries. The actual seeded weighted-purge survivors supply the parent pool; tournament selection, crossover, and mutation use the seeded variation stream. Surviving genomes are copied unchanged before the rest of the next generation is bred.
- Mutation percentage is configurable from 0 to 100, defaults to 20 for new runs, and sets the independent mutation chance for each child gene, detector angle, or detector count. At 0%, child creation still uses selection and crossover but performs no mutations.

Training evaluation does not use graphics timing. Population creation and genetic variation use separate seeded random streams. Fitness-version changes must be recorded before results are compared across versions.

The progress measure, fitness formula, penalties, and tie-break rules are versioned and frozen before tuning or comparing training runs. Straight-line distance alone is insufficient if it can reward movement into a wall. Training, replay, and baseline use the same evaluator and episode rules.

## Acceptance criteria

| Area | V1 acceptance criteria |
| --- | --- |
| First-use comprehension | A first-time visitor can identify the course, start, goal, rays, generation, score, batch outcome, baseline, and failure state without help. |
| Reachability and geometry | A known route reaches the goal. Ray sensing handles nearest hit, miss, tangent, and boundaries. Movement cannot tunnel through obstacles. |
| Honest results | Dashboard counts completed, successful, collision, out-of-fuel, and timeout episodes. Failed runs remain visible. Single samples are not presented as proof of superiority. |
| Fair comparison | Evolution and baseline use equal episode counts and identical episode rules and limits; the dashboard states the comparison budget and seeds. |
| Replay fidelity | Replaying a recorded episode matches its terminal outcome, step count, and fitness. |
| Reproducibility | Same seeds and versioned settings on the supported build reproduce batch summaries, selected policy, and outcomes. Incompatible run records are rejected clearly. |
| Responsiveness | The default configured demonstration completes within one minute on the selected typical laptop target, and visualization remains responsive during training. |
| Usability | Visitors can configure, start, stop, pause, step, inspect, replay, and export/import runs without losing completed results. |

The one-minute target is measured on the selected target laptop. If early measurements miss it, reduce default batch size or improve performance while keeping the comparison budget explicit; do not silently lower evaluation quality.

## Success measures

V1 is successful when:

- An unfamiliar visitor can explain what the rays indicate and what the dashboard outcomes mean after using the application.
- A configured batch completes within the target time and preserves accurate metrics while the interface remains responsive.
- Repeat runs with the same supported build and settings match, and replay agrees with evaluation.
- The random baseline is labeled and compared under equal budgets, including failures and sample counts.
- The public download or instructions let a new user launch the desktop demonstration locally.

An increasing best-fitness curve alone is not evidence of learning or general navigation ability.

## Delivery milestones

1. **Simulation:** implement and verify the fixed course, geometry, sensors, movement, fixed-step episodes, and terminal outcomes.
2. **Scoring and repeatability:** define the versioned fitness formula and prove that seeded episodes repeat on the supported runtime.
3. **Batch training and baseline:** add evolution, bounded batch settings, random baseline episodes, and aggregate summaries.
4. **Interactive desktop experience:** add dashboard, controls, inspection, and replay; confirm replay matches evaluation and conduct a first-use walkthrough.
5. **Public release:** add JSON export/import, download or run instructions, and measured target-device limits.

## Remaining future work - Family tree exploration

**Status:** Stable family naming and colors are implemented; the tree view remains out of scope for this slice.

- Improve specimen naming so family membership and descendant branches are apparent across generations.
- Preserve stable family/specimen IDs and explicit parent relationships independently of display names, enabling a family tree view or dedicated tab.
- Give families distinct, persistent colors. Use the same family color in population maps, specimen inspectors, family trees, and the specimen grid cells.
- Grid cells include a visible family color treatment alongside readable names and state labels. Family colors remain separate from selection, collision, fuel-death, and culling indicators.
- Retain lineage, naming, and color assignments in saved run records so a reopened run displays the same families and tree.

## Delivery status

Slice 6 run records, family naming/colors, optional GPU acceleration, and v5 exploration-fitness behavior are implemented. Family tree exploration and Slice 7 release packaging remain outstanding. GPU and CPU execution retain the same declared evaluator rules, while bit-identical results are not guaranteed.

## Known risks

- **Misleading fitness:** a weak progress measure can reward wall-hugging or shortcuts. Use course-aware progress and test representative success, failure, tie, and shortcut cases.
- **Overclaiming from small samples:** show sample counts, equal budgets, and failures; avoid claims beyond this course and configuration.
- **Training blocks interaction:** keep evaluation independent of rendering and move long-running work off the UI thread if measurements show the interface becoming unresponsive.
- **Run incompatibility:** version course, algorithm, and configuration and validate imported records before replay.

## Generation review and family composition

The viewed generation has a family composition color bar. A dedicated review view sorts every specimen by descending fitness and labels actual Protected, Retained, and Evicted decisions from the generation summary. Individual cards open the existing detailed inspector and preserve review scroll when closed. A pending generation is not assigned invented eviction outcomes.

## Goal platform and diversity update

New episodes use a passable circular goal platform (radius 36 px). Rays report the nearest visible surface, including the platform with a distinct signed goal signal; obstacles occlude it. This supplies local vision rather than a target vector. Autonomous specimens move freely without waypoint snapping and win when their whole radius-12 body is inside the pad. Scripted demonstrations and historical records keep their recorded behavior.

Fitness `ray-goal-overlap-v6` awards 1,500 times the maximum exact body-area overlap fraction reached, plus one quarter of the v5 exploration component for unfinished episodes. The overlap is the exact intersection area of two circles divided by body area. Time on the pad does not add rewards. Success retains the 2,000-3,000 speed-based score. V4 and V5 remain supported for recorded replay; schema/config version 3 saves platform settings and peak overlap.

New runs default to 20% mutation per trait. Weight changes use standard deviation 0.9 with occasional full resampling, angular changes use 0.6 radians, and detector counts can change by up to three within configured bounds. Zero mutation remains an explicit opt-out. Crossover does not drop/duplicate detectors when cloning identical parents. Each parent draw chooses a surviving family uniformly and then favors fitness within that family; no extra family protection overrides the weighted purge.

Family membership requires the same detector count and a layout close to a persistent family reference (up to 15 degrees per matched ray and 8 degrees RMS). Substantial morphology changes create a related named/color branch. Parent links remain independent of these morphology labels.

Generation review offers All/Purged-only filtering with original fitness ranks preserved. Fitness trends includes a normalized 100% stacked area chart of family population shares over completed generations, using the same family colors and exact hover shares; fuel trends remain selectable.
