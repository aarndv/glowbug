# Glowbug Evolution Lab — Overhaul Plan & Vertical Slices

This document records the audit findings, locked design decisions (from `/grill-me`), language/performance assessment, and vertical implementation slices to transform Glowbug from a fragile prototype into a deep, stable, scientifically grounded evolutionary sandbox.

---

## 1. Root-Cause Audit Summary

A full audit of the simulation, neuroevolution, fitness, GPU, and UI codebases identified concrete causes for why specimens fail to stabilize, die off immediately, get stuck in local minima, or feel mechanically shallow:

### A. Instability & Immediate Die-Offs
1. **1-Survivor Default & Zero Elitism** (`src/glowbug/app.py`, `src/glowbug/training.py`): Startup defaults (`population=16`, `purge=95%`, `protect_top=0`) leave a single survivor with a ~20–30% chance of evicting the #1 best specimen every generation.
2. **Catastrophic Over-Mutation** (`src/glowbug/training.py`): A 16-ray MLP has 178 genes. At 15% per-gene mutation with a 5% uniform `[-4, 4]` reset chance, ~70% of children suffer a destructive random weight reset (under adaptive mutation up to 65%, ~5 resets per child).
3. **Destructive Neural & Ray Crossover** (`src/glowbug/training.py`): Hidden/recurrent weights are crossed element-by-element without structural alignment (competing conventions), and ray lists are deduplicated by exact float equality then sampled randomly without angular alignment.
4. **Broken Tournament & Non-Functional Speciation** (`src/glowbug/training.py`, `src/glowbug/families.py`): Size-2 tournament sampling on a 2-member pool always picks the #1 member (75% asexual self-cross). Families have no survival protection or fitness sharing.
5. **Determinism & Wiring Bugs**:
   - `Episode.action` (`src/glowbug/simulation.py`) is a `@property` that invokes `policy.act(...)`, mutating `recurrent` hidden state on every UI read.
   - `Compare` (`src/glowbug/app.py`, `src/glowbug/comparison.py`) omits `brain_type`, `geodesic_shaping`, and `adaptive_mutation`.
   - God-mode trait editing (`src/glowbug/specimen_inspector.py`) assumes `linear` genomes and corrupts `mlp`/`recurrent` specimens.
   - GPU OpenCL kernel (`src/glowbug/gpu_kernel.py`) runs raycasting and inference in FP32 while CPU runs FP64, causing chaotic trajectory drift between GPU training and CPU `ReactivePolicy` re-evaluation.

### B. Local Minima & Brittle Overfitting
1. **Kamikaze Fitness Trap (`ray-goal-priority-v7`)** (`src/glowbug/fitness.py`): `peak_goal_progress` (400 pts) and `peak_goal_overlap` (500 pts) are unpenalized by collision, while exploration is scaled by `0.1×` — so crashing at maximum forward progress outscores careful survival.
2. **Fitness Cliff & Roulette Monopolization**: Jumping from `500` to `5000–7000` on first goal entry gives a single fragile solver ~17× mating weight, collapsing population diversity immediately.
3. **Deceptive Geodesic Field** (`src/glowbug/maps.py`): Walkability checks use `9 px` clearance while physics collides at `12 px`, creating dead-end fitness traps in narrow gaps, with no bilinear interpolation on the `20 px` grid.
4. **Open-Loop Memorization**: Fixed `start` and `heading = 0°` let brains memorize blind trajectories instead of relying on live sensor input.

### C. Shallow Variable Coupling & Low Observability
1. **Non-Binding Fuel & No Foraging** (`src/glowbug/simulation.py`): Default max recharge (`30/s`) is 5.5× max drain (`5.41/s`) near *every* wall and obstacle, making fuel effectively infinite. Detector cost (`0.01/ray/s`) is ~3% of movement cost. Min speed (`60 px/s`) prevents slowing down to graze or turn tightly.
2. **Conflated Sensors & Blind Linear Brains**: A single signed ray channel mixes obstacles (`+`) and goal (`-`), making `0.0` ambiguous. `linear` brains receive no fuel input at all; no brain senses live charge rate.
3. **Invisible Mechanics**: `FitnessBreakdown` is computed but never displayed; MLP/Recurrent weights are dumped as 178 raw floats; no map overlays exist for charge zones, death hotspots, or the geodesic gradient; and Run Settings show no live derived physics/selection math.

---

## 2. Language & Performance Architecture Assessment

**Recommendation: Keep Python 3.10+ + Pygame + PyOpenCL (and NumPy) rather than rewriting the application in another language.**

| Layer | Current Stack | Assessment |
| --- | --- | --- |
| **Desktop UI, Map Editor, Inspector, Persistence** | Python + Pygame (`pygame 2.6.1`) | ~30 working modules; UI frame rate is not the bottleneck. Rewriting in Rust/C++ would discard mature tooling and delay core learning/UX fixes. |
| **Large-Swarm Simulation (256–4096+ pop)** | PyOpenCL (`pyopencl 2026.1.5`) compiling C99 kernels | Already executes simulation, raycasting, neural inference, and collision in compiled C99 on the GPU. Upgrading `gpu_kernel.py` to full parity (including FP64 consistency, food nodes, split rays, and spawn jitter) gives native-speed mass learning. |
| **CPU Simulation & Batch Fallback** | Pure Python + NumPy (`numpy 2.5.5`) | Fast enough for interactive replay and small/medium runs (16–128 pop). If CPU-only multi-trial jitter benchmarks show bottlenecks on larger populations, we can isolate just the CPU batch step into a NumPy-vectorized or optional C/Cython/Rust hot-loop module *without* rewriting the app. |

---

## 3. Locked Design Decisions

1. **Neuroevolution Engine**: Full principled overhaul (aligned/safe crossover, calibrated Gaussian mutation without catastrophic full resets, true family/species survival quotas + elitism defaults, deterministic elite caching, and all core bug fixes).
2. **Fuel, Food & Sensors**: Coupled energy economy with speed-vs-efficiency drag, slow grazing (~15 px/s), fuel + charge-rate proprioception for *all* brains, split ray channels (obstacle vs. goal/food), and collectible Food/Energy pickups in maps and the Map Editor alongside obstacle skimming.
3. **Fitness & Generalization**: Smooth survival-aware `v8` fitness (eliminating the kamikaze trap and fitness cliff, fixing 12px geodesic clearance + bilinear interpolation, rewarding fuel efficiency on wins) + optional **Spawn Jitter / Multi-Trial** toggle.
4. **Evolution Lab UX**: Live Brain & Fitness Breakdown inspector, Population Map diagnostic overlays & trail filters, Derived Physics readouts + quick Preset picker, expanded `GraphExplorer` tabs, Manual Drive (WASD/Arrows) in Course tab, and Run-vs-Run A/B curve overlay in Runs tab.
5. **GPU Parity, Compatibility & README**: Full OpenCL GPU kernel parity, backward-compatible loading for existing maps/generations/`v7` run records, and a rewritten `README.md` with real rendered screenshots saved in `docs/images/`.

---

## 4. Vertical Implementation Slices

Each slice delivers a coherent, testable increment across the domains it touches.

---

### Slice 7 — Core Engine Bug Fixes & Sane Defaults

**Goal:** Eliminate silent state corruption, config mismatches, and the 1-survivor startup collapse before layering new mechanics.

**Domains touched:** `simulation.py`, `maps.py`, `training.py`, `comparison.py`, `specimen_inspector.py`, `app.py`, `presets.py`.

**Changes:**
- **Fix `Episode.action` RNN side-effect** (`simulation.py`): Cache the last computed action on `Episode` so reading `episode.action` from the UI/inspector never advances `recurrent` hidden state.
- **Fix geodesic clearance trap & smoothness** (`maps.py`): Use true `AGENT_RADIUS` (`12.0 px`) walkability checks (with a finer grid or bilinear interpolation) so impassable `9–12 px` gaps never create false geodesic attractors.
- **Fix `Compare` config parity** (`app.py`, `comparison.py`): Pass and honor `brain_type`, `geodesic_shaping`, `adaptive_mutation`, and future `v8` settings in `ComparisonRun` so Evolved vs. Random actually evaluates the user's configured engine.
- **Fix God-mode trait editor** (`specimen_inspector.py`): Support editing `linear`, `mlp`, and `recurrent` genomes safely without silently downgrading `brain_type` to `"linear"`.
- **Fix startup defaults & surface Presets** (`app.py`, `training.py`, `presets.py`): Change default startup configuration away from `pop=16, purge=95%, protect_top=0` to a healthy, immediately watchable baseline (e.g., `pop=48, gen=25, purge=80%, protect_top=4, mutation=12%`) and add a quick **Preset dropdown** directly on the Training control deck.

**Acceptance:**
- Inspecting or pausing a `recurrent` specimen produces bit-identical trajectories to headless evaluation.
- `Compare` uses the exact active `brain_type` and evolution settings.
- A default-settings first run retains multiple elites and never suffers 1-survivor collapse.

---

### Slice 8 — Coupled Energy Economy, Food/Energy Nodes & Split Sensors

**Goal:** Make speed, sensing, foraging, and navigation form a genuine, coupled trade-off across all brain architectures.

**Domains touched:** `maps.py`, `editor.py`, `simulation.py`, `training.py`, `app.py`, `presets.py`.

**Changes:**
- **Collectible Food / Energy Nodes**:
  - Add `FoodNode(x, y, radius, energy, respawn_steps=0)` (or single-use / regenerating energy orbs) to `MapDefinition` with backward-compatible JSON serialization (`food_nodes` defaults to `()` for legacy maps).
  - Add a **Food / Energy** placement tool to the Map Editor (`editor.py`) and populate curated energy nodes across built-in maps (including a dedicated foraging/routing course).
  - Render glowing energy nodes on the map with collected/active visual states.
- **Rebalanced Coupled Fuel Physics** (`simulation.py`):
  - Lower minimum speed from `60 px/s` to `15 px/s` (`[15.0, 210.0]` px/s) so specimens can slow down to turn tightly, skim safely, or graze energy nodes.
  - Add **speed-vs-efficiency drag** (e.g., movement fuel cost scales superlinearly with speed, `cost * dist * (0.65 + 0.70 * (v / v_max)^2)`) + a small **basal metabolic cost** so hovering forever isn't free, while sprinting burns noticeably more fuel than cruising.
  - Rebalance default obstacle skimming (`MAX_CHARGE_PER_SECOND` lowered from `30.0` to a realistic `8.0–12.0` fuel/s, `charge_range` tuned) and detector drain (`fuel_per_ray_second` scaled so extra rays impose a visible energy trade-off).
- **Split Sensor Channels & Universal Proprioception** (`simulation.py`, `training.py`):
  - Split each ray into clean, non-canceling channels: **obstacle proximity** `[0, 1]` and **target/food proximity** `[0, 1]` (distinguishing goal vs. food or encoding target attraction without canceling walls).
  - Give **all** brain architectures (`linear`, `mlp`, `recurrent`) internal state inputs: normalized `fuel_fraction` `[0, 1]` and normalized `charge_rate` (plus `speed_fraction` for proprioception), so even `linear` policies can learn "seek energy when low, head for goal when full."

**Acceptance:**
- Specimens visibly trade off speed vs. fuel consumption and ray count vs. battery life.
- Food nodes can be placed/edited/saved/loaded in `Maps`, collected during episodes to restore fuel, and legacy maps without `food_nodes` load without error.

---

### Slice 9 — Principled Neuroevolution, Smooth `v8` Fitness & Spawn Jitter

**Goal:** Eliminate local minima, catastrophic mutation, and open-loop overfitting so populations reliably learn, stabilize, and improve across generations.

**Domains touched:** `fitness.py`, `training.py`, `families.py`, `presets.py`, `run_records.py`.

**Changes:**
- **Principled Neuroevolution** (`training.py`, `families.py`):
  - **Calibrated mutation:** Replace the 5% full `[-4, 4]` uniform reset with smooth Gaussian perturbation ($\sigma \approx 0.18–0.25$, scaled inversely with gene count or gently annealed) and rare soft-reset (<0.5%). Newly added rays initialize with near-zero weights (`~N(0, 0.05)`) so structural mutations don't destroy working policies.
  - **Angularly-aligned ray crossover & safe neural crossover:** Match parent rays by nearest angular proximity instead of exact float equality. Perform hidden-unit crossover only between closely related intra-family parents (or use mutation-first cloning for cross-topology pairs) to eliminate competing-conventions scrambling.
  - **True speciation / family survival quotas:** Reserve a minimum survival slot per active top family (preventing a single lucky outlier from wiping out all other strategies) and fix the size-2 tournament bug (`training.py:879–880`) so non-top survivors can actually breed.
  - **Deterministic elite reuse:** When evaluation is deterministic (jitter off), optionally reuse cached elite episode results instead of wasting compute re-running identical survivors.
- **Smooth Survival-Aware Fitness (`ray-forage-survival-v8`)** (`fitness.py`):
  - **Eliminate kamikaze trap:** Apply collision (`0.60×`) and fuel-out (`0.72×`) multipliers to the *entire* non-success progress score (including geodesic progress and goal approach), so surviving and approaching cleanly always outscores wall-ramming.
  - **Smooth goal-approach & win transition:** Replace the harsh `500 → 5000` discontinuity with a smoother progressive curve (e.g., non-win `[0, 1000]`, win `1500 + speed_bonus + fuel_efficiency_bonus`) so roulette/rank selection strongly favors solvers without causing instant single-lineage collapse.
  - **Food & exploration credit:** Credit unique food nodes collected (capped so looping isn't exploitable) alongside exploration and smooth geodesic progress.
  - **Backward compatibility:** Retain `v7` scoring path when verifying or replaying legacy `v7` run records.
- **Optional Spawn Jitter / Multi-Trial Robustness** (`training.py`, `simulation.py`):
  - Add a `Spawn jitter` setting (e.g., `Off` / `±20° (3 trials)` / `±45° (3 trials)`) that evaluates each specimen across deterministic per-generation heading/position offsets and scores by mean (or worst-biased mean) fitness, forcing genuine reactive sensor use.

**Acceptance:**
- Multi-seed runs on Default, Pinball Gauntlet, and Canyon Split show smooth, monotonic-trending best & median fitness without random extinction cliffs.
- Turning on Spawn Jitter prevents open-loop memorization and produces robust reactive navigators.

---

### Slice 10 — Full GPU OpenCL Kernel Parity

**Goal:** Keep GPU mass-learning runs fast and consistent with the upgraded CPU engine.

**Domains touched:** `gpu_geometry.py`, `gpu_kernel.py`, `acceleration.py`.

**Changes:**
- Pack `FoodNode` arrays into GPU buffers and implement food-node ray intersection and collection inside `gpu_kernel.py`.
- Update OpenCL raycasting and brain inference to match the split sensor channels, universal proprioception (`fuel_frac`, `charge_rate`), speed-drag fuel model, `v8` fitness, and multi-trial spawn jitter.
- Upgrade critical ray/inference math in `gpu_kernel.py` to `double` (FP64, with clean FP32 fallback if a device lacks `cl_khr_fp64`) to eliminate CPU/GPU chaotic divergence.
- Keep `v7` legacy verification routed cleanly through CPU or version-tagged paths.

**Acceptance:**
- GPU and CPU runs with the same seed and settings produce consistent fitness distributions and valid replays across `linear`, `mlp`, and `recurrent` brains with food nodes and jitter enabled.

---

### Slice 11 — Evolution Lab Observability & Interactive UX

**Goal:** Make every variable connection, brain decision, and evolutionary bottleneck directly visible without cluttering the UI.

**Domains touched:** `specimen_inspector.py`, `training_dashboard.py`, `app.py`, `run_records_ui.py`, `run_records.py`.

**Changes:**
1. **Brain & Fitness Breakdown Inspector (`specimen_inspector.py`)**:
   - Add a `Telemetry | Brain & Score` toggle in the inspector's right pane.
   - Render `FitnessBreakdown` as a stacked horizontal bar (Geodesic / Exploration / Food / Goal Approach / Survival Penalty / Speed & Fuel Bonus).
   - Render a live **Brain Visualizer**: polar ray-influence halo for `linear`; compact node-activation graph (sensor/fuel inputs → hidden `tanh` nodes + recurrent memory bars → live Steer & Speed output meters) for `mlp` and `recurrent`.
2. **Population Map Diagnostic Overlays & Trail Filters (`app.py`)**:
   - Add a compact filter strip above the map: `All | Parents | Successes | Selected Family`.
   - Add toggleable map overlays: `Charge & Food zones` (soft charging auras + food radii), `Death heatmap` (clustered collision & fuel-out hotspots), and `Corridor gradient` (visualizing the geodesic shaping field).
3. **Derived Physics Readouts & Expanded `GraphExplorer` (`app.py`, `training_dashboard.py`)**:
   - Display live calculated physics/selection readouts at the bottom of each Run Settings tab (e.g., expected survivors/elites, unassisted cruise vs. sprint range, idle detector drain, max travel distance).
   - Add tabs inside `GraphExplorer` for **Fuel trends** (spent / regained / food / remaining / detector use) and **Evolution dynamics** (avg ray count, effective mutation %, stagnation, active families).
4. **Manual Drive Mode (`app.py`) & Run-vs-Run A/B Overlay (`run_records_ui.py`)**:
   - Add a `Manual Drive` scenario in the `Course` tab (WASD / Arrow keys to steer and throttle a Glowbug with live rays, fuel drain, skimming recharge, and food collection).
   - Allow selecting 2 captured runs in the `Runs` tab to overlay their Fitness, Progress, and Success-rate curves side by side.

**Acceptance:**
- Users can inspect *why* any specimen outscored another, watch its neural activations respond to rays and food in real time, see where a population is dying on the map, test-drive the physics themselves, and A/B compare two evolution configs.

---

### Slice 12 — Empirical Learning Benchmarks & Lean Test Verification

**Goal:** Prove mathematically and empirically that the overhaul fixes stabilization, local minima, and consistency, while respecting the repository's lean test policy (`AGENTS.md`).

**Domains touched:** `tests/test_detector_evolution.py`, `tests/test_maps.py`, `tests/test_run_records.py` (plus temporary scratch benchmark scripts).

**Changes:**
- Run headless multi-seed, multi-map benchmarks comparing before vs. after across `linear`, `mlp`, and `recurrent` brains (tracking success rate, generations to first win, post-win stability/retention, food utilization, and jitter robustness).
- Update the 3 retained test files to cover the new core simulation invariants (speed-drag fuel, food node round-trip & collection, `v8` fitness & `v7` backward-compatible replay verification) without bloating the test suite.

**Acceptance:**
- All retained unit tests pass.
- Benchmark runs confirm consistent learning, elite retention, and non-collapsing convergence across multiple built-in maps and seeds.

---

### Slice 13 — Real Rendered Screenshots & Complete `README.md` Overhaul

**Goal:** Give the target audience a clear, visual, deeply informative guide to Glowbug's mechanics and experiments.

**Domains touched:** `README.md`, `docs/images/*.png`.

**Changes:**
- Capture real rendered screenshots directly from the upgraded Pygame application into `docs/images/`:
  1. `population_overlays.png` — Population map with family trails, food/energy nodes, and diagnostic overlays (charge zones / death heatmap / corridor gradient).
  2. `brain_inspector.png` — Specimen Inspector showing live neural network activations, ray sensors, and the stacked Fitness Breakdown.
  3. `training_dashboard.png` — Training Dashboard / GraphExplorer showing stable learning curves, family share, and fuel/ray dynamics.
  4. `map_editor.png` — Map Editor with obstacles, route, and collectible Food/Energy nodes.
- Rewrite `README.md` with:
  - Clear visual overview with embedded screenshots.
  - **"How the Variables Connect"** section explaining the coupled physics (speed vs. drag, ray count vs. battery, obstacle skimming vs. food foraging, sensor channels, brain architectures, selection/speciation, `v8` fitness, and spawn jitter).
  - Curated **"Experiments to Try"** recipes for curious tinkerers (e.g., Minimalist Sensors, Fuel Scarcity Foraging, Generalization under Spawn Jitter, Linear vs. Recurrent A/B comparison).
  - Clean installation, GPU setup, controls, and file-format reference.

**Acceptance:**
- Every screenshot in `docs/images/` renders cleanly and accurately reflects the upgraded app.
- `README.md` is thorough, accurate, and tailored to enthusiasts of evolution and mass learning.
