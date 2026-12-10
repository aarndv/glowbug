# Glowbug

**An interactive desktop neuroevolution lab where evolving ray-sensing agents navigate obstacles, manage coupled energy budgets, forage for fuel nodes, and specialize across families — with every sensor ray, neural weight, and fitness component visible in real time.**

![Glowbug Live Population Evolution](docs/images/population_evolution.gif)

---

## What Glowbug Is

Glowbug is a local Python/Pygame simulation workbench (with optional **resident PyOpenCL GPU acceleration** for swarms of hundreds to thousands of agents) built for curious tinkerers who want to *see* evolutionary learning happen and understand **why** populations succeed, stall, speciate, or find clever exploits.

Every agent is a 12 px body navigating a 2D course using only its own evolvable ray sensors and internal proprioception — no hidden GPS, no waypoint snapping, and no goal-direction vector. Both **morphology** (how many rays an agent grows and at what angles) and **neural policy** (`Linear`, `MLP`, or `Recurrent`) evolve together under a coupled energy economy.

### What's New in the Evolution Lab
- **Split 3-channel ray sensing + universal proprioception** across `Linear`, `MLP (8)`, and `Recurrent (6)` brains.
- **Coupled energy physics**: quadratic speed-drag, basal metabolism, per-ray sensing drain, obstacle/wall skimming recharge, and collectible **Food/Energy nodes** on every built-in map and in the Map Editor.
- **Smooth survival-aware fitness (`ray-forage-survival-v8`)** with bilinear 12 px-clearance geodesic corridor shaping and zero kamikaze traps.
- **Principled neuroevolution**: family survival quotas, soft-scaled roulette, angularly-aligned ray crossover, zero-initialized ray growth, adaptive mutation + immigrant injection, and **multi-trial Spawn Jitter** (`0°`, `±15°`, `±30°`, `±45°`).
- **Live interpretability tools**: real-time **Brain & Score** neural activation diagram, stacked fitness breakdown, Population Map diagnostic overlays (`Zones`, `Deaths`, `Corridor`) + trail filters, interactive phylogenetic **Family Tree** view, 6-tab `GraphExplorer` with **CSV/JSON Analytics Export**, **Manual Drive** (`4` / WASD), **God Mode** live genome surgery, **Live-editable Run Settings**, **Auto-Stop / Goal Triggers**, **App Settings & customizable controls**, and **Run-vs-Run A/B Comparison**.
- **Specimen Museum, Cryo Vault & Teleporting Gauntlet Arena**: **Cryofreeze** any individual specimen or entire family squad from any run (1-click from the Population Map roster, Generation Review, Family View, Family Tree, or Specimen Inspector), browse the **Hall of Fame**, **thaw** chosen specimens as the starting lineup of future unrelated runs (`+Random` founders or `+Mutated` clones), or pit them against chosen/random challengers in a **Single Map** or **Teleporting Multi-Map Series** with live warp-ring playback and post-run analytics.

---

## How the Variables Connect

Evolutionary simulations are ecosystems of coupled trade-offs. Changing one parameter shifts selection pressure across the entire system. Here is how Glowbug's mechanics fit together quantitatively:

### 1. Sensors & Proprioception (What an Agent Sees and Feels)

Each specimen carries `1–32` evolvable rays (default `4–16`, range `155–200 px`). Instead of collapsing obstacle and target hits into a single signed channel (where an obstacle and a goal could cancel out), every ray produces **3 independent normalized proximity channels** in `[0, 1]`:

| Channel | Signal | Behavior |
| :--- | :--- | :--- |
| **`obs`** | Obstacle / border wall proximity | `1 - d / ray_length` on hit; occludes anything behind it |
| **`goal`** | Goal platform proximity | Visible only when unobstructed by walls/obstacles |
| **`food`** | Collectible Food/Energy node proximity | Visible only when unobstructed by walls/obstacles |

Every brain architecture also receives **3 universal proprioceptive inputs** in `[0, 1]`:
- **`fuel`**: remaining battery fraction (`fuel / capacity`)
- **`charge`**: normalized proximity recharge rate (`charge_rate / 15.0`)
- **`speed`**: current speed fraction (`(v - 15) / (210 - 15)`)

This lets even a `Linear` brain slow down when fuel is low, brake into a charging wall, or accelerate out of a turn.

| Brain Type | Hidden Layer | Weight Count (`n` rays) | Best For |
| :--- | :--- | :--- | :--- |
| **`linear`** | None (direct linear + `tanh` outputs) | `6n + 8` | Fast baselines, pure reactive wall-following |
| **`mlp`** *(default)* | 8 `tanh` hidden units | `24n + 50` | Combining obstacle avoidance, foraging, and goal homing |
| **`recurrent`** | 6 `tanh` units with full `6×6` recurrent state | `18n + 74` | Switchbacks, spirals, and memory-dependent corridors |

### 2. Coupled Energy Economy (Speed vs. Efficiency, Skimming vs. Foraging)

Agents cannot simply sprint blindly at maximum speed with 32 rays forever — speed, sensing, and survival are tightly coupled at `60 Hz` (`FIXED_STEP = 1/60 s`):

- **Speed range & quadratic drag**: Agents steer at up to `2.8 rad/s` and choose speed `v ∈ [15, 210] px/s`. Per-pixel movement cost scales quadratically with speed:
  $$\text{drag}(v) = 0.55 + 0.85 \cdot \left(\frac{v}{210}\right)^2$$
  Cruising at half speed burns **~45% less fuel per pixel** than sprinting at `210 px/s`, creating a real speed-vs-range trade-off.
- **Basal metabolism**: `0.8 fuel/s` (default) drains continuously, preventing infinite hovering or stalling.
- **Detector drain & evolvable ray lengths**: `0.35 fuel/ray/s` (default) charges for every active ray — making 16 rays cost `5.6 fuel/s` vs. `1.4 fuel/s` for 4 rays and driving natural ray parsimony. Enable **Randomize ray lengths (`±%`)** under **Run settings → Detectors** to let each ray evolve its own length, with fuel cost scaling proportionally to `ray_length / base_length` (short whiskers are cheap; long scout rays cost more).
- **Starting fuel & proximity skimming**: Agents start at `65 / 100` fuel (`movement_cost = 0.055/px`) so refueling actually matters. Passing within `charge_range` (default `65 px`) of an obstacle (or border wall when enabled) without touching it recharges linearly up to `9.0 × recharge_multiplier fuel/s` at zero clearance. Contact kills the agent — skimming is a high-risk, high-reward skill.
- **Food / Energy nodes**: Glowing teal-amber orbs placed along courses restore instant fuel (`+35` fuel) on body overlap and are directly visible on the `food` ray channel.

### 3. Smooth Fitness Landscape (`ray-forage-survival-v8`)

Earlier evolutionary setups often suffer from two classic pathologies: *kamikaze rushing* (crashing fast near the start scores higher than carefully navigating) or *premature collapse* (a massive cliff between non-winners and the first lucky winner wipes out all diversity). `ray-forage-survival-v8` solves both:

- **Non-winner score**:
  $$\text{score} = \Big(450 \cdot \text{geodesic} + 350 \cdot \text{goal\_overlap} + 120 \cdot \text{exploration} + 80 \cdot \text{food\_frac}\Big) \times m_{\text{survival}}$$
  - **Geodesic corridor shaping** (`geodesic ∈ [0, 1]`): Computed from a bilinear-interpolated, 12 px-clearance shortest-path distance field around obstacles (when `geodesic_shaping=True`), giving smooth gradient credit for rounding corners without leaking a target vector to the agent.
  - **Survival multipliers ($m_{\text{survival}}$)**: `0.62×` for **Collision**, `0.74×` for **Out of fuel**, and `1.00×` for **Timeout**. Surviving to the end of the episode beats crashing at the same distance every time.
- **Goal-reached score** (full body containment inside the 36 px goal pad):
  $$\text{score} = 1500 + 500 \cdot \frac{\text{steps\_left}}{\text{step\_limit}} + 250 \cdot \frac{\text{fuel}}{\text{capacity}} + 100 \cdot \text{food\_frac}$$
  The smooth transition (`~1000` max non-winner → `1500–2350` winner) rewards reaching the goal first, then progressively optimizes **speed**, **remaining battery**, and **foraging efficiency**.

### 4. Principled Neuroevolution, Speciation & Generalization

- **Elitism & Family Survival Quotas**: The top `protect_top` contenders are preserved untouched, and rank-weighted soft-scaled roulette (`kill_percentage`) protects surviving founder/branch families from accidental extinction in a single noisy generation.
- **Morphology & Speciation**: Families share a reference detector layout. Founders and diverged morphological branches each receive a unique, evocative binomial name from a **176 × 86 (15,136-pair)** modifier-and-species vocabulary (e.g., `Copper Moth`, `Garnet Scarab`, `Vesper Lacewing`) with a consistent color across the map, roster, charts, Family Tree, and saved files — while preserving full phylogenetic parent-child links back to each root ancestor.
- **Clean Genetic Operators**:
  - *Calibrated Gaussian weight mutation* without destructive random resets.
  - *Zero-initialized added rays*: new detectors start at zero weight so growing a ray never breaks a working policy on birth; evolution can then tune it smoothly.
  - *Angularly-aligned ray crossover* and *safe intra-family neural crossover* prevent scrambled hidden-unit permutations from destroying converged MLP/Recurrent policies.
- **Adaptive Mutation & Immigrants**: When best fitness plateaus (`stagnant_generations`), effective mutation scales up automatically and fresh immigrant genomes are injected if the population is stuck below a 15% win rate.
- **Spawn Jitter (`0°`, `±15°`, `±30°`, `±45°`)**: Evaluates each genome across 3 heading trials (`0°`, `-θ`, `+θ`) and scores it by the robust average — breaking open-loop trajectory memorization and forcing true sensor-driven steering.

---

## Visual Tour of the Lab

### Live Population Playback & 1-Click Cryofreezing
Watch every agent in a generation navigate in real time with sensitivity-colored rays, diagnostic overlays (`Zones`, `Deaths`, `Corridor`), and 1-click **Cryofreeze** (`❄` icon) right on every roster card, Generation Review card, Family View card, and Specimen Inspector header.

![Glowbug Population Map with Diagnostic Overlays](docs/images/population_overlays.png)

### Specimen Museum, Hall of Fame & Cryo Vault
Open the **Museum** tab to explore your **Hall of Fame** (tracking global **Peak Fitness**, **Fastest Finisher**, **Minimalist Finisher**, **Gauntlet Champion**, and **Per-Map Course Records**) and manage your persistent **Cryo Vault** (`cryo-vault.json`, plus portable `.glowcryo.json` / `.glowspec.json` Import & Export). Select any individual specimen, multi-selected lineup, or saved family squad and click **Stage for Run** to thaw them directly into Generation 1 of any future unrelated run (`Fill: +Random` or `Fill: +Mutated`) while preserving their exact genome, family name, and deterministic color.

![Glowbug Specimen Museum Hall of Fame](docs/images/museum_hall_of_fame.png)

![Glowbug Cryo Vault](docs/images/cryo_vault.png)

### Cryo Gauntlet Arena (Live Teleporting Multi-Map Series & Final Analytics)
Send cryofrozen specimens straight into the **Gauntlet Arena** to pit them against other chosen specimens and/or `0–16` fresh **Random Challengers** on a **Single Map** (chosen or random) or a **Teleport Series** (`2–8` maps). Whenever a contender reaches a map's goal, it pulses a warp ring and **teleports live** to the next map's start pad while you follow the leader or switch stage tabs (`S1..SN`). Afterward, inspect the **Final Analytics** podium and color-coded per-map outcome matrix, cryofreeze surprise random winners in 1 click, or export the full tournament report to **CSV / JSON**.

![Glowbug Cryo Gauntlet Live Teleport Series](docs/images/cryo_gauntlet_teleport.gif)

![Glowbug Cryo Gauntlet Final Analytics](docs/images/gauntlet_analytics.png)

### Auto-Stop / Goal Triggers & Analytics Export
Configure zero-overhead **Auto-Stop** rules live under **Run settings → Goals** (checked once per generation — zero impact on CPU or GPU rollout throughput): pause automatically on **first goal reached**, **target success rate %**, **target best fitness**, or **max stagnant generations**, with optional **Auto-cryofreeze champion**. Export generation-by-generation run telemetry (including Shannon family diversity entropy) and lineage tables anytime to **CSV** or **JSON** from **GraphExplorer** and **Family Tree**.

![Glowbug Auto-Stop Goal Triggers](docs/images/auto_stop_goals.png)

### Live Fitness Trends & Telemetry Dashboard
Track **Fitness by generation**, **Outcomes** (`Goal reached`, `Collisions`, `Out of fuel`, `Timeouts`), **100% stacked Family share**, and **Corridor progress** alongside a live telemetry strip (`Stagnation`, `Eff. Mutation`, `Peak Progress`, `Families`, `Avg Rays`, `gen/s · ep/s`, and per-generation fuel/foraging averages). Click any chart — or **Fuel & Dynamics** — to open the full-screen 6-tab **GraphExplorer** (`Fitness`, `Outcomes`, `Families`, `Progress`, `Fuel`, `Dynamics`).

![Glowbug Training Dashboard](docs/images/training_dashboard.png)

### Live Neural Brain & Score Inspector
Click **`...`** on any specimen card (or open **Review gen**) to inspect an agent mid-episode at up to 64× speed. The left pane shows zoomed live rays, trajectory, food nodes, and fuel HUD; the right pane's **Brain & Score** tab visualizes the stacked **Fitness Breakdown**, real-time **Steer/Speed meters**, and a **live Neural Activation Diagram** (`Obs / Goal / Food / Fuel / Chg / Spd → Hidden → Steer / Speed`) colored from blue (`-1`) through slate (`0`) to amber (`+1`). Switch to **Telemetry** for lineage links, parent navigation, and God-mode weight/angle editing.

![Glowbug Specimen Brain & Score Inspector](docs/images/brain_inspector.png)

### Map Editor & Built-In Courses
Draw rectangles, circles, triangles, diamonds, or freehand polygons, place **Start**, **Goal**, **Waypoints**, and **Food/Energy nodes** (`+35` fuel), run **Auto route** for clearance-aware pathing, and save/load portable JSON courses. Choose from **15 built-in courses** using **Maps → Built-in**, including *Default course*, *Honeycomb Hive*, *Hourglass Choke*, and *Asteroid Belt*.

When a run finishes its generation budget, you can edit the map, select a built-in course, or load JSON in **Maps**, then click **Use map** without stopping the run. **Add + Resume** continues the existing population on the new course. You can also apply maps while generations are paused in God mode. Completed generations keep their original maps for replay and saved run records; map changes apply to subsequent evaluations.

Six themed courses add new places to explore, each with colored obstacles, food, and a scripted route:

| Course | Navigation challenge |
| :--- | :--- |
| **Clockwork Garden** | Enter broken concentric rings, then turn back through an offset gate into the inner garden. |
| **Shipwreck Cove** | Thread a split hull past its broken mast, or forage around the outer reefs. |
| **Crystal Grotto** | Slalom between alternating crystal fangs reaching from the cave walls. |
| **Tidal Delta** | Pick channels between river islands and sandbanks before crossing the estuary. |
| **Lantern Market** | Weave through staggered stalls and lantern-lit plazas. |
| **Dragon's Spine** | Cross between fossil vertebrae and curl around alternating ribs. |

![Glowbug Map Editor](docs/images/map_editor.png)

### More Interactive Tools
- **Phylogenetic Family Tree (`Tree` button, click the family bar, or press `T`)**: Explore how every founder, diverged branch, and immigrant came to be on an interactive timeline cladogram with L-shaped parent→child connectors, extant vs. extinct lifespan bars, live updates during active runs, `All` / `Active` / `Wins` filtering, search & generation filters, pan/zoom, and a detail panel with detector morphology glyph, clickable parent/child links, and drill-down into **Family View** and **Specimen Inspector**.
- **Population Map Diagnostic Overlays, Navigation & Sensitivity-Colored Rays**: Toggle **`Zones`** (proximity recharge halos), **`Deaths`** (collision/fuel-out hotspot markers), and **`Corridor`** (geodesic distance-to-goal heatmap), plus **Trail filters** (`All`, `Parents`, `Successes`, `Family`). Navigate generations with **Skip to earliest** (`Home`), **Previous** (`←`), **Next** (`→`), **Skip to latest** (`End`), and **Auto-advance** (`F`). Focused specimen rays are colored along a **weight-sensitivity heatmap** (cool slate-blue for low weight → cyan → amber → hot coral for dominant rays, with hit-kind endpoint dots); click anywhere outside a specimen on the map to unfocus.
- **View & Live-Edit Run Settings While Running**: Open **Run settings** at any time — even during an active run. **Themes**, **Graph max generations**, **Preset saving/favoriting**, and evolutionary steering knobs (**Purge %**, **Protect top**, **Mutation %**, **Adaptive mutation**) update live for the next generation, while structural and physics settings remain readable and greyed out until the run is stopped.
- **Overall App Settings & Customizable Controls (Top-Right Gear Icon)**: Accessible from any page. Inspect and rebind all 31 **Population Map** and **Course & Drive** keyboard shortcuts (with automatic same-category conflict swapping, per-action or full reset-to-defaults, and live-updating button tooltips), or adjust global **Appearance** preferences (family color palette and graph window).
- **Favorite Presets**: Star (`★`/`☆`) any built-in or saved preset in the top-bar Preset dropdown or **Run settings → Presets** to pin your go-to setups to the top.
- **Manual Drive (`Course` tab → `4` or click Manual)**: Test-drive any map's physics, quadratic speed-drag, wall skimming, and food pickups yourself with `WASD` / Arrow keys (rebindable in **App settings → Controls**).
- **Compare Tab (Run-vs-Run A/B Lab)**: Compare an evolved population against a matched-budget random baseline — or pit two saved runs/configurations head-to-head with side-by-side aggregates and episode replay.
- **God Mode**: Pause at any generation boundary to inspect, manually purge specimens or entire families, force parents, or edit individual weights and detector angles before breeding.

---

## Experiments to Try

Use **Training → Quick preset...** (or **Run settings → Presets**) to launch curated experiments in one click:

1. **Minimalist Sensors** (`Minimalist Sensors` preset)
   - Sets detector drain to `0.85 fuel/ray/s` (`min_rays=2, max_rays=16`). Watch the `Mean detectors` counter drop over 30–80 generations as evolution prunes redundant rays and converges on sparse, asymmetric 3–6 ray whiskers. Try enabling **Randomize ray lengths (`±40%`)** too!
2. **Foraging & Fuel Scarcity** (`Foraging & Energy` or `Fuel Scarcity` preset)
   - Disables border wall charging and tightens the starting tank (`45–55` fuel). Turn on the **`Zones`** overlay on the Population Map and watch agents evolve to slow down near obstacles to skim-charge and detour cleanly through glowing Food nodes.
3. **Breaking Open-Loop Memorization** (`Spawn Jitter (±30°)` preset)
   - Run a standard `0°` jitter run, then switch to `Spawn Jitter (±30°)`. Notice how jitter slows early convergence slightly but produces robust, genuinely reactive policies that recover from off-angle starts and transfer better when imported onto a new map.
4. **Linear vs. MLP vs. Recurrent A/B Lab**
   - Pick a fixed seed in **Saved seeds**, run `Default course` or `Honeycomb Hive` with `brain_type = linear`, `mlp`, and `recurrent`, then inspect the winners in **Brain & Score** and compare outcomes side by side in the **Runs** and **Compare** tabs.
5. **Human vs. Evolved Best**
   - Finish a training run, click **Replay best** to watch the evolved champion's speed and fuel economy, then press **`4`** on the **Course** tab to drive the exact same map and fuel rules manually with `WASD`.

---

## Quick Start

Requires **Python 3.10+**. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .
.\run.ps1
```

After initial setup, launch with `.\run.ps1` (compiles `src/` bytecode first and runs inside `.venv`). On macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m glowbug
```

### Optional GPU Acceleration (`PyOpenCL`)

For large swarms (`256–2048+` agents at `2,000+ episodes/sec` and `6,000+ jitter trials/sec` on RTX-class GPUs), install the optional GPU extra:

```powershell
.venv\Scripts\python -m pip install -e ".[gpu]"
```

Then select **`GPU`** under **Run settings → Evolution → CPU/GPU** (or pick a GPU preset like *Universal (GPU)* or *Mega Swarm (GPU)*). The FP32 OpenCL backend runs sensing, per-ray lengths, neural inference (`Linear`, `MLP`, `Recurrent`), quadratic speed-drag, food collection, proximity skimming, batched 3-trial Spawn Jitter, and fitness evaluation resident on the device, with automatic CPU fallback if no OpenCL device is present.

---

## Keyboard Controls & Shortcuts

Default shortcuts are listed below. All **Population Map** and **Course & Drive** bindings can be viewed and customized anytime via the **App settings** gear button in the top-right header bar (saved to `user-settings.json`, with button tooltips updating automatically).

In **Family Tree**, use **Search family** (`Ctrl+F`) and **At gen** (type a generation and press `Enter`) to narrow **All**, **Active**, or **Wins**. **Wins** shows winning families; enable **Ancestors** to include their lineage context. **Clear** removes the search and generation filters. Use `Home` / `End`, `PgUp` / `PgDn`, or click the scrollbar to move through families; `Shift` + mouse wheel pans across generations. Selecting an offscreen family brings its origin into view.

| Context | Key(s) | Action |
| :--- | :--- | :--- |
| **Population Map** | `Space` | Play / Pause population playback |
| **Population Map** | `R` | Restart current generation playback |
| **Population Map** | `←` / `→`, `Home` / `End` | Previous / Next generation · Earliest / Latest generation |
| **Population Map** | `↑` / `↓`, `A` | Previous / Next specimen · Toggle All specimens |
| **Population Map** | `[` / `]` | Decrease / increase playback speed |
| **Population Map** | `F` | Toggle Auto-advance (follow new generations) |
| **Population Map** | `1` / `2` / `3` / `4` | Trail filter: All / Parents / Wins / Family |
| **Population Map** | `Z` / `D` / `C` | Toggle overlays: Zones / Deaths / Corridor |
| **Population Map** | `G` / `I` | Open **Review generation** / **Specimen Inspector** |
| **Training (Any View)** | `T` | Open phylogenetic **Family Tree** |
| **Course** | `1` / `2` / `3` / `4` | Switch scenario: Scripted / Collision / Timeout / **Manual Drive** |
| **Manual Drive** | `W`/`S` or `↑`/`↓`, `A`/`D` or `←`/`→` | Adjust speed (`15–210 px/s`) and steer |
| **Course & Inspector** | `Space` | Pause / Resume playback |
| **Course & Inspector** | `N` (Course) · `←`/`→` (Inspector) | Step single fixed `1/60 s` frame |
| **Course** | `[` / `]` · `R` | Adjust playback speed · Restart episode |
| **Generation Review** | `P` | Toggle **Purged only** filter |
| **Training / Inspector** | `Ctrl+S` | Save portable generation or specimen file |
| **Map Editor** | `Ctrl+Z` / `Ctrl+Y` | Undo / Redo map edits |
| **Gauntlet Arena (Live)** | `Space` / `R` / `[` `]` | Play-Pause / Restart / Adjust teleport playback speed |
| **Global** | `Esc` | Close modal or quit |

---

## File Formats & Backward Compatibility

All Glowbug artifacts use human-readable, versioned JSON with strict structural validation (no pickle or executable serialization):

- **Generation saves (`.glowgen.json`)**: Portable population snapshots storing genomes, detector morphologies, family identities, parent links, map definition, and training settings. Importing onto a different map via **Training → Import** evaluates the saved population on the newly selected course (paused in God mode).
- **Specimen saves (`.glowspec.json`)**: Individual evolved policies that can be saved or swapped into an active unfinished generation.
- **Maps (`.json`)**: Obstacles (rectangles, circles, polygons), colors, start/goal/waypoints, and Food/Energy nodes.
- **Run records (Runs tab)**: Versioned training and comparison archives preserving seeds, policies, outcomes, lineage, GPU action traces, and explicit **Verify replay** support.
- **Cryo Vault & Packs (`cryo-vault.json` / `.glowcryo.json`)**: Persistent archive of cryofrozen specimens, family squads, Hall of Fame trophies, and Gauntlet win/run records under `%LOCALAPPDATA%\Glowbug\`, plus portable `.glowcryo.json` pack export/import.
- **Analytics & Tournament Exports (`.csv` / `.json`)**: Generation metrics (with family Shannon entropy), phylogenetic lineage tables, and Gauntlet per-stage reports exported directly from **GraphExplorer**, **Family Tree**, and **Gauntlet Final Analytics**.
- **Per-user settings**: Saved seeds (`seeds.csv`), custom presets (`run-presets.json`), Cryo Vault (`cryo-vault.json`), and global preferences (`user-settings.json` — color palette, graph window, favorite presets, and custom keyboard controls) live under `%LOCALAPPDATA%\Glowbug\` on Windows.
- **Backward compatibility**: Older saved records and generation files using fitness versions `v4`–`v7` and legacy single-channel genomes continue to load, replay, and verify with their original physics and scoring rules intact.
