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

**Outcome:** A visitor can control an episode and understand what the agent sensed and did at a chosen step.

**Domains crossed:** simulation snapshots, observation/action inspection, Pygame controls, trajectory display, score/outcome presentation.

**Acceptance:**

- The visitor can pause, resume, and advance one simulation step at a time.
- The selected agent’s current sensor values, chosen action, position, path, and episode status are inspectable.
- Rendering at different speeds produces the same terminal outcome, step count, and score for the same inputs.
- Controls and status remain understandable without relying on color alone.

## Slice 3 — Train one seeded evolution run

**Outcome:** A visitor can configure and start one bounded evolution run, watch generations progress, and stop without losing completed work.

**Domains crossed:** policy, seeded randomness, headless evaluation, evolution, run configuration, responsive desktop presentation, generation dashboard.

**Acceptance:**

- The visitor can set or accept a seed and bounded run settings before starting.
- Generation count, completed episodes, best and median fitness, and outcome counts update as work completes.
- The best completed policy can be selected for inspection and replay.
- Stopping preserves all completed episodes and the last complete generation.
- Repeating the same seed and settings on the supported build reproduces generation summaries and the selected policy.
- Training does not make the interface unresponsive on the target laptop.

## Slice 4 — Compare equal-budget batches

**Outcome:** A visitor can compare evolution with random movement across declared, equal-budget batches and understand the results.

**Domains crossed:** batch orchestration, independent random streams, shared evaluator, baseline policy, aggregate metrics, dashboard visualization.

**Acceptance:**

- The visitor can configure a bounded batch and run evolved and random agents using the same course, start, action space, collision rules, and episode limit.
- The comparison uses equal episode counts and reports its configured episode and step budgets.
- The dashboard shows completed count, success count/rate, best and median fitness, steps to goal, and collision/timeout counts or rates for both groups.
- Seeds and configuration are visible; the baseline action seed is recorded separately.
- Results preserve individual outcomes so visitors can inspect failures and successful examples.
- A single episode is labeled as a sample; aggregate results are not described as proof of general navigation ability.

## Slice 5 — Replay and exchange a run record

**Outcome:** A visitor can save a run, reopen it later, and verify that its recorded results match replay.

**Domains crossed:** versioned run schema, serialization/validation, policy and seed retention, evaluator, replay controls, error presentation.

**Acceptance:**

- A run can be exported to and imported from versioned JSON.
- The record includes course, algorithm, and configuration versions; relevant seeds; generation and batch summaries; selected policies; and baseline outcomes.
- Imported records are validated before replay. Incompatible or malformed records produce a clear explanation.
- Replaying a recorded episode matches its terminal outcome, step count, and fitness.
- Import/export does not discard completed results or silently replace a policy or configuration.

## Slice 6 — Package and release the desktop demonstration

**Outcome:** A new user can obtain Glowbug, launch it locally, complete the default demonstration, and understand its limits.

**Domains crossed:** desktop packaging, setup/run instructions, default configuration, performance measurement, first-use experience, release notes.

**Acceptance:**

- The application and instructions are publicly available for the supported desktop environment.
- A first-time user can identify the course, rays, score, batch outcomes, baseline, and failure states without help.
- The default demonstration completes within one minute on the selected typical laptop target while the interface remains responsive.
- The release documents supported runtime/platform, default batch budget, known limitations, and how to export/import run records.
- The experience makes no claims beyond the fixed course and tested configuration.

## Suggested delivery order

Deliver slices in order because each proves behavior needed by the next. Keep each slice small enough to demonstrate end to end; split a slice only when the split still produces a usable result across its relevant domains. User-drawn courses remain outside v1 and should be planned only after the fixed-course release is evaluated.
