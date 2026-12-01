# Technical design

## Proposed shape

The provisional target is a local browser app using TypeScript, Canvas 2D, and a small build tool such as Vite. Do not add packages until implementation starts; pin versions then. No UI framework, physics engine, or ML library is justified yet. If desktop is chosen, keep the same core boundaries and use Python/Pygame for drawing.

| Module | Responsibility |
| --- | --- |
| Course and geometry | Versioned course; ray intersections, boundary and movement collisions. |
| Simulation | Fixed-step state transition and sensor observation; no graphics, clock, or UI state. |
| Policy | Convert bounded observations to bounded movement actions. |
| Evaluation | Run headless episodes; return trajectory, terminal reason, steps, and fitness. |
| Evolution | Initialize, select, vary, and evaluate policies with injected seeded randomness. |
| Run record | Store versions, settings, seeds, generation summaries, best policy and outcomes; validate loads. |
| Presentation | Control runs and draw course, agents, rays, paths, progress, and results from snapshots. |

`course + config + seed -> population -> policy + observation -> action -> simulation step -> episode -> fitness -> selection -> next generation`. The evaluator never draws or waits for animation frames. Presentation replays snapshots or trajectories at any display rate. A fixed step keeps training, baseline, and replay under identical physics. Move headless work to a Web Worker if training blocks interaction.

Use a small fixed-input policy and explicit seeded PRNG streams. Stable iteration order and versioned settings are part of reproducibility. Cross-browser bit-for-bit agreement is not assumed without testing.

Fitness comes from episode outcomes, not pixels. Proposed priority: reaching the goal dominates unfinished progress; among successes, fewer steps wins; among failures, greater course progress wins, with collision and timeout penalties. Straight-line distance alone can reward driving into a wall, so define a course-aware progress measure or checkpoints with the fixed course. Freeze and version the formula and tie-breaker before comparisons.

For release, a compact JSON export/import is the proposed minimum: course/configuration/algorithm versions, seeds, best policy, generation metrics, and best/baseline outcomes. Regenerate trajectories from policy and seed, but retain outcome summaries or hashes to detect drift. Reject incompatible records. Browser storage is an alternative if reopening a tab must restore a run.

## Choices and alternatives

| Proposal | Reason | Alternative / trigger |
| --- | --- | --- |
| Fixed course first | Stable comparisons and testable geometry. | Editor later; owner must confirm scope. |
| Browser and Canvas 2D | Easy to share and simple 2D drawing. | Python/Pygame if a desktop experiment is preferred. |
| Pure fixed-step core | Repeatable headless scoring and replay. | Frame-based movement is simpler but changes results with rendering speed. |
| Small custom evolution method | Makes the mechanism inspectable without a large dependency. | Library if measured complexity or performance requires it. |
| JSON run record | Portable and inspectable. | Browser storage for automatic resume; server only if sharing is needed. |

[raytest](https://github.com/aarndv/raytest) demonstrates ray-to-circle intersections and a Pygame drawing loop. Glowbug can use the geometric idea, but needs independently tested nearest-hit sensing, collision, deterministic stepping, and headless evaluation. Raytest is not imported or modified.
