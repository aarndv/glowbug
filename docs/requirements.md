# First fixed-course experiment

These are proposed first-release requirements. Numerical values are set with the course and target device, then recorded in a versioned run configuration.

## User flows and acceptance criteria

| Flow | Acceptance criteria |
| --- | --- |
| Inspect the course | Start, goal, obstacles, rays, and a brief scoring explanation are visible. Course and episode rules are identical for training, replay, and baseline. A valid route is documented or tested. |
| Train locally | Visitor chooses or accepts a seed and bounded settings, starts training, and sees completed generation count, best score, and outcome. Stop preserves the last complete generation. Rendering speed does not affect scores. |
| Replay the best | Visitor watches the best completed policy from the original start with path and rays visible. Terminal state, step count, and score match evaluation. Incompatible saved runs report an error rather than a substituted result. |
| Compare random movement | A labeled random-moving agent uses the same action space, start, collision rules, step limit, and evaluator. Its action seed is recorded separately. A single episode is labeled as a sample, not proof of superiority. Any aggregate comparison declares equal budgets and sample counts. |
| Reproduce | Seed and configuration can be copied or saved. Repeating them on the same supported build reproduces generation metrics, best policy, score, and replay. Run records contain course/algorithm/configuration versions, seeds, generation summaries, best policy, and best/baseline outcomes. |

## Rules shared by every flow

- Use fixed simulation steps and a finite episode limit, with explicit goal, collision, and timeout outcomes.
- Fitness ranks goal completion above unfinished progress; among successes, faster completion wins. Define and version the exact progress measure, formula, and tie-breaker before training is tuned.
- Sensors report bounded distances to the nearest obstacle or boundary and an explicit no-hit value. Rendering consumes observations but cannot change simulation state.
- Separate seeded random streams for population creation, variation, and baseline actions. Each run shows its limits and failure cases.
- An in-memory run record is enough during development. Release requires export/import or persistent local storage for later replay.
