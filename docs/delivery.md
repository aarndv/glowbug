# Quality and delivery plan

## Verification

| Area | Evidence |
| --- | --- |
| Geometry | Tests for nearest hit, miss, tangent, boundary, origin inside/at obstacle, and movement crossing an obstacle between steps; visual overlay of sensed hit points. |
| Scoring | Table-driven success, collision, timeout, no-progress, tie, and shortcut cases; displayed scores agree with evaluator. |
| Reproducibility | Repeat seeded headless runs and compare generation metrics, policy, terminal state, steps, and score; replay and baseline match their recorded evaluations; test different seeds and version mismatch. |
| Performance | Measure headless evaluations and a configured complete run on the chosen target device; check drawing stays responsive. Set budget from measurements before optimizing. |
| Visual experience | Unfamiliar-user walkthrough to identify controls, course, rays, generation, score, baseline, seed, and failures; check target viewport legibility and replay controls. |

A rising best-score line alone is not proof of learning. Show failed seeds and compare outcomes under identical rules. Tests should check invariants, not copy implementation steps.

## Ordered milestones

1. **Headless simulation.** Define fixed course, state, actions, rays, collision, goal, fixed step, and terminal rules. **Done:** a scripted policy reaches a terminal state without graphics; edge-case geometry and a known reachable route pass tests; course and rules are versioned.
2. **Scoring and seeded episodes.** Define exact fitness, course progress, tie-breaker, configuration, and random streams. **Done:** scoring tests pass; identical seed/settings reproduce episode and score in the supported runtime.
3. **Evolution and baseline.** Add a small policy and bounded training; evaluate random movement through the same runner. **Done:** a headless harness reports generations, best outcome, baseline outcome, budget, and failures.
4. **Visual demonstration.** Draw course, sensors, agents, progress, and scores; replay best and baseline. **Done:** replay matches evaluation and a visitor can complete the training-to-comparison flow.
5. **Portable release.** Add versioned run export/import or approved persistence, instructions, and measured limits. **Done:** saved runs replay or report incompatibility; quality checks pass; a fresh user can run the documented demonstration on the chosen device.

**Proposed first implementation task:** milestone 1, starting with course and fixed-step contracts, then headless simulation and geometry tests. Confirm scope and platform before adding renderer or package setup.
