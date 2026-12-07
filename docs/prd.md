# Glowbug Product Requirements Document

**Status:** Finalized v1 scope  
**Last updated:** 2026-12-07

## Product summary

Glowbug is a local desktop experiment that makes evolutionary learning visible. Small agents use ray sensors to navigate a fixed obstacle course. Visitors can configure and run training batches, inspect progress in a metrics dashboard, replay agents, and compare evolved behavior with random movement under equal episode rules.

Glowbug is an educational demonstration of one bounded experiment. It must show failures as clearly as successes and must not imply that one course or run proves general navigation ability.

## Audience and problem

The primary audience is curious visitors who want to understand what an agent senses, how it moves, and how repeated trials perform. The maker is a secondary audience who needs to inspect the experiment, reproduce runs, and compare results fairly.

Evolution can be difficult to understand from code or a final score alone. Glowbug connects sensor rays and actions to outcomes, then summarizes those outcomes across generations and batches so visitors can see what improved, what failed, and how results compare with a random baseline.

## Goals

- Make the course, start, goal, sensors, agent actions, score, and outcome understandable without technical setup.
- Let visitors configure and run bounded training batches locally.
- Show progress and meaningful aggregate metrics across generations and episodes.
- Allow visitors to pause, step, and inspect agents, then replay completed behavior.
- Compare evolution with random movement using the same course, evaluator, episode count, and step limits.
- Make runs reproducible and portable through versioned JSON records.
- Complete the default demonstration within one minute on the selected typical laptop target, while keeping the interface responsive.

## V1 scope

### Course and simulation

- One built-in 2D obstacle course with a documented, reachable route, visible start, and visible goal.
- Bounded ray-distance observations to the nearest obstacle or boundary, with an explicit no-hit value.
- Bounded movement actions and collision handling that prevents an agent from passing through obstacles between simulation steps.
- Fixed simulation steps and finite episode limits. Every episode ends in an explicit success, collision, or timeout outcome.
- A stable course version and run configuration so results can be interpreted and reproduced.

### Training and controls

- Local training runs use user-visible, bounded settings and a recorded seed. Separate seeded random streams are used for population creation, variation, and baseline actions.
- Visitors can start and stop a batch, pause and resume its visualization, step through an episode, and inspect an agent’s observations, action, and state.
- Stopping a batch preserves all completed episodes and the last complete generation.
- Training results do not depend on animation speed or display refresh rate.

### Dashboard and comparison

The dashboard summarizes the active or completed batch and makes failed outcomes visible. It includes:

- Episodes and generations completed, plus the configured limits.
- Success count and rate.
- Best and median fitness by generation and across the batch.
- Steps to goal for successful episodes.
- Collision and timeout counts/rates.
- Evolved and random-baseline results side by side, including their episode counts and step budgets.

A single episode is labeled as an example, not evidence of superiority. Aggregate comparisons use the same number of episodes and the same course, start, action space, collision rules, evaluator, and step limit. The dashboard identifies the seeds and configuration used.

### Replay and run records

- Visitors can replay any completed episode and the best completed policy, with path and sensor rays visible.
- Replay reports terminal outcome, steps, and fitness and matches the corresponding headless evaluation.
- Visitors can export and import a versioned JSON run record containing course/configuration/algorithm versions, seeds, generation and batch summaries, selected policies, and baseline outcomes.
- Invalid or incompatible records produce a clear error; Glowbug does not silently substitute a different result.
- The same seeds, course, configuration, algorithm version, and supported build reproduce the recorded metrics and outcomes.

### Presentation and distribution

- The visual style is a clear explanatory diagram with a playful touch. Essential states and outcomes are labeled in text and are not distinguished by color alone.
- V1 is a Python/Pygame desktop application. It is distributed publicly with a downloadable app or clear run instructions. It is not a browser app.

## Out of scope for v1

- User-drawn or edited courses. Course creation may be considered for a future version after the fixed-course experiment is understood.
- Multiple built-in courses, accounts, cloud training, online sharing, and leaderboards.
- A general-purpose machine-learning framework or claims of general navigation capability.
- Automatic cloud persistence or server-side training.

## Fitness and evaluation rules

The evaluator runs without graphics or animation timing and returns a trajectory, terminal outcome, step count, and fitness. Fitness ranks goal completion above unfinished progress; among successful episodes, fewer steps rank higher. Failed episodes are ranked by a course-aware progress measure, with collision and timeout handled explicitly.

The exact progress measure, fitness formula, penalties, and tie-break rules are versioned and frozen before tuning or comparing training runs. Straight-line distance alone is insufficient if it can reward movement into a wall. Training, replay, and baseline use the same evaluator and episode rules.

## Acceptance criteria

| Area | V1 acceptance criteria |
| --- | --- |
| First-use comprehension | A first-time visitor can identify the course, start, goal, rays, generation, score, batch outcome, baseline, and failure state without help. |
| Reachability and geometry | A known route reaches the goal. Ray sensing handles nearest hit, miss, tangent, and boundaries. Movement cannot tunnel through obstacles. |
| Honest results | Dashboard counts completed, successful, collision, and timeout episodes. Failed runs remain visible. Single samples are not presented as proof of superiority. |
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

## Known risks

- **Misleading fitness:** a weak progress measure can reward wall-hugging or shortcuts. Use course-aware progress and test representative success, failure, tie, and shortcut cases.
- **Overclaiming from small samples:** show sample counts, equal budgets, and failures; avoid claims beyond this course and configuration.
- **Training blocks interaction:** keep evaluation independent of rendering and move long-running work off the UI thread if measurements show the interface becoming unresponsive.
- **Run incompatibility:** version course, algorithm, and configuration and validate imported records before replay.
