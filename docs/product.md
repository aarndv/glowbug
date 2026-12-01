# Product definition

## Audience and experience

Glowbug is for curious visitors who want to see a simple learning process, and for the maker who wants to inspect whether it works. A visitor should understand what an agent senses, how it moves, and whether successive generations improve on a stable challenge. Evolution need not succeed on every run.

## Proposed first release

One built-in, fixed 2D obstacle course with visible start and goal. A visitor can start a bounded local training run, see generation and fitness progress, replay the best agent, and compare it with random movement under the same course and episode rules. A displayed seed and configuration allow runs to be reproduced. No account or server is required.

The course must have a known reachable route and enough obstacles for ray sensing to matter. Exact layout, dimensions, and movement parameters are set and tested in the first simulation milestone.

## Non-goals

Course drawing/editing, multiple courses, cloud training, sharing, leaderboards, a large ML framework, and claims of general navigation ability.

## Observable success

- A new visitor can identify the course, start, goal, sensor rays, generation, score, and run outcome without help.
- The same seed, course, configuration, and supported build produce the same scored results and replay.
- Replay agrees with headless evaluation. The labeled random baseline uses the same start, limit, collision, and scoring rules.
- A complete local demonstration finishes within a stated, measured budget on the chosen target device. Failed runs are shown honestly.

## Decisions for the owner

These proposals need input before they become product requirements:

1. **First-release scope:** fixed course first, or include the README's original drawn-course idea? This plan assumes fixed first.
2. **Platform:** browser-based local experience for easy sharing (recommended), or Python/Pygame desktop closer to raytest? The design provisionally assumes browser.
3. **Release bar:** must a configured run reliably reach the goal, or is visible improvement with honest failures sufficient? The plan does not promise every seed succeeds.
4. **Target device and wait time:** choose these before setting population/generation defaults and the performance gate.
