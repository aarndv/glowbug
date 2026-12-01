# Glowbug

> Evolve little agents that use ray sensors to navigate user-drawn obstacles.

Glowbug is a planned visual experiment in learning through evolution. Small agents sense obstacles with rays, choose how to move, and earn a score for reaching a goal. Visitors can watch training, replay behavior, and compare it with random movement. Failure and surprising shortcuts are part of the experience.

## Planned first version

Train locally on one fixed course, replay the best agent, inspect fitness across generations, and compare it with a random-moving agent. Drawing courses remains a possible later feature; the fixed-course scope needs owner confirmation.

## Status

Planning only. There is no application to run yet.

## Plan

- [Product definition and open decisions](docs/product.md)
- [First-release requirements](docs/requirements.md)
- [Technical design](docs/design.md)
- [Quality and delivery plan](docs/delivery.md)

The earlier [raytest playground](https://github.com/aarndv/raytest) informs the ray geometry and visual feel. It is not a dependency.
