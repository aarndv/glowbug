import unittest

from glowbug.geometry import Course, Rect
from glowbug.maps import FoodNode, MapDefinition
from glowbug.simulation import AGENT_SPEED, Episode, FuelConfig, Outcome, Scenario, SensorConfig


class _ConstantPolicy:
    def __init__(self, speed: float) -> None:
        self.speed = speed

    def act(self, readings) -> tuple[float, float]:
        return (0.0, self.speed)


class DetectorEvolutionTests(unittest.TestCase):
    def test_detector_cost_scales_with_ray_count_and_exhausts_exactly(self):
        config = SensorConfig(fuel_per_ray_second=0.6)
        fuel = FuelConfig(start_amount=10, capacity=10, recharge_multiplier=0, basal_cost_per_second=0.0)
        costs = []
        for count in (4, 16):
            episode = Episode(
                Scenario.TIMEOUT,
                fuel_config=fuel,
                sensor_config=config,
                sensor_angles=tuple(0.0 for _ in range(count)),
            )
            episode.step()
            costs.append(episode.detector_fuel_consumed)
            self.assertAlmostEqual(episode.fuel_consumed, episode.detector_fuel_consumed)
        self.assertAlmostEqual(costs[1], 4 * costs[0])

        exact_cost = 4 * config.fuel_per_ray_second / 60
        exact = Episode(
            Scenario.TIMEOUT,
            fuel_config=FuelConfig(
                start_amount=exact_cost,
                capacity=exact_cost,
                recharge_multiplier=0,
                basal_cost_per_second=0.0,
            ),
            sensor_config=config,
            sensor_angles=(0.0,) * 4,
        )
        exact.step()
        self.assertEqual(exact.outcome, Outcome.OUT_OF_FUEL)
        self.assertAlmostEqual(exact.detector_fuel_consumed, exact_cost)
        self.assertEqual(exact.fuel, 0.0)

    def test_border_wall_recharge_can_be_disabled(self):
        sensors = SensorConfig(fuel_per_ray_second=0)
        outcomes = []
        for enabled in (True, False):
            episode = Episode(
                Scenario.TIMEOUT,
                fuel_config=FuelConfig(
                    start_amount=10,
                    capacity=20,
                    movement_cost=0,
                    recharge_at_walls=enabled,
                    basal_cost_per_second=0.0,
                ),
                sensor_config=sensors,
            )
            episode.step()
            outcomes.append((episode.fuel, episode.fuel_recharged, episode.charge_rate))

        self.assertGreater(outcomes[0][0], 10)
        self.assertGreater(outcomes[0][1], 0)
        self.assertGreater(outcomes[0][2], 0)
        self.assertEqual(outcomes[1], (10, 0, 0))

    def test_speed_drag_basal_cost_and_food_collection(self):
        open_map = MapDefinition(
            "Open",
            Course(900, 650, Rect(0, 0, 900, 650), ()),
            (200.0, 325.0),
            ((700.0, 325.0),),
            food_nodes=(FoodNode(206.0, 325.0, radius=16.0, energy=25.0, respawn_steps=0),),
        )
        sensors = SensorConfig(fuel_per_ray_second=0.0)

        # Basal drain alone exhausts fuel when idle.
        basal_rate = 0.6
        idle = Episode(
            Scenario.TIMEOUT,
            fuel_config=FuelConfig(
                start_amount=basal_rate / 60,
                capacity=10.0,
                recharge_multiplier=0.0,
                basal_cost_per_second=basal_rate,
            ),
            map_definition=open_map,
            sensor_config=sensors,
        )
        idle.step()
        self.assertEqual(idle.outcome, Outcome.OUT_OF_FUEL)
        self.assertEqual(idle.fuel, 0.0)

        # Speed-drag makes sprinting burn more fuel per pixel than cruising.
        fuel_cfg = FuelConfig(
            start_amount=50.0,
            capacity=100.0,
            movement_cost=0.1,
            recharge_multiplier=0.0,
            basal_cost_per_second=0.0,
            speed_drag_exponent=2.0,
        )
        cruise = Episode(
            Scenario.SCRIPTED,
            policy=_ConstantPolicy(AGENT_SPEED * 0.25),
            fuel_config=fuel_cfg,
            map_definition=open_map,
            sensor_config=sensors,
            goal_platform_enabled=True,
        )
        sprint = Episode(
            Scenario.SCRIPTED,
            policy=_ConstantPolicy(AGENT_SPEED),
            fuel_config=fuel_cfg,
            map_definition=open_map,
            sensor_config=sensors,
            goal_platform_enabled=True,
        )
        cruise.step()
        sprint.step()
        cruise_per_px = cruise.fuel_consumed / (AGENT_SPEED * 0.25 / 60.0)
        sprint_per_px = sprint.fuel_consumed / (AGENT_SPEED / 60.0)
        self.assertGreater(sprint_per_px, cruise_per_px)

        # Moving over a food node restores fuel once and tracks collection counts.
        self.assertEqual(sprint.food_collected_count, 1)
        self.assertEqual(sprint.food_unique_count, 1)
        self.assertAlmostEqual(sprint.food_fuel_gained, 25.0)
        self.assertGreater(sprint.fuel, 50.0)
        sprint.step()
        self.assertEqual(sprint.food_collected_count, 1)
