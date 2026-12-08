import unittest

from glowbug.simulation import Episode, FuelConfig, Outcome, Scenario, SensorConfig


class DetectorEvolutionTests(unittest.TestCase):
    def test_detector_cost_scales_with_ray_count_and_exhausts_exactly(self):
        config = SensorConfig(fuel_per_ray_second=0.6)
        fuel = FuelConfig(start_amount=10, capacity=10, recharge_multiplier=0)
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
            fuel_config=FuelConfig(start_amount=exact_cost, capacity=exact_cost, recharge_multiplier=0),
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
                fuel_config=FuelConfig(start_amount=10, capacity=20, movement_cost=0, recharge_at_walls=enabled),
                sensor_config=sensors,
            )
            episode.step()
            outcomes.append((episode.fuel, episode.fuel_recharged, episode.charge_rate))

        self.assertGreater(outcomes[0][0], 10)
        self.assertGreater(outcomes[0][1], 0)
        self.assertGreater(outcomes[0][2], 0)
        self.assertEqual(outcomes[1], (10, 0, 0))
