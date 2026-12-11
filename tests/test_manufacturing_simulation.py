import unittest

from manufacturing_simulation import FactoryConfig, STATIONS, simulate_factory


class ManufacturingSimulationTests(unittest.TestCase):
    def test_reproducible_seed(self):
        cfg = FactoryConfig(horizon=120, seed=17)
        first = simulate_factory(cfg)
        second = simulate_factory(cfg)
        self.assertEqual(first[2], second[2])
        self.assertEqual(first[1].to_dict(), second[1].to_dict())
        self.assertEqual(first[0].to_dict(), second[0].to_dict())

    def test_station_order_and_summary(self):
        _, stations, summary = simulate_factory(FactoryConfig(horizon=240, seed=4))
        self.assertEqual(stations["Station"].tolist(), list(STATIONS))
        self.assertGreater(summary["Products arrived"], 0)
        self.assertGreaterEqual(summary["Products completed"], 0)
        self.assertLessEqual(summary["Products completed"] + summary["Products scrapped"], summary["Products arrived"])
        self.assertTrue(stations["Utilization (%)"].between(0, 100).all())

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            simulate_factory(FactoryConfig(horizon=0))
        with self.assertRaises(ValueError):
            simulate_factory(FactoryConfig(defect_probability=1.5))

    def test_zero_defect_probability_has_no_scrap(self):
        _, _, summary = simulate_factory(FactoryConfig(horizon=300, defect_probability=0, seed=9))
        self.assertEqual(summary["Products scrapped"], 0)


if __name__ == "__main__":
    unittest.main()
