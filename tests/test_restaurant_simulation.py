import unittest
from restaurant_simulation import RestaurantConfig, simulate_restaurant, compare_restaurant_configurations


class RestaurantSimulationTests(unittest.TestCase):
    def test_reproducible_run(self):
        cfg = RestaurantConfig(horizon=120, seed=7)
        a = simulate_restaurant(cfg)
        b = simulate_restaurant(cfg)
        self.assertEqual(a[-1], b[-1])
        self.assertEqual(len(a[0]), len(b[0]))

    def test_custom_group_sizes_and_capacity(self):
        cfg = RestaurantConfig(
            horizon=90, seed=3, group_values=(2, 6),
            group_probabilities=(0.5, 0.5), tables_2=1, tables_4=0,
            tables_6=1, waiters=2, chefs=2,
        )
        _, customers, tables, _, _, summary = simulate_restaurant(cfg)
        self.assertTrue(set(customers["Group size"]).issubset({2, 6}))
        self.assertTrue((customers["Table"].notna()).all())
        self.assertEqual(set(tables["Capacity"]), {2, 6})
        self.assertGreaterEqual(summary["Groups completed"], 0)

    def test_no_arrivals_when_horizon_is_short(self):
        cfg = RestaurantConfig(horizon=0.01, arrival_mean=1000)
        *_, summary = simulate_restaurant(cfg)
        self.assertEqual(summary["Groups arrived"], 0)
        self.assertEqual(summary["Groups completed"], 0)

    def test_comparison_returns_both_configurations(self):
        a = RestaurantConfig(horizon=60, seed=11)
        b = RestaurantConfig(horizon=60, seed=11, waiters=4)
        result = compare_restaurant_configurations({"A": a, "B": b}, replications=2)
        self.assertEqual(list(result["Configuration"]), ["A", "B"])
        self.assertIn("Mean Groups completed", result.columns)

    def test_invalid_resources_are_rejected(self):
        with self.assertRaises(ValueError):
            simulate_restaurant(RestaurantConfig(waiters=0))


if __name__ == "__main__":
    unittest.main()
