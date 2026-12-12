import unittest

import numpy as np

from inventory_simulation import Config, distribution_profile, sample_demand, sample_lead_time, simulate


class StockCustomDistributionTests(unittest.TestCase):
    def test_fixed_demand_and_lead_time_are_exact(self):
        cfg = Config(demand_distribution="Fixed", demand_mean=8,
                     lead_time_distribution="Fixed", lead_time_mean=3)
        rng = np.random.default_rng(4)
        self.assertEqual({sample_demand(rng, cfg) for _ in range(30)}, {8})
        self.assertEqual({sample_lead_time(rng, cfg) for _ in range(30)}, {3})
        demand_profile = distribution_profile("Fixed", 8, 0, 0, 0)
        lead_profile = distribution_profile("Fixed", 3, 0, 0, 0)
        self.assertEqual(demand_profile.to_dict("records"), [{"Value": 8, "Theoretical probability": 1.0}])
        self.assertEqual(lead_profile.to_dict("records"), [{"Value": 3, "Theoretical probability": 1.0}])

    def test_custom_demand_samples_only_configured_values(self):
        cfg = Config(demand_distribution="Custom",
                     demand_custom_values=(2, 7, 12),
                     demand_custom_probabilities=(0.2, 0.3, 0.5))
        rng = np.random.default_rng(21)
        draws = [sample_demand(rng, cfg) for _ in range(3000)]
        self.assertTrue(set(draws).issubset({2, 7, 12}))
        self.assertGreater(np.mean(np.asarray(draws) == 12), 0.45)

    def test_custom_lead_time_samples_only_configured_values(self):
        cfg = Config(lead_time_distribution="Custom",
                     lead_time_custom_values=(1, 3, 6),
                     lead_time_custom_probabilities=(1, 2, 1))
        rng = np.random.default_rng(22)
        draws = [sample_lead_time(rng, cfg) for _ in range(3000)]
        self.assertTrue(set(draws).issubset({1, 3, 6}))
        self.assertAlmostEqual(np.mean(np.asarray(draws) == 3), 0.5, delta=0.04)

    def test_custom_probability_profile_is_normalized(self):
        profile = distribution_profile("Custom", 0, 0, 0, 0, (2, 5), (1, 3))
        self.assertEqual(profile["Value"].tolist(), [2, 5])
        self.assertAlmostEqual(profile["Theoretical probability"].sum(), 1.0)
        self.assertAlmostEqual(profile.iloc[1]["Theoretical probability"], 0.75)

    def test_simulation_runs_with_custom_demand_and_lead_time(self):
        cfg = Config(days=60, demand_distribution="Custom",
                     demand_custom_values=(5, 10, 15),
                     demand_custom_probabilities=(1, 2, 1),
                     lead_time_distribution="Custom",
                     lead_time_custom_values=(1, 2, 4),
                     lead_time_custom_probabilities=(2, 1, 1))
        daily, summary = simulate(cfg)
        self.assertEqual(len(daily), 60)
        self.assertGreater(summary["Total demand"], 0)

    def test_invalid_custom_probabilities_are_rejected(self):
        cfg = Config(demand_distribution="Custom",
                     demand_custom_values=(2, 4),
                     demand_custom_probabilities=(0, 0))
        with self.assertRaises(ValueError):
            simulate(cfg)

    def test_reproducibility_with_custom_distributions(self):
        cfg = Config(days=30, demand_distribution="Custom",
                     demand_custom_values=(3, 9),
                     demand_custom_probabilities=(1, 1),
                     lead_time_distribution="Custom",
                     lead_time_custom_values=(1, 2),
                     lead_time_custom_probabilities=(1, 1),
                     seed=91)
        first = simulate(cfg)
        second = simulate(cfg)
        self.assertEqual(first[0].to_dict(), second[0].to_dict())
        self.assertEqual(first[1], second[1])


if __name__ == "__main__":
    unittest.main()
