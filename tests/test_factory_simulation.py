import unittest

import numpy as np

from factory_simulation import (
    FactoryConfig, STATIONS, sample_distribution, sample_reliability_distribution, simulate_factory,
)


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

    def test_reliability_custom_distribution_is_sampled(self):
        rng = np.random.default_rng(44)
        draws = [sample_reliability_distribution(rng, 'Custom', 0.0, 0.0, 0.0, 1.0, (0.01, 0.05), (0.2, 0.8), 'defect', bounded_probability=True) for _ in range(1000)]
        self.assertGreater(np.mean(np.asarray(draws) == 0.05), 0.7)
        self.assertTrue(set(draws).issubset({0.01, 0.05}))

    def test_reliability_uniform_and_fixed_quality_distributions(self):
        rng = np.random.default_rng(8)
        duration = sample_reliability_distribution(rng, 'Uniform', 10.0, 1.0, 5.0, 15.0, (), (), 'repair')
        defect = sample_reliability_distribution(rng, 'Fixed', 0.07, 0.0, 0.0, 1.0, (), (), 'quality', bounded_probability=True)
        self.assertGreaterEqual(duration, 5.0)
        self.assertLessEqual(duration, 15.0)
        self.assertEqual(defect, 0.07)

    def test_station_reliability_and_quality_distributions_run(self):
        cfg = FactoryConfig(horizon=120, seed=23,
            station_mtbf_distributions=('Uniform', 'Normal', 'Custom', 'Normal'),
            station_mtbf_uniform_min=(100.0, 1.0, 1.0, 1.0), station_mtbf_uniform_max=(200.0, 200.0, 200.0, 200.0),
            station_mtbf_stds=(10.0,) * 4, station_mtbf_custom_values=((100.0, 200.0),) * 4,
            station_mtbf_custom_probabilities=((0.5, 0.5),) * 4,
            station_repair_distributions=('Uniform', 'Normal', 'Custom', 'Normal'),
            station_repair_uniform_min=(1.0,) * 4, station_repair_uniform_max=(5.0,) * 4,
            station_repair_stds=(1.0,) * 4, station_repair_custom_values=((1.0, 3.0),) * 4,
            station_repair_custom_probabilities=((0.5, 0.5),) * 4, defect_check_mode='After each station',
            station_defect_distributions=('Fixed', 'Uniform', 'Normal', 'Custom'),
            station_defect_probabilities=(0.01, 0.02, 0.03, 0.04), station_defect_uniform_min=(0.0,) * 4,
            station_defect_uniform_max=(0.1,) * 4, station_defect_stds=(0.01,) * 4,
            station_defect_custom_values=((0.0, 0.1),) * 4, station_defect_custom_probabilities=((0.5, 0.5),) * 4)
        _, _, summary = simulate_factory(cfg)
        self.assertGreater(summary['Products arrived'], 0)

    def test_exponential_reliability_distribution_is_not_supported(self):
        rng = np.random.default_rng(1)
        with self.assertRaises(ValueError):
            sample_reliability_distribution(
                rng, "Exponential", 10.0, 1.0, 1.0, 20.0, (), (), "MTBF"
            )

    def test_configurable_machine_counts_are_used_by_each_stage(self):
        cfg = FactoryConfig(
            horizon=90, station_machine_counts=(2, 1, 3, 2),
            station_mtbf=(100000.0,) * 4,
            station_defect_probabilities=(0.0,) * 4,
        )
        _, stations, _ = simulate_factory(cfg)
        self.assertEqual(stations["Machines"].tolist(), [2, 1, 3, 2])

    def test_costs_are_reported_and_scale_with_machine_count(self):
        cfg = FactoryConfig(horizon=60, arrival_mean=2, arrival_std=0,
            station_stds=(0, 0, 0, 0), station_mtbf=(100000,) * 4,
            station_machine_counts=(2, 1, 1, 1),
            station_machine_purchase_costs=(100, 200, 300, 400),
            station_working_cost_per_hour=(60, 60, 60, 60),
            station_repair_cost_per_hour=(120, 120, 120, 120),
            station_defect_probabilities=(0, 0, 0, 0))
        _, stations, summary = simulate_factory(cfg)
        self.assertEqual(stations.loc[0, "Machine purchase cost"], 200)
        self.assertGreaterEqual(summary["Total operating and capital cost"], 1000)
        self.assertAlmostEqual(summary["Total operating and capital cost"], stations["Total cost"].sum())
        self.assertAlmostEqual(summary["Machine purchase cost"], 1100.0)
        self.assertGreaterEqual(summary["Working cost"], 0.0)
        self.assertEqual(summary["Repair cost"], 0.0)

    def test_machine_optimizer_finds_lowest_cost_feasible_allocation(self):
        from factory_simulation import find_optimal_machine_counts
        base = FactoryConfig(horizon=60, seed=5, station_mtbf=(100000.0,) * 4)
        results, recommendation = find_optimal_machine_counts(
            base, target_throughput=0.1, max_total_machines=5,
            max_machines_per_stage=2, replications=2,
        )
        self.assertIsNotNone(recommendation)
        self.assertTrue(recommendation["Target met"])
        self.assertIn("Mean total cost", results.columns)
        self.assertEqual(recommendation["Mean total cost"], results.loc[results["Target met"], "Mean total cost"].min())

    def test_fixed_processing_and_reliability_distributions_return_exact_values(self):
        rng = np.random.default_rng(7)
        self.assertEqual(sample_distribution(rng, "Fixed", 4.25, 0, 1, 2, (), (), "processing"), 4.25)
        self.assertEqual(sample_reliability_distribution(rng, "Fixed", 12.0, 0, 1, 2, (), (), "MTBF"), 12.0)
        self.assertEqual(sample_reliability_distribution(rng, "Fixed", 3.5, 0, 1, 2, (), (), "repair"), 3.5)

    def test_fixed_arrivals_and_station_processing_run(self):
        cfg = FactoryConfig(horizon=60, arrival_distribution="Fixed", arrival_mean=2.0,
            station_distributions=("Fixed",) * 4, cutting_mean=1.0, drilling_mean=1.0,
            assembly_mean=1.0, inspection_mean=1.0, station_mtbf_distributions=("Fixed",) * 4,
            station_mtbf=(100000.0,) * 4, station_repair_distributions=("Fixed",) * 4,
            station_repair_mean=(1.0,) * 4, station_defect_probabilities=(0.0,) * 4)
        _, _, summary = simulate_factory(cfg)
        self.assertGreater(summary["Products arrived"], 0)

    def test_custom_distribution_is_sampled_according_to_pmf(self):
        rng = np.random.default_rng(123)
        draws = [
            sample_distribution(rng, "Custom", 1, 0, 1, 2, (1.0, 3.0), (0.25, 0.75), "test")
            for _ in range(4000)
        ]
        self.assertGreater(np.mean(np.asarray(draws) == 3.0), 0.70)
        self.assertTrue(set(draws).issubset({1.0, 3.0}))

    def test_uniform_and_custom_inputs_run(self):
        uniform = FactoryConfig(horizon=120, arrival_distribution="Uniform",
                                arrival_min=2, arrival_max=5,
                                processing_distribution="Uniform",
                                processing_min=1, processing_max=4)
        custom = FactoryConfig(horizon=120, arrival_distribution="Custom",
                               arrival_custom_values=(2, 4),
                               arrival_custom_probabilities=(1, 3),
                               processing_distribution="Custom",
                               processing_custom_values=(1, 3, 5),
                               processing_custom_probabilities=(2, 5, 3))
        self.assertGreater(simulate_factory(uniform)[2]["Products arrived"], 0)
        self.assertGreater(simulate_factory(custom)[2]["Products arrived"], 0)

    def test_bad_custom_distribution_is_rejected(self):
        cfg = FactoryConfig(arrival_distribution="Custom",
                            arrival_custom_values=(1, 2),
                            arrival_custom_probabilities=(0, 0))
        with self.assertRaises(ValueError):
            simulate_factory(cfg)


    def test_two_configuration_comparison_returns_means_and_standard_deviations(self):
        from factory_simulation import compare_factory_configurations
        configurations = {
            "A": FactoryConfig(horizon=90, seed=10),
            "B": FactoryConfig(horizon=90, cutting_mean=2.0, seed=999),
        }
        result = compare_factory_configurations(configurations, replications=3)
        self.assertEqual(result["Configuration"].tolist(), ["A", "B"])
        self.assertIn("Mean Products completed", result.columns)
        self.assertIn("Std. dev. Throughput (products/hour)", result.columns)
        self.assertIn("Cutting Mean", result.columns)
        self.assertTrue((result["Std. dev. Products completed"] >= 0).all())


    def test_after_each_station_defect_mode_scraps_at_first_station(self):
        cfg = FactoryConfig(
            horizon=90, arrival_mean=2, arrival_std=0,
            station_distributions=("Normal",) * 4,
            station_stds=(0, 0, 0, 0),
            station_mtbf=(100000,) * 4,
            station_repair_mean=(1,) * 4,
            defect_check_mode="After each station",
            station_defect_probabilities=(1.0, 0.0, 0.0, 0.0),
            seed=12,
        )
        timeline, _, summary = simulate_factory(cfg)
        self.assertGreater(summary["Products scrapped"], 0)
        scraps = timeline[timeline["Event"] == "Scrapped"]
        self.assertTrue((scraps["Station"] == "Cutting").all())
        self.assertFalse((timeline["Event"] == "Finished").any())

    def test_final_inspection_mode_ignores_upstream_defect_probabilities(self):
        cfg = FactoryConfig(
            horizon=90, arrival_mean=2, arrival_std=0,
            station_stds=(0, 0, 0, 0),
            station_mtbf=(100000,) * 4,
            station_repair_mean=(1,) * 4,
            defect_check_mode="Final inspection only",
            station_defect_probabilities=(1.0, 1.0, 1.0, 0.0),
            seed=12,
        )
        timeline, _, summary = simulate_factory(cfg)
        self.assertEqual(summary["Products scrapped"], 0)
        self.assertGreater(summary["Products completed"], 0)
        self.assertFalse((timeline["Event"] == "Scrapped").any())

    def test_station_custom_distributions_are_independent(self):
        cfg = FactoryConfig(
            horizon=60, arrival_mean=2, arrival_std=0,
            station_distributions=("Custom", "Uniform", "Normal", "Normal"),
            station_custom_values=((2.0,), (1.0, 2.0), (1.0,), (1.0,)),
            station_custom_probabilities=((1.0,), (1.0, 1.0), (1.0,), (1.0,)),
            station_uniform_min=(0.5, 1.0, 0.5, 0.5),
            station_uniform_max=(10.0, 2.0, 10.0, 10.0),
            station_stds=(0.0, 0.0, 0.0, 0.0),
            station_mtbf=(100000,) * 4,
            station_repair_mean=(1,) * 4,
            station_defect_probabilities=(0.0,) * 4,
        )
        timeline, _, summary = simulate_factory(cfg)
        self.assertGreater(summary["Products arrived"], 0)
        started = timeline[timeline["Event"] == "Started"]
        self.assertEqual(set(started["Station"]), set(STATIONS))

    def test_comparison_requires_two_configurations_and_two_replications(self):
        from factory_simulation import compare_factory_configurations
        with self.assertRaises(ValueError):
            compare_factory_configurations({"Only one": FactoryConfig()}, replications=3)
        with self.assertRaises(ValueError):
            compare_factory_configurations({"A": FactoryConfig(), "B": FactoryConfig()}, replications=1)


if __name__ == "__main__":
    unittest.main()
