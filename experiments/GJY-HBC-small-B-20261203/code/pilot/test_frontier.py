import unittest

from frontier import interpolate_at_z, pareto_front, run_frontier


class FrontierTest(unittest.TestCase):
    def test_pareto_front_removes_dominated_records(self):
        records = [
            {"z": 0.2, "survival": 0.4, "mean_slot_entropy": 1.0},
            {"z": 0.3, "survival": 0.5, "mean_slot_entropy": 0.8},
            {"z": 0.1, "survival": 0.2, "mean_slot_entropy": 1.2},
            {"z": 0.2, "survival": 0.6, "mean_slot_entropy": 1.1},
        ]
        self.assertEqual(pareto_front(records), [records[1], records[3]])

    def test_interpolation_matches_a_z_crossing(self):
        history = [
            {"step": 0, "z": 0.0, "survival": 0.2, "mean_slot_entropy": 2.0, "cross": 0.0, "kappa": 0.8},
            {"step": 10, "z": 0.4, "survival": 0.6, "mean_slot_entropy": 1.0, "cross": 0.2, "kappa": 0.4},
        ]
        matched = interpolate_at_z(history, 0.1)
        self.assertEqual(matched["step"], 2.5)
        self.assertAlmostEqual(matched["survival"], 0.3)
        self.assertAlmostEqual(matched["mean_slot_entropy"], 1.75)
        self.assertIsNone(interpolate_at_z(history, 0.5))

    def test_frontier_runner_retains_history_and_front(self):
        runs = run_frontier([100], steps=2, objectives=("z", "survival"))
        for items in runs.values():
            self.assertEqual(len(items[0]["history"]), 3)
            self.assertTrue(items[0]["front"])


if __name__ == "__main__":
    unittest.main()
