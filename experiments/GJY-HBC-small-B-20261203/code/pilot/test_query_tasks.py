import unittest
from fractions import Fraction

from mode_diversity import encoded_integer_block
from query_comparison import run_query_comparison
from query_tasks import (
    coverage_metrics,
    generate_query_tasks,
    passes_coverage,
    query_success_function,
)


class QueryTaskTest(unittest.TestCase):
    def setUp(self):
        self.tasks = generate_query_tasks(seed=100)

    def test_uniform_policy_covers_every_query(self):
        metrics = coverage_metrics([[0.0] * 5] * 3, self.tasks)
        self.assertEqual(metrics["covered_queries"], 3)
        self.assertAlmostEqual(metrics["mean_query_success"], 1 / 25, places=12)
        self.assertAlmostEqual(metrics["min_query_success"], 1 / 25, places=12)
        self.assertAlmostEqual(metrics["effective_query_count"], 3.0, places=12)
        self.assertTrue(passes_coverage(metrics))

    def test_single_mode_policy_fails_query_coverage(self):
        block = encoded_integer_block(self.tasks[0], 0, 2)
        logits = [[-20.0] * 5 for _ in range(3)]
        for slot, token in enumerate(block):
            logits[slot][token] = 20.0
        metrics = coverage_metrics(logits, self.tasks)
        self.assertEqual(metrics["covered_queries"], 1)
        self.assertAlmostEqual(metrics["mean_query_success"], 1 / 3, places=12)
        self.assertAlmostEqual(metrics["effective_query_count"], 1.0, places=12)
        self.assertFalse(passes_coverage(metrics))
        self.assertEqual(query_success_function(self.tasks)(block), Fraction(1, 3))

    def test_query_comparison_returns_coverage_and_pass_status(self):
        results = run_query_comparison([100], steps=2)
        for items in results.values():
            self.assertEqual(len(items), 1)
            self.assertIn("coverage", items[0])
            self.assertIsInstance(items[0]["passes_coverage"], bool)


if __name__ == "__main__":
    unittest.main()
