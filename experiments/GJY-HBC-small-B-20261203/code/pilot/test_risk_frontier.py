import unittest

from risk_frontier import risk_pareto_front, run_weight_frontier, summarize_weights


class RiskFrontierTest(unittest.TestCase):
    def test_risk_front_removes_dominated_points(self):
        records = [
            {"coverage": {"mean_query_success": 0.2, "min_query_success": 0.1}},
            {"coverage": {"mean_query_success": 0.3, "min_query_success": 0.2}},
            {"coverage": {"mean_query_success": 0.1, "min_query_success": 0.05}},
            {"coverage": {"mean_query_success": 0.15, "min_query_success": 0.25}},
        ]
        self.assertEqual(risk_pareto_front(records), [records[1], records[3]])

    def test_weight_summary_averages_each_weight_separately(self):
        results = run_weight_frontier(
            [100, 200],
            [0.0, 0.5],
            steps=2,
            modes=("mean+cvar",),
        )
        summaries = summarize_weights(results["mean+cvar"])
        self.assertEqual(len(summaries), 2)
        self.assertEqual([summary["runs"] for summary in summaries], [2, 2])
        self.assertEqual([summary["cvar_weight"] for summary in summaries], [0.0, 0.5])


if __name__ == "__main__":
    unittest.main()
