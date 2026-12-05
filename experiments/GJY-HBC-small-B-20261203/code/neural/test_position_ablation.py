import unittest

from neural.position_ablation import run_position_ablation


class PositionAblationTest(unittest.TestCase):
    def test_k_one_has_identical_default_and_aligned_positions(self):
        results = run_position_ablation(
            k_values=(1, 2),
            steps=2,
            prefix_length=4,
            hidden_size=32,
            head_dim=16,
        )
        self.assertEqual(len(results), 2)
        first = results[0]
        self.assertAlmostEqual(first["default_initial"], first["aligned_initial"], places=8)
        self.assertAlmostEqual(first["default_final"], first["aligned_final"], places=8)
        self.assertNotEqual(results[1]["default_final"], results[1]["aligned_final"])


if __name__ == "__main__":
    unittest.main()
