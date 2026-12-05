import unittest

import torch

from neural import (
    DagTokenCodec,
    consistent_legal_block_log_probs,
    encode_reference_packets,
    expected_state_tensor,
    legal_block_statistics,
    reference_offset_pair,
    sample_consistent_blocks,
    success_coverage_loss,
    two_mode_slot_cross_entropy,
)
from pilot.dag_tasks import generate_dag_task


class DagObjectiveTest(unittest.TestCase):
    def setUp(self):
        self.tasks = [generate_dag_task(2, 2, 5, seed) for seed in (100, 101)]
        self.codec = DagTokenCodec.from_task(self.tasks[0], 64)
        self.expected = expected_state_tensor(self.tasks)

    def test_two_mode_references_are_deterministic_and_input_derived(self):
        first, second = reference_offset_pair(self.tasks)
        self.assertEqual(first.tolist(), [task.inputs[0][1] for task in self.tasks])
        self.assertEqual(second.tolist(), [(value + 1) % 5 for value in first.tolist()])
        packets = encode_reference_packets(self.codec, self.tasks, first)
        for packet, task, offset in zip(packets, self.tasks, first):
            expected = self.codec.encode_value_block(task, 0, int(offset))
            torch.testing.assert_close(packet, expected)

    def test_two_mode_loss_prefers_marginal_reference_distribution(self):
        first_offsets, second_offsets = reference_offset_pair(self.tasks)
        first = encode_reference_packets(self.codec, self.tasks, first_offsets)
        second = encode_reference_packets(self.codec, self.tasks, second_offsets)
        logits = torch.randn(2, 3, 64, requires_grad=True)
        loss = two_mode_slot_cross_entropy(
            logits,
            first,
            second,
            self.codec.value_base,
            self.codec.modulus,
        )
        loss.backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_exact_legal_probability_sums_all_offsets(self):
        logits = torch.full((1, 3, 64), -1000.0)
        logits[..., self.codec.value_base:self.codec.value_base + 5] = 0.0
        log_probabilities = consistent_legal_block_log_probs(
            logits,
            self.expected[:1],
            self.codec.value_base,
            5,
        )
        statistics = legal_block_statistics(log_probabilities)
        self.assertAlmostEqual(statistics["success_probability"].item(), 5 / 125, places=6)
        self.assertAlmostEqual(statistics["effective_mode_count"].item(), 5.0, places=5)

    def test_two_mode_product_distribution_has_expected_mass_and_diversity(self):
        first_offsets, second_offsets = reference_offset_pair(self.tasks[:1])
        first = encode_reference_packets(self.codec, self.tasks[:1], first_offsets)
        second = encode_reference_packets(self.codec, self.tasks[:1], second_offsets)
        logits = torch.full((1, 3, 64), -1000.0)
        for slot in range(3):
            first_value = int(first[0, slot])
            second_value = int(second[0, slot])
            logits[0, slot, first_value] = torch.logit(torch.tensor(0.6))
            logits[0, slot, second_value] = 0.0
        log_probabilities = consistent_legal_block_log_probs(
            logits,
            self.expected[:1],
            self.codec.value_base,
            5,
        )
        statistics = legal_block_statistics(log_probabilities)
        self.assertAlmostEqual(statistics["success_probability"].item(), 0.28, places=5)
        self.assertAlmostEqual(statistics["effective_mode_count"].item(), 1.7117982, places=4)

    def test_coverage_loss_is_differentiable_and_zero_at_the_two_mode_target(self):
        first_offsets, second_offsets = reference_offset_pair(self.tasks[:1])
        first = encode_reference_packets(self.codec, self.tasks[:1], first_offsets)
        second = encode_reference_packets(self.codec, self.tasks[:1], second_offsets)
        logits = torch.full((1, 3, 64), -1000.0, requires_grad=True)
        with torch.no_grad():
            for slot in range(3):
                logits[0, slot, int(first[0, slot])] = torch.logit(torch.tensor(0.6))
                logits[0, slot, int(second[0, slot])] = 0.0
        references = torch.stack([first_offsets, second_offsets], dim=1)
        result = success_coverage_loss(
            logits,
            self.expected[:1],
            references,
            self.codec.value_base,
            5,
        )
        self.assertAlmostEqual(result.loss.item(), 0.0, places=5)
        logits.data.fill_(0.0)
        result = success_coverage_loss(
            logits,
            self.expected[:1],
            references,
            self.codec.value_base,
            5,
        )
        self.assertGreater(result.success_floor.item(), 0.0)
        result.loss.backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_sampling_matches_any_legal_offset_and_receives_requested_draws(self):
        logits = torch.randn(2, 3, 64)
        result = sample_consistent_blocks(
            logits,
            self.expected,
            self.codec.value_base,
            5,
            draws=32,
            generator=torch.Generator().manual_seed(19),
        )
        self.assertEqual(result["tokens"].shape, (32, 2, 3))
        self.assertEqual(result["success"].shape, (32, 2))
        self.assertEqual(result["successful_draws"].shape, (2,))
        self.assertTrue((result["successful_draws"] <= 32).all())


if __name__ == "__main__":
    unittest.main()
