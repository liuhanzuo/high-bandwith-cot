import unittest
from copy import deepcopy

import torch

from neural import (
    BlockWriter,
    DiscretePacketReader,
    mix_packets,
    reader_distillation_loss,
    sample_independent,
    slot_cross_entropy,
)


class BlockInterfaceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.hidden_size = 8
        self.slots = 4
        self.vocabulary = 13
        self.embedding = torch.nn.Embedding(self.vocabulary, self.hidden_size)
        self.lm_head = torch.nn.Linear(self.hidden_size, self.vocabulary, bias=False)
        self.writer = BlockWriter(self.lm_head, self.slots, self.hidden_size)
        self.reader = DiscretePacketReader(self.embedding, self.slots, self.hidden_size)

    def test_writer_uses_independent_slot_context_projections(self):
        hidden = torch.randn(2, 3, self.hidden_size)
        logits = self.writer(hidden)
        self.assertEqual(logits.shape, (2, 3, self.slots, self.vocabulary))
        self.assertIs(self.writer.lm_head, self.lm_head)
        logits.square().mean().backward()
        self.assertIsNotNone(self.writer.slot_embeddings.grad)
        self.assertGreater(self.writer.slot_embeddings.grad.abs().sum().item(), 0)
        self.assertIsNotNone(self.writer.slot_projections.grad)
        self.assertGreater(self.writer.slot_projections.grad.abs().sum().item(), 0)

    def test_slot_log_odds_differences_depend_on_the_prefix(self):
        writer = BlockWriter(self.lm_head, 2, self.hidden_size)
        with torch.no_grad():
            writer.slot_projections[1].add_(0.1 * torch.randn_like(writer.slot_projections[1]))
        first = torch.randn(4, self.hidden_size)
        second = torch.randn(4, self.hidden_size)

        def relative_log_odds(hidden):
            logits = writer(hidden)
            slot_difference = logits[:, 0] - logits[:, 1]
            return slot_difference[:, 0] - slot_difference[:, 1]

        self.assertGreater(
            (relative_log_odds(first) - relative_log_odds(second)).abs().max().item(),
            1e-4,
        )

    def test_extra_token_head_is_independent_and_trainable(self):
        writer = BlockWriter(self.lm_head, self.slots, self.hidden_size, extra_tokens=3)
        hidden = torch.randn(2, self.hidden_size)
        logits = writer(hidden)
        self.assertEqual(logits.shape, (2, self.slots, self.vocabulary))
        self.assertIsNotNone(writer.extra_lm_head)
        logits[..., -3:].sum().backward()
        self.assertGreater(writer.extra_lm_head.weight.grad.abs().sum().item(), 0)

    def test_sampling_has_independent_slot_log_probs(self):
        logits = torch.randn(2, self.slots, self.vocabulary)
        sample = sample_independent(logits, generator=torch.Generator().manual_seed(11))
        self.assertEqual(sample.tokens.shape, (2, self.slots))
        self.assertEqual(sample.slot_log_probs.shape, (2, self.slots))
        self.assertEqual(sample.entropy.shape, (2, self.slots))
        torch.testing.assert_close(sample.log_prob, sample.slot_log_probs.sum(dim=-1))

    def test_packet_mix_selects_each_specified_slot(self):
        a = torch.tensor([[1, 2, 3, 4]])
        b = torch.tensor([[9, 8, 7, 6]])
        mask = torch.tensor([[True, False, True, False]])
        self.assertEqual(mix_packets(a, b, mask).tolist(), [[1, 8, 3, 6]])

    def test_reader_is_slot_sensitive_and_ignores_padding(self):
        tokens = torch.tensor([[1, 2, 3, 4]])
        swapped = torch.tensor([[2, 1, 3, 4]])
        self.assertFalse(torch.allclose(self.reader(tokens), self.reader(swapped)))
        padded = torch.tensor([[1, 2, 0, 0]])
        other_reader = deepcopy(self.reader)
        with torch.no_grad():
            other_reader.token_embedding.weight[0] = 100
        torch.testing.assert_close(
            self.reader(padded, pad_id=0),
            other_reader(padded, pad_id=0),
        )

    def test_slot_loss_ignores_padding_values_and_logits(self):
        logits = torch.randn(2, self.slots, self.vocabulary)
        targets = torch.tensor([[1, 2, 0, 0], [3, 4, 5, 0]])
        changed_logits = logits.clone()
        changed_logits[0, 2:] = 1000
        changed_logits[1, 3] = -1000
        torch.testing.assert_close(
            slot_cross_entropy(logits, targets, pad_id=0),
            slot_cross_entropy(changed_logits, targets, pad_id=0),
        )

    def test_all_padding_has_differentiable_zero_loss(self):
        logits = torch.randn(1, self.slots, self.vocabulary, requires_grad=True)
        targets = torch.zeros(1, self.slots, dtype=torch.long)
        loss = slot_cross_entropy(logits, targets, pad_id=0)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_reader_and_distillation_receive_gradients(self):
        tokens = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        student = self.reader(tokens)
        teacher = torch.randn_like(student)
        loss = reader_distillation_loss(student, teacher)
        loss.backward()
        for parameter in self.reader.parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad)

    def test_distillation_mask_excludes_examples(self):
        student = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        teacher = student.clone()
        mask = torch.tensor([True, False])
        self.assertEqual(reader_distillation_loss(student, teacher, mask).item(), 0)


if __name__ == "__main__":
    unittest.main()
