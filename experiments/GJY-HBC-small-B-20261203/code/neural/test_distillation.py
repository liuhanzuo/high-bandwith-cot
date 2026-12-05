import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from neural import (
    DiscretePacketReader,
    QwenPacketRuntime,
    functional_response_distillation_loss,
    reader_distillation_loss,
)


class ExpandedTeacherTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        config = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            max_position_embeddings=64,
        )
        self.model = Qwen3ForCausalLM(config)
        self.reader = DiscretePacketReader(self.model.get_input_embeddings(), 4, config.hidden_size)
        self.runtime = QwenPacketRuntime(self.model, self.reader)
        self.input_ids = torch.tensor([[1, 2, 3], [3, 2, 1]])
        self.tokens = torch.tensor([[4, 5, 6, 7], [7, 6, 5, 4]])

    def test_expanded_teacher_and_compressed_student_have_expected_positions(self):
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            teacher = self.runtime.expand(prefix, self.tokens, pad_id=0)
            student = self.runtime.extend(prefix, self.tokens, pad_id=0)
            self.assertEqual(teacher.hidden_states.shape, (2, 4, 16))
            self.assertEqual(student.hidden_states.shape, (2, 1, 16))
            self.assertEqual(teacher.sequence_length, 7)
            self.assertEqual(student.sequence_length, 4)
            self.assertEqual(prefix.sequence_length, 3)

    def test_expanded_teacher_rejects_silent_padding(self):
        partial = torch.tensor([[4, 5, 0, 0], [7, 6, 5, 4]])
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            with self.assertRaises(ValueError):
                self.runtime.expand(prefix, partial, pad_id=0)

    def test_variable_teacher_matches_individual_expanded_sequences(self):
        tokens = torch.tensor([[4, 5, 0, 0], [7, 6, 5, 4]])
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            teacher = self.runtime.expand_variable(prefix, tokens, [2, 4], pad_id=0)
            first_prefix = self.runtime.encode_prefix(self.input_ids[:1])
            second_prefix = self.runtime.encode_prefix(self.input_ids[1:])
            first = self.runtime.expand(first_prefix, tokens[:1, :2])
            second = self.runtime.expand(second_prefix, tokens[1:, :4])
            torch.testing.assert_close(teacher.last_hidden_state[0], first.hidden_states[0, -1])
            torch.testing.assert_close(teacher.last_hidden_state[1], second.hidden_states[0, -1])
            self.assertEqual([branch.sequence_length for branch in teacher.branches], [5, 7])
            self.assertEqual(prefix.sequence_length, 3)

    def test_variable_length_distillation_reduces_loss(self):
        tokens = torch.tensor([[4, 5, 0, 0], [7, 6, 5, 4]])
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            teacher = self.runtime.expand_variable(prefix, tokens, [2, 4], pad_id=0)
        optimizer = torch.optim.Adam(self.reader.parameters(), lr=0.02)
        losses = []
        for _ in range(30):
            optimizer.zero_grad()
            student = self.runtime.extend(prefix, tokens, pad_id=0)
            loss = reader_distillation_loss(student.hidden_states[:, -1], teacher.last_hidden_state)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0] * 0.5)

    def test_frozen_backbone_reader_distillation_reduces_loss(self):
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            teacher = self.runtime.expand(prefix, self.tokens, pad_id=0)
        optimizer = torch.optim.Adam(self.reader.parameters(), lr=0.02)
        losses = []
        for _ in range(30):
            optimizer.zero_grad()
            student = self.runtime.extend(prefix, self.tokens, pad_id=0)
            loss = reader_distillation_loss(
                student.hidden_states[:, -1],
                teacher.hidden_states[:, -1],
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0] * 0.5)


class FunctionalResponseLossTest(unittest.TestCase):
    def test_answer_and_teacher_losses_train_student_response(self):
        student = torch.randn(2, 3, 32, requires_grad=True)
        teacher = torch.randn(2, 3, 32)
        answers = torch.tensor([[20, 21, 22], [23, 24, 20]])
        result = functional_response_distillation_loss(
            student,
            teacher,
            answers,
            value_base=20,
            modulus=5,
        )
        result.loss.backward()
        self.assertGreater(student.grad.abs().sum().item(), 0)
        self.assertGreaterEqual(result.answer_cross_entropy.item(), 0)
        self.assertGreaterEqual(result.teacher_kl.item(), 0)


if __name__ == "__main__":
    unittest.main()
