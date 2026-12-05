import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from neural import DiscretePacketReader, QwenPacketRuntime, mix_packets


def cache_layers(cache):
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


class QwenRuntimeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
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
        self.a = torch.tensor([[4, 5, 6, 7], [7, 6, 5, 4]])
        self.b = torch.tensor([[8, 9, 10, 11], [11, 10, 9, 8]])
        self.mask = torch.tensor([[True, False, True, False], [False, True, False, True]])

    def assertCacheClose(self, actual, expected):
        self.assertEqual(actual.get_seq_length(), expected.get_seq_length())
        for (actual_keys, actual_values), (expected_keys, expected_values) in zip(
            cache_layers(actual), cache_layers(expected)
        ):
            torch.testing.assert_close(actual_keys, expected_keys)
            torch.testing.assert_close(actual_values, expected_values)

    def test_parent_branches_do_not_mutate_prefix_cache(self):
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            original = [(keys.clone(), values.clone()) for keys, values in cache_layers(prefix.cache)]
            self.runtime.extend(prefix, self.a)
            self.runtime.extend(prefix, self.b)
            self.assertEqual(prefix.sequence_length, 3)
            for (keys, values), (expected_keys, expected_values) in zip(cache_layers(prefix.cache), original):
                torch.testing.assert_close(keys, expected_keys)
                torch.testing.assert_close(values, expected_values)

    def test_mixed_branch_matches_direct_recomputation_from_prefix(self):
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            parent_a = self.runtime.extend(prefix, self.a)
            parent_b = self.runtime.extend(prefix, self.b)
            mixed = self.runtime.mix(prefix, self.a, self.b, self.mask)
            direct = self.runtime.extend(prefix, mix_packets(self.a, self.b, self.mask))
            self.assertEqual(parent_a.sequence_length, 4)
            self.assertEqual(parent_b.sequence_length, 4)
            self.assertEqual(mixed.sequence_length, 4)
            self.assertEqual(prefix.sequence_length, 3)
            torch.testing.assert_close(mixed.packet_state, direct.packet_state)
            torch.testing.assert_close(mixed.hidden_states, direct.hidden_states)
            self.assertCacheClose(mixed.cache, direct.cache)

    def test_previous_parent_rollout_cannot_change_fresh_mixed_branch(self):
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            self.runtime.extend(prefix, self.a)
            mixed = self.runtime.mix(prefix, self.a, self.b, self.mask)
            fresh_prefix = self.runtime.encode_prefix(self.input_ids)
            fresh = self.runtime.extend(fresh_prefix, mix_packets(self.a, self.b, self.mask))
            torch.testing.assert_close(mixed.hidden_states, fresh.hidden_states)
            self.assertCacheClose(mixed.cache, fresh.cache)

    def test_explicit_position_is_an_ablation_not_default_behavior(self):
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            default = self.runtime.extend(prefix, self.a)
            explicit = self.runtime.extend(
                prefix,
                self.a,
                position_ids=torch.full((2, 1), 3, dtype=torch.long),
            )
            shifted = self.runtime.extend(
                prefix,
                self.a,
                position_ids=torch.full((2, 1), 6, dtype=torch.long),
            )
            torch.testing.assert_close(default.hidden_states, explicit.hidden_states)
            self.assertFalse(torch.allclose(default.hidden_states, shifted.hidden_states))
            self.assertEqual(shifted.sequence_length, 4)
            self.assertEqual(prefix.sequence_length, 3)

    def test_macro_positions_match_teacher_with_one_physical_cache_position(self):
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            teacher = self.runtime.expand(prefix, self.a)
            student = self.runtime.extend_macro(prefix, self.a)
            explicit = self.runtime.extend(
                prefix,
                self.a,
                position_ids=teacher.next_positions.sub(1).unsqueeze(1),
            )
            torch.testing.assert_close(student.hidden_states, explicit.hidden_states)
            torch.testing.assert_close(student.next_positions, teacher.next_positions)
            self.assertEqual(student.sequence_length, 4)

            second = self.runtime.extend_macro(self.runtime.as_prefix(student), self.b)
            second_teacher = self.runtime.expand(self.runtime.as_prefix(student), self.b)
            torch.testing.assert_close(second.next_positions, second_teacher.next_positions)
            self.assertEqual(second.sequence_length, 5)
            self.assertEqual(second.next_positions.tolist(), [11, 11])

    def test_variable_macro_packets_use_valid_lengths_for_positions(self):
        tokens = torch.tensor([[4, 5, 0, 0], [7, 6, 5, 4]])
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
            branch = self.runtime.extend_macro(prefix, tokens, pad_id=0)
            self.assertEqual(branch.next_positions.tolist(), [5, 7])
            self.assertEqual(branch.sequence_length, 4)

    def test_mixed_branch_reader_receives_gradients(self):
        with torch.no_grad():
            prefix = self.runtime.encode_prefix(self.input_ids)
        mixed = self.runtime.mix(prefix, self.a, self.b, self.mask)
        mixed.hidden_states.square().mean().backward()
        self.assertIsNotNone(self.reader.slot_embeddings.grad)
        self.assertGreater(self.reader.slot_embeddings.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
