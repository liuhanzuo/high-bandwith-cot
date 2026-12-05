import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from neural import BlockWriter, DiscretePacketReader, sample_independent, slot_cross_entropy


class TinyQwenInterfaceTest(unittest.TestCase):
    def test_tiny_qwen_forward_and_backward_through_packet_interface(self):
        torch.manual_seed(19)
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
        model = Qwen3ForCausalLM(config)
        slots = 4
        writer = BlockWriter(model.get_output_embeddings(), slots, config.hidden_size)
        reader = DiscretePacketReader(model.get_input_embeddings(), slots, config.hidden_size)

        input_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        hidden = model.model(input_ids).last_hidden_state
        logits = writer(hidden)
        self.assertEqual(logits.shape, (2, 4, slots, config.vocab_size))

        sample = sample_independent(logits[:, -1], generator=torch.Generator().manual_seed(23))
        packet_state = reader(sample.tokens)
        self.assertEqual(packet_state.shape, (2, config.hidden_size))
        continued = model.model(inputs_embeds=packet_state.unsqueeze(1)).last_hidden_state
        self.assertEqual(continued.shape, (2, 1, config.hidden_size))

        targets = torch.randint(0, config.vocab_size, (2, 4, slots))
        loss = slot_cross_entropy(logits, targets, pad_id=0) + continued.square().mean()
        loss.backward()
        self.assertIsNotNone(writer.slot_embeddings.grad)
        self.assertIsNotNone(reader.slot_embeddings.grad)
        self.assertGreater(writer.slot_embeddings.grad.abs().sum().item(), 0)
        self.assertGreater(reader.output_projection.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
