import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from neural import (
    DagTokenCodec,
    DiscretePacketReader,
    PacketBatch,
    QwenPacketRuntime,
    structured_state_distillation,
)
from pilot.dag_tasks import generate_dag_task


class StructuredStateDistillationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(61)
        config = Qwen3Config(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            max_position_embeddings=64,
        )
        self.model = Qwen3ForCausalLM(config)
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.tasks = (
            generate_dag_task(width=2, depth=2, modulus=5, seed=61),
            generate_dag_task(width=2, depth=2, modulus=5, seed=62),
        )
        self.codec = DagTokenCodec.from_task(self.tasks[0], vocab_size=128)
        self.reader = DiscretePacketReader(self.model.get_input_embeddings(), 3, config.hidden_size)
        self.runtime = QwenPacketRuntime(self.model, self.reader)
        prompts = [self.codec.encode_prompt(task) for task in self.tasks]
        self.assertEqual(prompts[0].shape, prompts[1].shape)
        with torch.no_grad():
            self.prefix = self.runtime.encode_prefix(torch.stack(prompts))
        blocks = [
            self.codec.encode_value_block(self.tasks[0], 0, offset=2),
            self.codec.encode_value_block(self.tasks[1], 0, offset=4),
        ]
        self.packets = PacketBatch(
            torch.stack(blocks),
            torch.tensor([3, 3]),
            slots=3,
            pad_id=0,
        )

    def test_structured_distillation_shapes_and_gradients(self):
        output = structured_state_distillation(self.runtime, self.prefix, self.packets)
        self.assertEqual(output.teacher.last_hidden_state.shape, (2, 16))
        self.assertEqual(output.student.hidden_states.shape, (2, 1, 16))
        self.assertGreater(output.loss.item(), 0)
        output.loss.backward()
        self.assertIsNotNone(self.reader.slot_embeddings.grad)
        self.assertGreater(self.reader.slot_embeddings.grad.abs().sum().item(), 0)

    def test_structured_distillation_loss_decreases(self):
        optimizer = torch.optim.Adam(self.reader.parameters(), lr=0.02)
        losses = []
        for _ in range(30):
            optimizer.zero_grad()
            output = structured_state_distillation(self.runtime, self.prefix, self.packets)
            output.loss.backward()
            optimizer.step()
            losses.append(output.loss.item())
        self.assertLess(losses[-1], losses[0] * 0.5)


if __name__ == "__main__":
    unittest.main()
