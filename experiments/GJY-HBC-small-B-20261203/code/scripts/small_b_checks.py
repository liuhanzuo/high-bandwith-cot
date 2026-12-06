"""CPU regression checks for the new readback paths and chunked loss."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural.text_blocks import SerialSlotWriter, collate_blocks, writer_logits
from scripts.small_b_train import LastTokenReader, PlainWriter, bounded_loss, expanded_hidden, generate


def main():
    torch.manual_seed(19)
    torch.set_num_threads(2)
    config = Qwen2Config(vocab_size=31, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         pad_token_id=0, eos_token_id=2, attention_dropout=0.0)
    model = Qwen2ForCausalLM(config).eval()
    reader = LastTokenReader(model.get_input_embeddings())
    prompts = [[3, 4, 5], [6, 7]]
    plain = PlainWriter(model.get_output_embeddings())
    for prompt in prompts:
        generated = generate(model, plain, reader, [prompt], 1, "expanded", 2, 0, 12)[0][0]
        expected = model.generate(torch.tensor([prompt]), do_sample=False, max_new_tokens=12,
                                  pad_token_id=0, eos_token_id=2)[0, len(prompt):].tolist()
        if 2 in expected:
            expected = expected[:expected.index(2)]
        assert generated == expected, (generated, expected)
    print("PASS K=1 cached decoding matches model.generate")
    for k in (2, 4):
        examples = [(prompts[0], [8, 9, 10, 11, 12, 13]), (prompts[1], [14, 15, 16])]
        batch = collate_blocks(examples, k, 2, 0, "cpu")
        hidden, valid = expanded_hidden(model, reader, batch, k)
        for row, (prompt, _) in enumerate(examples):
            for block in range(int(batch.block_counts[row])):
                prefix = prompt + batch.blocks[row, :block].flatten().tolist()
                expected = model.model(torch.tensor([prefix]), use_cache=False).last_hidden_state[0, -1]
                torch.testing.assert_close(hidden[row, block], expected, atol=1e-5, rtol=1e-5)
        writer = SerialSlotWriter(model.get_output_embeddings(), model.get_input_embeddings(),
                                  k, 32, rank=4, serial_rank=8)
        features = hidden.detach().requires_grad_(True)
        dense = F.cross_entropy(writer_logits(writer, features, batch.blocks).flatten(0, 2),
                                batch.targets.flatten(), ignore_index=-100)
        dense_gradient = torch.autograd.grad(dense, features)[0]
        chunked = bounded_loss(writer, features, batch.targets, batch.blocks, chunk_blocks=1)
        chunked_gradient = torch.autograd.grad(chunked, features)[0]
        torch.testing.assert_close(chunked, dense)
        torch.testing.assert_close(chunked_gradient, dense_gradient)
        # Cache reuse is compared with recomputing each expanded prefix from scratch.
        tokens = generate(model, writer, reader, [prompts[0]], k, "expanded", 2, 0, 12)[0][0]
        prefix = prompts[0].copy()
        reference = []
        for _ in range(12 // k):
            state = model.model(torch.tensor([prefix]), use_cache=False).last_hidden_state[:, -1]
            block = writer.greedy_block(state)[0].tolist()
            if 2 in block:
                reference.extend(block[:block.index(2)])
                break
            reference.extend(block)
            prefix.extend(block)
        assert tokens == reference, (k, tokens, reference)
        print(f"PASS K={k} expanded hidden, chunked loss/gradient and cached decoding")


if __name__ == "__main__":
    main()
