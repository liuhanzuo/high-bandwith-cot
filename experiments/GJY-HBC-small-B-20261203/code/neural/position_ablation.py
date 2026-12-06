import argparse
from copy import deepcopy

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from .block_interface import DiscretePacketReader, reader_distillation_loss
from .qwen_runtime import QwenPacketRuntime


def run_position_ablation(
    k_values=(1, 2, 4, 8),
    steps=30,
    prefix_length=64,
    hidden_size=256,
    head_dim=128,
    learning_rate=0.01,
    seed=81,
):
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        max_position_embeddings=4096,
    )
    model = Qwen3ForCausalLM(config)
    for parameter in model.parameters():
        parameter.requires_grad = False
    input_ids = torch.randint(1, config.vocab_size, (2, prefix_length))
    results = []

    for slots in k_values:
        tokens = torch.randint(1, config.vocab_size, (2, slots))
        base_reader = DiscretePacketReader(model.get_input_embeddings(), slots, hidden_size)
        base_runtime = QwenPacketRuntime(model, base_reader)
        with torch.no_grad():
            prefix = base_runtime.encode_prefix(input_ids)
            teacher = base_runtime.expand(prefix, tokens)
        default_reader = DiscretePacketReader(model.get_input_embeddings(), slots, hidden_size)
        aligned_reader = deepcopy(default_reader)
        position_ids = torch.full((2, 1), prefix_length + slots - 1, dtype=torch.long)

        losses = {}
        for name, reader, positions in (
            ("default", default_reader, None),
            ("aligned", aligned_reader, position_ids),
        ):
            runtime = QwenPacketRuntime(model, reader)
            optimizer = torch.optim.Adam(
                (parameter for parameter in reader.parameters() if parameter.requires_grad),
                lr=learning_rate,
            )
            history = []
            for _ in range(steps):
                optimizer.zero_grad()
                student = runtime.extend(prefix, tokens, position_ids=positions)
                loss = reader_distillation_loss(
                    student.hidden_states[:, -1],
                    teacher.hidden_states[:, -1],
                )
                loss.backward()
                optimizer.step()
                history.append(loss.item())
            losses[name] = history
        results.append({
            "slots": slots,
            "default_initial": losses["default"][0],
            "default_final": losses["default"][-1],
            "aligned_initial": losses["aligned"][0],
            "aligned_final": losses["aligned"][-1],
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--prefix-length", type=int, default=64)
    parser.add_argument("--slots", default="1,2,4,8")
    args = parser.parse_args()
    results = run_position_ablation(
        tuple(int(value) for value in args.slots.split(",")),
        steps=args.steps,
        prefix_length=args.prefix_length,
    )
    print("slots  default_initial  default_final  aligned_initial  aligned_final")
    for result in results:
        print(
            f"{result['slots']:<5}  {result['default_initial']:.8f}       "
            f"{result['default_final']:.8f}      {result['aligned_initial']:.8f}       "
            f"{result['aligned_final']:.8f}"
        )


if __name__ == "__main__":
    main()
