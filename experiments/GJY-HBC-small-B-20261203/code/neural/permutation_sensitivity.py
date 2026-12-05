import argparse
import math
import random
from statistics import mean

import torch

from .block_interface import DiscretePacketReader


def relative_permutation_gap(reader, tokens, permutation):
    with torch.no_grad():
        original = reader(tokens)
        permuted = reader(tokens[:, permutation])
        return ((permuted - original).norm() / original.norm().clamp(min=1e-12)).item()


def run_permutation_sensitivity(
    slots=8,
    hidden_size=256,
    vocab_size=1024,
    steps=100,
    batch_size=16,
    permutations=8,
    learning_rate=0.01,
    seed=91,
):
    torch.manual_seed(seed)
    generator = random.Random(seed)
    embedding = torch.nn.Embedding(vocab_size, hidden_size)
    embedding.weight.requires_grad = False
    teacher = DiscretePacketReader(embedding, slots, hidden_size)
    student = DiscretePacketReader(embedding, slots, hidden_size)
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    tokens = torch.randint(1, vocab_size, (batch_size, slots))
    with torch.no_grad():
        target = teacher(tokens)
    permutation_list = []
    for _ in range(permutations):
        permutation = list(range(slots))
        generator.shuffle(permutation)
        permutation_list.append(permutation)

    initial_gaps = [relative_permutation_gap(student, tokens, p) for p in permutation_list]
    optimizer = torch.optim.Adam(
        (parameter for parameter in student.parameters() if parameter.requires_grad),
        lr=learning_rate,
    )
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = (student(tokens) - target).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    final_gaps = [relative_permutation_gap(student, tokens, p) for p in permutation_list]
    return {
        "initial_gap_mean": mean(initial_gaps),
        "initial_gap_max": max(initial_gaps),
        "final_gap_mean": mean(final_gaps),
        "final_gap_max": max(final_gaps),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    result = run_permutation_sensitivity(steps=args.steps)
    for key, value in result.items():
        if not math.isfinite(value):
            raise ValueError(f"non-finite metric: {key}")
        print(f"{key}: {value:.8f}")


if __name__ == "__main__":
    main()
