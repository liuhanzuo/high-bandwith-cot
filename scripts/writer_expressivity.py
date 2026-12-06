import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

from neural import BlockWriter


class SharedProjectionWriter(nn.Module):
    def __init__(self, lm_head: nn.Linear, slots: int, hidden_size: int):
        super().__init__()
        self.lm_head = lm_head
        self.slot_embeddings = nn.Parameter(torch.empty(slots, hidden_size))
        nn.init.normal_(self.slot_embeddings, std=0.02)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        conditioned = hidden_states.unsqueeze(-2) + self.slot_embeddings
        return nn.functional.linear(conditioned, self.lm_head.weight, self.lm_head.bias)


def oracle_states(modulus: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    states = torch.tensor([(a, b) for a in range(modulus) for b in range(modulus)])
    hidden = torch.eye(modulus * modulus)
    targets = torch.cat([torch.zeros(len(states), 1, dtype=torch.long), states], dim=1)
    return hidden, targets


def fit_writer(writer, hidden, targets, steps: int, learning_rate: float) -> dict:
    parameters = [parameter for parameter in writer.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    initial = None
    for step in range(steps + 1):
        logits = writer(hidden)
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        block_accuracy = (logits.argmax(dim=-1) == targets).all(dim=-1).float().mean().item()
        if step == 0:
            initial = {"loss": loss.item(), "block_accuracy": block_accuracy}
        if step == steps:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return {
        "initial": initial,
        "final": {"loss": loss.item(), "block_accuracy": block_accuracy},
    }


def run_experiment(seed: int = 13, steps: int = 500, learning_rate: float = 0.05) -> dict:
    torch.manual_seed(seed)
    hidden, targets = oracle_states()
    lm_head = nn.Linear(hidden.shape[1], 5, bias=False)
    lm_head.weight.requires_grad = False
    shared = SharedProjectionWriter(lm_head, 3, hidden.shape[1])
    independent = BlockWriter(lm_head, 3, hidden.shape[1])
    return {
        "seed": seed,
        "steps": steps,
        "learning_rate": learning_rate,
        "shared": fit_writer(shared, hidden, targets, steps, learning_rate),
        "independent": fit_writer(independent, hidden, targets, steps, learning_rate),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    args = parser.parse_args()
    result = run_experiment(args.seed, args.steps, args.learning_rate)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
