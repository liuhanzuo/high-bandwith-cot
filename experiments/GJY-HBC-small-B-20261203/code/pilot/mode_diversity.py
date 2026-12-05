import argparse
import math
from statistics import mean

from dag_tasks import expected_layer, generate_dag_task
from frontier import run_frontier
from policy_gradient import FiniteProductPolicy


def encoded_integer_block(task, layer_index, offset):
    expected = expected_layer(task, layer_index)
    return (offset,) + tuple(
        (expected[operation.target] + offset) % task.modulus
        for operation in task.layers[layer_index]
    )


def offset_mode_masses(logits, task, layer_index=0):
    policy = FiniteProductPolicy(logits)
    return [
        policy.distribution[encoded_integer_block(task, layer_index, offset)]
        for offset in range(task.modulus)
    ]


def diversity_metrics(masses):
    total = sum(masses)
    if total == 0:
        return {
            "z": 0.0,
            "effective_mode_count": 0.0,
            "dominant_mode_share": None,
            "mode_masses": list(masses),
        }
    normalized = [mass / total for mass in masses]
    entropy = -sum(mass * math.log(mass) for mass in normalized if mass > 0)
    return {
        "z": total,
        "effective_mode_count": math.exp(entropy),
        "dominant_mode_share": max(normalized),
        "mode_masses": list(masses),
    }


def run_mode_report(seeds, steps=1000, learning_rate=0.2):
    tasks = {seed: generate_dag_task(width=2, depth=1, modulus=5, seed=seed) for seed in seeds}
    runs = run_frontier(seeds, steps=steps, learning_rate=learning_rate)
    report = {}
    for objective, items in runs.items():
        report[objective] = []
        for item in items:
            task = tasks[item["seed"]]
            metrics = diversity_metrics(offset_mode_masses(item["final"]["logits"], task))
            report[objective].append({"seed": item["seed"], **metrics})
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    args = parser.parse_args()
    report = run_mode_report(
        range(100, 100 + args.seeds),
        steps=args.steps,
        learning_rate=args.learning_rate,
    )
    print("objective     z        effective_modes  dominant_share")
    for objective, items in report.items():
        print(
            f"{objective:<12} {mean(item['z'] for item in items):.6f} "
            f"{mean(item['effective_mode_count'] for item in items):.6f}          "
            f"{mean(item['dominant_mode_share'] for item in items):.6f}"
        )


if __name__ == "__main__":
    main()
