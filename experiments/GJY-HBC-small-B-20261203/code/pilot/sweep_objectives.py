import argparse
import random
from statistics import mean

from dag_tasks import block_verifier, generate_dag_task
from optimization import OBJECTIVES, optimize


def random_logits(seed, slots=3, vocabulary=5):
    rng = random.Random(seed)
    return [[rng.uniform(-0.25, 0.25) for _ in range(vocabulary)] for _ in range(slots)]


def run_seed_sweep(seeds, steps=100, learning_rate=0.2, entropy_weight=0.0):
    runs = {objective: [] for objective in OBJECTIVES}
    for seed in seeds:
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=seed)
        success = block_verifier(task, 0)
        logits = random_logits(seed + 100000)
        for objective in OBJECTIVES:
            records = optimize(
                logits,
                success,
                objective,
                steps,
                learning_rate,
                entropy_weight=entropy_weight,
            )
            runs[objective].append({"seed": seed, "initial": records[0], "final": records[-1]})

    summary = {}
    for objective, items in runs.items():
        summary[objective] = {
            "initial_survival_mean": mean(item["initial"]["survival"] for item in items),
            "final_survival_mean": mean(item["final"]["survival"] for item in items),
            "final_survival_min": min(item["final"]["survival"] for item in items),
            "final_survival_max": max(item["final"]["survival"] for item in items),
            "survival_gain_mean": mean(item["final"]["survival"] - item["initial"]["survival"] for item in items),
            "final_z_mean": mean(item["final"]["z"] for item in items),
            "final_entropy_mean": mean(item["final"]["mean_slot_entropy"] for item in items),
        }
    return {"runs": runs, "summary": summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    parser.add_argument("--entropy-weight", type=float, default=0.0)
    args = parser.parse_args()
    result = run_seed_sweep(
        range(100, 100 + args.seeds),
        steps=args.steps,
        learning_rate=args.learning_rate,
        entropy_weight=args.entropy_weight,
    )
    print(f"entropy_weight={args.entropy_weight}")
    print("objective     survival_mean  survival_min  survival_max  z_mean    entropy")
    for objective, metrics in result["summary"].items():
        print(
            f"{objective:<12} {metrics['final_survival_mean']:.6f}      "
            f"{metrics['final_survival_min']:.6f}      {metrics['final_survival_max']:.6f}      "
            f"{metrics['final_z_mean']:.6f} {metrics['final_entropy_mean']:.6f}"
        )


if __name__ == "__main__":
    main()
