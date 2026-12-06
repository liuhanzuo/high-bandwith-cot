import argparse
from statistics import mean

from optimization import optimize
from query_tasks import coverage_metrics, generate_query_tasks, passes_coverage, query_success_function
from sweep_objectives import random_logits


def run_query_comparison(seeds, steps=1000, learning_rate=0.2):
    results = {"z": [], "survival": []}
    for seed in seeds:
        tasks = generate_query_tasks(seed=seed)
        success = query_success_function(tasks)
        logits = random_logits(seed + 100000)
        for objective in results:
            final = optimize(logits, success, objective, steps, learning_rate)[-1]
            coverage = coverage_metrics(final["logits"], tasks)
            results[objective].append({
                "seed": seed,
                "final": final,
                "coverage": coverage,
                "passes_coverage": passes_coverage(coverage),
            })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    args = parser.parse_args()
    results = run_query_comparison(
        range(100, 100 + 100 * args.seeds, 100),
        steps=args.steps,
        learning_rate=args.learning_rate,
    )
    print("objective     z        survival  min_query  effective_queries  pass")
    for objective, items in results.items():
        print(
            f"{objective:<12} "
            f"{mean(item['final']['z'] for item in items):.6f} "
            f"{mean(item['final']['survival'] for item in items):.6f}  "
            f"{mean(item['coverage']['min_query_success'] for item in items):.6f}     "
            f"{mean(item['coverage']['effective_query_count'] for item in items):.6f}            "
            f"{sum(item['passes_coverage'] for item in items)}/{len(items)}"
        )
        for item in items:
            print(" ", item["seed"], [round(rate, 6) for rate in item["coverage"]["per_query_success_rates"]])


if __name__ == "__main__":
    main()
