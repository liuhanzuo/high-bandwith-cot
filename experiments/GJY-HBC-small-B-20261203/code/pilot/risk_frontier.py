import argparse
from statistics import mean

from query_tasks import generate_query_tasks
from risk_objectives import optimize_risk
from sweep_objectives import random_logits


def risk_dominates(a, b):
    a_mean = a["coverage"]["mean_query_success"]
    b_mean = b["coverage"]["mean_query_success"]
    a_min = a["coverage"]["min_query_success"]
    b_min = b["coverage"]["min_query_success"]
    return a_mean >= b_mean and a_min >= b_min and (a_mean > b_mean or a_min > b_min)


def risk_pareto_front(records):
    return [
        record for record in records
        if not any(risk_dominates(other, record) for other in records)
    ]


def run_weight_frontier(seeds, weights, steps=500, learning_rate=0.2, modes=("mean+cvar", "survival+cvar")):
    results = {mode: [] for mode in modes}
    for seed in seeds:
        tasks = generate_query_tasks(seed=seed)
        logits = random_logits(seed + 100000)
        for mode in modes:
            for weight in weights:
                final = optimize_risk(
                    logits,
                    tasks,
                    mode,
                    steps=steps,
                    learning_rate=learning_rate,
                    cvar_weight=weight,
                )[-1]
                results[mode].append({"seed": seed, "cvar_weight": weight, **final})
    return results


def summarize_weights(items):
    weights = sorted({item["cvar_weight"] for item in items})
    summaries = []
    for weight in weights:
        selected = [item for item in items if item["cvar_weight"] == weight]
        summaries.append({
            "cvar_weight": weight,
            "mean_query_success": mean(item["coverage"]["mean_query_success"] for item in selected),
            "min_query_success": mean(item["coverage"]["min_query_success"] for item in selected),
            "effective_query_count": mean(item["coverage"]["effective_query_count"] for item in selected),
            "pass_count": sum(item["passes_coverage"] for item in selected),
            "runs": len(selected),
        })
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    parser.add_argument("--weights", default="0,0.1,0.5,1,2")
    args = parser.parse_args()
    weights = [float(value) for value in args.weights.split(",")]
    results = run_weight_frontier(
        range(100, 100 + 100 * args.seeds, 100),
        weights,
        steps=args.steps,
        learning_rate=args.learning_rate,
    )
    for mode, items in results.items():
        print(mode)
        print("weight  mean_query  min_query  effective_queries  pass")
        for summary in summarize_weights(items):
            print(
                f"{summary['cvar_weight']:.4f}  "
                f"{summary['mean_query_success']:.6f}     {summary['min_query_success']:.6f}     "
                f"{summary['effective_query_count']:.6f}            {summary['pass_count']}/{summary['runs']}"
            )


if __name__ == "__main__":
    main()
