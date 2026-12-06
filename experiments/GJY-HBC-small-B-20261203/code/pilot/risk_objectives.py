import argparse
from statistics import mean

from dag_tasks import block_verifier
from policy_gradient import ValueGradient, evaluate_policy, success_rate_value_gradient
from query_tasks import coverage_metrics, generate_query_tasks, passes_coverage, query_success_function
from sweep_objectives import random_logits


def weighted_sum(objectives, weights):
    total_weight = sum(weights)
    value = sum(weight * objective.value for objective, weight in zip(objectives, weights)) / total_weight
    gradient = [
        [
            sum(weight * objective.gradient[slot][token] for objective, weight in zip(objectives, weights)) / total_weight
            for token in range(len(objectives[0].gradient[slot]))
        ]
        for slot in range(len(objectives[0].gradient))
    ]
    return ValueGradient(value, gradient)


def per_query_objectives(logits, tasks):
    return [
        success_rate_value_gradient(logits, block_verifier(task, 0))
        for task in tasks
    ]


def cvar_objective(query_objectives, alpha):
    if not 0 < alpha <= 1:
        raise ValueError("CVaR alpha must be in (0, 1]")
    ordered = sorted(query_objectives, key=lambda objective: objective.value)
    mass = alpha * len(ordered)
    remaining = mass
    selected = []
    weights = []
    for objective in ordered:
        weight = min(1.0, remaining)
        if weight <= 0:
            break
        selected.append(objective)
        weights.append(weight)
        remaining -= weight
    return weighted_sum(selected, weights)


def risk_objective(logits, tasks, mode, alpha=1 / 3, cvar_weight=0.5):
    queries = per_query_objectives(logits, tasks)
    mean_query = weighted_sum(queries, [1.0] * len(queries))
    cvar = cvar_objective(queries, alpha)
    if mode == "mean":
        return mean_query
    if mode == "cvar":
        return cvar
    if mode == "mean+cvar":
        return weighted_sum([mean_query, cvar], [1.0, cvar_weight])
    if mode == "survival":
        return evaluate_policy(logits, query_success_function(tasks))["survival"]
    if mode == "survival+cvar":
        survival = evaluate_policy(logits, query_success_function(tasks))["survival"]
        return weighted_sum([survival, cvar], [1.0, cvar_weight])
    raise ValueError(f"unknown risk objective: {mode}")


def optimize_risk(logits, tasks, mode, steps=1000, learning_rate=0.2, alpha=1 / 3, cvar_weight=0.5):
    current = [list(row) for row in logits]
    records = []
    for step in range(steps + 1):
        objective = risk_objective(current, tasks, mode, alpha, cvar_weight)
        if step == 0 or step == steps:
            coverage = coverage_metrics(current, tasks)
            records.append({
                "step": step,
                "logits": [row[:] for row in current],
                "objective_value": objective.value,
                "coverage": coverage,
                "passes_coverage": passes_coverage(coverage),
            })
        if step == steps:
            break
        for slot in range(len(current)):
            for token in range(len(current[slot])):
                current[slot][token] += learning_rate * objective.gradient[slot][token]
    return records


def run_risk_comparison(seeds, steps=1000, learning_rate=0.2, modes=("mean", "cvar", "mean+cvar", "survival", "survival+cvar")):
    results = {mode: [] for mode in modes}
    for seed in seeds:
        tasks = generate_query_tasks(seed=seed)
        logits = random_logits(seed + 100000)
        for mode in modes:
            final = optimize_risk(
                logits,
                tasks,
                mode,
                steps=steps,
                learning_rate=learning_rate,
            )[-1]
            results[mode].append({"seed": seed, **final})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    args = parser.parse_args()
    results = run_risk_comparison(
        range(100, 100 + 100 * args.seeds, 100),
        steps=args.steps,
        learning_rate=args.learning_rate,
    )
    print("mode            mean_query  min_query  effective_queries  pass")
    for mode, items in results.items():
        print(
            f"{mode:<14} "
            f"{mean(item['coverage']['mean_query_success'] for item in items):.6f}     "
            f"{mean(item['coverage']['min_query_success'] for item in items):.6f}     "
            f"{mean(item['coverage']['effective_query_count'] for item in items):.6f}            "
            f"{sum(item['passes_coverage'] for item in items)}/{len(items)}"
        )
        for item in items:
            print(" ", item["seed"], [round(rate, 6) for rate in item["coverage"]["per_query_success_rates"]])


if __name__ == "__main__":
    main()
