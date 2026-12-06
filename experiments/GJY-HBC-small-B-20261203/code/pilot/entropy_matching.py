import argparse
from statistics import mean

from dag_tasks import block_verifier, generate_dag_task
from diagnostics import required_slot_sensitivities, success_information_by_slot
from optimization import optimize
from sweep_objectives import random_logits


def calibrate_entropy(
    logits,
    success,
    objective,
    target_entropy,
    steps=100,
    learning_rate=0.2,
    upper_weight=2.0,
    tolerance=0.005,
    max_iterations=12,
):
    cache = {}
    initial = optimize(logits, success, objective, 0, learning_rate)[0]

    def evaluate(weight):
        if weight not in cache:
            cache[weight] = optimize(
                logits,
                success,
                objective,
                steps,
                learning_rate,
                entropy_weight=weight,
            )[-1]
        return cache[weight]

    lower = 0.0
    upper = upper_weight
    lower_record = evaluate(lower)
    upper_record = evaluate(upper)
    if not lower_record["mean_slot_entropy"] <= target_entropy <= upper_record["mean_slot_entropy"]:
        raise ValueError("target entropy is outside the calibrated range")

    for _ in range(max_iterations):
        middle = (lower + upper) / 2
        record = evaluate(middle)
        if abs(record["mean_slot_entropy"] - target_entropy) <= tolerance:
            break
        if record["mean_slot_entropy"] < target_entropy:
            lower = middle
        else:
            upper = middle
        if upper - lower < 1e-4:
            break

    weight, final = min(
        cache.items(),
        key=lambda item: abs(item[1]["mean_slot_entropy"] - target_entropy),
    )
    return {
        "objective": objective,
        "target_entropy": target_entropy,
        "entropy_weight": weight,
        "entropy_error": final["mean_slot_entropy"] - target_entropy,
        "initial": initial,
        "final": final,
        "evaluations": len(cache),
    }


def run_matched_sweep(seeds, steps=100, learning_rate=0.2, tolerance=0.005):
    items = []
    for seed in seeds:
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=seed)
        success = block_verifier(task, 0)
        logits = random_logits(seed + 100000)
        baseline = optimize(logits, success, "z", steps, learning_rate)
        matched = calibrate_entropy(
            logits,
            success,
            "survival",
            baseline[-1]["mean_slot_entropy"],
            steps=steps,
            learning_rate=learning_rate,
            tolerance=tolerance,
        )
        final = matched["final"]
        matched["required_slot_sensitivities"] = required_slot_sensitivities(final["logits"], success)
        matched["success_information_by_slot"] = success_information_by_slot(final["logits"], success)
        matched["baseline"] = baseline[-1]
        items.append(matched)
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    args = parser.parse_args()
    items = run_matched_sweep(
        range(100, 100 + args.seeds),
        steps=args.steps,
        learning_rate=args.learning_rate,
    )
    print("seed  weight   baseline_H  matched_H  error      survival  z        MI_total")
    for seed, item in zip(range(100, 100 + args.seeds), items):
        final = item["final"]
        print(
            f"{seed}    {item['entropy_weight']:.6f}  "
            f"{item['baseline']['mean_slot_entropy']:.6f}    {final['mean_slot_entropy']:.6f}  "
            f"{item['entropy_error']:+.6f}  {final['survival']:.6f}  {final['z']:.6f}  "
            f"{sum(item['success_information_by_slot']):.6f}"
        )
    print(
        "means:",
        f"survival={mean(item['final']['survival'] for item in items):.6f}",
        f"entropy={mean(item['final']['mean_slot_entropy'] for item in items):.6f}",
        f"abs_error={mean(abs(item['entropy_error']) for item in items):.6f}",
    )


if __name__ == "__main__":
    main()
