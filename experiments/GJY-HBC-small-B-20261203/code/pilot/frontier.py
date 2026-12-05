import argparse
from statistics import mean

from dag_tasks import block_verifier, generate_dag_task
from optimization import optimize
from sweep_objectives import random_logits


def dominates(a, b):
    return (
        a["z"] >= b["z"]
        and a["survival"] >= b["survival"]
        and a["mean_slot_entropy"] <= b["mean_slot_entropy"]
        and (
            a["z"] > b["z"]
            or a["survival"] > b["survival"]
            or a["mean_slot_entropy"] < b["mean_slot_entropy"]
        )
    )


def pareto_front(records):
    return [
        record for record in records
        if not any(dominates(other, record) for other in records)
    ]


def interpolate_at_z(history, target_z):
    candidates = []
    for record in history:
        if record["z"] == target_z:
            candidates.append(dict(record))
    for before, after in zip(history, history[1:]):
        if min(before["z"], after["z"]) <= target_z <= max(before["z"], after["z"]):
            if before["z"] == after["z"]:
                continue
            fraction = (target_z - before["z"]) / (after["z"] - before["z"])
            candidates.append({
                key: before[key] + fraction * (after[key] - before[key])
                for key in ("step", "z", "survival", "mean_slot_entropy", "cross", "kappa")
            })
    if not candidates:
        return None
    return max(candidates, key=lambda record: record["survival"])


def run_frontier(seeds, steps=1000, learning_rate=0.2, objectives=("z", "independent", "cross", "survival")):
    runs = {objective: [] for objective in objectives}
    for seed in seeds:
        task = generate_dag_task(width=2, depth=1, modulus=5, seed=seed)
        success = block_verifier(task, 0)
        logits = random_logits(seed + 100000)
        for objective in objectives:
            history = optimize(logits, success, objective, steps, learning_rate, history=True)
            runs[objective].append({
                "seed": seed,
                "history": history,
                "front": pareto_front(history),
                "final": history[-1],
            })
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    args = parser.parse_args()
    runs = run_frontier(
        range(100, 100 + args.seeds),
        steps=args.steps,
        learning_rate=args.learning_rate,
    )
    print("final")
    for objective, items in runs.items():
        print(
            objective,
            f"z={mean(item['final']['z'] for item in items):.6f}",
            f"survival={mean(item['final']['survival'] for item in items):.6f}",
            f"entropy={mean(item['final']['mean_slot_entropy'] for item in items):.6f}",
        )
    for target in (0.1, 0.25, 0.5, 0.9):
        print(f"matched z={target}")
        for objective, items in runs.items():
            matched = [interpolate_at_z(item["history"], target) for item in items]
            available = [record for record in matched if record is not None]
            if len(available) != len(items):
                print(objective, "unavailable")
                continue
            print(
                objective,
                f"survival={mean(record['survival'] for record in available):.6f}",
                f"entropy={mean(record['mean_slot_entropy'] for record in available):.6f}",
                f"step={mean(record['step'] for record in available):.1f}",
            )


if __name__ == "__main__":
    main()
