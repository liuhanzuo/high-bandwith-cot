"""Shared-offset vs per-group-offset block verifiers for success-conditioned recombination.

Shared layout (current neural verifier):   (o, s_0+o, s_1+o)            3 slots
Grouped layout (factorizable alternative): (o_0, s_0+o_0, o_1, s_1+o_1) 4 slots

The grouped verifier accepts a block iff every group (o_g, v_g) satisfies v_g = s_g + o_g.
Masks are classified as *group-respecting* (each group copied whole from one parent) or
*group-splitting*. The script reports kappa separately for both mask classes, so one can
see which part of the recombination signal depends on the verifier's structure.

Stdlib only, like the rest of ``pilot/``. The evaluator iterates successful parents only,
which is exact because zero-success parents carry zero weight.
"""
import argparse
import json
import math
import random
from itertools import product
from statistics import mean

from dag_tasks import expected_layer, generate_dag_task
from policy_gradient import FiniteProductPolicy, ValueGradient, _add, _zeros
from scr_math import mix, nontrivial_masks


def shared_layout(task, layer_index=0):
    expected = expected_layer(task, layer_index)
    states = [expected[operation.target] for operation in task.layers[layer_index]]
    groups = [tuple(range(len(states) + 1))]

    def verify(block):
        offset = block[0]
        return int(all(block[1 + i] == (s + offset) % task.modulus for i, s in enumerate(states)))

    return verify, groups


def grouped_layout(task, layer_index=0):
    expected = expected_layer(task, layer_index)
    states = [expected[operation.target] for operation in task.layers[layer_index]]
    groups = [(2 * i, 2 * i + 1) for i in range(len(states))]

    def verify(block):
        return int(all(block[2 * i + 1] == (s + block[2 * i]) % task.modulus for i, s in enumerate(states)))

    return verify, groups


def respects_groups(mask, groups):
    return all(len({(mask >> slot) & 1 for slot in group}) == 1 for group in groups)


def evaluate(logits, success, masks):
    """Exact Z, J_cross and their gradients (same definitions as policy_gradient.evaluate_policy)."""
    policy = FiniteProductPolicy(logits)
    winners = [(block, p) for block, p in policy.distribution.items() if success(block)]
    scores = {block: policy.score(block) for block, _ in winners}
    z = sum(p for _, p in winners)
    gradient_z = _zeros(policy)
    for block, p in winners:
        _add(gradient_z, scores[block], p)
    j_cross = 0.0
    gradient_cross = _zeros(policy)
    for a, pa in winners:
        for b, pb in winners:
            survived = sum(success(mix(a, b, mask)) for mask in masks) / len(masks)
            weight = pa * pb * survived
            if weight:
                j_cross += weight
                _add(gradient_cross, scores[a], weight)
                _add(gradient_cross, scores[b], weight)
    return ValueGradient(z, gradient_z), ValueGradient(j_cross, gradient_cross)


def objective_gradient(objective, z, cross):
    if objective == "z":
        return z.gradient
    if objective == "cross":
        return cross.gradient
    if objective == "survival":
        return [
            [gc / z.value ** 2 - 2 * cross.value * gz / z.value ** 3 for gc, gz in zip(row_c, row_z)]
            for row_c, row_z in zip(cross.gradient, z.gradient)
        ]
    raise ValueError(objective)


def group_offset_effective_counts(logits, groups):
    policy = FiniteProductPolicy(logits)
    counts = []
    for group in groups:
        probabilities = policy.probabilities[group[0]]
        entropy = -sum(p * math.log(p) for p in probabilities if p > 0)
        counts.append(math.exp(entropy))
    return counts


def metrics(logits, success, groups):
    width = len(logits)
    masks = nontrivial_masks(width)
    respecting = [m for m in masks if respects_groups(m, groups)]
    splitting = [m for m in masks if not respects_groups(m, groups)]
    z, cross_all = evaluate(logits, success, masks)
    result = {"z": z.value, "kappa_all": 1 - cross_all.value / z.value ** 2 if z.value else None}
    for name, subset in (("respecting", respecting), ("splitting", splitting)):
        if subset and z.value:
            _, cross = evaluate(logits, success, subset)
            result[f"kappa_{name}"] = 1 - cross.value / z.value ** 2
        else:
            result[f"kappa_{name}"] = None
    result["mask_counts"] = {"respecting": len(respecting), "splitting": len(splitting)}
    result["offset_slot_effective_counts"] = group_offset_effective_counts(logits, groups)
    policy = FiniteProductPolicy(logits)
    result["mean_slot_entropy"] = mean(
        -sum(p * math.log(p) for p in probabilities if p > 0) for probabilities in policy.probabilities
    )
    winners = [p for block, p in policy.distribution.items() if success(block)]
    total = sum(winners)
    result["effective_successful_blocks"] = (
        math.exp(-sum(p / total * math.log(p / total) for p in winners if p > 0)) if total else 0.0
    )
    return result


def optimize(logits, success, groups, objective, steps, learning_rate):
    current = [list(row) for row in logits]
    masks = nontrivial_masks(len(current))
    for _ in range(steps):
        z, cross = evaluate(current, success, masks)
        gradient = objective_gradient(objective, z, cross)
        for slot, row in enumerate(gradient):
            for token, value in enumerate(row):
                current[slot][token] += learning_rate * value
    return current


def run(seeds, steps, learning_rate, objectives=("z", "cross", "survival")):
    report = {}
    for layout_name, layout in (("shared", shared_layout), ("grouped", grouped_layout)):
        report[layout_name] = {}
        for objective in objectives:
            items = []
            for seed in seeds:
                task = generate_dag_task(width=2, depth=1, modulus=5, seed=seed)
                success, groups = layout(task)
                rng = random.Random(seed + 100000)
                slots = 3 if layout_name == "shared" else 4
                logits = [[rng.uniform(-0.25, 0.25) for _ in range(5)] for _ in range(slots)]
                final = optimize(logits, success, groups, objective, steps, learning_rate)
                items.append({"seed": seed, "initial": metrics(logits, success, groups),
                              "final": metrics(final, success, groups)})
            report[layout_name][objective] = items
    return report


def summarize(report):
    summary = {}
    for layout, by_objective in report.items():
        for objective, items in by_objective.items():
            finals = [item["final"] for item in items]

            def avg(key):
                values = [f[key] for f in finals if f[key] is not None]
                return mean(values) if values else None

            summary[f"{layout}/{objective}"] = {
                "z": avg("z"),
                "kappa_all": avg("kappa_all"),
                "kappa_respecting": avg("kappa_respecting"),
                "kappa_splitting": avg("kappa_splitting"),
                "mean_slot_entropy": avg("mean_slot_entropy"),
                "effective_successful_blocks": avg("effective_successful_blocks"),
                "mask_counts": finals[0]["mask_counts"],
            }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = run(list(range(args.seeds)), args.steps, args.learning_rate)
    result = {"args": vars(args), "summary": summarize(report), "runs": report}
    text = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(text + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
