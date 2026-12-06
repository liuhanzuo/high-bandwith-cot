import math

from policy_gradient import FiniteProductPolicy, ValueGradient, evaluate_policy

OBJECTIVES = ("z", "independent", "cross", "survival", "contrast")


def entropy_value_gradient(logits):
    policy = FiniteProductPolicy(logits)
    values = []
    gradients = []
    for probabilities in policy.probabilities:
        entropy = -sum(probability * math.log(probability) for probability in probabilities if probability > 0)
        values.append(entropy)
        gradients.append([
            -probability * (entropy + math.log(probability)) if probability > 0 else 0.0
            for probability in probabilities
        ])
    return ValueGradient(sum(values), gradients)


def policy_metrics(logits, success):
    policy = FiniteProductPolicy(logits)
    evaluated = evaluate_policy(logits, success)
    slot_entropies = [
        -sum(probability * math.log(probability) for probability in probabilities if probability > 0)
        for probabilities in policy.probabilities
    ]
    max_probabilities = [max(probabilities) for probabilities in policy.probabilities]
    return {
        "z": evaluated["z"].value,
        "cross": evaluated["cross"].value,
        "independent": evaluated["independent"].value,
        "contrast": evaluated["contrast"].value,
        "survival": evaluated["survival"].value,
        "kappa": 1 - evaluated["survival"].value,
        "slot_entropies": slot_entropies,
        "total_slot_entropy": sum(slot_entropies),
        "mean_slot_entropy": sum(slot_entropies) / len(slot_entropies),
        "mean_max_probability": sum(max_probabilities) / len(max_probabilities),
        "max_slot_probability": max(max_probabilities),
    }


def optimize(logits, success, objective, steps, learning_rate, history=False, entropy_weight=0.0):
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective: {objective}")
    if steps < 0 or learning_rate <= 0 or entropy_weight < 0:
        raise ValueError("steps and entropy weight must be nonnegative and learning rate must be positive")
    current = [list(row) for row in logits]
    records = [dict(step=0, logits=[row[:] for row in current], **policy_metrics(current, success))]
    for step in range(1, steps + 1):
        gradient = evaluate_policy(current, success)[objective].gradient
        if entropy_weight:
            entropy_gradient = entropy_value_gradient(current).gradient
            for slot in range(len(current)):
                for token in range(len(current[slot])):
                    gradient[slot][token] += entropy_weight * entropy_gradient[slot][token]
        for slot in range(len(current)):
            for token in range(len(current[slot])):
                current[slot][token] += learning_rate * gradient[slot][token]
        if history or step == steps:
            records.append(dict(step=step, logits=[row[:] for row in current], **policy_metrics(current, success)))
    return records


def compare_objectives(logits, success, steps, learning_rate, history=False, entropy_weight=0.0):
    runs = {}
    for objective in OBJECTIVES:
        records = optimize(
            logits, success, objective, steps, learning_rate,
            history=history, entropy_weight=entropy_weight,
        )
        runs[objective] = {
            "initial": records[0],
            "final": records[-1],
            "history": records if history else None,
        }
    return runs
