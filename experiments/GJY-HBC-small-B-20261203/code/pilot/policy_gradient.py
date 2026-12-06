import math
from dataclasses import dataclass
from itertools import product
from typing import Callable, Iterable, Sequence

from scr_math import mix, nontrivial_masks

Block = tuple[int, ...]
Success = Callable[[Block], object]
Logits = Sequence[Sequence[float]]
Gradient = list[list[float]]


@dataclass(frozen=True)
class ValueGradient:
    value: float
    gradient: Gradient


class FiniteProductPolicy:
    def __init__(self, logits: Logits):
        if not logits or not logits[0]:
            raise ValueError("logits must have at least one slot and token")
        width = len(logits[0])
        if any(len(slot) != width for slot in logits):
            raise ValueError("all slots must have the same vocabulary size")
        self.logits = tuple(tuple(float(value) for value in slot) for slot in logits)
        self.probabilities = tuple(_softmax(slot) for slot in self.logits)
        self.blocks = tuple(product(*(range(len(slot)) for slot in self.probabilities)))
        self.distribution = {
            block: math.prod(self.probabilities[slot][token] for slot, token in enumerate(block))
            for block in self.blocks
        }

    def score(self, block: Block) -> Gradient:
        if len(block) != len(self.probabilities):
            raise ValueError("block width does not match the policy")
        gradient = []
        for token, probabilities in zip(block, self.probabilities):
            row = [-probability for probability in probabilities]
            row[token] += 1
            gradient.append(row)
        return gradient


def _softmax(logits: Sequence[float]) -> tuple[float, ...]:
    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    total = sum(exponentials)
    return tuple(value / total for value in exponentials)


def _zeros(policy: FiniteProductPolicy) -> Gradient:
    return [[0.0 for _ in slot] for slot in policy.probabilities]


def _add(target: Gradient, source: Gradient, scale: float) -> None:
    for target_row, source_row in zip(target, source):
        for index, value in enumerate(source_row):
            target_row[index] += scale * value


def _combine(a: Gradient, b: Gradient, scale_a: float, scale_b: float) -> Gradient:
    return [
        [scale_a * x + scale_b * y for x, y in zip(row_a, row_b)]
        for row_a, row_b in zip(a, b)
    ]


def success_rate_value_gradient(logits: Logits, success: Success) -> ValueGradient:
    policy = FiniteProductPolicy(logits)
    z = 0.0
    gradient = _zeros(policy)
    for block, probability in policy.distribution.items():
        q = float(success(block))
        weight = probability * q
        z += weight
        _add(gradient, policy.score(block), weight)
    return ValueGradient(z, gradient)


def evaluate_policy(
    logits: Logits,
    success: Success,
    masks: Iterable[int] | None = None,
) -> dict[str, ValueGradient]:
    policy = FiniteProductPolicy(logits)
    width = len(policy.probabilities)
    mask_list = nontrivial_masks(width) if masks is None else list(masks)
    if not mask_list:
        raise ValueError("masks must be nonempty")
    q = {block: float(success(block)) for block in policy.blocks}
    if any(value < 0 or value > 1 for value in q.values()):
        raise ValueError("success probabilities must be in [0, 1]")
    scores = {block: policy.score(block) for block in policy.blocks}

    z = 0.0
    gradient_z = _zeros(policy)
    for block, probability in policy.distribution.items():
        weight = probability * q[block]
        z += weight
        _add(gradient_z, scores[block], weight)

    j_cross = 0.0
    gradient_cross = _zeros(policy)
    for a, pa in policy.distribution.items():
        if q[a] == 0:
            continue
        for b, pb in policy.distribution.items():
            parent_weight = pa * pb * q[a] * q[b] / len(mask_list)
            if parent_weight == 0:
                continue
            for mask in mask_list:
                weight = parent_weight * q[mix(a, b, mask)]
                j_cross += weight
                _add(gradient_cross, scores[a], weight)
                _add(gradient_cross, scores[b], weight)

    if z == 0:
        raise ValueError("conditional objectives are undefined when Z = 0")
    independent = z**3
    gradient_independent = [
        [3 * z * z * value for value in row]
        for row in gradient_z
    ]
    survival = j_cross / (z * z)
    gradient_survival = [
        [
            gradient_cross[slot][token] / (z * z)
            - 2 * j_cross * gradient_z[slot][token] / (z**3)
            for token in range(len(policy.probabilities[slot]))
        ]
        for slot in range(width)
    ]
    return {
        "z": ValueGradient(z, gradient_z),
        "cross": ValueGradient(j_cross, gradient_cross),
        "independent": ValueGradient(independent, gradient_independent),
        "contrast": ValueGradient(
            j_cross - independent,
            _combine(gradient_cross, gradient_independent, 1.0, -1.0),
        ),
        "survival": ValueGradient(survival, gradient_survival),
    }
