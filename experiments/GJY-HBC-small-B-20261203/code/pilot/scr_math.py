from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import Callable, Iterable, Mapping, Sequence

Block = tuple[int, ...]
Distribution = Mapping[Block, Fraction]
Success = Callable[[Block], Fraction]


@dataclass(frozen=True)
class CrossoverStats:
    z: Fraction
    j_cross: Fraction
    kappa: Fraction
    independent_triple: Fraction
    crossover_minus_independent: Fraction


def _fraction(value: object) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(value)


def _validate_distribution(distribution: Distribution) -> None:
    if not distribution:
        raise ValueError("empty distribution")
    if any(p < 0 for p in distribution.values()):
        raise ValueError("negative probability")
    if sum(distribution.values(), Fraction(0)) != 1:
        raise ValueError("probabilities must sum to one")
    widths = {len(block) for block in distribution}
    if len(widths) != 1:
        raise ValueError("blocks must have a common width")


def product_distribution(slot_probabilities: Sequence[Sequence[object]]) -> dict[Block, Fraction]:
    if not slot_probabilities:
        raise ValueError("at least one slot is required")
    slots = [[_fraction(p) for p in slot] for slot in slot_probabilities]
    for slot in slots:
        if not slot or any(p < 0 for p in slot) or sum(slot, Fraction(0)) != 1:
            raise ValueError("each slot must be a normalized nonnegative distribution")
    return {
        block: product_probability(block, slots)
        for block in product(*(range(len(slot)) for slot in slots))
    }


def product_probability(block: Block, slots: Sequence[Sequence[Fraction]]) -> Fraction:
    probability = Fraction(1)
    for token, slot in zip(block, slots):
        probability *= slot[token]
    return probability


def nontrivial_masks(width: int) -> list[int]:
    if width < 2:
        raise ValueError("crossover requires at least two slots")
    return list(range(1, (1 << width) - 1))


def mix(a: Block, b: Block, mask: int) -> Block:
    if len(a) != len(b):
        raise ValueError("parent blocks must have the same width")
    if mask < 0 or mask >= (1 << len(a)):
        raise ValueError("mask does not match the block width")
    return tuple(a[i] if (mask >> i) & 1 else b[i] for i in range(len(a)))


def expectation(distribution: Distribution, value: Callable[[Block], object]) -> Fraction:
    _validate_distribution(distribution)
    return sum((p * _fraction(value(block)) for block, p in distribution.items()), Fraction(0))


def success_conditioned_distribution(
    distribution: Distribution, success: Success
) -> dict[Block, Fraction]:
    z = expectation(distribution, success)
    if z == 0:
        raise ValueError("success conditioning is undefined when Z = 0")
    return {
        block: p * _fraction(success(block)) / z
        for block, p in distribution.items()
        if success(block) != 0
    }


def unconditioned_crossover_distribution(
    distribution: Distribution, mask: int
) -> dict[Block, Fraction]:
    _validate_distribution(distribution)
    mixed: dict[Block, Fraction] = {}
    for a, pa in distribution.items():
        for b, pb in distribution.items():
            c = mix(a, b, mask)
            mixed[c] = mixed.get(c, Fraction(0)) + pa * pb
    _validate_distribution(mixed)
    return mixed


def crossover_stats(
    distribution: Distribution,
    success: Success,
    masks: Iterable[int] | None = None,
) -> CrossoverStats:
    _validate_distribution(distribution)
    width = len(next(iter(distribution)))
    mask_list = nontrivial_masks(width) if masks is None else list(masks)
    if not mask_list or any(mask <= 0 or mask >= (1 << width) - 1 for mask in mask_list):
        raise ValueError("masks must be nonempty and nontrivial")

    z = expectation(distribution, success)
    if z == 0:
        raise ValueError("kappa is undefined when Z = 0")

    j_cross = Fraction(0)
    for a, pa in distribution.items():
        qa = _fraction(success(a))
        if qa == 0:
            continue
        for b, pb in distribution.items():
            parent_weight = pa * pb * qa * _fraction(success(b))
            if parent_weight == 0:
                continue
            mixed_success = sum(
                (_fraction(success(mix(a, b, mask))) for mask in mask_list),
                Fraction(0),
            ) / len(mask_list)
            j_cross += parent_weight * mixed_success

    kappa = 1 - j_cross / (z * z)
    independent_triple = z**3
    return CrossoverStats(
        z=z,
        j_cross=j_cross,
        kappa=kappa,
        independent_triple=independent_triple,
        crossover_minus_independent=j_cross - independent_triple,
    )
