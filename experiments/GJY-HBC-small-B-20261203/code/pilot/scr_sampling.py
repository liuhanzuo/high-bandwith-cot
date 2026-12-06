import math
import random
from dataclasses import dataclass
from statistics import NormalDist
from typing import Iterable

from scr_math import Distribution, Success, mix, nontrivial_masks

Interval = tuple[float, float]


@dataclass(frozen=True)
class CrossoverEstimate:
    trials: int
    z_hat: float
    z_interval: Interval
    successful_parent_pairs: int
    unique_crossed_blocks: int
    kappa_hat: float | None
    kappa_interval: Interval | None
    j_cross_hat: float
    j_cross_interval: Interval
    independent_triple_hat: float
    independent_triple_interval: Interval
    crossover_minus_independent_hat: float
    contrast_standard_error: float | None


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> Interval | None:
    if total == 0:
        return None
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def estimate_crossover(
    distribution: Distribution,
    success: Success,
    trials: int,
    seed: int,
    masks: Iterable[int] | None = None,
    confidence: float = 0.95,
) -> CrossoverEstimate:
    if trials < 1:
        raise ValueError("trials must be positive")
    if not distribution:
        raise ValueError("empty distribution")
    blocks = list(distribution)
    weights = [float(distribution[block]) for block in blocks]
    if any(weight < 0 for weight in weights) or not math.isclose(sum(weights), 1.0):
        raise ValueError("invalid distribution")
    width = len(blocks[0])
    mask_list = nontrivial_masks(width) if masks is None else list(masks)
    if not mask_list:
        raise ValueError("masks must be nonempty")

    rng = random.Random(seed)
    z_successes = 0
    successful_parent_pairs = 0
    cross_successes = 0
    j_cross_successes = 0
    independent_successes = 0
    contrasts: list[int] = []
    crossed_blocks = set()

    def draw_outcome(block):
        probability = float(success(block))
        if not 0 <= probability <= 1:
            raise ValueError("success probabilities must be in [0, 1]")
        return int(rng.random() < probability)

    for _ in range(trials):
        a, b, d = rng.choices(blocks, weights=weights, k=3)
        ua = draw_outcome(a)
        ub = draw_outcome(b)
        ud = draw_outcome(d)
        z_successes += ua + ub

        uc = 0
        if ua and ub:
            successful_parent_pairs += 1
            c = mix(a, b, rng.choice(mask_list))
            crossed_blocks.add(c)
            uc = draw_outcome(c)
            cross_successes += uc

        cross_outcome = ua * ub * uc
        independent_outcome = ua * ub * ud
        j_cross_successes += cross_outcome
        independent_successes += independent_outcome
        contrasts.append(cross_outcome - independent_outcome)

    z_interval = wilson_interval(z_successes, 2 * trials, confidence)
    assert z_interval is not None
    j_cross_interval = wilson_interval(j_cross_successes, trials, confidence)
    independent_interval = wilson_interval(independent_successes, trials, confidence)
    assert j_cross_interval is not None and independent_interval is not None

    if successful_parent_pairs:
        kappa_hat = 1 - cross_successes / successful_parent_pairs
        cross_interval = wilson_interval(cross_successes, successful_parent_pairs, confidence)
        assert cross_interval is not None
        kappa_interval = 1 - cross_interval[1], 1 - cross_interval[0]
    else:
        kappa_hat = None
        kappa_interval = None

    contrast_mean = sum(contrasts) / trials
    contrast_standard_error = None
    if trials > 1:
        contrast_variance = sum((value - contrast_mean) ** 2 for value in contrasts) / (trials - 1)
        contrast_standard_error = math.sqrt(contrast_variance / trials)

    return CrossoverEstimate(
        trials=trials,
        z_hat=z_successes / (2 * trials),
        z_interval=z_interval,
        successful_parent_pairs=successful_parent_pairs,
        unique_crossed_blocks=len(crossed_blocks),
        kappa_hat=kappa_hat,
        kappa_interval=kappa_interval,
        j_cross_hat=j_cross_successes / trials,
        j_cross_interval=j_cross_interval,
        independent_triple_hat=independent_successes / trials,
        independent_triple_interval=independent_interval,
        crossover_minus_independent_hat=contrast_mean,
        contrast_standard_error=contrast_standard_error,
    )
