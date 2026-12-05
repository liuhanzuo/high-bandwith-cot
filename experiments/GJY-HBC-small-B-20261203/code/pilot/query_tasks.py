import math
from fractions import Fraction

from dag_tasks import block_verifier, generate_dag_task
from policy_gradient import FiniteProductPolicy


def generate_query_tasks(count=3, seed=100, width=2, modulus=5):
    if count < 2:
        raise ValueError("at least two delayed queries are required")
    return tuple(
        generate_dag_task(width=width, depth=1, modulus=modulus, seed=seed + 1009 * index)
        for index in range(count)
    )


def query_success_function(tasks):
    verifiers = [block_verifier(task, 0) for task in tasks]

    def success(block):
        return Fraction(sum(verifier(block) for verifier in verifiers), len(verifiers))

    return success


def per_query_success_rates(logits, tasks):
    policy = FiniteProductPolicy(logits)
    rates = []
    for task in tasks:
        verify = block_verifier(task, 0)
        rates.append(sum(
            probability * verify(block)
            for block, probability in policy.distribution.items()
        ))
    return rates


def coverage_metrics(logits, tasks, coverage_threshold=1e-4):
    rates = per_query_success_rates(logits, tasks)
    total = sum(rates)
    if total:
        normalized = [rate / total for rate in rates]
        effective_queries = math.exp(-sum(
            rate * math.log(rate) for rate in normalized if rate > 0
        ))
    else:
        effective_queries = 0.0
    return {
        "per_query_success_rates": rates,
        "mean_query_success": total / len(rates),
        "min_query_success": min(rates),
        "effective_query_count": effective_queries,
        "covered_queries": sum(rate >= coverage_threshold for rate in rates),
    }


def passes_coverage(metrics, min_query_rate=0.01, required_queries=None):
    rates = metrics["per_query_success_rates"]
    required = len(rates) if required_queries is None else required_queries
    return (
        metrics["covered_queries"] >= required
        and metrics["min_query_success"] >= min_query_rate
    )
