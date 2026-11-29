# High-Bandwidth CoT

Research codebase for **success-conditioned recombination**: training discrete chain-of-thought blocks so that tokens produced by independent output heads remain useful when read back as a compressed block.

**Current status:** exact finite-policy experiments only. No Transformer has been trained, and no wall-clock speedup, KV-cache reduction, or 8× acceleration has been demonstrated.

## What is here

- `proposal/CURRENT_PROPOSAL.md` — updated research proposal, evidence, limitations, and next gates.
- `proposal/IDEA_04.md` — original generated idea card.
- `proposal/IDEA_04_readable.md` — readable explanation of the original card.
- `proposal/IDEAS_04.json` — structured proposal and reading evidence.
- `proposal/SEARCH_LOG.md` — original literature-search log.
- `pilot/` — dependency-free Python experiments and tests.

## Main findings so far

1. The core identities are exact and tested: unconditioned crossover preserves a product distribution, while success conditioning introduces a new signal; `J_cross = Z²(1−κ)`.
2. Exact policy gradients match finite differences, including the rule that a deterministic mixed child must not receive a separate `log π(C)` term.
3. Normalized recombination can greatly accelerate early optimization on sparse-success DAG tasks.
4. With a longer budget, ordinary result RL also reaches perfect crossover success and higher task success. The present evidence supports an **optimization benefit**, not a new asymptotic capability.
5. Entropy matching and mode diagnostics expose collapse: both ordinary RL and recombination can pass by retaining only one valid encoding.
6. Delayed-query tasks reveal discarded queries that average reward hides. CVaR objectives improve coverage at the cost of mean performance.

## Run

Requires Python 3.10+; the pilot uses only the standard library.

```bash
python3 -B -m unittest discover -s pilot -p 'test_*.py' -v
```

Reproduce selected experiments:

```bash
python3 -B pilot/compare_objectives.py --steps 100 --learning-rate 0.2
python3 -B pilot/sweep_objectives.py --seeds 8 --steps 100 --learning-rate 0.2
python3 -B pilot/frontier.py --seeds 4 --steps 1000 --learning-rate 0.2
python3 -B pilot/query_comparison.py --seeds 2 --steps 1000 --learning-rate 0.2
python3 -B pilot/risk_objectives.py --seeds 2 --steps 1000 --learning-rate 0.2
```

## Next decision gate

Do not scale directly to large-model RL. First require a multi-prefix, delayed-query experiment where recombination beats matched-budget controls without reducing query coverage or collapsing to one valid representation. Only then is a small neural pilot justified.
