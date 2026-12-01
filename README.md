# High-Bandwidth CoT

Research codebase for **success-conditioned recombination**: training discrete chain-of-thought blocks so that tokens produced by independent output heads remain useful when read back as a compressed block.

**Current status:** finite-policy experiments, tiny random Qwen3 tests, and real Qwen3-8B smoke/cold-start/full-parameter DAG SFT have run. Block-level REINFORCE triggered the M3 negative gate: ordinary reward abandoned all delayed queries while cross/independent arms did not learn. The follow-up audit found a shared-context writer bottleneck, unidentifiable offset labels, and evaluation overlap. Cold-start v2 fixed those definitions, but the real-Qwen pure-writer gate still failed: stable SGD runs remained at the uniform legal-block baseline (`Z≈0.04`) with zero delayed-query joint success. No stable multi-query checkpoint, wall-clock speedup, KV-cache reduction, natural-language reasoning gain, or 8× acceleration has been demonstrated.

## What is here

- `HANDOFF.md` — current project handoff, including the cold-start v2 negative result, cluster paths, reproduction commands, and RL gates.
- `proposal/CURRENT_PROPOSAL.md` — updated research proposal, evidence, limitations, and next gates.
- `proposal/IMPLEMENTATION_PLAN.md` — staged Qwen3-8B implementation and verification gates.
- `proposal/IDEA_04.md` — original generated idea card.
- `proposal/IDEA_04_readable.md` — readable explanation of the original card.
- `proposal/IDEAS_04.json` — structured proposal and reading evidence.
- `proposal/SEARCH_LOG.md` — original literature-search log.
- `pilot/` — dependency-free Python experiments and tests.
- `neural/` — PyTorch block writer/reader, Qwen packet/KV branching, variable-length teacher, DAG codec and embedding resize, structured distillation, and tiny random Qwen3 tests.
- `scripts/` — real-Qwen training/validation and cold-start v2 comparisons; `qwen8b_coldstart_v2.py` uses deterministic dual-mode labels and true delayed queries, while `qwen8b_validate_v2.py` reloads BF16 checkpoints and measures exact and sampled legal-block success.
- `experiments/` — real Qwen3-8B DAG result JSON, reproduction commands, the M3 negative-gate analysis, and the cold-start v2 audit.

## Main findings so far

1. The core identities are exact and tested: unconditioned crossover preserves a product distribution, while success conditioning introduces a new signal; `J_cross = Z²(1−κ)`.
2. Exact policy gradients match finite differences, including the rule that a deterministic mixed child must not receive a separate `log π(C)` term.
3. Normalized recombination can greatly accelerate early optimization on sparse-success DAG tasks.
4. With a longer budget, ordinary result RL also reaches perfect crossover success and higher task success. The present evidence supports an **optimization benefit**, not a new asymptotic capability.
5. Entropy matching and mode diagnostics expose collapse: both ordinary RL and recombination can pass by retaining only one valid encoding.
6. Delayed-query tasks reveal discarded queries that average reward hides. CVaR objectives improve coverage at the cost of mean performance.
7. In two finite query groups, recombination plus a large CVaR weight retained full coverage with higher mean success than mean-plus-CVaR; this is a preliminary combination signal, not a confirmed independent contribution.

## Run

Requires Python 3.10+; the pilot uses only the standard library.

```bash
python3 -B -m unittest discover -s pilot -p 'test_*.py' -v
```

For the neural interface tests, create an isolated CPU test environment (the B300 training image supplies its own GPU PyTorch):

```bash
uv venv .venv
uv pip install --python .venv/bin/python torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python transformers==5.24.1
.venv/bin/python -B -m unittest discover -s neural -p 'test_*.py' -v
```

Reproduce selected experiments:

```bash
python3 -B pilot/compare_objectives.py --steps 100 --learning-rate 0.2
python3 -B pilot/sweep_objectives.py --seeds 8 --steps 100 --learning-rate 0.2
python3 -B pilot/frontier.py --seeds 4 --steps 1000 --learning-rate 0.2
python3 -B pilot/query_comparison.py --seeds 2 --steps 1000 --learning-rate 0.2
python3 -B pilot/risk_objectives.py --seeds 2 --steps 1000 --learning-rate 0.2
python3 -B pilot/risk_frontier.py --seeds 2 --steps 1000 --learning-rate 0.2 --weights 0,0.5,2
```

## Neural backbone

The first neural backbone is `Qwen/Qwen3-8B`. Every training and architecture control must start from the same checkpoint. The initial cluster target is one 8×B300 node, with forward/backward smoke tests before selecting the full-parameter parallelism and checkpointing setup.

## Next decision gate

Do not resume large-model RL from the old checkpoints. Cold-start v2 must first demonstrate exact and sampled legal-block success, three covered delayed queries, and at least two successful encoding modes on two disjoint held-out DAG families for three seeds. The hidden-MSE and functional-readback arms must pass this gate after checkpoint reload; otherwise record the failure and stop rather than averaging away zero queries or selecting a lucky seed. See `experiments/COLDSTART_V2.md`.
