# Cold-start v2 audit

## Outcome so far

The original cold-start checkpoints remain inadmissible for RL, and the v2 pure-writer gate has now also failed. Code review and new CPU experiments identified structural problems in the original experiment; the corrected real-Qwen writer still remains near the uniform legal-block baseline. Tiny random-Qwen arms are negative controls, not evidence about Qwen3-8B capability. No stable checkpoint was selected and no further RL was run.

## External review and verified corrections

Claude and Codex were consulted independently. Claude withdrew its original `block→reader→writer→block` cycle because deployment writes the next block from the prefix hidden state, not from the reader output. It also withdrew a non-differentiable block-accuracy loss and corrected the entropy-regularizer sign. Codex independently confirmed the deployed data flow and identified additional implementation faults.

The retained and verified changes are:

1. **Independent slot contexts.** The old writer computed `W h + W e_i`; all slots shared the same context map. It cannot represent both `(a,b)` and `(b,a)` state pairs. `BlockWriter` now applies a learned hidden projection per slot before the shared Qwen `lm_head`. Sampling remains conditionally independent across slots.
2. **Deterministic, identifiable labels.** Batch-index offsets were replaced by two legal offsets derived from the input: `x0` and `(x0+1) mod 5`, with marginal weights 0.6/0.4. The ideal independent-head distribution has exact legal-block probability `Z=0.6³+0.4³=0.28` and effective successful-mode count about 1.712.
3. **True delayed queries.** The prompt no longer reveals answer requests. After the first compressed block, three queries ask for state 1, state 2, and their sum. The old `query_count` dimension represented different DAG prefixes, not delayed queries.
4. **Disjoint evaluation.** Training uses the 100000 seed interval, development uses 4000, and sealed audits use 9000/19000. The old arithmetic schedule could overlap the 4000 evaluation family.
5. **Correct success definition.** Evaluation sums the probability of all five consistent offset blocks and separately samples legal blocks. Matching one displayed reference block is no longer called total block success.
6. **Functional readback.** The functional arm passes the reader output through Qwen and then through delayed query tokens. Its loss is answer cross-entropy plus KL to the expanded teacher. The control uses last-hidden MSE. Writer inputs and writer losses are identical between arms.
7. **Differentiable coverage.** Exact legal-block log-probabilities provide a `Z≥0.20` floor and a successful-mode floor of 0.15 for each reference mode. No gradient is computed through `argmax` or exact-block accuracy.

## Oracle writer experiment

`experiments/writer-expressivity.json` trains on all 25 state pairs with one-hot oracle hidden states, fixed offset zero, 500 Adam steps, and learning rate 0.05:

| Writer | Initial exact block | Final exact block | Final loss |
|---|---:|---:|---:|
| Old shared context map | 0 | 0 | 1.0879 |
| Independent slot projections | 0 | 1.0 | 0.00173 |

The old head's measured result is below its structural upper bound; the important comparison is that the new head fits the swapped pairs exactly while the old head cannot.

## Tiny random-Qwen controls

The complete outputs are in `tiny-coldstart-comparison.json`. These runs exercise the same training and sampled-readback entry point as the 8B jobs.

| Arm | Steps | Final dev exact Z | Final sampled Z | Final min delayed-query joint success |
|---|---:|---:|---:|---:|
| Hidden MSE, initial joint loss | 100 | 0.0406 | 0.0352 | 0 |
| Functional, initial joint loss | 100 | 0.0412 | 0.0234 | 0 |
| Hidden MSE | 500 | 0.0445 | 0.0371 | 0 |
| Functional | 500 | 0.0535 | 0.0488 | 0 |
| Hidden MSE + coverage floors | 500 | 0.0548 | 0.0430 | 0 |
| Functional + coverage floors | 500 | 0.0555 | 0.0410 | 0 |
| Writer only, trainable random backbone | 500 | 0.0534 | see JSON | 0 |
| Writer only, frozen random backbone | 500 | 0.0403 | see JSON | 0 |

Functional supervision improved some teacher-forced query accuracies, but neither arm achieved stable sampled joint success. Exact coverage floors improved reference-mode conditioning more readily than absolute legal-block mass. The tiny random backbone is not a competent arithmetic teacher, so these failures motivate the pure-writer 8B gate rather than a broader tiny-model sweep.

## Initial real-Qwen optimization checks

| Setting | Steps | Final dev exact Z | Other result | Peak memory |
|---|---:|---:|---|---:|
| Full backbone, AdamW | 5 | `2.28e-10` | entropy 0.0072; severe collapse after step 0 | 145.50 GiB |
| Frozen backbone writer, AdamW | 20 | 0.0888 | oscillated down to 0.0086 at step 4; reference coverage 0 | 51.86 GiB |
| Frozen backbone writer, SGD | 50 | 0.0409 | sampled Z 0.0234; all delayed-query joint successes 0 | 51.49 GiB |
| Full backbone writer + coverage, SGD | 50 | 0.0413 | sampled Z 0.0391; reference coverage 0.75; all query joints 0 | 74.79 GiB |
| Full backbone writer, CE only, SGD | 50 | 0.0408 | sampled Z 0.0313; reference coverage 1.0; all query joints 0 | 74.79 GiB |

The full-backbone AdamW smoke is an invalid training run, not a usable scientific negative result. SGD is numerically stable but did not teach legal blocks above the uniform-five-value baseline `Z=5/5³=0.04`. Coverage floors did not improve absolute success over pure CE. The BF16 reload smoke completed successfully with zero train/audit seed overlap; it rejected the collapsed checkpoint, whose reloaded exact Z was about `8e-43`. No reader or RL claim is based on these failed runs.

The final pure-CE BF16 checkpoint audits both passed the technical reload path and failed every scientific gate:

| Sealed family | Exact Z | Sampled Z | Successful parent draws | Per-query joint success | Reference coverage |
|---|---:|---:|---:|---|---:|
| 9000 | 0.04135 | 0.03711 | 19 | `[0.03125, 0, 0.03125]` | 0.50 |
| 19000 | 0.04097 | 0.03320 | 17 | `[0, 0, 0]` | 0.875 |

Both audits have zero train/evaluation seed overlap. The 9000 family's two nonzero entries are insufficient because one query is zero and all minimum-coverage, Z, and diversity requirements fail together. The 19000 family has no successful delayed-query joint sample. These results complete the preregistered minimal experiment with a negative outcome; three-seed reader training and REINFORCE were intentionally not started.

## Real-Qwen decision order

1. Run a pure-writer Qwen3-8B smoke test, then require legal-block mass and dual-mode coverage before reader training.
2. Compare hidden-MSE and functional reader objectives with identical writer, data, optimization, and evaluation budgets.
3. Reload each saved BF16 checkpoint with `qwen8b_validate_v2.py`; audit both 9000 and 19000 series for three training seeds.
4. The initial gate requires mean exact `Z≥0.20`, every sampled delayed-query joint success at least 0.05 and nonzero, at least 90% reference-mode coverage, mean effective successful modes at least 1.5, mean slot entropy at least 0.4, and at least two successful parent draws.
5. Only a checkpoint passing both sealed audits for all three seeds can return to matched-budget REINFORCE. Otherwise save the negative result and stop; do not average away a zero query.

## Reproduction

```bash
.venv/bin/python -B scripts/writer_expressivity.py \
  --output experiments/writer-expressivity.json

python scripts/qwen8b_coldstart_v2.py \
  --model /jfs/hf/Qwen/Qwen3-8B \
  --reader-objective functional --writer-only \
  --output /jfs/liuhanzuo/cot-research/RUN.json \
  --checkpoint /jfs/liuhanzuo/cot-research/RUN

python scripts/qwen8b_validate_v2.py \
  --checkpoint /jfs/liuhanzuo/cot-research/RUN \
  --base-seed 9000 \
  --output /jfs/liuhanzuo/cot-research/RUN-validate-9000.json
```
