# Multi-query SFT initialization audit

**Outcome: no stable multi-query checkpoint has been obtained.** Do not use the apparent fixed-seed successes as an RL initialization.

## Subsequent v2 correction

A later source review found that this audit's `query_count` indexes different DAG prefixes, not queries revealed after a block. Its arithmetic seed schedule can also overlap the 4000 evaluation family, and batch-index offset labels are not identifiable from the prompt. The conclusions below remain a valid negative result for the old implementation, but its exact-block metric must not be interpreted as total legal-block sampling Z. Cold-start v2 corrects these definitions; see `COLDSTART_V2.md`.

## Evaluation protocol

- Three training seeds per main configuration.
- Three delayed queries per task group.
- Exact block success requires every slot to be correct.
- SFT evaluation uses the 4000 task series; independent validation uses the unseen 9000 series and both matched and unmatched offset schedules.
- The desired gate is nonzero held-out block success for every query, reproduced on independent tasks.

## Controls run

- Fixed two-group SFT, 50 steps (`mq`).
- Worst-query risk weighting, 100 steps (`mqr`).
- Resampled tasks with and without max-query risk (`mqs`, `mqn`).
- Shared DAGs across queries (`mqc`).
- 500-step/6000-block resampling (`mxl`).
- Weak-query loss weighting (`mqw`).
- Nonzero offsets to rule out the zero-offset shortcut (`mqz`).
- Slot-level target distribution matching (`mqd`).
- Higher backbone learning rate (`mxb`).
- Independent checkpoint validation (`validate-*`).

The detailed summaries are in `multi-query-initialization.json` and `multi-query-final-validation.json`.

## What looked successful but failed validation

The 303/505/606 distribution-matched runs reached per-query block accuracies `[0.125, 0.125, 0.25]` on the fixed 4000 evaluation series. On the independent 9000 series, the 303 checkpoint had zero block success in every query. The 505/606 checkpoints also failed independent coverage; matched-offset validation recovered only q0=0.125 and left q1/q2 at zero.

Higher backbone LR did not solve this: two runs reached 100% zero-block predictions, and all three had zero held-out coverage.

## Interpretation

The present SFT setup overfits specific task/offset combinations and can collapse to a constant block. Exact-block generalization is much weaker than token accuracy or loss curves suggest. More of the same hyperparameter sweeps are not justified.

Before RL, redesign the initialization curriculum rather than selecting these checkpoints: use stronger supervised intermediate-state traces, anti-collapse controls evaluated on independent tasks, and validation during training across multiple seed families. A future checkpoint is admissible only after every query is nonzero on at least two independent evaluation families.
