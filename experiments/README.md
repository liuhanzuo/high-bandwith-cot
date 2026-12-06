# Qwen3-8B DAG experiments

## Qwen2.5-Math-1.5B architecture and RL results (2026-12-05)

[GJY-HBC-small-B-20261203](GJY-HBC-small-B-20261203/README.md) records seven architecture arms with outcome RL and two independent-head/compressed arms with the original cross-recombination objective. All nine completed 500 sampling steps and full GSM8K test evaluation. The archive includes raw reports, 4,500 per-step records, dev-selected versus final-checkpoint tables, training curves, data hashes, environment metadata, and the deployed source snapshot. It reports a negative comparison for the current cross objective; no accuracy-preserving speedup is established. This natural-language experiment is separate from the DAG runs below.

These JSON files are copied from `/jfs/liuhanzuo/cot-research/` after real 1×B300 jobs. They contain structured DAG results only, not natural-language reasoning or latency evidence.

## Main records

- `qwen3-8b-smoke-1129b.json`: real 8B forward/backward and macro-KV smoke; peak 15.54 GiB, mixed-cache error 0.
- `qwen3-8b-jointw20-1129.json`: frozen-backbone cold start with read weight 20; train and unseen read/write losses improve.
- `qwen3-8b-fullsft50w-1129.json`: full-parameter SFT, backbone lr 1e-6, writer lr 1e-3, reader lr 1e-4; unseen token/block accuracy reach 0.5, peak 75.78 GiB.
- `qwen3-8b-fullsft50-1129.json`: negative higher-backbone-lr control; 50-step read loss diverges.
- `qwen3-8b-sftckpt-1129.json`: metrics for the checkpoint used by REINFORCE. Its unseen block accuracy is 0, so it is a weaker initialization than the previous SFT run.
- `qwen3-8b-reinforce-1129c.json`: temperature-1 block REINFORCE controls.
- `qwen3-8b-reinforce-t02-1129.json`: temperature-0.2 controls, 20 updates and 60 blocks per arm.

## M3 negative gate

At temperature 0.2, ordinary result reward reaches evaluation `Z=0.25` and `κ=0`, but mean slot entropy drops from 1.17 to 0.43 and all three delayed-query success rates are 0. Independent and cross arms do not improve their metrics. This is query abandonment and entropy collapse, not evidence of useful high-bandwidth reasoning.

The REINFORCE reward is exact DAG block correctness with no suffix rollout. `κ=null` means no successful evaluation parent pair, not zero failure. Every arm uses three blocks per update; total block count is recorded in each arm.

Reproduce from the cluster source checkout with:

```bash
python3 scripts/qwen8b_smoke.py --model /jfs/hf/Qwen/Qwen3-8B --output RESULT.json
python3 scripts/qwen8b_coldstart.py --model /jfs/hf/Qwen/Qwen3-8B --objective joint --read-weight 20 --steps 50 --output RESULT.json
python3 scripts/qwen8b_full_sft.py --model /jfs/hf/Qwen/Qwen3-8B --steps 50 --backbone-lr 0.000001 --writer-lr 0.001 --reader-lr 0.0001 --output RESULT.json
python3 scripts/qwen8b_reinforce.py --checkpoint /jfs/liuhanzuo/cot-research/qwen3-8b-sftckpt-1129 --steps 20 --temperature 0.2 --output RESULT.json
```

Stop scaling this setup. A future attempt needs a stronger multi-query SFT initialization with nonzero held-out block success before RL, followed by the same coverage and collapse controls.
