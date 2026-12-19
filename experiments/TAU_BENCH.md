# τ²-bench 结果

评审：COMMUNICATE 用语义评审（网关上的 `codex-auto-review`），两臂同一评审；用户模拟器固定为 AR（DPO r1+r2）。

| 配置 | arm | 题数 | mean reward | Pass^1 |
|---|---|---:|---:|---:|
| airline 语义评审 | k2 | 50 | 0.7400 | 0.740 |
| airline 语义评审 | ar | 50 | 0.6200 | 0.620 |
| retail 语义评审 | k2 | 114 | 0.5000 | 0.500 |
| retail 语义评审 | ar | 114 | 0.5351 | 0.535 |
