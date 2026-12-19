# 题单（12-19 从 /jfs 拷进仓库）

集群上这些题单放在 `/jfs/liuhanzuo/cot-research/...`。这里是 12-19 的副本，方便在没有这个 /jfs 的机器上复现。文件里只有公开数据集的 `instance_id`，没有轨迹，也没有权重。代码里的路径仍然写死成 /jfs，换机器时要么建同样的目录，要么改下面"代码里写死的路径"列出的常量。

## 数据集（都是公开的，按原样转成 jsonl）

| 代码里的路径 | 来源 | 怎么生成 |
|---|---|---|
| `/jfs/liuhanzuo/datasets/swe-gym/swe_gym.jsonl`（`gym_box.DATA`） | HF `SWE-Gym/SWE-Gym`，2438 题 | `scripts/antiloop/prepare_tasks.py` 第 1 步：parquet 转 jsonl，测试列表存成 JSON 列表 |
| `/jfs/liuhanzuo/datasets/swebench_verified/test.jsonl`（`run_swe_agent.DATA`） | HF `princeton-nlp/SWE-bench_Verified` test，500 题 | 原样转 jsonl |
| `/jfs/liuhanzuo/datasets/swebench_test/test.jsonl`（dev 集，`--data`） | HF `princeton-nlp/SWE-bench` test，2294 题 | 原样转 jsonl；去掉 Verified 500 题后剩 1794 题 |

## SWE-Gym 题单（`antiloop/`，原位置 `/jfs/liuhanzuo/cot-research/antiloop/tasks/`）

开 thinking 的新流程（`experiments/THINK_PIPELINE.md`）用这些：

| 文件 | 题数 | 用途 |
|---|---:|---|
| `thk-gym-330.json` | 331 | 从没跑过、也不在已知无效名单里的 1438 题中，按仓库分层抽样（pandas ≤ 25%，seed 20261218）；顺序已打乱，任意前缀的仓库分布都接近整体 |
| `thk-p1-110.json` | 110 | `thk-gym-330` 的前 110 题：P1（主干要不要 DPO），有效 100 题 |
| `thk-p3-221.json` | 221 | `thk-gym-330` 第 111–331 题：P3 老师采样 |
| `thk-p1-diag40.json` | 40 | P1 的 100 道公共题里按 seed 20261219 随机抽 40 题：写 K=1 的诊断对照（none-w1th1、dpo-w1th1） |
| `thk-smoke-2.json` | 2 | 冒烟 |
| `validation_thk.json` | 331 | 上面这些题的 gold / 空补丁校验结果（`prefetch_gym.py` 写的 `antiloop/validation/<iid>.json` 里的 `valid`）：307 题有效，15 题无效，9 题没校验过。agent 只跑有效的题；换机器后要重新校验（`prefetch_gym.py`），这里只用来核对 |

更早的关 thinking 流程（和 AR keep 打平 66/100 的那条训练链，见 `experiments/TRAINING_PIPELINE.md` 第 1 部分）用这些：

- `gym1000_s20261204.json`：`prepare_tasks.py --n 1000 --seed 20261204` 抽出的 1000 题，`.info.json` 是同一次的统计，`_nosmoke` 去掉了冒烟用过的题。
- `gym_dpo1_A/B.json`、`gym_rest_A/B.json`、`gym_r2x_solvable.json`：DPO 和 rollout 各轮用的切分。
- `c2pool200.json`、`comp_check40.json`：压缩组的采样池和快速检查集。
- `smoke5.json`、`smoke_job4.json`：冒烟。

SWE-Gym 和 SWE-bench Verified 没有共同的仓库（`prepare_tasks.py` 第 2 步检查过）。

## SWE-bench 题单（`swe/`，原位置 `/jfs/liuhanzuo/cot-research/swe/`）

| 文件 | 题数 | 用途 |
|---|---:|---|
| `verified100.json` | 100 | Verified 100 题子集：thinking 模式的主比较（AR keep 66、hybrid on1 66 等）；原位置 `swe/logs/think/t100/ids.json` |
| `verified40_heldout.json` | 40 | `verified100` 里没给 th1 训练用过的 40 题（th1 用了另外 60 题的轨迹），th1 只在这 40 题上评测；原位置是 `swe/logs/think/t40h1-p0..p3/ids.json` 合并 |
| `ids_dev100.json` | 100 | dev 集：SWE-bench test 去掉 Verified，按 Verified 的仓库比例给配额（django 46、sympy 15、sphinx 9、matplotlib 7、sklearn 6、astropy 5、xarray 4、pytest 4、requests 2、pylint 2），每个仓库按 seed 20261219 打乱后取前"配额"道有效题 |
| `ids_dev100_a.json` / `_b.json` | 50 / 50 | `ids_dev100` 按序号奇偶拆成两半，给断网的 dev 基准在两张卡上并行跑 |
| `dev_pool.json` | — | dev 选题的顺序和配额（每个仓库多备 25%、至少 2 道作候补） |
| `dev_candidates.json` | 133 | 校验过的 133 道候选 |
| `dev_validation.json` | 133 | 候选的校验结果（`scripts/swe/validate_dev.py`，用 12-19 修过的评测器）：129 题有效 |

Verified 全部 500 题的 id 在 `scripts/swe/ids_500.json`。

## 代码里写死的路径（换机器时要改）

- `scripts/antiloop/gym_box.py`：`ROOT=/scratch/gym`（镜像和运行目录），`SIF_DIR`、`DATA`
- `scripts/swe/swe_box.py`：`ROOT=/scratch/swe`
- `scripts/antiloop/prefetch_gym.py`：`VALID_DIR`（校验结果）
- `scripts/antiloop/run_gym_agent.py`：`OUT`（rollouts）、`SERVE`（服务的 READY.json）
- `scripts/swe/run_swe_agent.py`：`DATA`，结果目录 `/jfs/liuhanzuo/cot-research/swe/results`
- 启动脚本 `scripts/swe/thinking_run.sh`、`scripts/antiloop/think_gym_run*.sh`：`/jfs/liuhanzuo/cot-research/...`、venv `/jfs/liuhanzuo/venvs/{a3,swebench}`、跑 agent 的机器 `hbcot-eval`（ssh 配置 `/home/.ssh/hbcot_eval_config`）

## 不在仓库里的东西

权重和检查点都在 /jfs，没有放进 git：G（`gsm8k/blocks-27b-gen-mtp-k2`）、`mtp-train/comp-swe-k2*`（包括 th1）、DPO r1/r2 LoRA。轨迹、评测结果和日志也没放进来。
