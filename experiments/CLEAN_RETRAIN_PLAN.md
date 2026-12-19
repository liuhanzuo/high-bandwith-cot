# 干净重训"读"的部分：数据和训练方案（草案，2026-12-18，待用户定）

起因：th1（`mtp-train/comp-swe-k2-th1`）的训练轨迹来自 Verified 100 题里的 60 题。它在留出的 40 题上把每次调用的长度拉回到 keep 水平（39 题时 th1 / hybrid on1 = 0.46 [0.37, 0.57]），但没法在这 100 题或 Verified-500 上干净地评。用户："要用更干净的数据和训练方式从新训一次得到这个模型"。

## 1. 要回答的问题

1. 一个**从没见过 SWE-bench 测试集**的模型（下称 th2），开 thinking 时每次调用的长度能不能同样拉回 keep 水平。能，说明 th1 的效果不是靠见过同一批题。
2. 它的解出率能不能和 AR keep 持平。th1 在 39 题上解出 24，AR keep 27，40 题太少，判断不了。
3. （可选）同一个模型能不能也用在不开 thinking 的设置上，替代 on1。

## 2. "干净"的定义（先写下来）

- 训练数据里不出现任何 SWE-bench 测试集的题（Verified 和完整 test 集都不进训练）。
- 选模型（超参、checkpoint、要不要做下一轮）只看 dev。dev 和 Verified 不重合。
- 不用 KL 选模型。on1x、on1h、on3 都是留出 KL 降了、解出没升，KL 只用来确认训练没出问题。
- Verified 只在最后跑一次，跑之前写好对比口径和判定标准（第 6 节）。
- 训练栈第 1–4 层（DPO r1/r2、G、comp-swe-k2、on1）用的是 SWE-Gym 和通用数据，和 Verified 的仓库零重合，不需要重训。Qwen 预训练阶段可能见过的内容控制不了，它对 AR 基线的影响也一样。

## 3. 数据划分

| 用途 | 来源 | 规模 | 说明 |
|---|---|---:|---|
| 训练 | SWE-Gym 里**没用过**的题 | 150 题 | SWE-Gym 共 2438 题（有镜像 2401），DPO/GRPO 用过 914 题，剩约 1500 题。按仓库分层抽，pandas 占比压到 25% 以下。仓库和 Verified 零重合。选没用过的题，是因为 DPO 主干在这些题上的行为更接近它在没见过的题上的行为。 |
| KL 监控 | SWE-Gym 另抽 20 题 | 20 题 | 只看训练是否正常，不用来选模型。 |
| dev | SWE-bench 完整 test 集**去掉 Verified**（1794 题，和 Verified 是同样 12 个仓库） | 100 题 | 按 Verified 的仓库比例分层抽（django 约 46%、sympy 15%、sphinx 9%…）。dev 不进训练，所以不需要去近似重复。 |
| 最终测试 | Verified 100 题（`scripts/swe/ids_100.json`，含 t40 那 40 题） | 100 题 | 对 th2 是干净的。现有的 thinking 结果（AR keep 66、drop 71、hybrid on1 66、只改写 70）可以直接拿来比，不用重跑基线。之后再决定上不上 500 题。 |

为什么 dev 不用 SWE-Gym 留出题：同仓库留出以前误导过我们。40 题留出把工具压缩的代价估成 −6.7，Verified 上实际是 −12.3。
为什么 dev 不用 Verified 剩下的 400 题：那样 Verified-500 就不能再当干净的总成绩。

## 4. 训练轨迹怎么采

全部开 thinking、历史 thinking 保留（keep），单次调用最多 32768 个新 token，最多 100 次调用。agent、提示词、工具格式和 Verified 上的 thinking 各组完全一样。

每道训练题采 2 条：

1. **AR keep**（DPO 主干）：teacher 自己会走到的状态。
2. **hybrid K=2 + on1**：压缩模型实际会走到的状态，包括"把之前想过的重推一遍"的长调用。th1 的训练里就有这类数据。

th1 还用了"只改写 K=2"的轨迹。这里不用，可以省 1/3 的采样；它的文字也是 K=2 写的，和 hybrid 那条重复较多。

- hybrid 轨迹在服务端 history_reset 的那一轮截断，和 th1 一样。
- 不按是否解出过滤，但要报轨迹构成（撞上限比例、提交比例），并和 Verified 上的 AR 比（中位 40 次调用、22% 撞上限）。如果 SWE-Gym 轨迹明显更长（以前的 c2on1 中位 100 次、52% 撞上限），就把撞上限的轨迹压到 30% 以内，或者降低它们的权重。
- 合计约 300 条，th1 是 179 条。

## 5. 训练方案

**主组 th2：和 th1 只差训练数据这一个变量。**
- 从 on1 起训，用 `hyb_distill_swe.py --thinking` 的 hybrid 布局，和服务时一致：写完的轮次压成块，当前轮逐 token 读，LoRA 只加在块位置。
- 训 block LoRA + reader，MTP 头冻结（就是 on1 的）。t40d 已经说明写的部分不是变长的原因。
- 损失：teacher 读原文历史、student 读压缩历史，在当前轮每个 assistant token 上算两个槽的 KL。
- 超参和 th1 一样：lr 3e-5、1.5 个 epoch（300 条约 55 步）、`--teacher-chunk 8192 --loss-chunk 128`、`TRANSFORMERS_SDPA_FORCE_GQA=1`，带 gc 修复。

**可能值得改的一处**：`--max-turn-tokens 1024` 的意思是每个目标轮次只训前 1024 个 token。长的 thinking 轮次（正是我们关心的长尾）后半段从没进过损失。显存够就试 2048：th1 在 1024/768 时峰值 113 GiB，卡上能用约 146 GiB。放不下就保持 1024，和 th1 可比。

**可选组 th2-mix（一个模型同时管开和不开 thinking）**：在 th2 的数据上再加等量不开 thinking 的轨迹。直接复用 on1 自己的训练数据 `grpo-c2on1-async`（400 条，SWE-Gym），不用新采。dev 上两种模式都评。训练只要 1.5–3 小时，主要成本在评测。

**可选第二轮（on-policy）**：用 th2 在 100 道新的 SWE-Gym 题上采 hybrid 轨迹，从 th2 接着训出 th2b。只有在 dev 上 th2 的长度还明显比 AR keep 长时才做。之前 on3（第二轮 on-policy）没有帮助，所以优先级低。

## 6. 评测和判定标准（跑之前定下来）

**dev 100 题，开 thinking、keep**：AR keep、th1、th2（加 th2-mix 的话再加一组）。hybrid on1 可以不跑，已知它长。
- 指标：
  - 第 3–30 次调用的平均长度比值（按题 bootstrap 95% 区间）；
  - 解出（和 AR keep、和 th1 逐题配对，算差值和区间）；
  - 超过 8k token 的调用数；
  - 服务端回复比例和全上下文比例（按 `.claude/memory/reporting.md` 的口径）。
- 判定：
  - th2 / AR keep 的长度区间包含 1 附近（类似 th1 的 0.89 / keep 0.86），并且解出对 AR keep 的差值区间包含 0：th2 合格，取代 th1 作为开 thinking 时的模型。
  - th2 的长度明显比 th1 长：说明 th1 的效果有一部分来自训练数据的来源（见过 Verified 的同仓库题），要换数据或加量。注意 th1 见过 Verified 的仓库，dev 也是这些仓库，所以 dev 上 th1 有"熟悉仓库"的优势。两者打平，对 th2 是偏保守的结论。
- **可选对照：不带 DPO 的原版 Qwen，AR、开 thinking、keep，dev 100 题。** 防循环 DPO（r1、r2）是在不开 thinking 下训的（`dpo_train.py` 里 `enable_thinking=False`，SWE-Gym 轨迹里没有 thinking），开 thinking 时原版模型会不会卡循环、还需不需要 DPO，从没测过。如果不需要，以后可以考虑去掉 DPO，但 comp-swe-k2 以后的压缩层都是在 DPO 主干上训的，去掉就要重训第 3–5 层。这组只是为了弄清楚，不影响 th2 的判定。多 100 道题次。
- **最终**：选定的模型在 Verified 100 题上跑一次（开 thinking、keep），和现有的 AR keep、drop、hybrid on1、只改写比，并报 t40 那 40 题的子集。

## 7. 工程准备（还没做）

1. `scripts/antiloop/run_gym_agent.py` 透传 `--thinking-history keep`（`run_swe_agent.py` 已有这个参数），服务端用 thinking 那几组的设置（单次 32768 个新 token、上下文 262144）。
2. dev 数据：用平台下载任务把 `princeton-nlp/SWE-bench` 的 test 集下到 `/jfs/liuhanzuo/datasets/swebench_full/`。`run_swe_agent.py` 的 `DATA` 改成可传参（`--data`）。`swe_box` 的 GHCR 镜像只有 Verified，非 Verified 的题会退回 Docker Hub `swebench/sweb.eval.x86_64.*`，有匿名拉取次数限制，需要提前慢慢拉。在 hbcot-eval 上先验证 100 道 dev 题：gold 补丁能过、不打补丁会失败（只用 CPU）。
3. `hyb_distill_swe.py`：`--train-runs` 指向新的轨迹目录（已支持绝对路径）；eval/eval2 换成 SWE-Gym 监控题和 dev 轨迹，只用来监控。
4. 评测调度沿用 `thinking_sched.sh`（换 BASE、题单）。采训练数据用 `run_gym_agent.py` 配 `block_server.py`。

## 8. 算力估计（共享卡，每卡 6 行 / 16 GiB）

按 t40h1 的速度，每张卡每小时约 4–6 道题。

| 步骤 | 任务数 | 3 张卡约需 |
|---|---:|---:|
| 训练轨迹（150 题 × AR keep + hybrid on1） | 300 | 17–25 小时 |
| dev 基线（AR keep + th1） | 200 | 12–17 小时，可以和上一步错开跑 |
| th2 训练 | — | 1.5–3 小时（单卡） |
| dev 上 th2（加 th2-mix 再加 100） | 100–200 | 6–14 小时 |
| Verified 100 最终 | 100 | 6–8 小时 |

合计约 700–800 道题次。按 3 张共享卡算，墙钟时间约 2.5–3.5 天；空卡更多会更快。

## 9. 待用户定

1. dev 用 SWE-bench 完整 test 去掉 Verified（推荐，要先下数据、拉镜像），还是用 SWE-Gym 留出（省事，但以前误导过）。
2. 要不要同时训 th2-mix（一个模型管两种模式）。
3. 能不能接受约 3 天的共享卡占用。
