# 训练流程：Verified 上和 AR keep 打平的做法，以及合并后的新流程（2026-12-19）

用户 12-19："你把我们之前和AR keep都是66的做法写下来, 然后再写我们现在打算如何把整个训练步骤合并"。

本文分两部分。第 1 部分是 12-17 在 Verified 上和 AR keep 打平（都是 66/100）的那套做法：模型结构、四段训练链、评测设置和遗留问题。第 2 部分是正在执行的新流程：把四段合成一个损失、一种格式、一个循环。细节和进度分别在 `SWE_500.md`、`GSM8K_BLOCKS.md`、`THINK_PIPELINE.md`。

所有比较都对**同一主干上的 AR keep**（开 thinking、历史 thinking 保留），压缩比例分两列报：模型回复比例、全部上下文比例（见 `.claude/memory/reporting.md`）。

---

## 1. 和 AR keep 都是 66 的做法（hybrid K=2 + on1，12-17）

### 1.1 结果

SWE-bench Verified 100 题子集（`scripts/swe/ids_100.json`），开 thinking，各组各跑一遍：

| 组 | 解出 | 平均调用 | 每次调用生成（均值） | 每题前向步数 | 相对 AR keep | 模型回复比例 | 全部上下文比例 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AR keep**（基准） | **66** | 43.9 | 597 | 26.2k | 1.00× | 1.00 | 1.00 |
| **hybrid K=2 + on1**（我们的方法） | **66** | 55.0 | 1368 | 37.6k | 1.44× | 0.501 | 0.731 |
| 只改写 K=2（预训练 MTP 头，历史不压缩） | 70 | 52.8 | 660 | 17.4k | 0.67× | 0.501 | 1.00 |
| AR drop（历史 thinking 扔掉） | 71 | 48.4 | 1105 | 53.4k | 2.04× | 1.00 | 1.00 |
| AR 不开 thinking（两遍平均） | 55.5 | — | — | — | — | 1.00 | 1.00 |

- hybrid 对 AR keep：**+0.0 [−8.0, +8.0]**。两边都解出 57 题，各自独有 9 题。
- 打平的只是准确率，没有省算力。hybrid 每次调用生成 1368 个 token，是 AR keep 的 2.3 倍，所以每题前向步数反而是 AR keep 的 1.44 倍。
- 另有 8 题撞了单题 8 小时的墙钟上限，hybrid 在这 8 题上只解出 3 题，其他组各 7 题。原因一半是生成更长，一半是服务端会话缓存不够、频繁重建。
- 每组只跑了一遍。AR 两遍之间各自独有的解出就有 8–9 题，所以 ±8 以内都算噪声。
- 12-19 发现评测器在我们的沙箱里会把 matplotlib、astropy、pytest 的一部分题评错（见 `THINK_PIPELINE.md` P5"评测器修正"），所以绝对数偏低。各组受影响程度一样，组间比较不受影响。
- 结果目录：`swe/results/swe-think-t100h-p*-keep`（hybrid）、`swe-think-t100-p*-keep`（AR keep）。汇总脚本 `scripts/swe/think100_report.py`。

### 1.2 推理时的模型

- **主干**：Qwen3.8-27B，合并防循环 DPO r1+r2 两个 LoRA（见 1.3 第 0 步），推理和压缩训练时都冻结。
- **写**：每个前向步写 2 个 token。第 1 个由主干出；第 2 个由 MTP 头出（Qwen 自带 MTP 模块的结构，输入是主干最后的隐状态加第 1 个 token），不做校验，直接采纳。
- **读（hybrid 模式）**：
  - 已经写完的轮次（thinking + 命令）每 2 个 token 压成 1 个位置：两个 token 的 embedding 经 MixingBlockReader 合成一个输入向量，`emb(b_2) + W[emb(b_1); emb(b_2)] + SwiGLU-MLP(...)`。
  - 正在写的这一轮逐 token 读，写出的 2 个 token 作为 2 个普通位置喂回去。整轮写完后，才按块压进历史。
  - 工具输出、系统提示和 issue 都保持原文。
  - block LoRA 只在块位置生效，其他位置（当前轮、工具输出、模板）用原主干权重。
- **可训练部件**：

  | 部件 | 参数量 |
  |---|---:|
  | MixingBlockReader | 约 1.83 亿 |
  | block LoRA（rank 64，400 个模块） | 约 4.35 亿 |
  | MTP 头 | 约 4.25 亿 |
  | 合计 | 约 10.4 亿，约为主干的 4% |

- 服务端：`scripts/swe/block_server.py --mode hybrid --k 2 --block-lora --keep-blocks --reader-weights … --mtp-weights …`，adapter 用 `--lora-watch` 挂上。实现在 `neural/serving.py`（`plain_turn`）。

### 1.3 训练链：四段，一段一段修出来的

| 步 | 名字 / 路径 | 从哪起 | 数据 | 损失 | 训练时的格式 | thinking | 训哪些 | 规模 |
|---|---|---|---|---|---|---|---|---|
| 0 | DPO r1、r2（`antiloop/dpo/r1`、`r2`） | 原版 Qwen | r1：520 对单回合偏好（"换做法" 优于 "重复命令"，292 道 SWE-Gym 题）；r2：218 对整条轨迹（同题"解出"优于"没解出"） | DPO（+0.1 SFT） | 普通 AR | 关 | 主干上的 LoRA（rank 64） | r1 130 步 5.4 h；r2 55 步 3.5 h |
| 1 | G（`gsm8k/blocks-27b-gen-mtp-k2`） | 原版 Qwen | 通用数据 84,311 条：MetaMath/GSM8K 3 万、tulu 对话 4.53 万（主干自己生成的回答）、ProLong 原文 9012 段 | CE | 所有内容压成 K=2 块，LoRA 加在所有位置 | 关 | LoRA + MTP 头 + reader | 1 epoch，9.6 h |
| 2 | comp-swe-k2（`comp_distill_swe.py`） | G | DPO 主干在 SWE-Gym 上的 948 条 AR 轨迹 | KL(老师 ‖ 学生)，两个槽 | 每个 assistant 轮次都压成 K=2 块，LoRA 加在所有位置 | 关 | 三件 | 119 步，2.4 h |
| 3 | **on1**（`mtp-train/comp-swe-k2-on1`） | comp-swe-k2 | comp-swe-k2 自己在 compressed 模式下采的 400 条（200 道 SWE-Gym 题 × 2） | 同上，老师在学生走到的状态上打分 | 同上 | 关 | 三件 | 50 步，1.3 h |

- 老师 = 同一主干（含 DPO）读原文历史，就是 AR。学生 = 同一主干 + 三件可训部件，读压缩历史。
- KL 在每个 assistant token（含停止 token）上算两个：槽 0 是主干对第 t 个 token 的预测，槽 1 是 MTP 头对第 t+1 个的预测。
- 学习率（第 2、3 步）：LoRA 5e-5（on1 同），MTP 头 2e-5，reader 1e-4。
- 留出 KL（槽 0 / 槽 1）：
  - 第 2 步：0.194 / 0.188 → 0.083 / 0.111。
  - 第 3 步：在老师轨迹上基本不变（槽 0 0.0825 → 0.0838），在学生自己的轨迹上下降（槽 0 0.0866 → 0.0718）。
- G 单独看：GSM8K test 0.942，AR 0.957。
- 所有训练数据都来自 SWE-Gym 和通用数据，和 Verified 的仓库零重合。

### 1.4 评测设置（66 那次）

- 100 题 Verified 子集。DPO r1+r2 主干，`--thinking`，历史 thinking 按 keep 回传。
- 采样：T 1.0 / top_p 0.95 / top_k 20。单次最多 32768 个新 token，上下文上限 262144，每题最多 100 次调用、8 小时。
- hybrid 3 片，每片 12 行、会话预算 32 GiB。驱动 `scripts/swe/thinking_run.sh`。
- 沙箱能联网，镜像的 git 历史里有 base 之后的提交（12-19 才发现）。12-19 12:11 UTC 起新开的评测改成断网、清掉未来的 git 历史（`OFFLINE=1`，见 `THINK_PIPELINE.md` P5），所以 66 这组数和以后断网的数不能直接比。

### 1.5 这套做法留下的问题

1. **四段不一致**。主干、损失（CE / KL）、训练格式（全部压缩 / hybrid）、thinking（四段都是关）、训哪些部件都不统一。尤其是训练时每轮都压、LoRA 到处加，服务时却是 hybrid、LoRA 只在块上，训练和服务的格式对不上。论文里讲不清楚。
2. **开 thinking 后没省算力**。on1 是在不开 thinking 下训的。诊断（`SWE_500.md` t40d）表明，问题在读压缩后的历史 thinking：读不清就每轮重想，每次调用变成约 2.5 倍长。
3. **th1 修好了长度，但还有点数差距**。
   - th1 是从 on1 起，在 179 条 thinking keep 轨迹上只重训 reader 和 block LoRA，MTP 头冻结。这些轨迹来自 Verified 100 里**另外 60 题**，所以只能在剩下 40 题上评。
   - 第 3–30 次调用的长度回到正常（对只改写 0.91）。
   - 每题前向步数约是 AR keep 的 0.74 倍。
   - 解出 25 对 AR keep 27，差 −5.0 [−17.5, +7.5]；撞 100 次调用上限 7 对 1。
4. **P1b（12-19，SWE-Gym 100 题）**：th1 装到原版主干上 72 对原版 AR 77（−5.0 [−15.0, +5.0]），装到 DPO 主干上 74 对 DPO AR 82（−8.0 [−18.0, +1.0]），都不卡循环。
   - 掉的点几乎都来自撞上限。
   - 原因（`THINK_PIPELINE.md` P1b"最终诊断"）：hybrid 写的命令更常失败。语法错误每题 0.76 次，AR 只有 0.08 次，主要是括号、引号不配对，每次失败要多花一轮。
   - 12-19 逐条读轨迹后更正：语法错误只是一小部分。更大的问题是停不下来、越修越宽，记不住或推翻自己之前的结论，脚本有 bug 给出错误证据，以及思考失控。这些更像读被压缩的自己的历史时丢了信息。写的一侧（每步第 2 个 token）主要贡献语法错误。"写用 K=1、读仍折叠"的诊断对照（none-w1th1、dpo-w1th1）用来把两者分开。详见 `THINK_PIPELINE.md` P1b"最终诊断"的更正。
   - 评测本身也有问题：各组 20–39% 的题联网查了上游修复，SWE-Gym 镜像的 git 历史里还留着未来的提交。


### 1.6 hybrid K=2 + th1 对 AR keep

th1 = 从 on1 起，在 179 条 thinking keep 轨迹上只重训 reader 和 block LoRA，MTP 头冻结（`mtp-train/comp-swe-k2-th1`）。这些轨迹来自 Verified 100 里的另外 60 题，所以 Verified 上只能在剩下的 40 题上评。th1 有两处对 AR keep 的结果。

**(a) Verified 40 题（DPO 主干，12-18，这 40 题没进训练）**

| 组（同 40 题） | 解出 | 对 AR keep（配对 95% 区间） | 平均调用 | 撞 100 次上限 | 每次调用 | 每题生成 | 每题前向步数 / AR keep | 模型回复比例 | 全部上下文比例 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **AR keep**（基准） | **27** | — | 41.8 | 1 | 600 | 25.1k | 1.00 | 1.00 | 1.00 |
| **hybrid K=2 + th1** | **25** | **−5.0 [−17.5, +7.5]** | 57.8 | 7 | 644 | 37.2k | **0.74** | 0.501 | **0.709** |
| hybrid K=2 + on1 | 24 | — | 54.6 | 3 | 1497 | 81.7k | 1.63 | 0.501 | — |
| 只改写 K=2（预训练头，历史不压） | 28 | — | 49.2 | 3 | 675 | 33.2k | 0.66 | 0.501 | 1.00 |
| AR drop | 27 | — | 46.4 | 2 | 1117 | 51.8k | 2.06 | 1.00 | 1.00 |

- th1 把每次调用的长度修回来了：644 个 token，on1 是 1497。超过 8k 的调用从 67 次降到 5 次。每题前向步数也从 AR keep 的 1.63 倍降到 0.74 倍。
- 解出 25 对 27，区间包含 0。但 th1 每题多调用 16 次，撞上限 7 题，AR keep 只有 1 题。
- th1 对 on1 是 +2.5 [−7.5, +12.5]，对只改写是 −7.5 [−15.0, 0.0]。
- 结果在 `swe/results/swe-think-t40h1-p*-keep`，汇总 `python3 scripts/swe/think_diag_report.py --main th1`。

**(b) P1b：SWE-Gym 100 题，原版和 DPO 两种主干（12-19）**

| 组（同 100 题） | 解出 | 对同主干 AR keep（配对 95% 区间） | 提交 | 撞 100 次上限 | 平均调用 | 每次调用 | 每题生成 | 每题前向步数 / 同主干 AR keep | 模型回复比例 | 全部上下文比例 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原版 AR keep | 77 | — | 89 | 11 | 57.8 | 587 | 34.0k | 1.00 | 1.00 | 1.00 |
| **原版 + hybrid K=2 + th1** | **72** | **−5.0 [−15.0, +5.0]** | 74 | 25 | 66.6 | 694 | 46.2k | **0.68 [0.59, 0.78]** | 0.501 | 0.725 |
| DPO AR keep | 82 | — | 93 | 7 | 54.2 | 584 | 31.7k | 1.00 | 1.00 | 1.00 |
| **DPO + hybrid K=2 + th1** | **74** | **−8.0 [−18.0, +1.0]** | 79 | 21 | 64.2 | 631 | 40.6k | **0.64 [0.56, 0.74]** | 0.501 | 0.729 |

- 四组都不卡循环：同一命令、同样输出连续 ≥ 3 次的题都是 0。
- th1 在原版主干上是不匹配的（它是在 DPO 主干上训的），但两个主干上掉的点差不多：两组 hybrid 之间只差 −2.0 [−12.0, +8.0]。
- 掉的点几乎都来自撞上限。原因见 1.5 第 4 条：写的命令语法错误多，每次失败要多花一轮。
- 汇总：`python3 scripts/antiloop/think_p1_report.py`；诊断：`python3 scripts/diag/p1b_drop_diag.py`。比例取自服务端 `FINAL_STATS.json` 的 forward_steps / generated_tokens 和 fed / flat。

**小结**：th1 在两套题上的表现一致。
- 每题前向步数约是 AR keep 的 0.64–0.74 倍，全部上下文压到 0.71–0.73。
- 解出比 AR keep 少 2–8 题，三个区间都包含 0，但点估计都是负的。
- 少的部分主要是撞调用上限。

---

## 2. 合并后的训练流程（12-18 定，12-19 执行中）

### 2.1 原则：一个损失、一种格式、一个循环

- **主干冻结，不改权重**。P1 定了用原版 Qwen、去掉 DPO：原版 AR keep 77、DPO 82，差 −5.0 [−15.0, +5.0]，原版也不卡循环。所以论文可以写"主干权重完全不动"，也不再有单独的 DPO 阶段。
- **老师和学生是同一个主干**。老师关掉 adapter、读原文历史，它本身就是 AR keep 基准。学生打开 adapter、读 hybrid 历史。不需要外部老师。
- **可训练部件三件一起训**：reader、block LoRA（rank 64）、MTP 头，约 10.4 亿参数。哪一件都不冻结。
- **一个损失**：每个被打分的 token 上，KL(老师 ‖ 学生) 槽 0 + 槽 1。
- **一种格式，从第一步起就和服务一致**：
  - 写完的轮次压成 K=2 块，当前轮逐 token 读；
  - LoRA 只在块位置；
  - 工具输出原文；
  - thinking keep。
  - 实现是 `scripts/antiloop/hyb_distill_swe.py --thinking --block-lora`。
- **一个循环**：每一轮先采样，再蒸馏。只是采样策略不同。

### 2.2 算法

```
输入：冻结主干 M（原版 Qwen3.8-27B）；可训部件 θ = {reader, block LoRA, MTP 头}；SWE-Gym 题（和 Verified 仓库零重合）
初始化 θ：从 G（P3-G），或零初始化（P3-0：LoRA 的 B=0，reader 等于取第 2 个 token 的 embedding，MTP 头用模型自带的）
for r = 0 .. R（默认 R = 1）:
    采样策略 π_r = 老师 M（r = 0，即 AR keep）；学生 M+θ（r ≥ 1，hybrid K=2，thinking keep）
    D_r ← π_r 在一批新的 SWE-Gym 题上的轨迹（每题最多 100 次调用；r ≥ 1 时在 history_reset 处截断）
    对 D_r 里每条轨迹的 assistant 轮次（每条最多 8 轮、每轮最多 2048 个 token 进损失）：
        老师：M 读原文历史 → p(x_t)，p(x_{t+1} | x_t)
        学生：M+θ 读 hybrid 历史 → 槽 0 q0(x_t)，槽 1 q1(x_{t+1} | x_t)
        L = KL(p ‖ q0) + KL(p ‖ q1)
    θ ← 用 L 训练约 1.5 个 epoch（lr：LoRA 3e-5，MTP 头 2e-5，reader 1e-4）
```

- 第 0 轮的数据就是 AR keep 的轨迹，所以学生学的正是它要比的那个基准。
- "离线蒸馏"就是采样策略为老师的那一轮，不再单独算一个阶段。

### 2.3 和旧四段的对应

| 旧 | 新 |
|---|---|
| DPO r1、r2 | 去掉（P1 / P1b 决定） |
| G | 只作初始化，由 P3 的对照决定留不留；留的话改成同样的损失和格式，作为第 0 轮的预热数据 |
| comp-swe-k2 | 第 0 轮（P3） |
| on1 | 第 1 轮（P4） |
| th1 | 不再需要：一开始就用 thinking 数据和对齐的格式，三件一起训 |

### 2.4 步骤和现状（12-19 11:30 UTC）

| 步 | 做什么 | 状态 |
|---|---|---|
| P0 | 题目：SWE-Gym 去掉用过的 914 题和无效的 86 题，剩 1438 题。按仓库分层抽 331 题（`thk-gym-330.json`），前 110 题给 P1，后 221 题给 P3 | 完成 |
| P1 | 主干：原版对 DPO，都用 AR keep，110 题（有效 100 题） | 完成：原版 77、DPO 82，**用原版** |
| P1b | 我们的方法（th1）在两种主干上卡不卡循环 | 完成：都不卡；对同主干 AR −5 / −8。诊断对照在跑 |
| P2 | G 不重训，作为 P3 的对照 | — |
| P3 第 0 轮 | 原版 AR keep 在 221 道新题上采样，加上 P1 的 100 条，约 300 条 | 采样中：86/221（解出 61），预计 12-20 01:00 UTC 采完 |
| | 训两组，数据和超参完全一样，只有初始化不同：`P3-G`（从 G 起）、`P3-0`（零初始化） | 采完后两张卡并行，每组估计 3–5 小时 |
| P4 第 1 轮 | 选中那一组在 hybrid 下对 150 道新题采样，再蒸馏一轮 | 等 P3 |
| P5 | dev 评测：SWE-bench test 去掉 Verified，按 Verified 的仓库比例抽 100 题（`swe/ids_dev100.json`）；最后在 Verified 100 题上只跑一次。12-19 起断网（`OFFLINE=1`），基准也要断网 | dev 原版 AR keep 联网这轮在跑：45/100；断网的要重跑 |

P3 训练命令（两组只差初始化那一项）：

```
CUDA_VISIBLE_DEVICES=<卡> PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra:/home/high-bandwith-cot /jfs/liuhanzuo/venvs/a3/bin/python -u \
  scripts/antiloop/hyb_distill_swe.py --base-lora '' <--init-g /jfs/liuhanzuo/cot-research/gsm8k/blocks-27b-gen-mtp-k2 | --init-scratch --lora-rank 64> \
  --train-runs 'thk-p1-none/*' 'thk-p3-none/*' --eval-runs 'thk-p3-none/*' --n-eval 20 \
  --lr 3e-5 --mtp-lr 2e-5 --reader-lr 1e-4 --warmup 10 --accum 8 --epochs 1.5 --max-tokens 32768 \
  --turns-per-rollout 8 --branch-max 768 --max-turn-tokens 2048 --thinking --block-lora --log-micro \
  --out /jfs/liuhanzuo/cot-research/mtp-train/think-p3-<g|0>
```

### 2.5 判定规则（事先写下）

- **G 留不留**（P3，dev 上比 `P3-0` 和 `P3-G`，hybrid K=2，各 100 题）：
  - 删掉 G：`P3-0` 不明显更差。即解出差值的区间包含 0、点估计 ≥ −3，并且每次调用长度对 AR keep 的比值不超过 `P3-G` 的 1.1 倍。
  - 保留 G：`P3-0` 明显更差。即解出差值的区间整体 < 0，或长度比值超过 `P3-G` 的 1.2 倍。
  - 介于两者之间：带数据回来让用户定。
  - 训完时，留出 KL 上 `P3-0` 比 `P3-G` 高 30% 以上，就先把曲线给用户看，再决定跑不跑 dev。
- **P4 之后还掉点**（dev 上对同主干 AR keep 的配对差区间整体 < 0，或点估计 ≤ −5），按顺序试：
  1. block LoRA 的 rank 从 64 加到 128；
  2. 针对收尾做 RL（奖励解出，撞上限扣分）；
  3. 最后才考虑把 LoRA 挂到块以外（12-09 的证据是这样更差：53 对 40）。
- **写工具调用时用 K=1**（12-19 新增候选，等诊断对照）：
  - 如果写用 K=1 后语法错误回到 AR 水平，就只在 thinking 里每步写 2 个 token，写 `<tool_call>` 时改回每步 1 个。
  - 命令和回答约占生成文本的 25%，前向步数大约多 25%，大部分加速还在。
  - 从此以后，每次评测都要报每条命令的语法错误率和工具失败率（`scripts/diag/p1b_drop_diag.py`），它们比解出率灵敏。

### 2.6 论文里怎么写

- 方法只写 2.1–2.2 这一套：冻结主干，三件可训部件，同主干老师的两槽 KL，hybrid 布局，采样 → 蒸馏的循环（R = 1）。
- 消融：G 初始化对零初始化（P3-G / P3-0）；第 0 轮对第 1 轮（P3 / P4）；写工具调用时用 K=1 对 K=2（看诊断结果）。
- 主结果：dev 和 Verified 100 上对原版 AR keep 的解出配对差、每题前向步数比值、模型回复比例和全部上下文比例。
  - Verified 上原版主干的 AR keep 还要补跑：现有的 66 是 DPO 主干上的。
  - 补跑时用修过的评测器。
- 旧四段（含 on1 的 66、th1）只作为开发过程和动机，例如"训练格式不一致导致每轮重想"，不当主结果。

---

## 3. 路径速查

| 东西 | 路径（`/jfs/liuhanzuo/cot-research/` 下） |
|---|---|
| DPO r1 / r2 LoRA | `antiloop/dpo/r1/lora`、`antiloop/dpo/r2/lora` |
| G | `gsm8k/blocks-27b-gen-mtp-k2` |
| on1 | `mtp-train/comp-swe-k2-on1` |
| th1 | `mtp-train/comp-swe-k2-th1`（服务用 `swe/logs/think/student-th1.json`） |
| 66 那次的结果 | `swe/results/swe-think-t100h-p*-keep`、`swe-think-t100-p*-keep` |
| 新流程题目 | `antiloop/tasks/thk-gym-330.json`、`thk-p1-110.json`、`thk-p3-221.json` |
| 新流程轨迹 | `antiloop/rollouts/thk-p1-*`、`thk-p3-none` |
| P3 输出（待训） | `mtp-train/think-p3-g`、`mtp-train/think-p3-0` |
| dev 题单 | `swe/ids_dev100.json`；数据 `/jfs/liuhanzuo/datasets/swebench_test/test.jsonl` |

所有题单（SWE-Gym、Verified 100、留出 40、dev 100）12-19 的副本都在仓库的 `data/tasks/`，说明见 `data/tasks/README.md`。
