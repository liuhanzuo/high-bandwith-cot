# High-Bandwidth CoT 项目交接

状态核对时间：2026-11-29 12:51 UTC。

# 2026-12-01 更新（最新，先读这一节）

**口径**：这是**加速**工作。在同一格式下，比较 K 槽块解码相对 K=1 的准确率损失、前向次数，以及每 token 计算量和 KV。"让模型写短"是另一条可以叠加的路线，不作为对照（11-30 那几条"写短打平 K=2"的结论在加速口径下不适用）。

27B（Qwen3.8-27B），GSM8K test，自然语言格式（参照：AR 0.957，391 步）：

| 方法 | 准确率 | 每题前向次数 | 每 token 计算量 / KV |
|---|---:|---:|---|
| MTP 投机解码（无损，接受率 0.965） | 0.957 | 199 | ≥1× / 1× |
| MTP 免训练 K=2（不验证、不压缩） | 0.957 | 198 | 1× / 1× |
| 压缩 K=2（MTP + 低秩 reader） | 0.864 | 186 | ≈0.53× |
| **压缩 K=2（MTP + 全秩混合 reader）** | **0.928** | **187** | **≈0.53×** |
| 同上，11.4 万条数据 | **0.942** | 192 | ≈0.53× |

- 预训练 MTP 头（`neural/mtp.py`）在 27B 上 97% 能猜对下下个 token；不验证地直接用它写第二个 token 不损失准确率。所以 K=2 的损失全部来自**压缩**（两个 token 压成一个输入位置）。逐槽诊断显示，压缩后主要是主干网络对槽位 1 的预测变差（0.998 → 0.945）。
- 全秩混合 reader（`MixingBlockReader`）把压缩损失从 −9.6 降到 −3.1（95% CI [−4.5, −1.7]）。算式格式上混合 reader 反而更差（0.798 对 0.882），推测是数据太少。
- 算式格式：MTP + 压缩 K=2 先 SFT 再 RL，得 0.905（24.7 步）；K=1 SFT 0.929，K=1 RL 0.946。用 7 倍数据（GSM8K + MetaMath）SFT 得 0.891。
- 大数据（GSM8K + MetaMath，5.4 万条）压缩块 SFT，自然语言格式：K=2 **0.940**（191 步，约 0.53× 计算量/KV）；K=3 0.884（127 步，约 0.38×）；K=4 0.824（95 步，约 0.30×）。无损投机解码在 1/2/3 个草稿下前向次数减少 1.96×/2.83×/3.57×；不压缩、不验证的 K=3/4 只有 0.835/0.472。
- /jfs 文件数配额曾经满过（见 GSM8K_BLOCKS.md 的事故记录）。
- K=2 自然语言 RL（150 步）：test 0.937，和 SFT 起点 0.940 持平（−0.3 [−1.4, +0.9]），在这个设置下 RL 没有带来提升。
- K=3 RL（从 11.4 万条 SFT 的 0.904 起步，150 步）：test 0.910，配对差 +0.6 [−1.1, +2.3]，不显著。结果级 RL 在 K=2 和 K=3 上对压缩块都没有显著帮助，因此不做 K=4 RL；提升主要靠数据。
- 数据翻倍到 11.4 万条后：K=2 **0.942**（与 AR 之差 −1.5，基本饱和）；K=3 **0.904**（+2.0，提升显著）；K=4 **0.838**。K=2 三个种子为 0.942/0.944/0.939，**均值 0.942 ± 0.002**，与 AR 之差 −1.5 [−2.5, −0.6]，结果稳定。注意：现在提交带卡作业需要 `"group": "navers-model-rsi-others"`。
- SWE-bench 离线迁移评测：预训练 MTP 头在 SWE agent 输出上的相对一致率和 GSM8K 相同（0.968）；只用数学数据训练的压缩块在 SWE 上一致率只有 0.42–0.65，迁移失败，需要通用训练数据。端到端 SWE harness 已搭好（`scripts/swe/`：块解码服务，加上从 CoAgent 复制来的 agent 和 singularity 沙箱），正在等卡运行 AR 和 MTP 免训练 K=2。
- **通用数据（G 组：数学 3 万 + tulu 对话 4.5 万 + ProLong 原文 9 千，K=2）**：GSM8K 0.942，和纯数学 11.4 万条持平（+0.1 [−1.3, +1.4]）；SWE 离线槽位一致率从 0.644/0.648 升到 **0.765/0.750**（AR 上限 0.836），迁移问题修好了一大半。但压缩 K=2 的端到端 SWE 只解决 **10/100**（AR 25，MTP 免训练 30；相对 AR −15.0 [−24.0, −6.0]），主要失败是长 agent 上下文里陷入重复循环，很少收尾；速度上每请求秒生成的 token 是 AR 的 1.8 倍。离线一致率预测不了端到端效果。GA 组（再加 6000 条 SWE-smith agentic 数据）在重跑。
- **训练 MTP 头加深链式草稿**（12-03，主干网络冻结，自蒸馏数据，链式训练到第 3 层）：逐层草稿准确率从 0.963/0.918/0.859 提高到 **0.969/0.945/0.924**（链深 3 +6.5 个百分点）；2 层头和 1 层头一样，加深没有额外帮助。不验证 K=3/4、动态 K、SWE 离线的评测在跑。
- **12-07（最新）**：第二轮 DPO（整条轨迹配对，叠在 r1 上的新 LoRA `/jfs/liuhanzuo/cot-research/antiloop/dpo/r2/lora`，服务器用 `--lora r1/lora,r2/lora`）在 Verified 上 56/100，对 r1 三次合并（47.7%）+8.3 [+1.7, +15.0]。代码 `scripts/antiloop/build_traj_pairs.py`、`dpo_train.py`（整条轨迹 + `--init-lora`）。错补丁数没改善。待定：第三轮 DPO 或 GRPO；CUDA Graph；投机解码上 Verified；重训 MTP 头。
- **12-06 下午**：第二轮采样（DPO r1 模型跑 SWE-Gym 914 题）跑完：解出 38.8%，第一轮 20.0%（同题 +19.0 [+15.8, +22.1]），卡循环 48.9% → 0；剩下的失败是不收尾（376 题用满调用）和错补丁（183 题），结果在 `/jfs/liuhanzuo/cot-research/antiloop/rollouts/gym-dpo1`。解码提速已合回（8439e5f）：投机解码每 token 49.8/37.4/33.1 ms（1/2/3 草稿），AR 71.2 ms；瓶颈是 CPU 发射 kernel，可选 split-KV 注意力核 `HBCOT_DECODE_ATTN=1` 默认关。大 K + DPO：动态 K≤4 43/100（3.20 token/前向），K=3 不验证 28/100。多工作区 CoT 试点在另一个 session（分支 multi-workspace，`/home/high-bandwith-cot/.wt/mw`，方案 `experiments/MULTI_WORKSPACE_PLAN.md`）。待定：第二轮训练用 DPO r2 还是 GRPO；CUDA Graph；投机解码上 Verified；在 DPO 主干上重训 MTP 头。
- **12-06**：K=2 不验证 + DPO LoRA 在 Verified 上 48/100，同期 AR + DPO 45/100（+3.0 [−6.0, +12.0]），两者可以叠加；DPO 两次合并对对照 +23.0 [+15.0, +31.5]；DPO 主干 GSM8K 0.957 不变。引擎加了无损投机解码（`neural/serving.py` 的 `spec` 模式、服务器 `--mode mtp-spec`），27B 上每 token 比 AR 快 1.32–1.59 倍，每步开销还要优化。沙盒命令改为按会话杀全部进程（`kill_session`）。英文报告 `experiments/REPORT_2026-12-06_en.md` 已更新。
- **防循环 DPO（12-05）**：27B 在 SWE-Gym（与 Verified 不重合）上自己跑轨迹 → 在卡循环处分叉采样 + DeLoop 配对 → LoRA DPO 一轮（520 对）。SWE-bench Verified 100 题（AR，不加提示）：**49 对同期对照 24，+25.0 [+16.0, +34.0]，卡循环 41 → 0 题**。代码 scripts/antiloop/，LoRA /jfs/liuhanzuo/cot-research/antiloop/dpo/r1/lora，记录见 GSM8K_BLOCKS.md 12-05。
- **最新现状报告：`experiments/STATUS_2026-12-04.md`**（结论、速度、GSM8K、SWE 全部运行、训练方法汇总、进行中和下一步）。防循环训练（SWE-Gym 环境 → 27B 自己的轨迹 → DPO → GRPO）已开始，代码在 `scripts/antiloop/`。
- **SWE 端到端（12-04）**：预训练头不验证 K=2 和 AR 打平（各跑三次合并 29.0% 对 26.7%，+2.3 [−1.7, +6.7]），每次前向 1.97 个 token；训练后头 + 动态 K（τ=0.9）明显更差（17–19 题，比 K=2 低约 12 个百分点，GSM8K 上的好结果没迁移到代码 agent）。SWE 单次 100 题波动约 ±5 题。agent 加了防循环（`--loop-nudge 3 --loop-stop 15`），调用次数少约三分之一、解题数不变。
- **12-03 阶段总结**：MTP 头和思路 2 的评测全部结束。τ=0.7 比 τ=0.9 每步只多 0.33 个 token、准确率掉 7 个百分点；GA 组不建议跑端到端；思路 2 结束。下一阶段方向待用户确认（见 GSM8K_BLOCKS.md 的“阶段总结”）。
- **目前最好的速度/质量平衡点**（12-03）：训练后的 MTP 头（1 层）+ 动态 K（最多 4 个，τ=0.9，不验证）：GSM8K **0.936，每步 3.26 个 token**，比 AR 低 2.1 [−3.2, −1.1]；预训练头同设置只有 0.669。训练让深层草稿的置信度变可信，门控才起作用。
- **思路 2（只训 reader）跨领域撑不住**（12-03）：E1 纯数学 0.917，E2 混合数据掉到 0.861（比 E1 低 5.7 个百分点）；训 LoRA 的 G 组加通用数据不掉（0.942）。
- **训练后的 MTP 头**：不验证 K=3/4 从 0.835/0.472 提到 0.887/0.730（AR 0.957），无损 3 草稿前向减少 3.57→3.70 倍；但 SWE 离线 mtp1/2/3 从 0.809/0.757/0.699 降到 0.786/0.726/0.677（训练数据以数学和对话为主）。E2 SWE 离线 0.637/0.667，不跑端到端；预训练头的动态 K 即使 τ=0.999 也只有 0.868（每步 2.32 个 token），置信度没校准。
- **SWE-bench 端到端**（Verified 100 题，非 thinking，最多 100 次调用；服务端为 `neural/serving.py`，支持连续批处理和按会话前缀缓存，已关闭有 bug 的 cuDNN 注意力内核）：AR 解决 25/100，MTP 免训练 K=2 解决 30/100，配对差 +5.0 [−2.0, +13.0]，不掉点，每 token 前向次数 0.506。当时 K=2 每步比 AR 慢约 5 倍，原因是 transformers 对多 token query 用 repeat_kv 把 KV cache 复制 6 份，12-03 在 `neural/serving.py` 修了三处多 token 路径的问题（packed GQA、线性注意力走递推路径、新 K/V 转连续）。27B 实测：MTP K=2 每步 736 → 117 ms，**每 token 是 AR 的 1.81 倍速度**；压缩 K=2 是 1.89 倍。非 thinking 模式的主要失败是 100 次调用内收不了尾。
- 吞吐实测（27B，未优化的 HF 实现，相对公平的 AR 基线）：压缩 K=2/K=4 的吞吐为 1.9×/3.5×（batch 1 和 32 都是）。长生成（batch 32，2048 token）时显存比 AR 少 1.9/2.8 GiB，和 KV 减为 1/K 的理论一致。投机解码估算在同一实现下为 1.2–2.1×。
- 详细记录见 `experiments/GSM8K_BLOCKS.md` 最后几节；W&B 项目为 `forge.coreweave.com` 上的 `lhz24-tsinghua-university/high-bandwidth-cot`。

# 2026-11-30 更新（已部分被 12-01 修正）

- **cold-start v3**（详见 `experiments/COLDSTART_V3.md`）：查明了 v2 停在 Z≈0.04 的原因，有三个：prompt 全是随机初始化的新 token；全局梯度裁剪几乎把 writer 的更新清零；writer 输入被共模分量主导。改用原生文本、先训展开教师、用校准低秩 writer、按配置划分数据之后，封存审计 Z=0.25，有效模式数 1.72，熵 0.70。但覆盖率只有 0.75–0.79（门槛 0.90），**writer 阶段门槛仍未通过**，所以没有进入 reader 或 RL 阶段。
- **门槛拆分**（用户已同意）：writer 阶段只看 Z、覆盖率、模式数和熵；延迟查询联合成功率挪到 reader 训练之后再测。数值门槛没有放宽。
- **pilot 分组验证器**（`pilot/group_offset.py`）：在"独立头 + 乘积验证器"下，κ 只反映每个协调单元内部的模式集中度；保持组完整的交叉其 κ 恒为 0。
- **GSM8K 真实数据 pilot**（详见 `experiments/GSM8K_BLOCKS.md`）：用 Qwen3-8B 自蒸馏 CoT 做 SFT，测试准确率随 K 的变化：AR 0.929；K=1 0.924；K=2 0.673；K=4 0.156；K=8 0.068。主要失败模式是槽位之间重复和拼接错误。这直接说明，在自然语言 CoT 上，独立槽位的代价非常大。
- **2×2 对照**（块内串行头 × 只写算式的 CoT，详见 `experiments/GSM8K_BLOCKS.md` 后半部分）：串行头能消除重复和拼接错误，但准确率提升有限（自然语言 K=4：0.156 升到 0.246）。只写算式的 CoT 把平均长度从 256 个 token 降到 50 个，K=1 准确率 0.828，只需 54 步，在所有前向步数预算下都压过自然语言分块。下一步的可检验目标是：算式格式 K=2（约 30 步）通过 RL 或更好的块表达，达到算式 K=1 的 0.83。
- **RL**（详见 `experiments/GSM8K_BLOCKS.md` 最后一节）：只写算式的 K=2，串行版从 0.623 升到 0.683/0.691，独立版从 0.603 升到 0.685/0.695，均约 28 步；K=1 对照从 0.828 升到 0.906，步数从 54 增加到 71。RL 后 K=2 与 K=1 的差距基本不变，串行头的优势也消失了，所以没有加重组臂。所有结果都已上传 W&B（`forge.coreweave.com`，项目 `high-bandwidth-cot`）。
- **步数对齐对照**：K=1 加生成上限 C=40 再做 RL，test 0.733（25 步）/ 0.718（27.5 步）；K=2 串行 0.683（28.5 步）/ 0.691（27.5 步）。相同步数下配对差值 +0.027，95% CI [0, 0.053]。（加速口径下这组对照不适用：写短是另一条可叠加的路线，见 12-01 更新。）dev 上方向相反，跨设置比较以 test 为准。
- **27B（Qwen3.8-27B，SFT 3 个 epoch，RL 400 步）**：SFT 阶段分块代价小得多（算式 K=2 串行 0.861，25 步，是 K=1 0.929 的 93%；K=4 串行 0.531，12 步）。但对齐前向步数后，K=1 上限 40 做 RL 得 0.895（21.9 步），与 K=2 串行 RL 的 0.888（25 步）打平（差值 +0.007，95% CI [−0.011, 0.024]），结论与 8B 相同。唯一没测的是约 12 步的低预算区间（K=4 对 K=1 上限约 20 token）。适配代码在 `neural/model_loading.py`，K=1 块解码与 HF greedy 逐 token 一致；训练已加入 NaN 梯度保护。
- 环境：开发机用 `/jfs/liuhanzuo/venvs/a3/bin/python`，加上 `PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra`（peft/accelerate）；训练作业必须指定 `devbox:0.1.1` 镜像。

## 0. 当前结论

本项目研究“多个条件独立输出头并行写入离散 CoT 块，再由 reader 压回一个 Transformer 位置”，最终希望用成功条件重组 RL 改善独立表达与推理带宽。

**目前没有可交给 RL 的稳定 Qwen3-8B 冷启动。** 旧版块级 REINFORCE 已因熵塌缩和延迟查询遗弃触发停止条件。随后完成的 cold-start v2 修复了 writer、标签、查询和评估中的结构性问题，但真实 8B 纯 writer 门槛仍失败：合法块概率约为均匀随机基线 `Z≈0.04`，远低于预注册的 `Z≥0.20`，两个封存系列均未通过逐查询覆盖。

本轮 goal 已按“最小对照明确失败则保存负结果并停止扩参”的条件完成。没有遗留训练作业或后台推进任务，没有恢复 RL，也没有自动 commit/push。

## 1. 研究设想与原始卡片

用户原始设想：每个 Transformer 位置用 JTP/多头输出一次产生约 8 个弱相关 token；如果 CoT 步骤也一次读入约 8 个 token，并通过 RL 自适应选择中间表达，可能用弱相关性换取更高推理带宽，即 high-bandwidth CoT。

当前实现沿用生成的 04 号卡片“成功条件重组”：

- 同一前缀采样成功父块 A/B。
- 用外生掩码逐槽混合得到 C，并重新经过 reader 和后续 backbone。
- 未筛选的交叉对条件独立乘积分布没有影响；先筛选成功块才产生新信号。
- 原始推导 `J_cross = Z²(1−κ)` 已由 Astra 评委和有限策略测试支持。
- 但有限策略结果只支持潜在的优化收益，不支持新的渐近能力，也不证明真实 CoT 加速。

原始材料：

- `proposal/IDEA_04.md`：原始 idea card。
- `proposal/IDEA_04_readable.md`：只要求基础 LLM 知识的通俗版。
- `proposal/IDEAS_04.json`：结构化卡片与证据。
- `proposal/SEARCH_LOG.md`：原始检索日志；生成时受 arXiv/OpenAlex 限流影响，前作表不完整。
- `proposal/CURRENT_PROPOSAL.md`：当前研究判断和负结果。
- `proposal/IMPLEMENTATION_PLAN.md`：M0–M4 实验计划与停止条件。

文献方面特别需要注意：原始 04 卡片漏列了 SuperThoughts（arXiv 2606.13862）；它是“每位置多 token CoT”的直接近邻。当前新颖性判断仍只是初步判断。

## 2. 仓库与版本状态

- 本地仓库：`/home/liuhanzuo/high-bandwith-cot`
- 远端：`git@github.com:liuhanzuo/high-bandwith-cot.git`
- 开发机源码副本：`/home/high-bandwith-cot`
- 当前 HEAD：`e41bddc`
- **大量后续改动尚未提交。** `neural/`、`scripts/`、`experiments/` 等仍包含 untracked 文件，`README.md`、proposal 和一项测试也有本地修改。本文件同样未自动提交。

接手后先运行：

```bash
cd /home/liuhanzuo/high-bandwith-cot
git status --short
git log --oneline -5
```

不要把远端 HEAD 误认为当前实验代码。开发机副本已在 2026-11-29 同步到本交接所述状态，但 checkpoint 和主要实验输出在 `/jfs`，不在 git 中。

## 3. 已有实验脉络

### 3.1 有限策略 pilot

已验证：

- 精确策略梯度与有限差分一致。
- 确定性的混合子块不能额外添加独立 `log π(C)` 项。
- 成功条件交叉在部分稀疏成功任务上加速早期优化。
- 长预算下普通 RL 也能追上，因此现有证据更像优化收益。
- 普通 RL 和重组都可能只保留一种合法编码。
- 宏平均奖励会掩盖接近零的延迟查询；CVaR 改善覆盖但可能牺牲平均成功率。
- 归一化重组＋CVaR 在两个有限查询组出现初步组合优势，但任务数量不足以确认独立贡献。

代码和测试在 `pilot/`。这些不是 Transformer 或真实 CoT 结果。

### 3.2 旧 Qwen3-8B 实验

用户明确指定 backbone 为 `Qwen/Qwen3-8B`，不要重新讨论 backbone 选择。

旧实验已经完成：

- 1×B300 接口烟测成功：hidden=4096、原 vocab=151936，8 槽包只占一个物理 KV；混合 KV 重算误差 0，writer/reader 梯度非零，峰值 15.5418 GiB。
- 冻结冷启动 `qwen3-8b-jointw20-1129` 的 read/write loss 下降，但 held-out exact block 为 0。
- 全参数 SFT `qwen3-8b-fullsft50w-1129` 在两个评估块上 token/block 均达到 0.5；样本太少，不能视为稳定泛化。
- 用于 RL 的 `qwen3-8b-sftckpt-1129` 未见 block 为 0。
- 低温普通 RL 得到 `Z=0.25, κ=0`，但槽位熵从 1.17 降至 0.43，三个查询全为 0；独立和交叉臂没有有效学习。

这些结果及原始 JSON 见 `experiments/README.md`、`experiments/MULTI_QUERY.md` 和 `experiments/qwen3-8b-*.json`。

**旧指标有定义问题，不能直接和 v2 数字比较：** 旧 exact block 只检查一个指定 offset；旧“三查询”实际是不同 DAG 前缀；旧连续 seed 调度还可能覆盖 4000 评估系列。

## 4. Codex/Claude 复核与 v2 修复

### 4.1 外部意见的有效部分

Codex 做了原生源码只读审查，并通过 CPU 数值检查确认：

1. 旧 writer 实际计算 `logits_i = W h + W e_i`，各槽位共享上下文映射，只有固定角色偏置不同。
2. 旧 writer 无法同时表达交换状态 `(a,b)` 和 `(b,a)`。
3. offset 由 batch 下标决定，输入中没有该下标，因此标签不可辨识。
4. writer 的真实输入是 prefix hidden，不是 reader 输出。
5. 旧 RL 只验证第一层写块，没有加载 reader，未测试读回后的续算。
6. hidden MSE 不等于后续功能一致；旧展开 teacher 也未先训练成 DAG 求解器。
7. 旧训练/评估 seed 可能重叠，旧采样成本计数也不完整。

Claude 的有效建议是保留 writer CE，并尝试 reader→下一 backbone→后续可验证行为的功能蒸馏。

### 4.2 已撤回或未采用的建议

- 不采用 `block→reader→writer→block` 原块 cycle；它与实际部署接口不一致，Claude 已撤回。
- 不采用 argmax block-accuracy 作为 coverage loss，因为不可微。
- 不采用正系数正熵项作为反塌缩正则；那会降低熵。
- 不把单个种子的偶然成功作为进入 RL 的依据。
- 不把 ROUGE 当作当前精确 DAG 的验证器。

### 4.3 writer 修复与 oracle 证据

`neural/block_interface.py` 现在在共享 Qwen `lm_head` 前加入逐槽独立 hidden 投影。这样不会让每个槽位都复制一个巨大词表头，同时允许不同槽位随前缀产生不同预测；采样仍条件独立。

`experiments/writer-expressivity.json` 的 25 状态对、500 步 oracle 对照：

| Writer | 初始 exact block | 最终 exact block | 最终 loss |
|---|---:|---:|---:|
| 旧共享上下文头 | 0 | 0 | 1.0879 |
| 新逐槽独立投影 | 0 | 1.0 | 0.00173 |

这证实了结构诊断，但不代表真实 Qwen 写块已经学会。

### 4.4 双模式标签与精确成功率

v2 不再随机指定 offset。每个输入使用两个确定合法编码：

- `o*=x0`
- `(o*+1) mod 5`

两个模式的边际权重为 0.6/0.4。理想条件独立三槽分布满足：

```text
Z = 0.6³ + 0.4³ = 0.28
P(mode | success) ≈ (0.7714, 0.2286)
有效成功模式数 ≈ 1.712
```

`neural/dag_objectives.py` 对所有五个一致 offset 精确求和：

```text
a_o = p_offset(o) × p_state1(y1+o) × p_state2(y2+o)
Z = Σ_o a_o
```

训练和评估只对五个 value token 归一化，避免原词表其他 token 干扰语法。

coverage loss 直接作用于这些 FP32 对数概率，包括 `Z≥0.20` 和成功条件下两个参考模式各至少 0.15 的下限。没有通过 argmax 或 exact-block accuracy 求梯度。

### 4.5 真正的延迟查询和功能蒸馏

prompt 不再包含答案请求。第一层块之后提供三个查询：

1. 状态 `s0_0`；
2. 状态 `s0_1`；
3. 两个状态之和模 5。

相关实现：

- `neural/dag_codec.py`：无答案 prompt、延迟查询及答案编码。
- `neural/dag_coldstart.py`：统一 batch、双参考块和查询构造。
- `neural/distillation.py`：答案 CE＋展开教师 KL。
- `scripts/qwen8b_full_sft.py` 中的 `packet_forward`：支持压缩/展开包和延迟查询联合前向。
- `neural/qwen_runtime.py`：新增 `continue_tokens`，支持部署式 cache 续算。

两臂定义：

- hidden 臂：reader 最后 hidden 与展开教师做 MSE。
- functional 臂：reader 输出经过下一 Qwen backbone 和查询 token，优化答案 CE＋教师 KL。
- 两臂共享 writer、数据、writer loss、coverage loss 和评估。

`neural/test_functional_coldstart.py` 验证联合前向与 `prefix cache → 一个压缩 KV → 查询 token` 的逐步部署路径一致，并确认答案损失能穿过下一 backbone 到达 reader。

### 4.6 数据隔离

- 训练：100000 开始的连续 seed 区间。
- 开发：4000 系列。
- 封存审计：9000 和 19000 系列。
- 最终审计结果中 `train_eval_overlap_count=0`。

## 5. cold-start v2 真实结果

完整分析见 `experiments/COLDSTART_V2.md`，原始 JSON 均在 `experiments/hbcot-v2-*.json`。

### 5.1 优化器与纯 writer 对照

| 设置 | 步数 | 最终开发集精确 Z | 主要现象 | 峰值显存 |
|---|---:|---:|---|---:|
| 全参数 AdamW 烟测 | 5 | `2.28e-10` | 第一步后严重塌缩，最终熵 0.0072 | 145.50 GiB |
| 冻结主干纯 writer，AdamW | 20 | 0.0888 | 大幅振荡，参考模式覆盖 0 | 51.86 GiB |
| 冻结主干纯 writer，SGD | 50 | 0.0409 | 数值稳定但未学会 | 51.49 GiB |
| 全参数纯 writer＋coverage，SGD | 50 | 0.0413 | 三查询联合成功全为 0 | 74.79 GiB |
| 全参数纯 writer，纯 CE，SGD | 50 | 0.0408 | 三查询联合成功全为 0 | 74.79 GiB |

五个均匀独立槽位的随机合法率是 `5/5³=0.04`。两个稳定的全参数设置都停留在这一水平；coverage loss 没有比纯 CE 改善绝对成功率。AdamW 烟测属于优化失稳，不能当作有效科学负结果。

### 5.2 BF16 重载与封存审计

BF16 重载链路已通过工程验证。失稳烟测 checkpoint 重载后的精确 Z 约 `8e-43`，进一步说明它必须被拒绝。

较简单的纯 CE checkpoint 最终封存审计：

| 系列 | 精确 Z | 采样 Z | 成功父 draw 数 | 逐查询联合成功率 | 参考模式覆盖 |
|---|---:|---:|---:|---|---:|
| 9000 | 0.04135 | 0.03711 | 19 | `[0.03125, 0, 0.03125]` | 0.50 |
| 19000 | 0.04097 | 0.03320 | 17 | `[0, 0, 0]` | 0.875 |

两者都没有通过初始化门槛。9000 的两个非零数字不能抵消 q1=0；19000 没有任何延迟查询联合成功。

因此没有启动三种子 reader 扩展，也没有重新运行 REINFORCE。

### 5.3 tiny 随机 Qwen 对照

`experiments/tiny-coldstart-comparison.json` 保存了 hidden/functional、有无 coverage、纯 writer、冻结/训练主干的八组完整结果。

所有 tiny 臂都未过线。功能臂改善过部分 teacher-forced 查询准确率，但采样后的联合查询没有稳定成功。tiny 随机 backbone 不是合格的算术教师，这些结果只证明训练入口、损失和评估能运行，不能替代 8B 结论。

## 6. 主要文件地图

### 通用神经接口

- `neural/block_interface.py`：独立槽位 writer、reader、采样、混合、CE 和 hidden MSE。
- `neural/qwen_runtime.py`：新旧 Transformers cache 适配、父/混合 KV 分叉、宏位置、变长教师和查询续算。
- `neural/dag_codec.py`：DAG 专用 token、双模式块和延迟查询。
- `neural/qwen_dag.py`：新增 token 并 resize Qwen embedding，`mean_resizing=False`。
- `neural/dag_objectives.py`：精确合法块概率、采样成功和可微 coverage。
- `neural/dag_coldstart.py`：v2 训练/验证共用 batch。
- `neural/distillation.py`：hidden 和功能响应蒸馏。
- `neural/reinforce.py`：普通、独立和成功条件交叉损失。

### 真实模型脚本

- `scripts/qwen8b_coldstart_v2.py`：当前主训练入口，支持 hidden/functional、writer-only、冻结主干、SGD/AdamW。
- `scripts/coldstart_evaluation.py`：精确 Z、真实采样、采样后逐查询回答、熵和模式覆盖。
- `scripts/qwen8b_validate_v2.py`：重载 version-2 BF16 checkpoint 并应用独立门槛。
- `scripts/writer_expressivity.py`：旧/新 writer oracle 对照。
- `scripts/qwen8b_smoke.py`：原始 8B 接口烟测。
- `scripts/qwen8b_coldstart.py`、`qwen8b_full_sft.py`、`qwen8b_validate_checkpoint.py`、`qwen8b_reinforce.py`：旧实验保留用于复现，不代表当前查询和成功定义。

### 实验与文档

- `experiments/COLDSTART_V2.md`：本轮最详细的技术审计。
- `experiments/MULTI_QUERY.md`：旧多查询实验及其后补定义修正。
- `experiments/writer-expressivity.json`：writer 结构实验。
- `experiments/tiny-coldstart-comparison.json`：tiny 两臂和纯 writer 对照。
- `experiments/hbcot-v2-ce-audit9000.json`、`...19000.json`：最终封存审计。

## 7. B300 集群与结果位置

平台 API 文档由用户在会话中提供，基础地址为 `https://ml.xiaoaojianghu.fun`。不要在文档、日志或命令输出中写入用户令牌。

- 开发机：`dev-0a3664`
- 远端源码：`/home/high-bandwith-cot`
- Qwen 权重：`/jfs/hf/Qwen/Qwen3-8B`
- checkpoint 和结果：`/jfs/liuhanzuo/cot-research/`
- SSH 经 `ssh.ml.xiaoaojianghu.fun:2200` 跳转，使用用户既有 SSH 身份；不要读取或打印私钥。
- 开发机的 `/var/run/ml/token` 存在，但旧开发机没有设置 `ML_TOKEN_FILE`/`ML_URL` 环境变量。此前脚本直接通过 `Authorization: Bearer $(cat /var/run/ml/token)` 调用 API，未输出令牌。

主要 v2 作业均已完成：

```text
hbcot-v2-writer-smoke
hbcot-v2-reload-smoke
hbcot-v2-writer-frozen20
hbcot-v2-writer-sgd50
hbcot-v2-writer-fullsgd50
hbcot-v2-writer-ce50
hbcot-v2-ce-audit9000
hbcot-v2-ce-audit19000
```

最终没有 queued/running 的本批作业。平台会在作业结束后自动清理作业对象，日志按平台规则保留；本地 `experiments/` 已保存关键 JSON。

重要 checkpoint：

- `/jfs/liuhanzuo/cot-research/hbcot-v2-writer-ce50`：最终封存审计对象，**仍未通过门槛，不可用于 RL**。
- `/jfs/liuhanzuo/cot-research/hbcot-v2-writer-fullsgd50`：coverage 对照，同样未通过。
- `/jfs/liuhanzuo/cot-research/hbcot-v2-writer-smoke`：AdamW 失稳烟测，仅用于工程排错。
- 旧 `/jfs/liuhanzuo/cot-research/qwen3-8b-sftckpt-1129`：旧定义 checkpoint，不可与 v2 混用。

## 8. 复现

### 8.1 本地测试

本地 `.venv` 是 CPU 测试环境，PyTorch 2.15.0+cpu、Transformers 5.24.1。

```bash
cd /home/liuhanzuo/high-bandwith-cot
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest discover -s neural -p 'test*.py'
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest discover -s pilot -p 'test*.py'
```

交接前最终结果：53 个 neural 测试＋54 个 pilot 测试，**107/107 通过**。

writer oracle：

```bash
.venv/bin/python -B scripts/writer_expressivity.py \
  --output experiments/writer-expressivity.json
```

### 8.2 真实 Qwen 训练

在集群作业容器内：

```bash
cd /home/high-bandwith-cot
python scripts/qwen8b_coldstart_v2.py \
  --model /jfs/hf/Qwen/Qwen3-8B \
  --reader-objective functional \
  --writer-only --optimizer sgd \
  --steps 50 --batch-size 4 \
  --eval-batch-size 4 --eval-every 10 \
  --eval-draws 32 --readback-draws 2 \
  --backbone-lr 1e-6 --writer-lr 1e-3 \
  --coverage-weight 0 --mode-weight 0 \
  --output /jfs/liuhanzuo/cot-research/NEW-RUN.json \
  --checkpoint /jfs/liuhanzuo/cot-research/NEW-RUN
```

纯 writer 只是当前最小门槛，不是最终训练方案。正常两臂比较去掉 `--writer-only`，分别设置：

```text
--reader-objective hidden
--reader-objective functional
```

不要在纯 writer 门槛未过线时直接扩大这些训练。

### 8.3 重载审计

```bash
python scripts/qwen8b_validate_v2.py \
  --checkpoint /jfs/liuhanzuo/cot-research/NEW-RUN \
  --base-seed 9000 \
  --eval-batch-size 8 --draws 64 --readback-draws 4 \
  --output /jfs/liuhanzuo/cot-research/NEW-RUN-audit9000.json
```

将 `--base-seed` 换成 19000 做第二个封存系列。验证脚本只接受 `format_version=2` 的 checkpoint。

## 9. 进入 RL 的预注册门槛

只有三个训练种子的实际保存 BF16 checkpoint 都在两个封存系列通过，才可恢复同预算 RL：

- 平均精确 `Z≥0.20`。
- 每个延迟查询的采样联合成功率非零且至少 0.05。
- 至少 90% 输入的两个参考成功模式各占至少 0.15。
- 平均有效成功模式数至少 1.5。
- 平均每槽熵至少 0.4，无明显塌缩。
- 至少两个成功父 draw；正式 κ 评估还应扩大到至少 200 个成功父对。
- 训练/审计 seed 重叠必须为 0。
- 不能通过宏平均隐藏任何零查询。

当前纯 CE checkpoint 明确不满足这些条件。

还有一个研究边界：当前 exact-block 验证器接受的是“所有槽位共享同一 offset”的块。不同 offset 的成功父块一旦做非平凡交叉就必败，因此此验证器中的 κ 完全由成功模式分布决定。即使将来初始化通过，也必须先解决或明确这一边界，不能把 κ 下降直接解释为独立重组收益。

## 10. 已知坑与注意事项

1. **旧脚本不是当前协议。** 它们保留用于历史复现；旧 exact-block、query_count 和 offset 含义见第 3 节。
2. **旧 checkpoint 与 v2 不兼容。** 新 writer 多了 `slot_projections`，v2 保存 `format_version=2`；不要静默加载到旧评估器。
3. **指定参考块准确率为 0 不等于真实 Z=0。** v2 才对所有合法 offset 求和并采样。
4. **成功模式比例高不等于绝对 Z 高。** 条件分布可以只看两个参考模式很漂亮，但总合法概率仍接近随机。
5. **BF16 重载必须实际执行。** 失稳 AdamW checkpoint 在 FP32 训练和 BF16 重载后的 Z 差别很大。
6. **功能损失必须经过下一 backbone。** 不能只把 reader hidden 直接接 `lm_head` 就声称验证了续算。
7. **block accuracy coverage 不可微。** 当前 coverage 使用精确概率求和，不能改回 argmax 后比较。
8. **熵正则符号不要写反。** 正系数正熵会促进降熵；当前门槛直接测量熵和成功模式。
9. **有限 pilot 与神经“多查询”定义不同。** 有限 pilot 中可能有互斥验证器，不能套用相容三查询的成功率门槛。
10. **旧 RL 脚本还有成本统计问题。** `total_blocks` 没完整乘 batch/query 数，熵也未按实际温度计算；恢复 RL 前必须修复。
11. **旧 RL 没加载 reader。** 它只验证第一层块，不足以证明高带宽读回能力。
12. `pilot/test_diagnostics.py` 的纯数学 1.0 断言已改为 12 位浮点近似，避免 `0.9999999999999998` 造成假失败。
13. 不在 `/tmp` 运行旧 IdeaX 评分工具的历史问题与本仓库无直接关系，但不要从任意目录导入旧环境脚本。

## 11. 推荐下一步

本轮不是“再扫一轮 LR”就能继续的状态。最有依据的新阶段是：

1. 先训练并验证**普通展开版 Qwen3-8B DAG 求解器**：给定真值展开块，状态解码和三个延迟查询都应先达到高精度。
2. 冻结这套语义教师，再训练 reader 对齐状态和后缀行为；覆盖反事实块，而不只覆盖原 DAG 的真值块。
3. 在 writer 已通过独立 `Z` 门槛后，才做 hidden-MSE 与 functional 的真实多种子对照。
4. 最后才恢复普通 RL、独立分支和成功条件交叉的同预算比较。

如果展开教师也无法泛化，应先修数据/语义任务，而不是压缩接口或 RL。如果展开教师可学但纯 writer 仍不可学，才有依据集中研究独立头表达与课程。

这是新的研究阶段，不是本交接中已经实现或验证的结果。

## 12. 未触碰与已停止事项

- 没有恢复或扩大 REINFORCE。
- 没有进入 OlympiadBench、LiveCodeBench 等高难 benchmark；冷启动机制门槛尚未通过。
- 没有声称真实延迟、KV 字节或 8 倍加速收益。
- 没有修改旧 IdeaX 生产评分链路或原始 hbcot_v3 批次。
- 没有自动 commit/push 当前改动。
- 每小时推进 cron 曾设置为 `01M8KMDDB28YVWE3W8VV9A56H3`，在本轮负结果完成后已删除。
- 交接时没有本批运行中的 B300 作业或后台监控任务。
