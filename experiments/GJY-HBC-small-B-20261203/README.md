# Qwen2.5-Math-1.5B：七组架构与两组重组 RL 实验

本目录归档 2026-12-03 启动、截至 2026-12-05 已完成的实验。七组普通 RL 和两组原始重组 RL 均完成 500 个采样步骤，并分别评估第 500 步和验证集选出的权重。全部测试使用 GSM8K 的 1,319 道 test 题。仅运行 seed 0。

主要结果：标准自回归 A 的第 500 步测试准确率为 **85.90%**；K=2 串行头＋展开 C 为 **68.23%**；K=2 独立头＋压缩 B 为 **53.83%**。同架构的重组 RL B-SCR 为 **36.62%**，低于普通 RL。K=4 的 G-SCR 为 **2.88%**，500 个采样步骤仅产生 **143 次参数更新**。这轮实验没有证明重组 RL 优于普通 RL，也没有证明在保持准确率的同时实现推理加速。

完整数值见 [TABLES.md](TABLES.md)，机器可读结果见 [summary.csv](summary.csv) 和 [summary.json](summary.json)。

## 1. 模型、环境与架构

| 项目 | 实际配置 |
| --- | --- |
| 基础模型 | Qwen/Qwen2.5-Math-1.5B-Instruct |
| 模型 revision | aafeb0fc6f22cbf0eaeed126eff8be45b0360a35 |
| GPU 型号 | NVIDIA A100-SXM4-40GB，多任务共享 |
| Python | 3.10.20 |
| PyTorch | 2.8.0+cu128 |
| Transformers / PEFT | 4.57.1 / 0.17.1 |
| 更新范围 | 主干 LoRA 与本组新增 writer/reader；冻结基础模型参数 |
| LoRA | rank=64，alpha=64，dropout=0 |
| LoRA 注入层 | q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj |
| 数值精度 | 基础模型 BF16；新增 writer/reader 的独立参数 FP32 |
| 注意力实现 | SDPA |
| 随机种子 | seed=0；RL 采样 generator seed=1；SCR 前缀/掩码 RNG seed=2 |

完整环境版本见 [environment.json](provenance/environment.json)，实际 LoRA 配置在各组 raw 目录的 final/lora/adapter_config.json。

| 组别 | K | 写入方式 | 读回方式 | RL 目标 |
| --- | --- | --- | --- | --- |
| A | 1 | 原词表头 | 标准逐 token | 普通结果奖励 |
| B | 2 | 独立槽位头 | 压缩 | 普通结果奖励 |
| C | 2 | 轻量串行槽位头 | 展开 | 普通结果奖励 |
| D | 2 | 轻量串行槽位头 | 压缩 | 普通结果奖励 |
| E | 4 | 轻量串行槽位头 | 展开 | 普通结果奖励 |
| F | 4 | 轻量串行槽位头 | 压缩 | 普通结果奖励 |
| G | 4 | 独立槽位头 | 压缩 | 普通结果奖励 |
| B-SCR | 2 | 与 B 相同 | 与 B 相同 | 原始交叉乘积目标 |
| G-SCR | 4 | 与 G 相同 | 与 G 相同 | 原始交叉乘积目标 |

独立头使用 CalibratedSlotWriter：给定同一个主干状态，各槽位分别产生 token 分布。串行头使用 SerialSlotWriter：块内后面的槽位能依赖前面槽位的 token；块内依赖由轻量模块计算，每块仍只调用一次主干。它不等于每个 token 都重新运行完整主干的标准自回归。

展开读回把 K 个 token 放回 K 个普通位置；压缩读回使用 MixingBlockReader，把 K 个 token 的 embedding 映射为一个主干输入位置。压缩组沿用代码中的位置编号和 RoPE 推进规则，没有在本次 RL 中替换读入架构。

## 2. 数据集与划分

| 用途 | 数量 | 来源 |
| --- | --- | --- |
| SFT | 20,000 条 | 7,273 条 GSM8K 原始人工解答＋12,727 条公开 MetaMathQA 参考解答 |
| RL 训练题池 | 7,273 题 | GSM8K train 留出验证题后的全部问题 |
| 验证集 | 200 题 | 在 SFT 前从 GSM8K train 留出 |
| 测试集 | 1,319 题 | 完整 GSM8K test |

GSM8K 原 train 共 7,473 题。对问题执行 NFKC、合并空白字符，再按 SHA-256 排序取前 200 题作为 dev。其余 7,273 题用于 RL，也提供 SFT 的人工解答。MetaMath 候选按原始题和 query 的哈希排序；排除与 GSM8K 问题匹配的 parent/query、重复 query、最终答案无法解析或超过长度上限的解答，再补足 20,000 条 SFT 数据。具体规则以归档的 [small_b_prepare.py](code/scripts/small_b_prepare.py) 为准。

去重是规范化文本与 MetaMath original_question 的匹配，不是对所有潜在语义改写的完备去重保证。MetaMath 不进入 RL 题池，也不使用此前 27B 模型生成的轨迹。

原始数据来源：

- [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)，main/train 与 main/test parquet。
- [meta-math/MetaMathQA](https://huggingface.co/datasets/meta-math/MetaMathQA/tree/aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18)，MetaMathQA-395K.json。

下载版本来自原下载缓存元数据，保存在 [dataset-cache](provenance/dataset-cache)。准备后的文件 SHA-256、计数和模型 revision 见 [data-manifest.json](provenance/data-manifest.json)。本分支不重复发布原始数据集。

## 3. SFT 初始化

各架构使用同一份 20,000 条参考解答，seed 0，训练 1 epoch、1,250 次更新。有效 batch=16，microbatch 的实际配置保存在 raw/sft 下。LoRA 学习率为 2e-4，新增模块为 1e-3，AdamW weight_decay=0；warmup 与余弦衰减见归档代码。总序列上限为 1,536 token，参考回答上限为 1,024 token。第 500、1000、1250 步保存权重。

每组 RL 都从自身 SFT 第 1,250 步开始。B-SCR 从 B 的 SFT 权重开始，G-SCR 从 G 的 SFT 权重开始；二者都没有接在普通 RL 的权重之后。因此 B/B-SCR 和 G/G-SCR 是相同架构、相同 SFT 初始化下的不同 RL 目标对照。

## 4. 普通 RL：A—G

参考仓库分支 hbcot-v3-gsm8k-mtp 的 c918aaef8e00225f52a2a9edbf95941bb9bfc025，原入口为 scripts/gsm8k_block_rl.py；实际小模型入口为 [small_b_rl.py](code/scripts/small_b_rl.py)。算法一致性与接入差异分别保存在 [RL_PARITY.json](provenance/RL_PARITY.json) 和 [RL_COMPATIBILITY.patch](provenance/RL_COMPATIBILITY.patch)。

每步取 32 道问题，每题独立采样 8 条回答，温度 1.0。沿用原 extract_answer 和 normalize：最终数值答案正确奖励 1，否则 0；没有 #### 时允许提取最后一个数值。

对于同题回答 i，优势为：

$$A_i=r_i-\frac{1}{8}\sum_{j=1}^{8}r_j.$$

不除以组内标准差。损失是有非零优势回答的输出槽位 log probability 乘优势，取负求和，再除以这些回答实际输出的总槽位数。EOS 计入，EOS 之后的槽位不计入。同题八个奖励完全相同时，该组优势为零。

每批新采样只更新一次；不加入 PPO clipping、KL、熵奖励、长度惩罚或格式奖励。

## 5. 原始重组 RL：B-SCR、G-SCR

使用 [neural/reinforce.py](code/neural/reinforce.py) 的 cross_reinforce_loss，Git blob 为 6a4df1066931206b2ca0841605776ac7875ab5f0。实际自然语言入口为 [small_b_scr.py](code/scripts/small_b_scr.py) 和 [small_b_scr_core.py](code/scripts/small_b_scr_core.py)。

目标为：

$$J_{\mathrm{cross}}=\mathbb E[U_A U_B U_C],\qquad U_A,U_B,U_C\in\{0,1\}.$$

这是 baseline=0 的原始乘积目标，没有叠加普通任务奖励，也没有改成 survival、contrast 或 CVaR 目标。

每步流程：

1. 取 32 道问题。每题先采样一条未按答案筛选的完整探索轨迹，在实际块边界上均匀选一个分叉点；分叉前的离散块作为共享上下文，不为探索前缀额外附加交叉目标的梯度。
2. 每个共享前缀下采样 8 条父分支，固定组成 4 对；每步共 128 次父对子尝试，不反复采样直到父分支成功。
3. 两个父分支都答对时，从两个父分支的第一个块逐槽混合：K=2 的掩码从 1、2 中均匀取；K=4 从 1—14 中均匀取。
4. 从问题与共享离散前缀重新编码，读入混合块 C，再独立生成 C 的后缀并验证最终答案。不能复用父分支在分叉后的隐藏状态或 KV。
5. 只有 A、B、C 全部成功时产生交叉梯度。损失对两父块与三条实际采样后缀的 log probability 求和，乘三分支乘积奖励取负，除以全部 128 次尝试。混合块 C 是确定函数，不添加独立 log π(C) 项。

父分支失败时跳过 C 的计算，对乘积目标等价于零奖励，不是额外的筛选奖励。父块内 EOS 后仍采样的潜在槽位可能被交换进 C，因此父块全部 K 个槽位进入交叉信用分配；其余后缀在 EOS 后的槽位不进入损失。

没有成功三元组时不调用 optimizer.step，但仍计为一个采样步骤，scheduler 按原流程推进。日志中的 reward_mean 是父分支正确率；真正乘入 SCR 损失的是 cross_reward_mean。两者不能混用。

## 6. 共同训练配置与实际执行

| 参数 | 配置 |
| --- | --- |
| RL 采样步数 | 500 |
| 问题数 / 每题父回答数 | 32 / 8 |
| 训练与评估生成上限 | 1,024 token |
| 训练温度 / 评估解码 | 1.0 / 贪心 |
| LoRA 学习率 | 2e-5 |
| writer/reader 学习率 | 1e-4 |
| 优化器 | AdamW，weight_decay=0 |
| warmup | 10 步，随后保持学习率 |
| 梯度裁剪 | LoRA 与新增模块分别裁剪至 1.0 |
| 物理 rollout batch / 反向 slot budget | 16 / 1024 |
| 评估 batch | 16 |
| 验证与保存 | 第 0 步验证，此后每 50 步验证并保存 |
| 单进程显存预算 | 16 GiB |

最初已启动的 150 步普通 RL 完成后，从最后训练检查点恢复至 500 步；没有从验证集最佳权重续训。恢复包含参数、Adam、scheduler、题目顺序与所有相关随机状态。F、B、D 迁移 GPU 时分别从 350、300、200 步的完整状态恢复，重跑了 21、44、13 个未保存步骤；最终历史按恢复后的 1—500 步归档。额外计算和中断不能被当成等预算的 GPU 小时比较。迁移记录见 [GPU_MIGRATION_20261204.md](provenance/GPU_MIGRATION_20261204.md)。

SCR 除父回答之外还有探索轨迹、混合验证、前缀重算，因此与普通 RL 的总生成量和计算量不相等。每步具体 token、主干调用、耗时、奖励和更新标记均在 [training.csv](training.csv) 中。普通 RL 与 SCR 的 loss 尺度、归一化分母不同，不按 loss 数值大小判断优劣。

## 7. 评估与结果

答案准确率是相同数值验证器判对的题数除以 1,319。平均 token 和平均主干调用次数对全部测试题取均值。tokens_per_step 是总输出 token 除以总主干调用次数。unfinished 表示达到生成上限仍未输出 EOS 的题目比例。

同时报告两种检查点口径：

- 固定第 500 步，比较相同采样步数后的模型。
- 选取 200 题 dev 准确率最高的检查点；并列保留较早步骤，再报告该模型的测试成绩。不能用测试集选择检查点，也不能逐组挑两个口径中较好的测试成绩。

G-SCR 的 dev 最佳步骤为 0，即 SFT 初始化；其后没有 RL 检查点超过初始 dev 准确率。所有检查点对应的完整指标见 [TABLES.md](TABLES.md)。

![第500步结果与准确率/主干调用次数关系](figures/final_results.png)

普通 RL 曲线使用训练奖励的尾随 20 步均值；开头不足 20 步时使用已有步骤。dev 曲线保留每 50 步的原始评估值，不进行平滑。横轴是采样步数。

![普通RL训练奖励与验证准确率](figures/ordinary_training.png)

重组曲线区分普通 RL、SCR 的 dev 表现、实际交叉奖励与累计参数更新。右下角是每 20 步内所有成功三元组除以所有成功父对子；分母为零时留空，不填零。

![重组RL的有效信号与实际参数更新](figures/recombination_training.png)

B-SCR 共尝试 64,000 对，13,688 对父分支同时成功，11,967 个三元组成功，实际更新 500 次。G-SCR 共尝试 64,000 对，仅 546 对父分支同时成功、410 个三元组成功，实际更新 143 次。成功三元组占全部尝试分别为 18.698% 和 0.641%。

在成功父对子中，子分支正确率分别为 87.43% 和 75.09%。这些是训练过程中不断变化的策略、前缀和成功条件下的聚合值，不是固定测试分布上的重组能力评测；不能用它们单独证明块内 token 已经可以可靠重组。

## 8. 证据支持的结论与边界

1. K=2 普通 RL 能改善当前模型的任务表现，但第 500 步的 C、B 都没有保持 A 的解题准确率。架构变化在当前训练条件下有明显代价。
2. 当前原始 SCR 目标下，B-SCR 比 B 低 17.21 个百分点，G-SCR 比 G 低 4.85 个百分点。这轮实验不支持 SCR 优于普通 RL。
3. K=4 的 SFT 初始化 dev 正确率低，SCR 的成功父对子与三元组信号稀疏。G-SCR 有 357 步没有参数更新。这提供了训练信号不足的直接证据，但没有隔离初始化、奖励形式和模型容量各自的因果贡献。
4. G-SCR 第 500 步平均只输出 13.69 个 token，准确率 2.88%；较少调用不能解释为保持解题能力的加速。F/G 的 dev 选模结果也存在非常短的输出。
5. 只有一个随机种子，没有跨种子方差或显著性结论；没有在相同 GPU 并发条件下测量这批 RL 权重的端到端延迟，也没有匹配总 FLOPs 或 GPU 小时。结果不足以否定所有重组目标，也不足以用于宣称稳定的主实验优势。

## 9. 归档结构与复核

- raw/A—G、raw/B-SCR、raw/G-SCR：从集群复制的原始 report、逐步日志、完成标记与可用配置。
- raw/sft：可用的原始 SFT 配置与评估元数据，供核查初始化；本文主表使用 RL 评估口径。
- code：本次集群实际使用的 Python 源码快照，保持原字节；不覆盖仓库当前训练代码，也不包含队列/监控入口。
- provenance：数据哈希、数据下载版本、训练环境、算法一致性检查、恢复检查和历史部署协议。
- summary.json / summary.csv：九组最终与 dev 选模指标；training.csv：全部 4,500 条采样步骤记录；dev.csv：99 条验证记录。
- figures：三个多面板图的 300 DPI PNG 与 SVG；build_results.py：从原始报告重建表格和图。

续训或迁移目录中的原始 history.jsonl 可能只包含该阶段；完整 1—500 步曲线使用各组 report.json 中恢复合并后的 history。training.csv 从后者生成，不把被回退重跑的步骤重复计为额外训练步数。

历史 RUN_PLAN、RL_PROTOCOL、SCR_PROTOCOL 中的队列启动与 GPU 分配记录描述当时部署，不代表当前仍有进程运行。2026-12-05 查询时，九组训练和评估进程均已退出，队列守护关闭，本次发布没有重新启动训练或监控。

export-manifest.json 为每个导出文件记录源路径、字节数和 SHA-256。远端源码通过归档部署，没有远端 Git HEAD；不能把当前结果分支的基础提交冒充实验源码提交。算法来源由上面的源提交/blob、原有 parity 记录和实际 code 快照共同确定。

模型张量、优化器状态和原始数据集不放入 Git。已保存的模型路径和大小见 [rl-weight-locations.json](provenance/rl-weight-locations.json) 与 [scr-weight-locations.json](provenance/scr-weight-locations.json)。各运行目录根部的 lora/adapters 是 dev 选出的权重；final/ 是第 500 步权重。G-SCR 根部是第 0 步，不是训练后的最终模型。

在本目录运行：

~~~bash
python -m pip install numpy matplotlib
python -B build_results.py --check-only
python -B build_results.py
~~~

检查覆盖原始文件哈希、九条连续 1—500 步历史、200/1319 题评估数量、dev 选模规则、SCR 奖励计数和源码语法。训练复现步骤见 [REPRODUCE.md](REPRODUCE.md)。
