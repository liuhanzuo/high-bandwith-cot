# 独立头加压缩：B-SCR 与 G-SCR

## 新增实验与初始化

新增 B-SCR（K=2）和 G-SCR（K=4），分别使用 B、G 最终 SFT 第 1250 步的 LoRA、独立 CalibratedSlotWriter 和 MixingBlockReader。两组均从 SFT 开始，不接在已有普通 RL 权重之后。原 A–G 普通 RL 全部保留，因此 B 对 B-SCR、G 对 G-SCR 比较的是同初始化架构下不同 RL 目标的结果。

采用 Qwen2.5-Math-1.5B-Instruct、原项目 .venv、7273 道 GSM8K RL 训练题、200 道 SFT 前留出验证题和 1319 道测试题。题池与文件哈希沿用 prepared/manifest.json。MetaMath 只属于此前 SFT，不进入 RL 题池。

## 原始重组目标

原始代码为 neural/reinforce.py 的 cross_reinforce_loss，Git blob 为 6a4df1066931206b2ca0841605776ac7875ab5f0。已核对更新分支 hbcot-v3-gsm8k-mtp@efb126712bf275ea1b06321e04d8f9c58ecfe111，此函数未改动。

三条分支最终答案正确时分别记为 U_A、U_B、U_C，奖励均为 0 或 1。目标为 J_cross = E[U_A U_B U_C]，baseline=0。损失使用两父块的采样 log probability 与三条独立后缀的采样 log probability 之和，乘三分支乘积奖励并取负。

本次使用已实现的未归一化原始交叉目标，不使用有限策略的 survival/contrast/CVaR 变体，也不加入 proposal 中未固定系数的 J_task + eta J_cross 混合目标。没有新增长度惩罚、KL、熵奖励、格式奖励、准确率门槛或成功重采样门槛。答案提取函数和数值规范化函数沿用当前普通 RL。

## 自然语言接入流程

仓库此前的神经重组实验使用 DAG 单块验证器，没有可直接运行的 GSM8K 重组训练入口。本次新增 scripts/small_b_scr.py 与 scripts/small_b_scr_core.py，接入原交叉目标和最终答案验证，保留原 SFT 架构。

每步 32 道问题。每题先用当前策略采样一条未经过答案筛选的完整探索轨迹，再在其实际生成块边界上均匀选一个分叉点。分叉点之前的离散块作为共享上下文；不保留任何父分支在分叉点之后的隐藏状态或 KV。该共享前缀视为给定训练状态，不为探索前缀额外附加交叉分支的 log probability。

在每个共享前缀下独立采样 8 条父分支，固定配为 4 个 A/B 对。因此每步总计 256 条父分支、128 次父对子尝试。每对只有两个父分支都答对，才需要实际运行混合分支：若任一父分支失败，U_A U_B U_C 对任何 C 都是零，跳过 C 的计算与原目标等价。不会反复采样直到得到两个成功父块。

对两个成功父分支的第一个块，均匀采样一个非平凡 K 位掩码：K=2 时为 1 或 2，K=4 时为 1 至 14。逐槽使用原 mix_packets 函数确定 C。随后从相同问题和共享离散前缀重新编码，读入 C，经原 reader 和 backbone 生成 C 的全部后缀，再验证最终答案。不存在父分支后缀 KV 的复用。

C 的混合块是父块与外生掩码的确定函数，不添加 log pi(C)。只对 C 后续实际采样的后缀计入 log probability。若 C 的混合块已包含 EOS，C 没有后缀采样项。父块内 EOS 之后仍实际采样的槽位可能被交换进 C，因此父块的全部 K 个槽位均计入交叉信用分配；父分支其他后缀的 EOS 后槽位不计入损失。

只有三条分支都成功的样本产生原始交叉梯度。损失按所有 128 次父对子尝试取平均，不按成功对子数或输出 token 数归一化。实现调用原 cross_reinforce_loss，并用线性可加性做物理拆批。无成功三元组时不调用 optimizer.step，与当前普通 RL 在无有效优势时的处理一致；该步仍计入采样预算，实际优化器更新次数单独报告。

## 固定训练配置

| 参数 | 配置 |
| --- | --- |
| 训练步数 | 500 |
| 问题数/步 | 32 |
| 父分支数/题 | 8，固定组成 4 对 |
| 探索轨迹数/题 | 1，用于共享前缀采样 |
| 子分支数/题 | 0–4，仅验证成功父对子 |
| 温度 | 1.0 |
| 完整回答上限 | 1024 token，包含共享前缀 |
| LoRA 学习率 | 2e-5 |
| writer/reader 学习率 | 1e-4 |
| 优化器 | AdamW，weight_decay=0 |
| warmup | 10 步 |
| 梯度裁剪 | LoRA、适配器分别为 1.0，沿用普通 RL |
| seed | 0；采样 generator seed=1；前缀和掩码 RNG seed=2 |
| rollout 物理批次 | 16 |
| 反向 slot budget | 1024 |
| 评估物理批次 | 16 |
| 每进程显存预算 | 16 GiB |
| 验证和保存 | 第 0 步验证，之后每 50 步验证和保存 |

保存 LoRA、writer/reader、Adam、scheduler、Python/Torch/CUDA 与采样 generator 状态，以及前缀/掩码 RNG、题目抽样顺序和历史最佳验证状态。最终分别评估最后一步与最佳验证权重的完整测试集。推理仍为原有单条独立头加压缩链，重组只在训练期发生。

## 指标与预算记录

每步保存父分支答案成功率、128 次尝试中的成功父对子数、成功三元组数、parent_pair_coverage、cross_reward_mean、kappa、完全相同的成功父块对子数、梯度范数、是否实际执行优化器更新，以及三类轨迹各自的生成 token、主干调用次数、耗时。没有成功父对子时 kappa 为 null。

普通 RL 的同一问题数、父分支数和 500 步与 SCR 一致，但 SCR 增加了探索轨迹、混合验证和共享前缀重算，因此不声称总生成 token、FLOPs 或 GPU 小时已匹配。完整记录额外成本，不能只按优化步数宣称算法效率更高。

验证/测试指标沿用答案准确率、平均生成 token、主干调用次数、tokens_per_step 和未结束比例。三分支乘积信号可能稀疏，必须同时报告采样步数和真实优化器更新次数；不会在零信号时自动切换为普通 RL 或改造奖励。

## 检查与部署

CPU 数值检查已通过 K=2、K=4：空共享前缀时与原 SFT 解码一致；缓存采样状态与训练概率重算一致；逐槽非平凡混合；C 重新经过 reader/backbone；无独立 child-block score；父 EOS 后潜在动作的信用分配；原始五项交叉损失与拆批损失/梯度一致；父失败时交叉梯度为零。证据为 scr-checks.json、scr-source.PASS。

独立队列为 scripts/small_b_scr_queue.py，状态为项目目录下 scr-queue-status.json，每 5 秒查看全部 GPU，包含 GPU6。利用率连续三次低于 80%、剩余显存至少 20 GiB 时可启动，优先空闲卡。允许使用普通 RL 所在卡的剩余计算与显存，记录共享状态，不停止或修改普通 RL。

项目目录：/home/tao/gjy/GJY-HBC-small-B-20261203。

训练结果：/data/GJY-HBC-small-B-20261203/scr/B-SCR-seed0 和 /data/GJY-HBC-small-B-20261203/scr/G-SCR-seed0。

日志：项目目录下 logs/SCR-B-seed0-attempt1.log 和 logs/SCR-G-seed0-attempt1.log。

2026-12-04 16:23 调度更新：用户要求让卡，GPU 调度现仅限 GPU1、2、3、4，覆盖此前包含 GPU6 或全部 GPU 的规则。两个队列均读取 gpu-placement.json。算法与训练参数不变，迁移记录见 GPU_MIGRATION_20261204.md。
