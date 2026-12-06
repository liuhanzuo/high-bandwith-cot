# A–G 组 SFT 后的 RL 部署

## 参考版本与一致性结论

采用仓库分支 `hbcot-v3-gsm8k-mtp` 的提交 `c918aaef8e00225f52a2a9edbf95941bb9bfc025`。参考脚本为 `scripts/gsm8k_block_rl.py`，Git blob 为 `f4c05dfd0fa5c50733dd6374b897e363b1c49c29`。运行参数对应已完成的 `experiments/gsm8k-rl-27b-mtp-std-k2.json`，而非 main 分支早期的有限 logits 算术实验。

原脚本保留在 source/scripts/gsm8k_block_rl.py。适配后的入口为 source/scripts/small_b_rl.py。RL_COMPATIBILITY.patch 记录全部差异，RL_PARITY.json 记录源文件哈希和未改动算法片段的哈希。

已在集群通过 A–E 真实 SFT 权重加载、解码一致性和有限梯度反向传播检查，结果保存于 rl-real-checkpoint-checks.json。七组 CPU 数值检查均通过：SFT 与 RL 贪心解码一致；缓存采样时的动作概率与训练重算一致；EOS 之后的槽位不进入损失；物理拆批前后的损失和梯度一致。优化器初始化、采样、奖励、优势、策略损失和更新片段与分支原脚本逐字相同。

## 环境和奖励

任务为 GSM8K 数学问答。模型根据问题和原有 standard 提示生成完整回答；原脚本的 extract_answer 和 normalize 提取并规范化最终数值答案。答案正确奖励为 1，错误或无法提取奖励为 0。原脚本允许在没有 #### 标记时提取最后一个数值，此规则保留。

不增加格式奖励、长度惩罚、未结束惩罚、KL 正则、熵奖励、难度筛选或准确率门槛。

## 训练方法与参数

采用原脚本的 on-policy、GRPO-style 组内中心化策略梯度。每题的优势为该回答奖励减去该题 8 条回答的平均奖励，不除以标准差。每批新采样后只更新一次，不加入 PPO ratio clipping。

损失为有效 rollout 的各输出槽位 log probability 乘优势、取负并求和，再除以这些 rollout 实际输出的总槽位数，包含 EOS，不包含 EOS 后槽位。同题 8 条回答奖励全部相同时优势均为零，该组不产生梯度，与原脚本一致。

| 参数 | 配置 |
| --- | --- |
| RL 步数 | 500，总步数，由用户在 2026-12-04 明确延长 |
| 每步问题数 | 32 |
| 每题采样数 | 8，共 256 条回答/步 |
| 采样温度 | 1.0 |
| 训练生成上限 | 1024 token |
| 评估生成上限 | 1024 token，贪心解码 |
| 主干更新范围 | 原 SFT 的 LoRA，基础参数保持原设置 |
| LoRA 学习率 | 2e-5 |
| 输出和读入模块学习率 | 1e-4 |
| 优化器 | AdamW，weight_decay=0 |
| 学习率 warmup | 10 步，与原脚本相同 |
| 梯度裁剪 | LoRA 和适配器分别裁剪至 1.0，与原脚本相同 |
| 验证步数 | 0、50、100，之后每 50 步直至 500 |
| seed | 0，采样 generator seed=1 |

## 模型与数据

基础模型为 /data/model/GJY-HBC-Qwen2.5-Math-1.5B-Instruct，模型 revision 为 aafeb0fc6f22cbf0eaeed126eff8be45b0360a35。训练环境沿用项目 .venv，Python 3.10.20、Torch 2.8.0+cu128、Transformers 4.57.1、PEFT 0.17.1，GPU 为 A100-SXM4-40GB。

每组从自身 SFT 第 1250 步的 LoRA 和 writer/reader 权重开始，不重新初始化或替换架构。A 保留标准词表头；B/G 保留独立头加压缩，K 分别为 2/4；C/E 保留串行头加展开，K 分别为 2/4；D/F 保留串行头加压缩，K 分别为 2/4。展开组的 rollout 和概率重算均使用展开前缀；压缩组均使用原 MixingBlockReader 和原位置编号规则。

RL 使用 prepared/rl.jsonl 的 7273 道 GSM8K 训练题。MetaMath 只属于此前的 SFT，不加入 RL 题池。验证使用 SFT 前已排除的 200 道 GSM8K 题，测试为完整的 1319 道 GSM8K test。沿用预先留出的验证集，避免在 SFT 后重新划分导致验证题已参与 SFT。三个文件哈希与 prepared/manifest.json 一致。

## 调度、产物与评估

队列入口为 `python -B -u -m scripts.small_b_rl_queue`。独立监督进程写入项目下的 rl-queue.pid 和 rl-queue-status.json，每 5 秒检查 GPU。按照用户“有卡就用”的要求，优先使用空闲卡，也允许有余量的共享卡：利用率连续三次低于 80%，剩余显存至少 20 GiB，排除仍在运行本项目 SFT/RL 的 GPU，包含 GPU6。启动时记录共享状态。这仅影响 GPU 调度，不改变训练目标和算法。

SFT 保存函数最后写入 checkpoint-01250/config.json。该文件与 LoRA、training.pt 均存在时，RL 即可使用完整最终权重，不必等待 SFT 的测试和延迟测量结束；如果对应 GPU 仍在评估，则等待其他可用 GPU。

物理 rollout batch 为 16，反向传播 slot budget 为 1024，评估 batch 为 16，沿用每进程 16 GiB 显存预算。这些值仅适配 40GB 集群资源。每步 32 题、每题 8 条回答、总槽位归一化和一次优化器更新保持不变。不同物理批次下随机采样的具体轨迹不要求逐 token 相同。

每 50 步验证并保存模型、优化器、scheduler 和 RNG。额外保留 final 权重；根目录保存验证集准确率最高的权重，允许最佳权重为 RL 第 0 步，与原脚本一致。训练结束后，分别评估最后一步与最佳验证权重的完整测试集表现，不用测试集选权重。

每步记录 reward_mean、全对/全错组比例、有梯度的 rollout 数、输出长度、主干调用次数、未结束比例、策略损失、熵、梯度范数与耗时。最终报告准确率、平均 token 数、平均主干调用次数、tokens_per_step 和未结束比例。GPU 共享条件下的速度数据需记录并发状态；调用次数不直接等同于 FLOPs 或实际加速。

项目目录：/home/tao/gjy/GJY-HBC-small-B-20261203。

训练结果：/data/GJY-HBC-small-B-20261203/rl/<组别>-seed0。

训练日志：项目目录下 logs/RL-<组别>-seed0-attempt1.log。

检查证据：项目目录下 rl-checks.json、rl-parity.PASS、RL_PARITY.json、RL_COMPATIBILITY.patch。

## 2026-12-04 延长至 500 步

用户要求七组 RL 总步数统一延长到 500，不是额外再训练 500 步。参考实验原预算为 150 步；奖励、优势、策略梯度、优化器、学习率、采样数、数据和各组架构不变。

已经启动的进程保留原来的 150 步循环，原进程不会被中断或回退。原阶段完成后，队列从该组 checkpoint-00150 的最后训练权重继续执行第 151 至 500 步，不从验证集选出的最佳权重重启。恢复内容包括 LoRA、输出头、读入器、Adam 状态、scheduler、Python/Torch/CUDA 与采样 generator 的随机状态、题目抽样顺序和历史最佳验证状态。学习率 warmup 不重置。

尚未启动的组直接运行 500 步。续训结果写入 rl/<组别>-seed0-to500，保留原 150 步阶段的全部结果。新目录继承前 150 步的训练与验证记录，因此完整曲线连续。第 150 步原有测试保留为中间阶段结果，最终结果以第 500 步和截至第 500 步的最佳验证权重为准。

七组 CPU 数值检查确认：恢复后下一步的采样结果、损失、模型参数、优化器状态、scheduler、Python/Torch/采样 RNG 和题目顺序与连续训练完全一致。证据保存在 rl-resume-checks.json、rl-resume-parity.PASS。原奖励、优势、损失、采样和更新代码片段哈希保持不变。
2026-12-04 16:23 调度更新：用户要求让卡，GPU 调度现仅限 GPU1、2、3、4，覆盖此前包含 GPU6 或全部 GPU 的规则。两个队列均读取 gpu-placement.json。算法与训练参数不变，迁移记录见 GPU_MIGRATION_20261204.md。
