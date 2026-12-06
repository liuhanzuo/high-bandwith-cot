# GJY-HBC 小模型 A–G 实验记录

本项目使用 Qwen2.5-Math-1.5B-Instruct，模型 revision 为 aafeb0fc6f22cbf0eaeed126eff8be45b0360a35。

| 组别 | 块宽度 | 写入方式 | 读入方式 |
| --- | --- | --- | --- |
| A | 1 | 原词表头 | 标准逐 token |
| B | 2 | 两个独立槽位 | 混合读入器压回一个位置 |
| C | 2 | 轻量串行槽位头 | 两个普通位置 |
| D | 2 | 与 C 同结构的串行头 | 混合读入器压回一个位置 |
| E | 4 | 轻量串行槽位头 | 四个普通位置 |
| F | 4 | 与 E 同结构的串行头 | 混合读入器压回一个位置 |
| G | 4 | 四个独立槽位 | 混合读入器压回一个位置 |

第一阶段共用 20,000 条 SFT 数据，其中 GSM8K 原始解答 7,273 条，MetaMathQA 参考解答 12,727 条。200 道 GSM8K 验证题在 SFT 前留出。GSM8K test 共 1,319 道。MetaMath 改写题按原始题关联检查留出集，训练集内保留不同改写。prepared/manifest.json 记录文件哈希。

每组先运行 seed 0、1 个 epoch、1,250 次优化器更新。有效 batch 为 16，microbatch 为 8，出现显存不足时减小 microbatch 并保持有效 batch。LoRA rank/alpha 为 64/64，LoRA 学习率 2e-4，新增头和读入器学习率 1e-3。训练总序列上限 1536，参考回答上限 1024。第 500、1000、1250 步保存 checkpoint，并用相同验证集评估。最终对完整测试集贪心作答。

batch-1 完整解题延迟使用按测试 ID 的 SHA-256 排序取前 32 题，每题重复 3 次。计时包含 prefill 和完整生成。共享 GPU 情况写入 latency.json，这些测量需结合并发状态解释。训练利用率写入 gpu-utilization.csv。

第二阶段 A–G 七组 RL 队列已部署。按 hbcot-v3-gsm8k-mtp 分支 c918aae 的原 RL 方法运行，从每组 SFT 第 1250 步权重继续，等待可用 GPU 自动启动。完整协议、参数与一致性证据见 RL_PROTOCOL.md。

代码目录为 /home/tao/gjy/GJY-HBC-small-B-20261203/source。
环境目录为 /home/tao/gjy/GJY-HBC-small-B-20261203/.venv。
日志和队列状态在 /home/tao/gjy/GJY-HBC-small-B-20261203。
数据和模型训练产物在 /data/GJY-HBC-small-B-20261203。
共享基础模型在 /data/model/GJY-HBC-Qwen2.5-Math-1.5B-Instruct。

GPU 队列每 5 秒检查所有卡，包含 GPU 6。连续三次采样利用率低于 10%、剩余显存至少 20 GiB 时可启动下一组。优先使用没有其他计算进程的卡。每个进程的 PyTorch 显存上限设为 16 GiB。各组最多占用一张卡。运行中发现 OOM 会保留失败日志并以更小 microbatch 重新尝试。

训练前 CPU 检查已通过，覆盖 K=1 与原模型生成一致、K=2/4 展开读入前缀正确、分块损失及梯度一致、缓存生成与无缓存参照一致。

2026-12-04 更新：按用户要求，A–G 七组 RL 总步数延长至 500。运行中的 150 步进程保留，阶段完成后恢复完整训练状态继续至 500；尚未启动的组直接运行 500。每 50 步验证、保存，算法、奖励和架构不变。

2026-12-04 新增：B-SCR（K=2）与 G-SCR（K=4）两条独立头加压缩重组 RL，各从自身 SFT 最终权重开始训练 500 步，原普通 RL 对照继续。采用 neural/reinforce.py 的原始 cross_reinforce_loss，详细流程、信用分配和预算记录见 SCR_PROTOCOL.md。

2026-12-04 16:23 资源迁移：按用户要求，F 从 GPU5 到 GPU1，B 从 GPU6 到 GPU1，D 从 GPU7 到 GPU2。当前仅允许 GPU1–4，GPU0、5、6、7 保留给集群其他任务。不得恢复旧的全卡自动占用规则。回退步数和恢复证据见 GPU_MIGRATION_20261204.md。

2026-12-04 用户更新：不再实时监控 GPU1 显存。保持全部训练运行、队列守护关闭，等待用户主动通知 GPU1 可以合并后再迁移。不得自动监控、抢卡、重启守护或执行迁移。
