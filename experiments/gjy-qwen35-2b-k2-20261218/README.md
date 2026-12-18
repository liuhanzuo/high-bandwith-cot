# Qwen3.5-2B 的 K=2 压缩回读实验

这次实验测量链式 MTP 每次写出两个 token、再用 Mixing Reader 将它们压成一个位置后，模型还能保留多少数学解题能力。基于上游提交 [449733f](https://github.com/liuhanzuo/high-bandwith-cot/commit/449733f49fa330c6e218bfef5aa04aa80ebfa0b9)。归档于北京时间 2026 年 12 月 18 日 09:40。

## GSM8K 全量测试

| 模型 | 答对 / 1,319 | 准确率 | 平均主干前向次数 | token / 前向 | 全集耗时（秒） | 耗时加速比 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 AR CoT | 1,032 | 78.24% | 441.91 | 0.998 | 1,390.26 | 1.000× |
| 纯数学 SFT，K=2 | 679 | 51.48% | 203.66 | 1.993 | 1,145.18 | 1.214× |
| 混合 SFT，K=2 | 595 | 45.11% | 196.45 | 1.993 | 1,093.72 | 1.271× |

纯数学组平均少用 53.91% 的主干前向，准确率下降 26.76 个百分点。对照 AR，纯数学组丢掉 412 题、追回 59 题。混合组丢掉 476 题、追回 39 题。两组分别只有 28 和 16 道丢失的题触及 1,024 token 上限。生成长度上限无法解释大部分差距。

三组按表中顺序在同一张共享 A100-SXM4-40GB 上独立启动，使用同一份测试集、标准逐步求解提示、贪心解码、批大小 32 和 1,024 token 上限。取最后一个 `####` 后的第一个数值，缺失时回退到全文最后一个数值。每组先用 32 题预热 16 个 token，CUDA 同步后计时，排除加载和预热。加速比等于 AR 总耗时除以各组总耗时。输出长度和共享负载会影响耗时。每组只测了一次。两个检查点重新加载后逐题对错均与训练结束时一致。

旧版仅训练 MTP 头、以两个位置回读的 CE K=2 曾达到 73.62%。该组训练数据、可训练参数和评测批大小都不同，见 [历史记录](results.json) 中的 `history_baselines`。现有结果无法单独估计压缩的因果效应。

## 训练和数据

主干先预测第一个 token。原生 MTP 模块结合主干隐状态和第一个 token 预测第二个 token。下一步主干读入该块的一个混合向量。训练使用参考轨迹上的逐 token 交叉熵，同时更新 rank 64 的 LoRA、MTP 模块与 Mixing Reader。两组均从同一基座初始化，随机种子为 0，训练一轮。两组均未使用 RL 或 DPO。

| 组别 | 数据 | 训练序列 | 优化步数 | 跳过更新 |
|---|---|---:|---:|---:|
| `big2-mtp-std-k2` | 全部通过筛选的数学轨迹 | 89,653 | 5,604 | 0 |
| `gen-mtp-k2` | 数学子集 30,000 条、Tulu 及 ProLong 窗口 | 82,340 | 5,307 | 0 |

数学候选来自 GSM8K 训练题和 MetaMathQA 的 GSM 类问题，按题面排除已有开发及测试题。用同一 2B 基座贪心生成 109,705 条轨迹，其中 60,000 条来自已有生成结果。只用正确且未截断的数学轨迹。Tulu 来自基座对 Tulu-3 提示的回答，ProLong 64K 用教材、论文、书籍和代码各自首分片构造 9,012 个窗口。混合组还应用上游的长度过滤与分桶。原 27B 私有题单和采样记录未公开，本次从相同公开数据源重建，无法保证逐条一致。

首次训练整批反向传播显存溢出。正式运行保留上游批次顺序、分桶和每批一次优化更新，物理微批最多 4 条，较长序列使用更小微批。每份交叉熵求和后除以原批有效目标 token 数，包含 EOS，忽略填充。16 条短样本上的梯度余弦相似度为 0.99975，存在浮点差异。详见 [训练补丁](train.patch) 和 [配置与运行环境](results.json)。

## SWE-Gym 采样快照

这部分是抗循环 DPO 之前的原始 AR 采样，尚未评测 K=2 策略。公开题库 2,438 题中有 2,371 个镜像获得确认，28 个被两个镜像站共同报告为缺失，39 个未能确认。使用上游 `prepare_tasks.py` 排除与 SWE-bench Verified 重合的仓库和题目，按种子 20261204 抽取 1,000 题。采用本地 FUSE 可写层，沿用上游标准补丁通过、空补丁失败的环境验证条件。

快照中 26 个环境通过验证，2 个未通过，10 个拉取失败。24 道已评分题中，14 道达到 100 次调用上限，10 道触及单次生成长度上限。9 道出现至少 3 次连续重复，0 道主动提交。测试器在停止后提取工作区差异，1 道通过测试。已评分任务受镜像可用性影响，不能据此估计 1,000 题的最终通过率。

## 复核与复现

在仓库根目录运行以下命令。第一条仅用 Python 标准库，检查逐题统计、完整训练日志和 SWE 快照。

```bash
D=experiments/gjy-qwen35-2b-k2-20261218
python "$D/verify.py"
git apply --check "$D/train.patch"
```

[逐题判分](gsm8k_paired.csv) 保留题号、对错、主干前向次数、生成长度和答案标记。训练曲线见 [纯数学](math_train.csv) 和 [混合](mix_train.csv)，步号从 0 开始。[SWE 快照](swe_ar_snapshot.csv) 只含任务编号和指标。[SHA-256](sha256.json) 记录输入、检查点、原始预测和运行脚本的散列。仓库不包含模型权重、原始轨迹和完整提示。运行脚本的散列对应集群原件，补丁省略了集群默认路径。

在干净的本分支副本中使用以下命令复跑。设置 `MODEL`、`DATA` 和 `OUT` 分别指向基座模型、按校验表准备的输入目录和新的结果目录。补丁仅适用于本实验的 K=2 MTP 训练。

```bash
set -eu
D=experiments/gjy-qwen35-2b-k2-20261218
git apply "$D/train.patch"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
train() {
  python scripts/gsm8k_block_train.py --model "$MODEL" --test "$DATA/test.jsonl" \
    --k 2 --writer mtp --reader mixing --format standard --epochs 1 --batch-size 16 \
    --lora-rank 64 --adapter-rank 64 --lora-lr 0.0002 --adapter-lr 0.001 --mtp-lr 0.00002 \
    --eval-batch-size 32 --max-new-tokens 1024 --seed 0 "$@"
}
train --traces "$DATA/combined-v2-traces-train.jsonl" --output-dir "$OUT/math"
train --traces "$DATA/combined-v2-traces-train.jsonl::30000" "$DATA/tulu.jsonl" "$DATA/prolong_windows.jsonl" \
    --max-batch-tokens 32000 --max-seq-tokens 14000 --output-dir "$OUT/mix"
python "$D/benchmark.py" --model "$MODEL" --test "$DATA/test.jsonl" --output "$OUT/eval/ar"
for group in math mix; do
  python "$D/benchmark.py" --model "$MODEL" --test "$DATA/test.jsonl" \
    --checkpoint "$OUT/$group" --output "$OUT/eval/$group"
done
```
