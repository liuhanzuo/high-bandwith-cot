# Cold-start v3：原生文本编码 + 校准 writer（2026-11-30）

## 结论

- v2 停在 `Z≈0.04` 的原因已经定位，并且有实验证据：prompt 全部由随机初始化的新 token 组成；全局梯度裁剪几乎把 writer 的更新清零；writer 输入被一个与 prompt 无关的共模分量主导。v2 的 writer 实际收敛到了"输入无关"的最优 CE。
- v3 改用 Qwen 原生文本、先训练展开教师、使用校准低秩 writer，并按配置划分数据之后，封存审计（3 个种子 × 2 个系列）中 **Z 达到 0.250–0.255**，有效成功模式数 1.71–1.73，熵 0.70–0.71。
- **writer 阶段门槛仍未通过**：参考模式覆盖率为 0.754–0.791，门槛是 0.90。按停止规则，没有继续扫超参数，也没有进入 reader 或 RL 阶段。
- 有限策略 pilot 证明：在"独立头 + 乘积验证器"的设定下，保持组完整的交叉其 κ 恒为 0。所以换用可分解的验证器，并不能让 κ 衡量协调结构以外的东西（见最后一节）。

## 1. v2 失败诊断（`v2-writer-diagnosis.json`，脚本 `scripts/diagnose_v2_writer.py`）

| 现象 | 数值 |
|---|---|
| prompt 中新 token 的比例 | 34/34。新 embedding 范数 1.28，相当于 std=0.02 的随机初始化 |
| `--freeze-backbone` 先冻结、再 resize | resize 之后模型里没有任何可训练参数，新 embedding 也被冻结 |
| 第 0 步梯度范数 | backbone 103.2，slot_projections 19.4，extra_lm_head 55.7 |
| 全局裁剪系数 | 0.0084。50 步里 writer 参数路径总长 0.018，而投影矩阵范数为 110.9 |
| writer 输入几何 | |h|=144.1，|mean h|=142.3，样本间方差只占 2.6% |
| v2 最终训练 write CE | 1.57–1.65。输入无关最优 CE = 1.594，理想值 = 0.673 |
| 冻结特征上的线性探针（按 seed 划分，配置大量重叠） | x0 1.0，x1 1.0，s0_0 0.986，s0_1 0.934，块槽位 0.973/0.851 |
| writer 重放：原设置 | Z 0.041 |
| writer 重放：SGD 不裁剪 | Z 0.147，但熵 0.27、CE 8.98，不稳定 |
| writer 重放：AdamW 1e-5，2000×64 | Z 0.087，offset 槽 0.95，状态槽仍然很慢 |

另外，在 writer-only 设置下 reader 是随机冻结的，backbone 也从没学过用 value token 回答，所以 v2 的"延迟查询联合成功"按构造必然为 0，与 writer 学得好坏无关。

## 2. v3 改动

1. `neural/text_dag.py`：DAG 用 Qwen 原生文本表示，块的值用 `0`–`4` 这几个数字 token（id 15–19，连续）。prompt 固定 74 个 token，不需要 resize 词表。
2. **按第 0 层配置划分数据**：第 0 层一共 900 种配置，按哈希分成 train/dev/sealed = 629/88/183。v2 按 seed 划分时，测试集和训练集的配置几乎完全重叠。
3. `CalibratedSlotWriter`（`neural/block_interface.py`）：输入先用校准统计量标准化，再接每槽独立的低秩残差（rank 64，U 初始化为 0），最后共享 `lm_head`。初始化时每个槽位等于 backbone 的 next-token 分布。
4. 梯度裁剪按参数组分别进行；使用 AdamW；学习率只按 dev 选择；writer 保存后从磁盘重载，再做封存审计。
5. 展开教师采用 LoRA SFT（`scripts/qwen8b_text_teacher_sft.py`）：读块的 offset 在 0..4 中均匀随机；写块按 0.6/0.4 两种模式做自回归。

## 3. 展开教师（门槛 0）

| 设置 | s0_0 | s0_1 | s0_0+s0_1 | 备注 |
|---|---:|---:|---:|---|
| 零样本（sealed） | 0.24–0.31 | 0.26–0.38 | 0.19–0.27 | digit 概率质量 0.16–0.50 |
| 4-shot（sealed） | 0.96–0.97 | 0.88–0.94 | 0.30–0.36 | |
| 只训读 SFT（dev） | 1.0 | 1.0 | 0.83–0.84 | 训练准确率 1.0，存在过拟合 |
| 读+写 SFT（dev） | 1.0 | 1.0 | 0.86–0.88 | 自回归写块精确 Z=1.000（最小 0.998），模式比例 0.602/0.398 |
| 读+写 SFT（sealed 9000/19000） | 1.0 | 1.0 | 0.869–0.881 | |

求和查询没有达到 95% 的教师门槛。这不影响 writer 阶段，但 reader 阶段之前必须解决。

## 4. writer 阶段（sealed 9000/19000 × seed 101/202/303，给出范围）

| 设置 | exact Z | 覆盖率 | 有效模式数 | 熵 | 同一特征上的 v2 writer（dev） |
|---|---:|---:|---:|---:|---:|
| 只训读教师，冻结 backbone | 0.175 | 0.42–0.43 | 1.49 | 0.75 | 0.076 |
| 读+写教师，冻结 backbone | 0.240–0.246 | 0.61–0.64 | 1.62–1.63 | 0.72–0.73 | 0.092 |
| 读+写教师，冻结 backbone，加覆盖损失 | 0.218–0.222 | 0.76–0.79 | 1.73–1.74 | 0.78 | – |
| 读+写教师，学生 LoRA 与 writer 联合训练，加覆盖损失 | **0.250–0.255** | **0.754–0.791** | 1.71–1.73 | 0.70–0.71 | – |
| 门槛 | ≥0.20 | ≥0.90 | ≥1.5 | ≥0.4 | |

在所有设置中，train/dev/sealed 之间的配置重叠都为 0，成功父 draw 数都在几千以上。联合训练之后，backbone 的查询能力没有下降：在 sealed 上 s0_0 和 s0_1 仍为 1.0，求和为 0.86–0.89。

覆盖率没过线的原因：冻结 backbone 时，两个状态槽在留出配置上的贪心准确率只有 0.70–0.75 和 0.62–0.65，而训练 CE 已经是 0.71（理想值 0.673），属于泛化差距，不是容量不足。对写错的输入，模式 2 的条件概率会低于 0.15。加覆盖损失之后，Z 和覆盖率之间存在此消彼长的关系；联合 LoRA 训练在 Z 和覆盖率两个指标上都优于冻结 backbone 的版本，但覆盖率仍不到 0.80。

原始结果：`v3-writer-readteacher.json`、`v3-writer-rwteacher.json`、`v3-writer-rwteacher-cov.json`、`v3-joint-rw.json`。checkpoint 位于 `/jfs/liuhanzuo/cot-research/v3/`。

## 5. 门槛拆分（用户 2026-11-30 同意）

- **writer 阶段**：exact Z ≥ 0.20；至少 90% 的输入两个参考模式各占 ≥ 0.15；有效模式数 ≥ 1.5；熵 ≥ 0.4；成功父 draw 数 ≥ 2；配置重叠为 0。以上条件要求 3 个种子 × 2 个封存系列全部满足。
- **reader 阶段**：每个延迟查询的采样联合成功率非零且 ≥ 0.05，不允许用宏平均掩盖。
- 原有数值门槛都没有放宽，只是放到能够测量它的阶段。

## 6. 研究层面的边界

1. **κ 的含义**（`pilot/group_offset.py`、`pilot-group-offset.json`，8 个种子、300 步）：在分组 offset 验证器下，保持组完整的交叉其 κ 恒为 0（测试覆盖任意乘积策略），重组信号全部来自拆组的掩码。survival 目标在共享 offset 和分组 offset 两种验证器下，有效成功块数分别是 1.02 和 1.19，都塌缩了。也就是说，在"独立头 + 乘积验证器"下，κ 只反映每个协调单元内部的成功模式集中度。
2. **块并不是必需的**：当前的延迟查询都能直接从 prompt 回答。进入 reader 阶段之前，需要做反事实块检验，或者把任务改成多层链式，让后续计算只能通过块拿到中间结果。
3. 教师在求和查询上只有 0.87。

## 7. 复现

```bash
PY=/jfs/liuhanzuo/venvs/a3/bin/python; export PYTHONPATH=/jfs/liuhanzuo/venvs/hbcot-extra
$PY scripts/qwen8b_text_teacher_sft.py --write-weight 1.0 --dropout 0.05 \
  --output /jfs/liuhanzuo/cot-research/v3/teacher-sft-rw-r16.json \
  --adapter-dir /jfs/liuhanzuo/cot-research/v3/teacher-lora-rw-r16
$PY scripts/qwen8b_text_teacher.py --adapter /jfs/liuhanzuo/cot-research/v3/teacher-lora-rw-r16 --shots 0 \
  --output /jfs/liuhanzuo/cot-research/v3/teacher-rw-sealed.json
$PY scripts/qwen8b_coldstart_v3_writer.py --teacher-adapter /jfs/liuhanzuo/cot-research/v3/teacher-lora-rw-r16 \
  --output /jfs/liuhanzuo/cot-research/v3/writer-rwteacher.json --checkpoint-dir /jfs/liuhanzuo/cot-research/v3/writer-rwteacher
$PY scripts/qwen8b_coldstart_v3_joint.py --teacher-adapter /jfs/liuhanzuo/cot-research/v3/teacher-lora-rw-r16 \
  --writer-dir /jfs/liuhanzuo/cot-research/v3/writer-rwteacher \
  --output /jfs/liuhanzuo/cot-research/v3/joint-rw.json --checkpoint-dir /jfs/liuhanzuo/cot-research/v3/joint-rw
```

开发机上的 `/usr/bin/python3` 是 3.12，可以直接使用 a3 venv。训练作业需要指定 `devbox:0.1.1` 镜像；默认的 `pt-b300` 镜像里 a3 venv 不可用。
