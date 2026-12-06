# 复核与训练复现

这里提供从公开数据、固定模型 revision 到相同训练配置的复现入口。数据准备逻辑和训练算法使用 code 里的集群源码快照；辅助脚本只指定新目录、下载固定版本和打印命令，不改变奖励、损失或架构。没有在本次结果发布中重新运行训练。

## 1. 环境

使用 Linux、Python 3.10.20、支持 BF16 的 NVIDIA GPU。原运行硬件是 A100-SXM4-40GB，PyTorch CUDA 构建为 12.8。完整包版本见 [environment.json](provenance/environment.json)。以下 requirements 固定所记录的主要训练依赖，不是训练环境全部传递依赖的 lockfile。

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-training.txt
pip install matplotlib
~~~

以下命令均从本实验归档目录运行。prepare_data.py 会下载约 1.5B 模型和公开数据集，print_command.py 只输出训练命令，不启动进程。

## 2. 准备相同数据

~~~bash
python prepare_data.py \
  --data-root /srv/hbc/data \
  --model /srv/hbc/model
~~~

prepare_data.py 从下载缓存元数据读取原数据集提交，固定模型 revision，并调用原 small_b_prepare.main。它只覆盖该模块的 ROOT 和 MODEL 路径。完成后逐项比较 prepared 文件哈希与归档的 data-manifest.json；任何不一致会报错，不能用新生成的近似数据冒充原数据。

## 3. 复现各组 SFT

以 B 为例：

~~~bash
python print_command.py \
  --stage sft --arm B \
  --data-root /srv/hbc/data --model /srv/hbc/model \
  --sft-root /srv/hbc/sft --output-root /srv/hbc/rl \
  > run-sft-B.sh
~~~

检查生成命令，选择已经获准使用的 GPU 后执行：

~~~bash
CUDA_VISIBLE_DEVICES=0 bash run-sft-B.sh
~~~

分别将 arm 替换为 A—G。命令使用归档的该组 SFT 参数，包括实际 microbatch，输出到新的 <group>-seed0 目录。F 原运行从 F-seed0-retry2 获得最终 SFT 权重；归档已按 RL 实际初始化路径收集该重试目录的配置。新的独立复现仍输出为 F-seed0，名称不影响算法。

输出目录必须尚不存在，避免覆盖已有实验。各组 SFT 完成第 1250 步保存后才能运行对应 RL；不把一种架构的 checkpoint 交给另一种架构。

## 4. 复现普通 RL 与重组 RL

普通 B：

~~~bash
python print_command.py \
  --stage rl --arm B \
  --data-root /srv/hbc/data --model /srv/hbc/model \
  --sft-root /srv/hbc/sft --output-root /srv/hbc/rl \
  > run-rl-B.sh
CUDA_VISIBLE_DEVICES=0 bash run-rl-B.sh
~~~

B-SCR：

~~~bash
python print_command.py \
  --stage rl --arm B-SCR \
  --data-root /srv/hbc/data --model /srv/hbc/model \
  --sft-root /srv/hbc/sft --output-root /srv/hbc/rl \
  > run-rl-B-SCR.sh
CUDA_VISIBLE_DEVICES=0 bash run-rl-B-SCR.sh
~~~

A—G 为普通 RL；B-SCR、G-SCR 为原始交叉 RL。两类命令都直接读取归档 report.args，替换模型、数据、SFT 与新输出目录，去掉历史 resume 路径，从对应 SFT checkpoint 新训 500 步。SCR 的 method 和 arm 字段由原训练入口生成，不作为未支持的 CLI 参数传入。

原运行 A—D 包含 150→500 步续训，B/D/F 又包含 GPU 迁移与从完整状态重跑。此处从 SFT 直接训练 500 步用于复现配置与算法，不重现当时 GPU 争用和中断时间线。不同硬件、共享负载或物理执行条件下，不承诺逐 token 相同或完全相同的浮点结果。恢复算法的原检查记录在 provenance 中。

训练入口的少数默认值和旧 docstring 来自上游，不能据此把实际 dev 数量误读为 500。实际运行明确传入 dev 文件、dev_size=200、steps=500；以原始 report.args 与生成的完整命令为准。

## 5. 结果复核

无需 GPU，无需下载模型：

~~~bash
python -B build_results.py --check-only
python -B build_results.py
~~~

检查并重建 summary.json、summary.csv、training.csv、dev.csv、TABLES.md，以及三张 PNG/SVG 图。原始文件不被修改。逐步奖励平滑只用于画图，CSV 保留原始值。图中没有构造跨种子置信区间。

只运行普通 RL 和 SCR 的自然语言入口，不运行历史部署文档中的队列程序。此归档不提供自动占卡、重启守护或监控操作。

## 6. 权重和数据的可用范围

本分支包含结果与运行代码，不包含模型张量、优化器状态或原始数据集。集群上的现存权重位置与文件大小列在 provenance/rl-weight-locations.json 和 provenance/scr-weight-locations.json；它们是原运行节点的定位记录，不是公共下载链接。重新训练可按上述步骤生成对应权重。

根目录 lora/ 与 adapters.pt 是 dev 选出的权重；final/ 与 checkpoint-00500/ 对应最后训练状态。加载时必须同时使用同一 checkpoint 的 LoRA 和 writer/reader，以及固定 revision 的基础模型，不能只加载 LoRA 或把最佳权重与最终 adapters 混用。
