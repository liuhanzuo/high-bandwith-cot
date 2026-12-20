# High-Bandwidth CoT 项目交接

# 2026-12-18 更新（最新，先读这一节）

**为开 thinking 重跑整条训练流程（12-18 10:00 UTC 起，用户："从开thinking上试一下吧. 我们现在整个为开thinking重新跑一次流程"；方案和进度在 `experiments/THINK_PIPELINE.md`）**
- 取代 `CLEAN_RETRAIN_PLAN.md` 里只重做读的部分的 th2。所有训练数据来自 SWE-Gym 以前没跑过的题；选模型只看 dev（SWE-bench 完整 test 去掉 Verified），Verified 100 题最后只跑一次。新流程出结果之前，开 thinking 时用 th1。
- P0 完成：从 1438 道没用过的 SWE-Gym 题里按仓库分层抽了 331 题（`antiloop/tasks/thk-gym-330.json`，前 110 题 `thk-p1-110.json`）。
- P1（开 thinking 时还要不要 DPO）：原版 Qwen 对 DPO r1+r2，AR、thinking keep、不加防循环提示，同样 110 题。脚本 `scripts/antiloop/think_gym_run.sh`（新）；`run_gym_agent.py` 加了 `--thinking-history`（默认 raw，旧调用不变）。判定标准写在方案里。
- 10:07 UTC：卡 1 上冒烟（2 题、每题最多 3 次调用，原版主干）。
- 10:23 UTC：冒烟通过（modin-6263，3 次调用：reasoning_content 拆分正确，正文以 tool call 开头，历史前缀缓存命中 2/3；hydra-1905 校验无效被跳过）。P1 启动：dpo 组卡 2、6（端口 8783–8784，带 prefetcher），none 组卡 1、3（8781–8782），每台 6 行 / 24 GiB，每组 agent 并发 12。汇总 `scripts/antiloop/think_p1_report.py`；会话内 cron 01d44f65（每小时 :17）推进（13:45 换成 107a5acb，带上 P1b，四组跑完后不自动启动 P3）。dev 数据集已提交平台下载（`dl-swe-bench-7e4180` → `/jfs/liuhanzuo/datasets/swebench_full/`）。
- 11:17 UTC（P1 进度 1）：两个驱动、两个 agent、prefetcher 都活着；4 台服务 errors 0、OOM 0，峰值 108–113 GiB。prefetcher 已处理 84/110 题（无效 6 题），hbcot-eval /scratch 剩 1.4T。完成数：none 4、dpo 4（同题 2）。8 道已完成的题 max_streak 全是 0（见 13:17 更正：记录值恒为 0，重算后结论不变）；解出 none 3/4、dpo 4/4；每题调用 none 21–52、dpo 23–39。题太少，不下结论。
- 12:17 UTC（P1 进度 2）：驱动、两个 agent 都活着；4 台服务 errors 0、OOM 0，torch 峰值 129–132 GiB。原来占着卡 1、2、3、6 的另一个容器的 124 GiB 已释放，现在这 4 张卡上只有我们的服务（每台 141–152 GiB），余量充足。prefetcher 11:31 结束：100 题可用、6 题无效、4 题拉镜像失败。完成数 none 12、dpo 12（同题 10）。同 10 题：解出 none 9、dpo 8（+10.0 [0.0, +30.0]），提交都是 10/10，撞上限 0，卡循环（≥3）两组都是 0；每题调用 none 51.0、dpo 44.3，每题生成 30.9k 对 23.9k，每次调用 606 对 540。24 道已完成的题 max_streak 全是 0（这一说法见 13:17 更正：记录值恒为 0，重算后结论不变）。
- 12:40 UTC（用户问"直接 apply 我们的方法会不会循环"；`scripts/swe/think_loop_stats.py`，表在 SWE_500 最后一节）：Verified 上开 thinking 的所有组（AR keep/drop、只改写、hybrid on1、th1，都是 DPO 主干）都没有一道题连续 ≥3 次同命令同输出；不开 thinking 时 hybrid on1 是 50/300 题、每题重复命令 7.4 条、39% 撞上限，开 thinking 后是 0 题、0.3 条、7%。th1 撞上限的 7 题命令几乎全不重复，是不收尾而不是循环。原版主干 + 我们的方法开 thinking 还没测（P3/P4 会测到）。
- 13:17 UTC（P1 进度 3）：驱动、两个 agent 都活着；4 台服务 errors 0、OOM 0，torch 峰值 133–162 GiB（卡上已没有别人的进程）。完成数 none 20、dpo 19（同题 17），约每组每小时 8 题，按这个速度两组跑完约在 22:00–23:00 UTC。同 17 题：解出 none 16、dpo 13（+17.6 [0.0, +35.3]，只 none 解出 3、只 dpo 解出 0），提交 15 对 16，撞上限 2 对 1，每题调用 61.4 对 51.6，每题生成 32.2k 对 27.5k，每次调用 524 对 533。先跑完的题偏短偏易，解出率偏高。
  - **更正**：`run_gym_agent.py` 只在开了 `--loop-nudge`/`--loop-stop` 时才计算 `max_streak`，P1 没开，所以记录里的 `max_streak` 恒为 0，前两条进度里"max_streak 全是 0"没有依据。`think_p1_report.py` 改成用每次调用记录的命令和输出哈希重算（在带提示的旧轨迹 `gym1000-ar-nudge3` 上和记录值 300/300 题一致，158 题 ≥3）。重算后 P1 已完成的 39 题最长连续重复都是 1（没有一次连续重复），每题重复命令 0.1–0.2 条，结论不变。
- 13:45 UTC（用户："如果我们的压缩方案在开thinking的前提下没有卡循环的问题不就不需要了么 或者说得先验证下开thinking+K=2的效果啊"）：加 P1b，凑成 2×2（主干 × AR / hybrid）。`none-h2th1` = 原版主干 + hybrid K=2 + th1 adapter（th1 在 DPO 主干上训的，不匹配，偏保守），卡 5 端口 8785，13:35 起，adapter 已挂上；`dpo-h2th1` 等 P1 的 AR 两组跑完后在空出的卡上跑。脚本 `think_gym_run2.sh`（副本）。P3 开始前先把 2×2 结果给用户看。判定标准澄清：原版明显更好也算"去掉 DPO"（见方案）。同 21 题 AR：原版 +23.8 [+9.5, +42.9]。
- 14:05 UTC（用户："我们都和AR keep比吧"）：比较基准统一成同主干的 AR keep（开 thinking、keep）。`think_diag_report.py` 默认 `--ref keep`（`--ref write-only` 是旧口径）；`think_p1_report.py` 每组给出对同主干 AR keep 和对 DPO 主干 AR keep 的差值、每次调用长度和每题前向步数的比值；口径写进 `.claude/memory/reporting.md`。Verified 40 题按新口径（相对 AR keep，第 3–30 次调用长度）：th1 1.05 [0.81, 1.36]、解出 −5.0 [−17.5, +7.5]；hybrid on1 2.37 [1.99, 2.86]、−7.5 [−20.0, +5.0]；只改写 1.15、+2.5；诊断组 0.96、+2.5；drop 1.79、0.0。报告第 9 节还是"相对只改写"的旧口径，没改。
- 12-18 14:40 UTC（用户："把这些训练流程整合成一个? 毕竟你最后投稿的时候肯定希望训练流程可以说清楚" → "写进去，加对照"）：论文里的训练流程改成一个损失、一种格式、一个循环，写在 THINK_PIPELINE 新的一节"论文里的训练流程"。
  - 主干冻结。原版权重从没训过，只有 DPO 合并进去改过主干。
  - 老师 = 同一主干关掉 adapter、读原文。
  - 三件（reader、block LoRA、MTP 头）一起训，损失是两个槽的 KL。
  - 格式从一开始就是 hybrid、块位置 LoRA、thinking keep。
  - 第 0 轮用老师自己的 AR keep 轨迹，第 1 轮用学生自己的轨迹。
  - 旧的 G / comp-swe-k2 / on1 / th1 只算开发过程。
  - G 是唯一合并不进去的部分：P3 改成两组，`P3-G` 从 G 起，`P3-0` 用新加的 `hyb_distill_swe.py --init-scratch`；在 dev 上比，判定标准已写进方案。P4 只做选中的那一组。
- 14:20 UTC（P1 进度 4）：都活着，errors 0、OOM 0。完成 none 31、dpo 35、none-h2th1 2。AR 同 30 题：解出 none 26、dpo 22（+13.3 [0.0, +30.0]），两组都不卡循环，每题调用 61.0 对 52.9。none-h2th1 只有 2 题（1 题解出、不卡循环），单台服务太慢，跑完 100 题要一天以上。
- 15:16 UTC（用户："从零根据我们目前的结果写论文 重点突出我们th K=2 vs AR keep 几乎不掉点(在swe上). 没有的结果你可以先把表画出来 我们再填数"）：论文初稿 `paper/draft-1218/main.pdf`（ICML 2026 模板，正文满 8 页，hub 的 check-paper 全过：0 Error / 0 Overfull / 0 短行 / 引用和图表无孤立）。训练流程按 THINK_PIPELINE 的合并方案写。缺的数字都是橙色 TBD（`\tbd`），清单在 `main.tex` 开头注释里：最终模型在 Verified 100/500 上的结果、500 题 AR keep、表 4 的 dev 消融（P3-G / P3-0 / P4 / 主干）、thinking 下的速度和显存、P1 的数字、原版主干 AR keep 的重复统计。已填的数字都来自 DPO 主干；如果 P1/P1b 定下换原版主干，表 1 里的 AR / 只改写行要在原版主干上重跑。图的数据脚本 `figs/calllen_data.py`、`figs/context_share.py`；参考文献 39 条，作者按 arXiv/会议页核对过。
- 15:22 UTC（P1 进度 5）：都活着，errors 0、OOM 0。完成 none 42、dpo 46、none-h2th1 3。AR 同 41 题：解出 none 34、dpo 32（+4.9 [−9.8, +19.5]，比 14:20 的 +13.3 缩小），两组都不卡循环，每题调用 57.5 对 52.7。按规则仍指向去掉 DPO，两组跑完才定；估计 20:00–22:00 UTC 跑完。none-h2th1 只完成 3 题（解出 1，1 题撞 100 次上限），回复比例 0.501，fed/flat 0.781；会话缓存开始被挤掉（evictions 16），照现在的速度跑完要两天以上，AR 两组空出卡后再定怎么分卡。上两条进度的时间原来写错（15:30 / 15:40），已改成实际的 15:14 / 15:16。
- 16:19 UTC（P1 进度 6）：都活着，errors 0、OOM 0。完成 none 55、dpo 53、none-h2th1 7。AR 同 52 题：解出 none 43、dpo 42（+1.9 [−9.6, +13.5]，差距一直在缩小），两组都不卡循环；按规则仍指向去掉 DPO，估计 20:30–22:00 UTC 跑完。同 7 题：none-h2th1 解出 2（原版 AR 5、DPO AR 4，对原版 AR −42.9 [−85.7, −14.3]），撞上限 3；三组都不卡循环；每题前向步数是原版 AR 的 0.51×。th1 是在 DPO 主干上训的，放到原版主干上不匹配，题也太少，要等 dpo-h2th1 再分开原因。none-h2th1 照现在的速度还要约 25 小时。
- 17:19 UTC（P1 进度 7）：都活着，errors 0、OOM 0。完成 none 61、dpo 62、none-h2th1 11。AR 同 60 题：解出 none 50、dpo 50（+0.0 [−11.7, +11.7]），两组都不卡循环；按规则仍指向去掉 DPO，估计 22:00–23:30 UTC 跑完。同 11 题：none-h2th1 解出 6（原版 AR 9、DPO AR 6；对原版 AR −27.3 [−54.5, 0.0]，对 DPO AR 0.0），撞上限 4，三组都不卡循环；每题前向步数是原版 AR 的 0.55×。none-h2th1 照现在的速度还要约 22 小时。
- 18:19 UTC（P1 进度 8）：都活着，errors 0、OOM 0。完成 none 72、dpo 75、none-h2th1 16。AR 同 71 题：解出 none 58、dpo 59（−1.4 [−12.7, +8.5]，已打平），两组都不卡循环；按规则仍指向去掉 DPO，估计 21:00–22:00 UTC 跑完。同 16 题：none-h2th1 解出 10（原版 AR 14、DPO AR 11；对原版 AR −25.0 [−50.0, −6.2]，对 DPO AR −6.2 [−31.2, +18.8]），撞上限 4；三组都不卡循环；每题前向步数是原版 AR 的 0.54×。这 16 题上原版 AR 比 DPO AR 多解 3 题（全部 71 题上打平），差距可能被高估。none-h2th1 还要约 17 小时。
- 12-19 00:19 UTC（P1 进度 9）：18:19 后会话不在线，中间几次检查没执行。**P1 的 AR 两组已跑完**（dpo 20:25、none 21:31，各 100 题）：解出原版 77、DPO 82（−5.0 [−15.0, +5.0]），提交 89 对 93，撞上限 11 对 7，两组都不卡循环（≥3、≥15 都是 0）。按 P1 的判定是去掉 DPO、用原版，和 P1b 一起最终定。none-h2th1 跑到 45 题：同 45 题上解出 30（原版 AR 38、DPO AR 36；对原版 AR −17.8 [−31.1, −6.7]），撞上限 12，不卡循环，每题前向步数是原版 AR 的 0.62×；会话缓存被挤掉的次数涨到 149；还要 10–14 小时。**dpo-h2th1 已在卡 1、2、3、6（端口 8786–8789）启动**，参数和 none-h2th1 相同，24 题并发，估计 5–7 小时跑完。00:28 UTC 确认：4 台服务都已就绪，adapter 都已挂上，agent 已启动，errors 0。
- 12-19 01:19 UTC（P1b 进度 1）：都活着，errors 0、OOM 0。完成 none-h2th1 51、dpo-h2th1 22。四组同 21 题：解出 none AR 20、dpo AR 16、none-h2th1 17、dpo-h2th1 15，四组都不卡循环；每题前向步数 hybrid 是同主干 AR 的 0.57× / 0.50×。两两配对：none-h2th1 对原版 AR −13.7 [−25.5, −2.0]（51 题）；dpo-h2th1 对 DPO AR −4.5 [−18.2, +9.1]（22 题）；同 22 题上 none-h2th1 18、dpo-h2th1 16，主干不匹配目前解释不了 none-h2th1 的掉点。题少，dpo-h2th1 估计再 4–6 小时跑完，none-h2th1 还要 10–12 小时。
- 12-19 02:19 UTC（P1b 进度 2）：都活着，errors 0、OOM 0。完成 none-h2th1 55、dpo-h2th1 50。四组同 47 题：解出 none AR 39、dpo AR 37、none-h2th1 32、dpo-h2th1 34，四组都不卡循环；每题前向步数 hybrid 是同主干 AR 的 0.64× / 0.58×。两两配对：none-h2th1 对原版 AR −14.5 [−27.3, −3.6]（55 题），dpo-h2th1 对 DPO AR −8.0 [−20.0, +4.0]（50 题），同 47 题上 none-h2th1 比 dpo-h2th1 −4.3 [−19.1, +10.6]。dpo-h2th1 估计 05:30–06:30 跑完；之后用空出的卡给 none-h2th1 加服务重启，单卡要到下午才能跑完。
- 12-19 02:50 UTC（用户："是不是应该在我们的方法加LoRA之类的来让它适配好? 现在相比于原版AR还有掉点" → "写进去"）：掉点分析写进 THINK_PIPELINE 的 P1b 一节（"中间结果：hybrid 掉在哪"），备选方案写进 P4 一节。要点：两个 hybrid 组都比同主干 AR 少解，彼此几乎一样，问题在 th1 这套 adapter，不在主干。少解的题都是长题，约一半撞 100 次上限没提交，一半提交了但改错。单 token 接受率已和完整模型重采样相当，不缺容量。LoRA 挂到所有位置以前更差（53 对 40）。th1 起点是关 thinking 的 on1、MTP 冻结、只有 179 条老师轨迹，这些 P3/P4 都会改；预期 P4（学生自己的轨迹）最关键。P4 之后还掉点时的备选依次是：rank 64→128、针对收尾的 RL、最后才是 LoRA 挂到块以外。
- 12-19 03:05 UTC（用户："现在其实能看出来我们的效果相比dense有一定差距 你可以开始后续的实验了. 这边接着跑"）：**主干定为原版 Qwen**：P1 原版 77、DPO 82，差 −5.0 [−15.0, +5.0]；hybrid 在两种主干上掉点一样，原因在 th1，不在主干。账号不在平台用户组里，全部用开发机卡。已启动：P3 采样题（第 111–331 题，`thk-p3-221.json`）的镜像预拉；dev 候选校验（`scripts/swe/validate_dev.py`，新；SWE-bench test 去掉 Verified 后按仓库比例抽 100 题，另有候补）；`--init-g` + thinking + MTP 不冻结的 2B 冒烟已通过。`run_swe_agent.py` 加了 `--data`，`thinking_run.sh` 加了 `BASE` 和 `DATA`。astropy 5.x 题的官方 eval 会 pip 重装，在我们的 overlay 沙箱里失败，这些题判为无效，由候补顶上。cron 换成 d0b72483：dpo-h2th1 跑完后在卡 1、2、3、6 采 P3 数据；none-h2th1 跑完后在卡 5 跑原版 AR keep 的 dev 基准；采完后两张卡同时训 P3-G 和 P3-0。训完先给用户看留出 KL，不自动进 P4。命令都在 THINK_PIPELINE P3"执行"和 P5"dev 集的做法"。
- 12-19 04:00 UTC：**发现并修了 SWE-bench 评测器的问题**（`scripts/swe/swe_box.py`）。我们的 singularity overlay 沙箱里，目录 rename 会失败：①很多 eval 脚本先 `pip install -e .` 重装项目，新式可编辑安装（astropy、matplotlib、pytest 等）卸载时搬 dist-info 目录失败，包会被弄坏；②新版 pytest 收尾时 rename 缓存目录失败，整个 pytest 崩掉、所有测试算失败（matplotlib）。现在评测时跳过项目重装、关掉 pytest 缓存插件（pytest 仓库除外），gold / 空补丁都验证过。**以前 Verified 的绝对数偏低**：matplotlib 7 题在每个组都是 0，astropy、pytest 也可能有评错的；组间比较不受影响。旧补丁都还在，可以用新评测器重新评分。dev 候选用新评测器重新校验，到 03:59 每个仓库的有效题都已够数。另外 hbcot-eval /scratch 不够放 P3 的镜像：删了 62 道已用完的 P1 镜像（剩 721 GiB），`think_gym_run.sh` 加了 `KEEP_IMAGES`，P3 采样用 0。cron 换成 0693e89d。P1b：none-h2th1 62 题、dpo-h2th1 89 题，两组 hybrid 比同主干 AR 少 8–13 个点，都不卡循环。
- 12-19 04:25 UTC：dpo-h2th1 99/100（最后 1 题在卡 1）。对 DPO AR −7.1 [−16.2, +2.0]；none-h2th1 65 题，对原版 AR −13.8 [−26.2, −1.5]；四组都不卡循环。dpo-h2th1 卡 2、3、6 的服务已没有题，停掉后 04:18 在这三张卡上**启动 P3 采样**（ARM=none TAG=p3，KEEP_IMAGES=0）。卡 1 等最后 1 题跑完后跑 dev 的原版 AR keep 基准。dev 新评测器校验 132/133，每个仓库都够配额。cron 换成 0f2fd48e。
- 12-19 05:22 UTC：dpo-h2th1 最后 1 题还在卡 1 上跑（最晚 09:05 结束）。none-h2th1 72 题，对原版 AR −12.5 [−25.0, −1.4]；dpo-h2th1 对 DPO AR −7.1 [−16.2, +2.0]；不卡循环。P3 采样 15/221（解出 9，撞上限 0），预拉完成，hbcot-eval /scratch 剩 179 GiB。验证器在汇总前退出，重跑后写出 `swe/ids_dev100.json`（100 题，配额对，和 Verified 500 不重叠）。dev 基准等卡 1。
- 12-19 06:24 UTC：**dpo-h2th1 跑完**：74/100，对 DPO AR −8.0 [−18.0, +1.0]，撞上限 21（DPO AR 7），不卡循环。none-h2th1 83 题，对原版 AR −9.6 [−20.5, +1.2]，08:30 左右跑完。P3 采样 29/221（解出 21），预计 20:00 UTC 采完。卡 1 06:19 起跑 dev 的原版 AR keep 基准（100 题，16 并发），服务已就绪、agent 已启动。
- 12-19 07:19 UTC：none-h2th1 89 题，对原版 AR −7.9 [−19.1, +2.2]，09:00 前后跑完。P3 采样 41/221（解出 31，撞上限 2），预计 22:00 UTC 前后采完。dev 原版 AR keep 11/100，解出 9。全部服务 errors 0、OOM 0。
- 12-19 08:19 UTC：none-h2th1 96 题（还剩 4 题），对原版 AR −5.2 [−15.6, +5.2]，和 dpo-h2th1 只差 −1.0。P3 采样 53/221（解出 38，撞上限 5）。dev 原版 AR keep 22/100，解出 14。全部服务 errors 0、OOM 0。
- 12-19 09:22 UTC：**P1b 跑完**：同 100 题，none-h2th1 72 对原版 AR 77（−5.0 [−15.0, +5.0]），dpo-h2th1 74 对 DPO AR 82（−8.0 [−18.0, +1.0]），都不卡循环；掉点主要在撞上限（25 / 21 对 11 / 7）。按 P1b 判定也去掉 DPO，表格已补进 THINK_PIPELINE P1 结论。删了剩下 38 个 P1 镜像（hbcot-eval /scratch 642 GiB）。P3 采样 65/221（解出 46）。dev 原版 AR keep 27/100，解出 16。卡 5 空出。
- 12-19 10:19 UTC：P3 采样 74/221（解出 52，撞上限 6，不卡循环），变慢到约 10 题/小时，预计 12-20 01:00 前后采完（期限 02:18）。dev 原版 AR keep 34/100，解出 20。全部服务 errors 0、OOM 0。卡 5 空着。
- 12-19 11:13 UTC：**为什么 hybrid 比原版 AR 差**（用户问）：同 100 题净少 5 题，基本都来自撞 100 次上限（25 对 11）。hybrid 写的命令更常失败：失败的工具调用每题 10.9 对 7.1，语法错误 0.76 对 0.08（括号不配对、引号没收尾），每次失败多花一轮。不卡循环，也不重跑同一命令。正在写的这一轮不折叠，所以错在写的一侧（MTP 第 2 个 token）可能性最大。用户说"跑诊断对照"：卡 5 11:09 起跑 none-w1th1（写用 K=1、读仍折叠，随机 40 题）。详见 THINK_PIPELINE P1b"最终诊断"，脚本 `scripts/diag/p1b_drop_diag.py`。cron 换成 1fff4095。
- 12-19 11:21 UTC：诊断 none-w1th1 0/40（已发 84 次请求，每步 1 个 token 已确认）。P3 采样 86/221（解出 61，撞上限 9）。dev 原版 AR keep 45/100，解出 25。全部服务 errors 0、OOM 0。
- 12-19 11:27 UTC：用户要求再测 DPO 主干 + th1 的写 K=1 诊断组 dpo-w1th1（th1 当初是在 DPO 主干上训的）。排在卡 1 的 dev 跑完之后（预计 18:30–20:00 UTC），同 40 题，端口 8786。cron 换成 d0420642。
- 12-19 11:36 UTC：用户要求把"和 AR keep 都是 66 的做法"和"合并后的训练流程"写成文档：`experiments/TRAINING_PIPELINE.md`。第 1 部分写 hybrid K=2 + on1（Verified 100 题 66 对 66，但前向步数是 AR keep 的 1.44 倍）的模型结构、四段训练链（DPO r1/r2、G、comp-swe-k2、on1）和遗留问题；第 2 部分写新流程（冻结原版主干，同主干老师的两槽 KL，hybrid 格式，采样 → 蒸馏循环，P0–P5 现状和判定规则）。
- 12-19 11:54 UTC：**更正 11:13 的诊断**（用户问"你详细看了轨迹就是因为语法错误问题么"）。按命令类型数，hybrid 多出来的主要是读代码（每题 40.8 → 49.6；撞上限的题 52.6 → 78.9），其次是改文件失败和脚本报错（AttributeError、TypeError、AssertionError 都约翻倍）；语法错误每题只多约 0.7 次。逐条读 4 对"AR 解出、hybrid 撞上限"的轨迹，hybrid 的输法是：停不下来、越修越宽；推翻自己之前的正确结论；同一个错命令重复用；思考量是 AR 的 9–15 倍。这些更像读压缩历史时丢信息，不只是写错。另外发现评测泄漏：各组 18–39% 的题联网查上游修复，SWE-Gym 镜像 git 历史里有未来提交，4 对里 3 对 AR 是靠查到的上游修复解出的。THINK_PIPELINE P1b 和 TRAINING_PIPELINE 1.5 已更正。脚本 `scripts/diag/p1b_call_kinds.py`、`scripts/diag/trace_view.py`。
- 12-19 12:11 UTC：用户说"下一批起断网"。`run_swe_agent.py` / `run_gym_agent.py` 加 `--offline`（启动脚本 `OFFLINE=1`，默认关）：agent 沙箱 `--net --network none`，开头在 overlay 里删掉不是 HEAD 祖先的 ref，`git gc --prune=now`（`swe_box.STRIP_FUTURE_GIT`）。评分仍联网。查过的 SWE-Gym 和 Verified/dev 镜像全部有 base 之后的提交（148–33200 个，最新 2024 年），所以以前包括 66 在内的结果都是在能查到答案的设置下测的。在 hbcot-eval 上验证过沙箱和两个 runner（假服务器各跑一题）。顺带修了 `run_swe_agent.py` 每题留下运行目录的问题。三个启动脚本是写新文件再 mv 替换的，正在跑的 bash 仍读旧文件，不受影响。正在跑的 P3 采样、dev AR keep、none-w1th1 和排着的 dpo-w1th1 都继续联网；之后的 dev 评测、P4、Verified 断网，dev AR keep 和 Verified AR keep 要断网重测。详见 THINK_PIPELINE P5。
- 12-19 12:19 UTC：用户说"采完就用卡 2、3 断网重跑"。P3 采样正常采完后，cron 在卡 2、3 各跑一半 dev 原版 AR keep（`OFFLINE=1`，题单 `swe/ids_dev100_a.json` / `_b.json`，端口 8794 / 8795，结果在 `swe-think-dev-none-off-{a,b}-keep`）。跑完和联网那轮配对比较，此后 dev 上的比较都以断网这轮为基准。如果 P3 是撞期限停的，先续跑 P3。cron 换成 95708a0c，停止条件加了"断网 dev 基准跑完并写完对比"。
- 12-19 13:35 UTC：none-w1th1 10/40（早期：语法错误每题 AR 0.10、h2th1 1.20、w1th1 0.90，写 K=1 没把错误降回 AR，等跑完再定）。P3 采样 116/221（解出 87，撞上限 12），预计 21–22 点采完。dev 联网 AR keep 70/100，解出 44，预计 16:30 跑完。全部服务 errors 0、OOM 0。
- 12-19 13:47 UTC：用户问工具失败率高能不能训练过来。回答：工具失败是症状，根子更可能是读压缩后的自己的历史，P3/P4 的蒸馏本来就针对它。另一个选项是蒸馏时提高"只在自己历史里出现过的词"的权重，用户说"等诊断跑完"再定。记在 THINK_PIPELINE P4 的"待定"里：w1th1 两组跑完后按结果问用户。
- 12-19 14:35 UTC：none-w1th1 15/40（语法错误每题 AR 0.07、h2th1 1.13、w1th1 0.67；工具失败 8.9、12.2、13.2。写 K=1 让语法错误少了约四成，但工具失败没降）。P3 采样 133/221（解出 104，撞上限 12），预计 20–21 点采完。dev 联网 AR keep 78/100，解出 45。全部服务 errors 0、OOM 0。12-19 13:5x 已把截至此时的代码和题单推到 origin/hbcot-v3-gsm8k-mtp（549f908，题单在 data/tasks/）。
- 12-19 15:35 UTC：none-w1th1 21/40（语法错误每题 AR 0.05、h2th1 1.00、w1th1 0.48；工具失败 9.6、12.4、13.1；解出 19、17、13）。P3 采样 148/221（解出 115，撞上限 13），预计 20–21 点采完。dev 联网 AR keep 89/100，解出 48，预计 17 点前后跑完。全部服务 errors 0、OOM 0。
- 12-19 15:41 UTC：用户说"P3 训完直接接着跑 dev 评测"。cron 换成 a2e39b17，新加的第 ⑥ 步：某一组训完且留出 KL 下降，就立刻断网跑 dev（每组拆两半 ids_dev100_a/b；a 半放在训练用的卡上，端口 8781 / 8783；b 半放在下一张空出来的卡上，端口 8782 / 8784；前 5 题当冒烟）。学生配置 `swe/logs/think/student-p3-{g,0}.json` 已写好。KL 差 30% 的规则改成照样评测、在汇报里标出来。停止条件改为两组 dev 评测都写完结论。
- 12-19 16:36 UTC：none-w1th1 27/40（语法错误每题 AR 0.04、h2th1 1.04、w1th1 0.41；工具失败 8.9、12.4、13.9；解出 23、21、17）。P3 采样 159/221（解出 125，撞上限 13），变慢，预计 21–22 点采完。dev 联网 AR keep 95/100，解出 50。全部服务 errors 0、OOM 0。
- 12-19 17:38 UTC：dev 联网 AR keep 跑完，54/100（撞上限 3；sphinx 0/9 查过是真的没修对）。卡 1 17:38 起跑 dpo-w1th1（联网，adapter 已挂上，k 为 1）。none-w1th1 34/40：语法错误每题 AR 0.03、h2th1 0.91、w1th1 0.35，工具失败 7.9、11.6、13.4，解出 25、27、18。**异常**：w1th1 比 h2th1 还差，可能是噪声，也可能 `--write-k 1` 路径有问题，下结论前要先用固定前缀比较两种服务第 1 个槽位的分布。P3 采样 177/221，预计 20–21 点采完。
- 12-19 18:38 UTC：none-w1th1 40/40 跑完（18:09）：语法错误每题 AR 0.05、h2th1 0.93、w1th1 0.30，工具失败 7.9、11.8、13.2，解出 29、31、21（w1th1 对 h2th1 3 对 13，p≈0.02）。写 K=1 只降了语法错误，工具失败没降；w1th1 解出反而显著更差，读法暂定，等 `--write-k 1` 路径检查或 dpo-w1th1（3/40）。卡 5 空出留给 P3 训练。P3 采样 191/221，预计 20:30–21:30 采完。详见 THINK_PIPELINE P1b。
- 12-19 19:38 UTC：P3 采样 199/221；221 题里只有 207 题能用（9 题校验不过、5 题镜像拉不下来），剩下 8 题都在卡 2、3 上跑，预计 21–22 点采完。dpo-w1th1 9/40：和原版主干一样，写 K=1 让语法错误回到 AR 水平（0.22 / h2th1 0.89），但工具失败（15.8 / 11.4）和内联 python Traceback（8.9 / 4.4）更多。w1th1 多出的 Traceback 是 AttributeError / AssertionError 这类假设错误，不是乱码，不像解码写坏 token。卡 5 空着留给 P3 训练。
- 12-19 20:52 UTC：**P3 两组 20:38 开训**（P3-G 卡 6 `--init-g`，P3-0 卡 5 `--init-scratch`，`--max-turn-tokens 2048` 没 OOM，54 步，预计 22:15–22:30 训完，cron 接着断网跑 dev）。P3 采样能用的 207 题完成 206 题；最后一题 modin-6759 最晚 01:11 才结束，没等它：手动 STOP 了没题可接的卡 6 服务，用 206 条 + P1 的 100 条开训（留出 20 条，训练 285 条）。卡 2、3 的服务和驱动不动，那题跑完照常停服务，再触发断网 dev 基准。训练前留出 KL（槽 0 / 槽 1）：P3-G 0.053 / 0.157，P3-0 0.079 / 0.172。dpo-w1th1 14/40，趋势同前。cron 换成 d78959e4。
- 12-19 21:54 UTC：P3 采样 21:11 正常结束（207 题，解出 158，撞上限 18）。断网 dev 原版 AR keep 21:42 在卡 2、3 启动（各 50 题，offline=1，服务正常）。P3 训练第 41/54 步，预计 22:15 训完；P3-0 同批数据上训练 KL 一直是 P3-G 的两倍多，还高于自己的起点（第 41 步 0.124 / 0.221，P3-G 0.048 / 0.147），留出 KL 没降就不评 dev。dpo-w1th1 23/40：工具失败 AR 8.7、h2th1 12.3、w1th1 10.6，语法错误 0.13、1.13、0.26，解出 21、20、16，撞上限 0、5、8。
- 12-19 22:17 UTC：**P3 两组 22:13 训完**。P3-G 留出 KL 0.053 / 0.157 → 0.043 / 0.136；P3-0 0.079 / 0.172 → 0.118 / 0.212，训完比起点还差（从第 3 步起梯度范数 11–13，没恢复），按规则不评 dev，要不要换超参重训等用户定。P3-G 断网 dev 22:13 起在卡 6（a 半，8781）和卡 5（b 半，8782）跑，k 为 2、步数/token 0.508、服务正常。断网 dev 基准前 3 题验证通过（offline、git_strip 都对）。cron 换成 3777a189。
- 12-19 22:24 UTC：P3-G 断网 dev 开跑 10 分钟，还没有完成的题，服务和 agent 都正常（k 为 2、步数/token 0.501、每次调用约 580 token、无格式错误）。断网 dev 基准 a、b 各 2/50。dpo-w1th1 26/40。
- 12-19 23:26 UTC：P3-G 断网 dev 冒烟通过（18 题 offline、git_strip 都对，无格式错误，服务正常），但 b 半 14 题里 4 题单次调用写满 32768 token（其中 3 题是 thinking 里不停数编号）。联网 AR 基准 100 题也有 7 题这样（3 题数编号），所以没停这一组，改为每轮盯 length 比例，跑完再和断网基准比。P3-G 解出 a 2/4、b 2/14；断网基准 a 4/9、b 4/7。dpo-w1th1 30/40：解出 AR 27、h2th1 25、w1th1 20，撞上限 1、6、9。cron 换成 9eddb07e。
- 12-20 00:50 UTC：用户说"换超参重训"。**P3-0b 00:38 在卡 1 开训**：P3-0 训崩是因为 reader 学习率太大（梯度几乎全来自 reader），这次 LoRA / MTP / reader 学习率 1e-5 / 5e-6 / 5e-6（原 3e-5 / 2e-5 / 1e-4），预热 20 步、3 遍（107 步），每 18 步评一次留出 KL 并保存最优检查点（`hyb_distill_swe.py` 新加 `--eval-every` / `--save-best` 和按组件的梯度范数，2B 冒烟通过）；训练集和留出集和 P3-G 完全一样。预计 03:40 训完，比起点好就自动断网跑 dev。dpo-w1th1 00:27 跑完：两个主干上写 K=1 都只降了语法错误，解出反而显著更差（合计 4 对 22），`--write-k 1` 路径很可能有问题，诊断结论写在 P1b。诊断镜像已删。cron 换成 7bdc25c2。
- 12-20 01:32 UTC：P3-0b 第 18 步留出 KL 0.073 / 0.161，已比起点（0.079 / 0.172）低，存为 best；每步约 136 秒，预计 05:00 训完。P3-G 断网 dev 38/100，断网 AR 基准 33/100。两组都完成的 29 题上：AR 解出 14、P3-G 8（7 对 1）；单次调用写满 32768 token 的 P3-G 6 题、AR 1 题，只 AR 解出的 7 题里 3 题是 P3-G 写满上限。还早，有选择效应，但 P3-G 的写满上限明显偏多。
- 12-20 02:33 UTC：P3-0b 第 36 步留出 KL 0.0745 / 0.159，比第 18 步只好一点，仍存为 best；第 26 步 reader 梯度范数冲到 22.7（被裁剪压住），之后回落，没有发散，预计 05:00 训完。P3-G 断网 dev 48/100，断网 AR 基准 41/100。两组都完成的 39 题上：AR 解出 16、P3-G 10（8 对 2）；写满 32768 token 的 P3-G 6 题、AR 1 题；撞 100 次调用上限 P3-G 8 题、AR 2 题；每次调用 token 比 1.14。
- 12-20 03:31 UTC：P3-0b 到第 63/107 步，第 54 步留出 KL 0.0669 / 0.151（起点 0.079 / 0.172），存为 best，比第 36 步明显好了；reader 梯度范数 2–3，没有发散；预计 05:30–05:45 训完。P3-G 断网 dev 57/100，断网 AR 基准 49/100（b 半长题多，一小时没新完成，进程和服务都正常）。两组都完成的 45 题上：AR 解出 20、P3-G 14（8 对 2）；写满 32768 token P3-G 6、AR 1；撞调用上限 P3-G 9、AR 3；每次调用 token 比 1.14。
- 12-20 04:31 UTC：P3-0b 到第 82/107 步，第 72 步留出 KL 0.0648 / 0.149（起点 0.079 / 0.172，P3-G 训完 0.043 / 0.136），存为 best，还在降但变慢；预计 06:00 前后训完。P3-G 断网 dev 66/100，断网 AR 基准 59/100（b 半只到 24/50，长题多，还要 7 小时以上）。两组都完成的 55 题上：AR 解出 26、P3-G 19（10 对 3）；写满 32768 token P3-G 7、AR 1；撞调用上限 P3-G 12、AR 3。全部已完成题的写满比例 P3-G 14% 对 AR 2%。
- 12-20 05:4x UTC：P3-0b 05:43 训完，best 第 90 步留出 KL 0.0639 / 0.147（起点 0.079 / 0.172，P3-G 0.043 / 0.136），相对降幅和 P3-G 差不多，但绝对值仍高，LoRA 梯度只有 0.01 量级、几乎没学。05:44 在卡 1 端口 8783 用 best/ 开断网 dev a 半，05:48 就绪（adapter 指向 best/lora，k 2，offline=1）；b 半等下一张空卡（8784）。cron 换成 d15ff010。P3-G 断网 dev 78/100，断网 AR 基准 66/100；两组都完成的 63 题上 AR 27、P3-G 20（10 对 3），写满 32768 token P3-G 8、AR 1，撞调用上限 14、4。
- 12-20 06:xx UTC（用户："可以做这个检查"）：`--write-k 1` 路径检查不占卡的部分做完，写在 THINK_PIPELINE P1b"最终诊断"末尾。代码和 12-09 的 2B 对拍（写:块 1:2 + block LoRA，逐词全对）都没问题，服务代码两次诊断之间没改过。找到一个环境混杂：w1th1 用的重新展开的镜像里 dask-7073、dask-8820 是坏的（/bin/sh 是空文件），去掉后只 h2th1 解出对只 w1th1 解出仍是 19 对 4（p≈0.003），没解释完。剩下没验证的只有开 thinking 时的历史拼接（12-09 对拍关着 thinking），要一张卡在 27B 上逐词对照，等用户决定用哪张卡。dev 评测里没有坏镜像。
  - P3-G 对断网 AR 的差距（两组都完成的 67 题，AR 28、P3-G 21，−10.4 个百分点，95% 区间 [−20.9, 0.0]）：P3-G 没写满、没撞上限的 44 题里 AR 解出 19、P3-G 17，差不多；差距集中在没做完——单次写满 32768 token 7 对 1、撞 100 次调用上限 12 对 4。只 AR 解出的 10 题里 P3-G 3 题写满、3 题撞上限、4 题补丁错。每题工具失败 11.3 对 6.1、语法错误 0.84 对 0.15、调用 59.7 对 47.8。
- 12-20 06:xx UTC（用户："这样 你把100次上限放宽一点, 改成500次"、"只续跑撞上限的题"）：调用上限改为 500、单题时间 8 h → 20 h（`thinking_run.sh` 默认 MAX_CALLS=500 TASK_HOURS=20，已用 mv 换掉，正在跑的驱动不受影响；`think_gym_run*.sh` 默认同样改了）。上限对模型不可见，所以只补撞上限的题：`run_swe_agent.py --resume-from` 从第 101 次接着跑（沙箱里恢复原补丁、读回消息和调用记录），hybrid 再加 `--restore-history`，新服务端点 `/restore` 用 `comp_history.served_history` 按记录重放出原来的压缩历史。实际多数会在 130–250 次撞上 262k 上下文。验证：served_history 在 P3-G 撞上限的题上逐次重放，提示 token 数和历史类型全部和服务端记录一致；restore_box 在真实断网沙箱里恢复的补丁和原补丁逐字相同。续跑由 cron 在卡空出来后开（先给 P3-0b b 半，再按半组续跑），方法和合并口径写在 THINK_PIPELINE P5"调用上限 100 → 500"。
- 12-20 06:xx UTC（用户："诊断一下为什么tool call的错误率会高这么多 以及是否已有修复方案"）：写在 THINK_PIPELINE P5"P3-G 工具失败为什么多"。dev 70 题上每次调用失败率 15.1% 对 AR 9.5%；多出来的失败 45% 是内联 python 报异常，主要是"名字找不到"（AttributeError / ImportError / ModuleNotFoundError / NameError 合计每题 3.1 对 1.0，多是凭印象写 API），语法错误只占 13%。按调用序号：第 1–3 次 7.8% 对 2.0%（几乎没有压缩历史，是 K=2 写法：猜路径、命令写坏），第 4–15 次持平，第 16 次以后 17% 对 9.5%（像读压缩历史时没用上前面的教训）。两侧都有份；缺"写 K=2、历史不压缩"那一格来量份额（mtp-noverify + P3-G 的 MTP 头，不用改代码）。修复：投机写（mtp-spec，已实现但不能和压缩历史一起用，接上后写的一侧的错误全消、前向次数/token 约 0.53）、写工具调用切回 K=1（没实现）、--plain-recent（已实现，开 thinking 没测）、P4 on-policy（计划中）。
- 12-20 07:3x UTC（用户："先做投机写"）：hybrid 接上无损投机写：`block_server.py --mode hybrid --k 2 --spec-write`（`Engine(mode="spec", plain_turn=True)`，只支持 k=2；改动在 `neural/serving.py` 的 `_prefill_mixed` / `_admit_adaptive` / `_step_spec`，chain/AR/原 spec 模式行为不变）。2B fp32 对拍全过（整段对话和 `--write-k 1` 逐 token 相同，命中=重建、并发=单独、教师强制全对），bf16 采样分布和写 1 个的差在噪声内（前 3 token 总变差 0.041 对噪声基线 0.058），2B 前向次数/token 0.57。详见 THINK_PIPELINE P5"投机写接到 hybrid"。27B 冒烟和 dev 评测还没跑（没有空卡）。测试期间卡 1 的 P3-0b 服务有 2 次 OOM 恢复（errors 0）。
- 12-20 07:38 UTC：断网 AR a 47/50（解出 17，撞上限 3，infra 1：django-17058 第 50 次调用单次请求超过 7200 秒超时，不评分，同 TAG 重跑时从头重试），b 37/50（解出 13）；P3-G a 39/50（解出 14，撞上限 11），b 49/50（解出 10，撞上限 13，剩 1 行）；P3-0b a 1/50（05:44 起，服务 oom_recoveries 2，见上一条，errors 0）。还没有空卡，没有新开运行。配对 76 题：AR 解出 28、P3-G 21（只 AR 10、只 P3-G 3），length 1 对 9，撞上限 5 对 18。
- 12-20 07:4x UTC（用户："Put it first"）：投机写 dev（`dev-p3gs-off-a/b`，端口 8785/8786，P3-G 参数 + `--spec-write`，500 次）排在空卡队列最前，之后才是 P3-0b b 半和续跑；cron 换成 c26ae039。还没有空卡（P3-G b 半剩 1 行、AR a 半剩 2 题），另有后台监视，空卡后立即开。
- 12-20 08:2x UTC：断网 AR a 半 08:15 跑完（解出 18/49，撞上限 4，infra 1）。08:17 在卡 2 开投机写 dev a 半（dev-p3gs-off-a，端口 8785）；27B 冒烟：接受率 94.3%，步数/token 0.522（不验证 K=2 是 0.501），errors 0。b 半等下一张空卡（后台监视在跑）。
- 12-20 08:40 UTC：AR b 40/50（解出 15），P3-G a 39/50、b 49/50（剩 1 行），P3-0b a 1/50 + infra 1（django-11688 单次请求超 7200 秒，07:1x 的 OOM 恢复把它重排过，服务 token budget 降到约 0.64 倍，只能并行 6–7 行，所以慢），投机写 a 1/50（解出）。投机写 310 个请求：接受率 90.4%，步数/token 0.527，errors 0。没有新空卡。
- 12-20 08:5x UTC：P3-G b 半跑完（100 次口径解出 10/50，撞上限 13，length 8），等续跑。08:49 在卡 5 开投机写 b 半（dev-p3gs-off-b，端口 8786），冒烟正常（接受率 95.0%，步数/token 0.521，errors 0）。下一张空卡给 P3-0b b 半。
- 12-20 09:4x UTC：AR b 41/50，P3-G a 47/50（django-15248 撞了旧的 8 小时上限：续跑条件扩到这类题，cron 换成 eb1f4b7d），P3-0b a 1/50，投机写 a 17/50、b 9/50。早期三方配对 27 题（偏投机写先做完的短题）：解出 AR 11 / P3-G 8 / 投机写 13，语法错误每题 0.26 / 0.63 / 0.26，名字找不到 0.96 / 2.30 / 1.59。
- 12-20 10:44 UTC：AR b 47/50，P3-G a 48/50，P3-0b a 2/50，投机写 a 22/50、b 18/50（errors 0）。早期三方配对 41 题（偏投机写先做完的题）：解出 AR 18 / P3-G 13 / 投机写 20；语法错误每题 0.17 / 0.90 / 0.20；名字找不到 0.93 / 3.12 / 2.24；每次调用失败率 9.7% / 14.6% / 14.8%。
- 12-20 11:0x UTC：P3-G a 半跑完（100 次口径解出 18/50，撞上限 15）。11:00 在卡 6 开 P3-0b b 半（dev-p30b-off-b，端口 8784），冒烟正常。下一张空卡按完成先后开续跑：AR a → P3-G b → P3-G a。
- 12-20 11:3x UTC：AR b 半跑完（100 次口径解出 17/50，撞上限 6）。11:31 在卡 3 开 AR a 半续跑（dev-none-off-a-r500，5 题）；sympy-18532 第 101 次提交并解出。两道 astropy 题因镜像里 pyproject.toml 有没提交的改动，恢复补丁时 git apply 冲突；`run_swe_agent.restore_box` 改成先把补丁涉及的文件恢复到 HEAD 再 apply，实测两题 resume.same 都为 true，11:35 重跑。下一张空卡开 P3-G b 续跑。
- 12-20 11:47 UTC：没有空卡。AR a 续跑 2/5 都解出（sympy-18532、astropy-12825）。投机写 a 32/50（解出 16，length 3：thinking 里列等差数字停不下来）、b 23/50（解出 12），接受率约 90%。P3-0b a 很慢（6 小时 5/50，OOM 后 token budget 降到 0.64 倍、会话缓存反复淘汰），照这样还要约 30 小时；重启会让在跑的 13 题从头重做，等用户定。早期三方配对 55 题：解出 AR 24 / P3-G 19 / 投机写 28。
- 12-20 12:45 UTC：没有空卡。AR a 续跑 4/5（4 道撞上限的题续跑后解出 2），剩 django-17058。投机写 a 35/50（解出 17）、b 27/50（解出 14）；P3-0b b 9/50，P3-0b a 6/50（仍慢）。length 大多是模型断网后去"回忆 SWE-bench 里的修复提交"，在 thinking 里列上千个实例号写满 32k：AR 2/100，P3-G 13/100，投机写 5/62，P3-0b b 4/10。
- 12-20 13:34 UTC：投机写中期配对（三组都跑完的 67 题）：解出 AR 28 / P3-G 23 / 投机写 32；投机写对 AR +6.0 [−4.5, +16.4]，对 P3-G +13.4 [+6.0, +22.4]。写的一侧的问题（语法错误、开头几步失败、调用变长、撞上限）基本消失；读的一侧还在（第 16 次以后工具失败率高 3–5 个百分点，"名字找不到" 1.7 倍）。这 67 题偏容易。**用户定方法的写法用投机写**（"投机写放到github里面 我们后面就测这个了"）：之后 dev / Verified 评测都加 `--spec-write`，统计用 `scripts/swe/think_dev_pair.py`。代码已推到 GitHub。

# 2026-12-17 更新

**thinking 模式下的方法测试已跑完（12-17 04:23 – 17:38 UTC；完整表格和结论在 `experiments/SWE_500.md` 最后一节）**：
- 准确率四组打平：只改写 K=2 **70/100**，hybrid K=2 + on1 **66/100**，AR keep 66，drop 71。只改写 − keep +4.0 [−2.0, +10.0]，hybrid − keep +0.0 [−8.0, +8.0]。
- 每题前向步数（相对 AR keep）：只改写 0.67×，hybrid 1.44×，drop 2.04×。hybrid 每次调用生成 1368 token，keep 597、drop 1105；回复比例 0.501，全上下文比例 0.731，但最终上下文按原文 103.9k token（约 76k 个位置），仍比 keep 的 45.0k 长。
- 所以在 thinking 下，目前真正省步数的是只改写；hybrid 的压缩被它多生成的部分抵消了。原因（读不懂压缩的历史 thinking，还是 on1 本身写得长）还没分开。
- hybrid 有 8 题撞上单题 8 小时上限（只解出 3 题，其他组各 7 题），原因之一是会话缓存装不下、每次调用都重建历史；不算这 8 题时 hybrid 63、只改写 63、keep 59、drop 64。
- 卡已全部释放，两个调度都已退出，定时任务已删除。

**诊断：hybrid 为什么每次调用想得更长（12-18 02:25 UTC 起，用户要求"跑诊断"）**
- 先用已有数据按调用序号比每次调用的平均生成长度（100 题）：

  | 组 | 第 1 次 | 第 2 次 | 3–5 | 6–15 | 16–30 | 31–60 | 61–100 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | hybrid on1 | 139 | 356 | 1000 | 1541 | 1615 | 1451 | 998 |
  | 只改写（预训练 MTP 头） | 120 | 336 | 666 | 805 | 795 | 598 | 497 |
  | AR keep | 304 | 356 | 637 | 751 | 652 | 508 | 456 |
  | AR drop | 447 | 323 | 1010 | 1335 | 1239 | 943 | 1180 |

  - 第 1、2 次调用时历史里还没有（或只有一轮）压缩块，hybrid 和只改写、keep 一样短；从第 3 次起 hybrid 变成约 2 倍，曲线形状和 drop 很像。逐题看，第 1 次调用的长度比值中位数是 1.01。
  - 第 3–30 次调用的平均长度：hybrid / 只改写 = 1.94 [1.68, 2.23]（100 题，按题 bootstrap），keep / 只改写 = 0.88 [0.78, 0.99]。
  - 这已经偏向"读不懂压缩历史"这一条，但 on1 的 MTP 头在第 1–2 次调用里也可能表现正常、之后才变长，所以还要直接测。
- 诊断组 `t40d`：`--mode mtp-noverify --k 2 --mtp-weights comp-swe-k2-on1/mtp_head.pt`，历史不压缩（没有块、reader、block LoRA），thinking keep；从 100 题里随机抽 40 题（seed 20261218，题单 `swe/logs/think/t40d-ids-all.json`，分 4 片）。这 40 题在已有各组里的每次调用长度和 100 题接近（hybrid 1497 / 只改写 675 / keep 600）。
  - 判断：诊断组接近 hybrid，说明是 on1 的写的部分让输出变长；接近只改写 / keep，说明是读压缩历史造成的。
  - 卡：卡 1、2、3、6，各已被别人的进程占着约 121 GiB，剩约 147 GiB，所以每片 6 行、会话预算 16 GiB。端口 8761–8764。调度 PID 2652954（`BASE=t40d CANDS="1 2 3 6" PORT_BASE=8761 MODE=mtp-noverify SRV_EXTRA="--k 2 --mtp-weights …/comp-swe-k2-on1/mtp_head.pt" ARMS=keep MIN_FREE=0 STABLE=3 SETTLE_MIN=3 NEED=130 BIG=150`）。
  - 汇总：`python3 scripts/swe/think_diag_report.py`，只用诊断组已跑完的题，和其他各组按调用序号比，给出第 3–30 次调用相对只改写的比值和区间。
  - 02:39 时 p0 已就绪：66 次请求，每次平均 308 token（前几轮），回复比例 0.502，没有报错。
  - 推进：会话内每小时 :23 触发的 cron（f0adf110）；跑完后写进 SWE_500 并删掉。
- 进度 1（03:51 UTC，调度活着，4 片都在跑，各片 errors 0、OOM 0）：诊断组完成 30/40。
  - 第 3–30 次调用的平均长度，相对只改写（预训练头）：诊断组（on1 头，历史不压）0.73 [0.60, 0.90]，hybrid 1.75 [1.39, 2.22]，AR keep 0.79，AR drop 1.49。同样用 on1 头，hybrid / 诊断组 = 2.40 [1.92, 2.96]。
  - 每次调用平均：诊断组 501，hybrid 1177，只改写 653，keep 539，drop 1065；超过 8k 的调用：诊断组 0，hybrid 20。
  - 30 题上解出：诊断组 18，hybrid 18，只改写 19，keep 19，drop 18。
  - 数据支持"读压缩的历史 thinking 导致变长"：on1 的写的部分在历史不压时不比只改写、keep 长。剩 10 题跑完后定稿。
- 进度 2（04:11 UTC，35/40）：诊断组 0.79 [0.65, 0.98]，hybrid 1.97 [1.58, 2.45]，keep 0.87，drop 1.51；结论不变。
- 进度 3（07:13 UTC，39/40）：诊断组 **0.81 [0.68, 0.99]**，hybrid **1.94 [1.59, 2.36]**，keep 0.86 [0.69, 1.07]，drop 1.53 [1.26, 1.81]。每次调用平均：诊断组 605，hybrid 1441，只改写 685，keep 584，drop 1088；>8k 的调用 3 / 57 / 4 / 8 / 32。解出（39 题）：诊断组 27，hybrid 24，只改写 27，keep 27，drop 26。4 片服务端 errors 0、OOM 0，回复比例 0.501。
  - 最后一题 sympy-13878（p1）：原 agent 在 06:47 无报错退出（已跑约 4 小时，没留结果），run.log 记 "FATAL: agent gone"；调度 06:48 在卡 1 上重启 p1，这题从头重跑（最晚约 14:50 撞 8 小时上限）。
- **定稿（08:47 UTC 查到；调度 08:08 已退出，40/40）**：sympy-13878 重跑后解出（100 次调用）。40 题上第 3–30 次调用相对只改写：诊断组 **0.83 [0.70, 1.01]**，keep 0.87 [0.70, 1.07]，drop 1.56 [1.29, 1.84]，hybrid on1 **2.06 [1.65, 2.54]**；hybrid / 诊断组 = **2.46 [2.00, 3.02]**。每次调用：诊断组 605，hybrid 1497，只改写 675，keep 600，drop 1117；>8k 的调用 4 / 67 / 4 / 9 / 37。解出：诊断组 28，hybrid 24，只改写 28，keep 27，drop 27（诊断组对 hybrid 独有 6 / 2）。errors 0、OOM 0，回复比例 0.501。**结论：读压缩的历史 thinking 导致变长，不是 on1 写的部分。** 已写进 `experiments/SWE_500.md`（"诊断：hybrid 在 thinking 下为什么每次调用更长"一节）和两版报告第 9 节；cron f0adf110 已删。

**在 thinking 轨迹上重训"读"的部分：th1（12-18 04:37 UTC 起，用户："那就按你说的训一下读的部分"）**
- 做法：`scripts/antiloop/hyb_distill_swe.py`（hybrid 布局蒸馏），teacher = DPO 主干读原文历史，student = on1 的 LoRA（只加在块位置）+ MTP 头 + reader 读压缩历史，逐 token KL。从 `comp-swe-k2-on1` 起训。
- 代码改动（还没 commit）：
  - `neural/comp_history.py` `rollout_segments` 新增 `check=`、`truncate=`；关轮改成 `closed_text(解码出的 token)`，默认校验下和原来完全一样。
  - `hyb_distill_swe.py` 新增：`--thinking`（用 `enable_thinking=True` 渲染；轮次 = 推理 + `</think>` + 正文；在服务端 history_reset 的那一轮截断）、绝对路径的 `--train-runs`、`--teacher-chunk`（teacher 分块前向）、`--loss-chunk`（KL 按段在 detach 的状态上算，分支只反向一次）。还修了一个隐患：分支里没有块时 slot 0 没有可训练的上游。
- 数据：Verified 100 题里**不在 t40d 那 40 题里的 60 题**，三组 thinking keep 轨迹：hybrid on1（`t100h`，带服务端 token）、只改写（`t100w`）、AR keep（`t100`），共 179 条（1 条撞 32k 被丢）。hybrid 有 21/60 条在服务端 reset 处被截断（截断点大多在第 20 轮以后）。holdout = `t40d-ids-all.json`；eval2 = 那 40 题的 hybrid 轨迹中抽 16 条。
- 显存：卡 3（别人占约 124 GiB，进程上限约 146.5 GiB）。四次都在第 2 步 OOM，依次调成：`--max-turn-tokens 2048 --branch-max 1024` → 1024/768 + `--loss-chunk 128` → 再加 `--freeze-mtp`、896/640 → 再加 `TRANSFORMERS_SDPA_FORCE_GQA=1`（带 mask 时 transformers 会对整段历史做 repeat_kv 并存下来给反向；原生 GQA 走 efficient 内核，单测输出完全一致）。
  - `--log-micro` 查明：每个 micro-batch 的峰值在 86–136 GiB 之间，取决于分支里有没有回读到块（有块时从第一个块往后每个位置约 47 MB 激活；工具输出长于回读窗口时分支里没有块，几乎不占）。第 2 步那批里最重的一条 136 GiB，再加上开头 eval 留下的碎片就超了。`evaluate()` 之后已加 `torch.cuda.empty_cache()`（对正在跑的那次不生效）。
  - **真正的原因是泄漏**（第 5、6 次 OOM 后查明）：micro-batch 峰值一路上涨（第 1 步 92→104，第 2 步 107→124，第 3 步 121→140），和分支长短无关。`hyb_distill.read_only_view` 给线性注意力层绑方法（`types.MethodType(_conv_view, new)`）形成引用环，每个分支视图连同 48 层递归状态（约 150 MB）要等完整 GC 才释放。训练循环和 `evaluate()` 每条轨迹后加 `gc.collect()` 后，峰值稳定在 80–112 GiB。以前 on1h（115→183 GiB）、on3 的峰值增长很可能也是这个泄漏。
- **正在跑的这次**（05:41 UTC 起，PID 2852502，输出 `/jfs/liuhanzuo/cot-research/mtp-train/comp-swe-k2-th1`，失败的几次日志留作 `train-oom*.log`）：`TRANSFORMERS_SDPA_FORCE_GQA=1`，`--thinking --block-lora --freeze-mtp --log-micro --max-turn-tokens 1024 --branch-max 768 --max-tokens 32768 --teacher-chunk 8192 --loss-chunk 128 --epochs 1.5 --lr 3e-5 --n-eval2 12`。MTP 头冻结 = 只训"读"的部分（块位置的 LoRA + reader），slot 1 的 KL 仍经 MTP 头回传。每轮只打前 1024 个 token，teacher 序列上限 32k（约覆盖前 20 次调用）。34 步，每步约 2 分钟，约 07:00 UTC 跑完。
- 训练前 eval2（12 条留出的 hybrid 轨迹）：slot0 KL 0.0621 / top-1 一致 0.925，slot1 KL 0.187 / 0.873。
- **训练完成（07:02 UTC，4947 s，34 步，没有 OOM，micro 峰值最高约 113 GiB）**：eval2 训练后 slot0 KL **0.0554**（−11%）/ 0.928，slot1 **0.182**（−3%）/ 0.874。checkpoint 在 `comp-swe-k2-th1/{lora,mtp_head.pt,reader.pt}`（MTP 头和 on1 一样）。
- **评测已启动（07:03 UTC）**：调度 PID 2916107，`BASE=t40h1 CANDS="1 6 3 2" PORT_BASE=8771 MODE=hybrid SRV_EXTRA="--k 2 --block-lora --keep-blocks --reader-weights …/th1/reader.pt --mtp-weights …/th1/mtp_head.pt --return-tokens" STUDENT=…/student-th1.json ARMS=keep MIN_FREE=0 STABLE=3 SETTLE_MIN=3 NEED=130 BIG=300`（6 行 / 16 GiB）。p0 卡 3 07:07 就绪（`lora_swap` 已挂，400 个模块），p1 卡 2 07:12 就绪；卡 1 还被 t40d 最后一题占着（它的服务 06:48 重启过，sympy-13878 在重跑）。结果 `swe/results/swe-think-t40h1-p*-keep`。
- 推进：会话内 cron 0426bf0c（每小时 :47，替换 75529e9b、d55764ec），跑完写进 SWE_500、HANDOFF 和中英两版报告 `REPORT_2026-12-11{,_en}.md` 第 9 节（并重新生成两份 PDF），然后删掉自己。t40d 的 cron f0adf110 已在 08:47 定稿后删除。
- 进度 1（08:01 UTC）：调度活着；p0 卡 3、p1 卡 2、p2 卡 6 在跑（三片都挂上了 adapter），p3 等卡（卡 1 还被 t40d 最后一题占着）。th1 完成 **16/40**。服务端三片 errors 0、OOM 0，回复比例 0.501，全上下文比例 0.715–0.737，history hit 1314、rebuilt 0、reset 0（6 行 / 16 GiB 到现在还没有挤掉会话）。
  - 第 3–30 次调用的平均长度：**th1 / hybrid on1 = 0.39 [0.29, 0.51]**（16 题）；相对只改写，th1 0.59 [0.47, 0.77]，诊断组 0.69，keep 0.70，hybrid on1 1.53，drop 1.54。每次调用平均 th1 474、hybrid on1 1145、keep 531；超过 8k 的调用 th1 0、on1 8。
  - 解出（同 16 题）：th1 10，on1 11（只 th1 解出 1，只 on1 解出 2），keep 11，只改写 11。
  - ⚠ 先跑完的题偏向短的、快的题，这时的 th1 长度会偏低；配对比较是同一批题，但题目本身有筛选，要等 40 题跑完再下结论。
- 进度 2（08:47 UTC）：调度活着，p0（卡 3）、p2（卡 6）已跑完 10/10 并停服，p1（卡 2）9/10，p3（卡 1）2/10；th1 完成 **31/40**。服务端 errors 0、OOM 0，回复比例 0.501，全上下文比例 0.69–0.75，rebuilt 0、reset 0。
  - 第 3–30 次调用：**th1 / hybrid on1 = 0.54 [0.43, 0.66]**（31 题，比 16 题时的 0.39 上升，符合"先跑完的题偏短"）；相对只改写，th1 0.93 [0.68, 1.26]，诊断组 0.81，keep 0.80，hybrid on1 1.74，drop 1.54。每次调用 th1 630、on1 1333、keep 564；>8k 的调用 th1 2、on1 37。
  - 解出（同 31 题）：th1 19，on1 19（各自独有 2），keep 21，只改写 20，诊断组 20。
- 进度 3（09:47 UTC）：调度活着；p0、p2、p3 已跑完 10/10，p1（卡 2）9/10，最后一题 sympy-13878 自 08:42 起在跑（t40d 里这题跑了约 4 小时、用满 100 次调用）。th1 完成 **39/40**。p1、p3 服务端 errors 0、OOM 0、traceback 0，adapter 都已挂上（lora_swap 0，400 个模块）；p1 回复比例 0.501、全上下文比例 0.685；p3 全上下文比例 0.737，history_rebuilt 4（有 4 次前缀被挤出后重建）。
  - 第 3–30 次调用：**th1 / hybrid on1 = 0.46 [0.37, 0.57]**（39 题）；相对只改写，th1 0.89 [0.69, 1.16]，诊断组 0.81，keep 0.86，hybrid on1 1.94，drop 1.53。每次调用 th1 618、on1 1441、keep 584；>8k 的调用 th1 3、on1 57。
  - 解出（同 39 题）：th1 24，on1 24（各自独有 2），keep 27，只改写 27，诊断组 27，drop 26。
- **定稿（10:47 UTC 查到；p1 最后一题 sympy-13878 于 10:03 跑完，40/40；详见 `experiments/SWE_500.md`"th1 … 40 题最终结果"一节）**：第 3–30 次调用 **th1 / hybrid on1 = 0.44 [0.35, 0.55]**；相对只改写，th1 0.91 [0.72, 1.18]，keep 0.87，诊断组 0.83，on1 2.06，drop 1.56。每次调用 th1 644、on1 1497、keep 600；>8k 的调用 th1 5、on1 67。解出 th1 25、on1 24（+2.5 [−7.5, +12.5]），keep 27（−5.0 [−17.5, +7.5]），只改写 28 / 诊断组 28（都是 −7.5 [−15.0/−17.5, 0.0]）。th1 平均 57.8 次调用、7 题撞 100 次上限（keep 41.8 次、1 题）。服务端 4 片 errors 0、OOM 0，回复比例 0.501，全上下文比例 0.709；每题前向步数约是 AR keep 的 0.74 倍（只改写 0.66 倍）。结论：重训读的部分把每次调用的长度拉回了只改写 / keep 水平，解出没变；但调用次数和撞上限更多，"不收尾"的问题还在。中英两版报告第 9 节和一页结论第 6 条已换成 40 题结果，PDF 已重新生成；cron 0426bf0c 已删除。
- **干净重训方案（12-18 10:00 UTC，草案，待用户定；`experiments/CLEAN_RETRAIN_PLAN.md`）**：用户决定先不在 100 题上测 th1，因为 th1 的训练轨迹来自其中 60 题，要求用干净的数据重训。方案：th2 = 从 on1 起、配方同 th1，只换数据：SWE-Gym 没用过的 150 题，每题采 AR keep 和 hybrid on1 各一条 thinking 轨迹。dev = SWE-bench 完整 test 去掉 Verified 后的 100 题，只在 dev 上选模型；最后在 Verified 100 题上跑一次。可选：th2-mix（加不开 thinking 的数据，一个模型管两种模式）、`--max-turn-tokens 2048`。估计约 700–800 道题次，3 张共享卡约 3 天。还没开始做任何一步。
- **两个 token 在完整模型下的似然（12-18 08:13–08:45，用户问"有没有校验两个 token"；详见 `experiments/SWE_500.md` 最后一节）**：主设置不校验（引擎有无损的 `mtp-spec`，只在 GSM8K 测过）。离线打分：`hyb_distill_swe.py --eval-only`（新加：完整模型对实际 token 的 log p、p < 0.01 的比例、期望接受率 1 − TV），卡 5，结果 `mtp-train/score-2tok/`。
  - 完整模型给 p < 0.01 的比例：slot 0 约 0.7%、slot 1 约 3%，AR 自己采的约 0.05–0.1%。期望接受率 slot 0 约 0.94、slot 1 约 0.88（on1 和 th1 几乎一样）。
  - th1 没让逐 token 更接近完整模型，却把每次调用的长度降了约一半（31 题时 0.54）：逐 token 平均指标看不出任务层面的差别。
  - 只改写模式下只需校验 slot 1（`mtp-spec`），按约 0.88 的接受率估算每步约 1.88 个 token、输出和 AR 同分布；预训练头 + 原文历史的接受率还没测（脚本暂不支持纯原文布局）。
- 多出来的 thinking 是什么（12-18，38 题，`scripts/swe/think_recheck_stats.py`，详见 SWE_500 最后一节）：hybrid on1 变长是长尾（p90 4103 对 keep 1488，>4k 的调用占总 token 52%，和 AR drop 的 52% 一样），每千词自我纠正 / 回头核对用词和重复命令与各组相近；即个别调用把之前想过的重推一遍，像 drop。th1 的 p90 1751、长尾占比 26%，回到只改写 / keep 水平。
- `scripts/swe/think_diag_report.py --main th1`：在 th1 已跑完的题上和各组按调用序号比，并给出 th1 / hybrid on1（第 3–30 次调用）和配对解出。
- 评测：t40d 最后一题（sympy-13878）还占着调度脚本。评测用现有脚本不改：`BASE=t40h1 CANDS="1 6 3 2" PORT_BASE=8771 MODE=hybrid SRV_EXTRA="--k 2 --block-lora --keep-blocks --reader-weights …/th1/reader.pt --mtp-weights …/th1/mtp_head.pt --return-tokens" STUDENT=…/student-th1.json ARMS=keep NEED=130 BIG=300`（6 行 / 16 GiB）。hybrid on1 那次是 12 行 / 32 GiB、整卡（服务端峰值 253–258 GiB），这里复刻不了；主指标是每次调用的长度，不受速度影响，但撞 8 小时上限的题数不能直接比。
- 评测计划：同 40 题（t40d 题单）跑 hybrid thinking keep，换成 th1 的 LoRA / MTP 头 / reader（`swe/logs/think/student-th1.json`，shard 在 `t40h1-shards/`）；主指标是第 3–30 次调用的平均长度（对 hybrid on1 1.97×、诊断组 0.79×），再看解出数。之前 hybrid 布局重训（on1h、on3）KL 降了但解出率没升，所以这次以长度和解出为准，不看 KL。
- 会话缓存：调度脚本写死 6 行 / 16 GiB，hybrid thinking 下会反复重建历史；等 t40d 调度退出后再给它加覆盖行数和预算的变量。

**运行记录（下面是跑的过程中写的）：thinking 模式下测我们的方法（12-17 04:23 UTC 起，卡 1–6，开发机共享卡，没走平台作业）**。用户要求"先测一下我们的方法在 thinking 模式下效果如何"。
- 两组都在 100 题子集上跑，history thinking 用 keep。不用 drop，因为 drop 每次调用都会让 hybrid 的历史失配重置，等于不压缩。对照是 12-16 跑完的 AR keep 66/100、drop 71/100。
  | 组 | BASE | 卡 | 端口 | 服务设置 |
  |---|---|---|---|---|
  | hybrid K=2 + block LoRA（主设置） | `t100h` | 1–3 | 8741–8743 | `MODE=hybrid`；`SRV_EXTRA="--k 2 --block-lora --keep-blocks --reader-weights $ON1/reader.pt --mtp-weights $ON1/mtp_head.pt --return-tokens"`；`STUDENT=/jfs/liuhanzuo/cot-research/swe/logs/think/student-on1.json` |
  | 只改写 K=2（对照） | `t100w` | 4–6 | 8751–8753 | `MODE=mtp-noverify SRV_EXTRA="--k 2"`，用预训练的 MTP 头 |
  - `ON1=/jfs/liuhanzuo/cot-research/mtp-train/comp-swe-k2-on1`。两组的骨干相同，都是合并了 DPO r1+r2 的 Qwen3.8-27B。thinking 参数和 AR keep 一样：T 1.0 / top_p 0.95 / top_k 20，单次最多 32768 个新 token，上下文 262144。
  - 每组分 3 片（34/33/33），题单在 `swe/logs/think/<BASE>-shards/ids-p*.json`。每片 12 行、session 预算 32 GiB。
- 脚本改动（都是在没有实例运行时改的）：
  - `thinking_run.sh` 新增 `MODE`、`SRV_EXTRA`、`STUDENT`。设了 STUDENT 时，脚本把它复制成 `$D/STUDENT.json` 传给 `--lora-watch`；服务 READY 后，如果 server.log 里没有 `lora_swap` 就 FATAL。
  - `thinking_sched.sh` 新增 `ARMS`（一片完成 = ARMS 里每组都跑完）和 `PORT_BASE`；MODE、SRV_EXTRA、STUDENT 通过环境变量传下去。
  - `think100_report.py` 新增 hybrid / 只改写两组和它们的配对差异，还有按服务统计汇总的两种压缩比例：回复比例 = forward_steps / generated_tokens，全上下文比例 = fed / flat。运行中的服务直接查 `GET /`。
- 启动方式（重启时照抄；两个调度错开约 2.5 分钟，免得同时加载）：
  ```
  export ARMS=keep MIN_FREE=0 STABLE=3 SETTLE_MIN=3
  BASE=t100h CANDS="1 2 3" PORT_BASE=8741 MODE=hybrid STUDENT=… SRV_EXTRA="…" setsid nohup bash scripts/swe/thinking_sched.sh > /dev/null 2>&1 < /dev/null &
  BASE=t100w CANDS="4 5 6" PORT_BASE=8751 MODE=mtp-noverify SRV_EXTRA="--k 2" setsid nohup bash scripts/swe/thinking_sched.sh > /dev/null 2>&1 < /dev/null &
  ```
  第一次启动的调度 PID：t100h 是 1609790，t100w 是 1609892。
- 前几分钟的核对（04:30–04:33）：
  - hybrid 服务加载了 on1 的 LoRA（`lora_swap 0`，400 个模块，和主设置一样）。
  - **thinking 下历史压缩能正常匹配**：75 次命中、0 次重置。回复比例 0.502，全上下文比例此时 0.877（刚开始，历史还短）。
  - 只改写对照的回复比例 0.503；前缀缓存 77 次命中、0 次未命中。
  - 两组都没有报错，也没有显存溢出。
- 卡 0（别的用户）和卡 7（hbcot 的 g1 服务）没有动。04:49 UTC hbcot 会话回复：它停了 g1，卡 7 空出来了（卡 7 上还显示约 42 GiB 占用，不是我们的进程）。6 片都已经在卡 1–6 上跑，卡 7 暂时用不上，只在有分片需要重启、而原卡不能用时可以作为备用。
- 推进：会话内有一个每小时 :17 触发的 cron（41f6027c）；17:38 两组跑完后已写进 `experiments/SWE_500.md`，cron 已删除。
- 进度 1（05:25 UTC，两个调度都活着，6 个服务都在跑）：hybrid 完成 13/100（13 解出），只改写完成 26/100（22 解出）。先跑完的都是短题，样本有偏，不能拿来比准确率。
  - hybrid：回复比例 0.501，全上下文比例 0.704（fed 29.7M / flat 42.2M）；history hit 1292、reset 3、rebuilt 25，errors 0，OOM 0。
  - 只改写：回复比例 0.501，errors 0，OOM 0。
  - 那 3+1 次 reset 很小（约占调用的 0.3%），原因还没查清；每次 reset 只是那一次调用把历史当普通 token 送，不影响结果。后面的简报里继续看它会不会涨。
  - 显存偏紧：卡 1–6 每张已用到 220–257 GiB（共 268），剩余 21–62 GiB。看门狗是关着的（MIN_FREE=0），没有出过 OOM；服务端遇到 OOM 会自己恢复。
- 进度 2（06:25 UTC，两个调度都活着，6 个服务都在跑）：hybrid 完成 24/100（23 解出），只改写完成 53/100（41 解出）。仍然先跑完短题，不能拿来比准确率。
  - hybrid：回复比例 0.501，全上下文比例 0.717（fed 69.2M / flat 96.5M）；history hit 1822、reset 11、rebuilt 316，errors 0，OOM 0。
  - 只改写：回复比例 0.501，errors 0，OOM 0。
  - hybrid 的卡 1–3 显存只剩 2–11 GiB，会话预算 32 GiB 一直在挤出旧会话：evictions 316 = rebuilt 316（被挤出后下次调用从保存的片段重建，不算失败）。reset 11 次约占调用 0.6%，没有涨得很快，仍在观察。
  - 只改写的卡 4–6 剩 2–10 GiB。
- 进度 3（07:25 UTC，两个调度都活着，6 个服务都在跑）：hybrid 完成 28/100（24 解出），只改写约 91/100（64 解出，马上跑完）。
  - hybrid：回复比例 0.501，全上下文比例 0.721（fed 95.7M / flat 132.7M）；history hit 1842、reset 14、rebuilt 714，errors 0，OOM 0。只改写：回复比例 0.501，errors 0，OOM 0；有 3 题撞 100 次调用上限。
  - 配对（只算 hybrid 已跑完的 28 题）：hybrid 24 解出，keep 17，只改写 23，AR r2/r2b 平均 11.5。hybrid − keep +7.1 [+0.0, +17.9]，hybrid − 只改写 +3.6 [+0.0, +10.7]，hybrid − AR +14.3 [+5.4, +26.8]。样本小，只能看方向。
  - **hybrid 慢很多**：同样这 28 题，hybrid 每题 38.2 次调用、生成 33.8k、耗时 44 分钟；只改写 42.1 次、25.5k、34 分钟。hybrid 现在还有 23 题已经跑了约 3 小时没结束（任务上限 8 小时）。所以 hybrid 的完成数远远落后于只改写。还没法判断是这批题难，还是 hybrid 在长上下文上转圈；要等它们结束。
  - 显存：hybrid 卡剩 20–31 GiB，只改写卡剩 1–4 GiB。卡 7 上现在 0 占用（hbcot 的 g1 已停，我们不用它）。
- 进度 4（08:25 UTC）：只改写 98/100（69 解出）。p0、p1 已跑完，卡 4、5 已空出；p2 还剩 2 题在卡 6 上跑。hybrid 34/100（30 解出），其中 36 题在跑、28 题还没开始。
  - 配对（hybrid 已跑完的 34 题）：hybrid − keep +11.8 [+2.9, +23.5]，hybrid − 只改写 +8.8 [+0.0, +17.6]。先跑完的题偏简单，结论还早。
  - hybrid 全上下文比例 0.726，回复比例 0.501；history hit 1842、reset 17、rebuilt 997，errors 0，OOM 0。
  - **hybrid 为什么慢**：大约 07:00 起，三个服务的 history_hit 就不再增加，每次调用都是从压缩历史整段重建（rebuilt）。原因是会话缓存被挤出：预算 32 GiB，12 个会话装不下。重建时预填速度只有约 2000–2850 token/s，而且会挡住解码：解码步数从约 5.6 步/s 降到约 2 步/s，每个服务 90 秒只完成 2–4 次调用。在跑的题平均已有 30–51 次调用、51–88k 生成 token。照现在的速度，部分题可能撞上单题 8 小时上限（最早的题 04:30 开始），那样 hybrid 会因为服务端的原因吃亏。
  - 只改写那边没有出现这种挤出（prefix miss 0、evictions 0）。两边的差别还没完全查清：hybrid 在调用结束时把整段缓存存成会话（`neural/serving.py` `_finish` 约 763 行），只改写只在 admit 时存 prompt 的快照。
  - 可选做法（等用户决定）：用空出的卡 4–6 再起 hybrid 服务，跑三片里还没开始的约 28 题。为了不和原 agent 重复，在原输出目录里给这些题放占位的 RESULT.json（带 eval_error，汇总脚本会跳过）。重启现有服务不可取，会丢掉 36 道各跑了约 4 小时的题。
- 进度 5（09:25 UTC）：**只改写已跑完**（调度 09:04 自动退出，卡 4–6 已释放）。hybrid 42/100（34 解出），36 题在跑，22 题没开始；t100h 调度还活着。
  - 只改写最终 70/100：比 AR keep 高 +4.0 [−2.0, +10.0]，比 drop 低 −1.0 [−6.0, +3.0]。和 keep 对比：两边都解出 63 题，只有只改写解出的 7 题，只有 keep 解出的 3 题。每题 52.8 次调用、生成 34.9k（keep 43.9 次、26.2k），撞 100 次调用上限 6 题，errors 0，OOM 0。回复比例 0.501，所以每题前向步数约为 keep 的 0.67 倍。
  - **hybrid 每次调用想得更长，和 drop 一样**。在 hybrid 已跑完的题上（42–43 题，两次统计之间又跑完 1 题），每次调用平均生成 1079 token，超过 8k 的调用有 28 次；只改写是 641 / 4 次，AR keep 556 / 4 次，AR drop 1061 / 31 次。每题生成 hybrid 48.7k，keep 18.6k，只改写 28.6k。所以就算每步写 2 个 token，hybrid 每题的前向步数约 24.4k，比 AR keep 的 18.6k 还多（约 1.3 倍）。07:00 前跑完的 26 题每次调用平均 916 token（975 次调用里 9 次超过 8k），07:00 后跑完的 17 题是 1238。服务变慢只影响速度、不改变生成内容，所以调用变长来自方法本身。可能的原因（未验证）：模型读 K=2 块形式的历史 thinking 时，表现接近看不到它们，每轮重新想；drop 的每次调用长度几乎和 hybrid 一样。
  - 缓存为什么全部失效（推测，未验证）：三个服务的 history_hit 停在 570 / 669 / 603 后就不再涨，像是 LRU 抖动。12 个会话轮流调用，预算只装得下其中一部分时，LRU 挤掉的正好是下一个要用的会话，所以命中率直接掉到 0。只改写组也有挤出（397 / 159 / 116 次），但前缀命中率还有 75–92%。下次跑 hybrid thinking，要么少开行，要么加大会话预算。
  - 准确率（同 42 题）：hybrid 34，只改写 33，AR keep 32，差别很小。hybrid 有 2 题因单次调用达到 32k 上限而结束：django-14539 最后一轮退化成反复输出 "lt;"（另外三组都解出了这题）；pytest-5262 是一长串数字，四组都没解出。
  - **8 小时上限**：36 题在跑，最早 16 题会在 12:30–12:53 UTC 撞上单题 8 小时上限，届时按当时的 diff 评分。原因是服务端变慢（07:00 起每次调用都重建历史），不是方法本身的问题。汇总时要把这些题单独标出来。
  - 卡：卡 6 现在 0 占用；卡 4、5、7 各有约 26 GiB 被别人的进程占着（我们的容器里看不到进程）。
- 进度 6（10:25 UTC，t100h 调度活着，3 个服务都在跑）：hybrid 45/100（37 解出），36 题在跑，19 题没开始。最早的单题 8 小时上限仍是 12:30。
  - 配对（45 题）：hybrid − keep +4.4 [−6.7, +15.6]，hybrid − 只改写 +2.2 [−6.7, +11.1]，hybrid − drop +6.7 [−4.4, +17.8]。
  - 回复比例 0.501，全上下文比例 0.734；history hit 1842（仍不涨）、reset 23、rebuilt 1623，errors 0，OOM 0。
  - 这一小时只跑完 3 题。是否在卡 4–6 加开分片的问题，用户还没回复，没有动。
- 进度 7（11:25 UTC，t100h 调度活着，3 个服务都在跑）：hybrid 50/100（41 解出），36 题在跑，14 题没开始；这一小时跑完 5 题。最早的单题 8 小时上限是 12:30。
  - 配对（50 题）：hybrid − keep +4.0 [−6.0, +14.0]，hybrid − 只改写 +4.0 [−6.0, +14.0]，hybrid − drop +6.0 [−4.0, +16.0]。
  - 回复比例 0.501，全上下文比例 0.736；history hit 1889（p0 又有少量命中，570→617；原因没查，可能是在跑的行数少了）、reset 27、rebuilt 1991，errors 0，OOM 0。
  - 加开分片的问题用户仍未回复，没有动。
- 进度 8（13:43 UTC；12:25 那次检查没有完成；t100h 调度活着，3 个服务都在跑）：hybrid 80/100（57 解出），20 题在跑，已经没有没开始的题。
  - 结束原因：正常结束 65、单题 8 小时上限 7、100 次调用上限 5、单次调用 32k 上限 3。
  - 撞 8 小时上限的 7 题，截止时分别调用了 55–98 次，hybrid 解出 3 题；同样这 7 题，只改写、AR keep、drop 各解出 6 题。不算这 7 题时（73 题）：hybrid 54，只改写 52，AR keep 52，drop 51。
  - 配对（80 题）：hybrid − keep −1.2 [−10.0, +6.2]，hybrid − 只改写 −1.2 [−8.8, +6.2]，hybrid − drop +0.0 [−7.5, +7.5]，hybrid − AR off +10.0 [+1.9, +18.8]。
  - 回复比例 0.501，全上下文比例 0.742；history hit 2258、reset 31、rebuilt 2465，errors 0，OOM 0。
- 进度 9（14:25 UTC，t100h 调度活着，3 个服务都在跑）：hybrid 88/100（60 解出），12 题在跑。
  - 结束原因：正常结束 73、8 小时上限 7、100 次调用上限 5、32k 上限 3。撞 8 小时上限的仍是那 7 题：hybrid 解出 3 题，其他三组各 6 题。不算这 7 题时（81 题）：hybrid 57，只改写 55，AR keep 55，drop 54。
  - 配对（88 题）：hybrid − keep −1.1 [−9.1, +6.8]，hybrid − 只改写 −1.1 [−8.0, +5.7]，hybrid − drop +0.0 [−6.8, +6.8]。
  - 回复比例 0.501，全上下文比例 0.739；history hit 2626、reset 32，errors 0，OOM 0。
- 进度 10（15:25 UTC，t100h 调度活着）：hybrid 95/100（65 解出），剩 5 题在跑（sympy 4 题、sphinx 1 题；8 小时上限在 17:15–21:02 之间）。
  - 结束原因：正常结束 79、8 小时上限 8、100 次调用上限 5、32k 上限 3。撞 8 小时上限的 8 题：hybrid 解出 3 题，只改写、AR keep、drop 各 7 题。不算这 8 题时（87 题）：hybrid 62，只改写 59，AR keep 57，drop 60。
  - 配对（95 题）：hybrid − keep +1.1 [−7.4, +9.5]，hybrid − 只改写 −1.1 [−8.4, +6.3]，hybrid − drop −2.1 [−9.5, +5.3]。
  - 回复比例 0.501，全上下文比例 0.735；reset 34，errors 0，OOM 0。
  - 同一批 95 题上每题前向步数：AR keep 24.0k，只改写 16.8k（0.70×），hybrid 34.5k（1.44×），drop 49.4k（2.06×）。hybrid 每次调用生成 1280 token，keep 568，drop 1047。
- 进度 11（16:25 UTC，t100h 调度活着）：hybrid 97/100（65 解出），剩 3 题在跑，都在 p1（卡 2）：sympy-12419、13615、17655，8 小时上限分别在 17:15、18:22、19:30。p0、p2 已跑完，卡 1、3 已释放。
  - 结束原因：正常结束 80、8 小时上限 8、100 次调用上限 6、32k 上限 3。不算撞 8 小时上限的 8 题时（89 题）：hybrid 62，只改写 60，AR keep 57，drop 61。
  - 配对（97 题）：hybrid − keep +1.0 [−7.2, +8.2]，hybrid − 只改写 −2.1 [−9.3, +5.2]，hybrid − drop −3.1 [−10.3, +4.1]。
  - 回复比例 0.501，全上下文比例 0.733；reset 35，errors 0，OOM 0。
- 进度 12（17:25 UTC，t100h 调度活着）：hybrid 99/100（66 解出），只剩 p1 上的 sympy-13615，8 小时上限在 18:22。
  - 结束原因：正常结束 80、8 小时上限 8、100 次调用上限 7、32k 上限 3、HTTP 400 1。sympy-12419 在第 62 次调用时上下文到了 262793 token，超过 262144 的上限；按当时的 diff 评分，判为解出。
  - 不算撞 8 小时上限的 8 题时（91 题）：hybrid 63，只改写 62，AR keep 58，drop 63。
  - 配对（99 题）：hybrid − keep +1.0 [−7.1, +9.1]，hybrid − 只改写 −3.0 [−11.1, +5.1]，hybrid − drop −4.0 [−11.1, +3.0]。
  - 回复比例 0.501，全上下文比例 0.731；reset 35，errors 0，OOM 0。

# 2026-12-16 更新

状态核对时间：2026-12-16 06:57 UTC。**有东西在跑**：GRPO 第二遍 `c2g2`，跑在开发机的共享卡上，没走平台作业。

**开 thinking 的 100 题结果（12-17 03:22 跑完，最新）**：keep（历史 thinking 回传）66/100，drop（不回传）71/100，不开 thinking 的 AR 56/55。
- 两组都比 AR 高 10–15 个点，区间都不含 0：keep +10.5 [+3.5, +18.0]，drop +15.5 [+8.0, +23.0]。主要是收得了尾：撞 100 次调用上限的从 28/23 题降到 4/6 题。
- keep 对 drop −5.0 [−11.0, +1.0]：把历史 thinking 留在上下文里没带来准确率。但 drop 每次调用的生成量是 keep 的 1.85 倍（每轮重想），而且用不上前缀缓存。
- 代价：每题生成 keep 26k、drop 53k，AR 5.5k。历史 reasoning 约占 keep 上下文的 40%，所以"只压 reasoning"有东西可压，但准确率底线是 drop 的 71。
- 两组各只跑了一遍，keep − drop 要再跑一遍才能下定论。细节见 `experiments/SWE_500.md` 最后一节；下面是冒烟和运行过程的记录。

**开 thinking 的 AR 冒烟（12-16 08:11–11:03 在卡 7 上跑完，卡已还给 hbcot 会话；结果见 `experiments/SWE_500.md` 最后一节）**：
- 结果（3 题，太少，不能用来比准确率）：keep 解出 2/3（django-11149 没过，差 1 个测试），drop 3/3，同 3 题上不开 thinking 的 AR 两遍都是 3/3。
- 开 thinking 后生成量是 AR 的约 9 倍（keep，drop 约 12 倍），其中 71–78% 是 thinking；调用次数是 AR 的 1.3 倍（keep）和 1.6 倍（drop）；最长那题从约 11 分钟变成 74 分钟和 96 分钟。三组都没有重复调用。
- **keep 时历史 thinking 约占最终上下文的 46%**（不开 thinking 时是 1.5–2%），所以"只压 reasoning"在开 thinking 时有东西可压，按 K=2 算约省 23% 上下文。但 drop（直接扔掉）上下文更短、这 3 题也没掉点，所以压缩 reasoning 要和 drop 比，不只是和 keep 比。
- drop 和按会话的前缀缓存冲突：keep 的 105 次请求全部命中，只重算 4% 的 prompt；drop 的 128 次全部未命中，重算约 87%。
- 单次调用最长 10910 token，32k 上限没碰到过；但 django-11551 有 4 次调用（keep 1 次、drop 3 次）超过 8192，**原来的 8k 上限会让这题在两组里都中途结束**。
- 两组其实是先后跑的：远端命令写成了 `cd … && cmd &`，整个 `&&` 列表在后台子 shell 里跑，这个子 shell 一直占着 ssh 的输出，所以 ssh 要等 agent 跑完才返回。在 hbcot-eval 上验证过：用 15 秒的 sleep 测，`&&` 写法挂 15 秒，`cd … || exit; cmd &` 写法 1 秒就返回。新脚本已经改成后一种写法。
- **100 题的 keep / drop（12-16 12:16 – 12-17 03:22，已跑完；中途从 5 片改成 6 片，卡也换过）**：
  - 经过：用户让直接用共享卡，不等 hbcot 会话交卡；后来又说可以用多张卡。12:05 先在卡 7 上单卡跑了约 15 分钟，还没有一题跑完，就停掉改成分片。那一轮的目录改名成 `*-t100-aborted*`，不用。
  - 分片：100 题轮流分成 5 片，每个服务上 keep 和 drop 两组跑同一片题。
    | 片 | 卡 | 题数 | 行数 | session 预算 | 端口 |
    |---|---:|---:|---:|---:|---:|
    | p0 | 7 | 34 | 12 | 32 GiB | 8731 |
    | p1–p4 | 2、3、4、5 | 17/17/16/16 | 6 | 16 GiB | 8732–8735 |
    - 分片文件在 `swe/logs/think/t100-shards/ids-p*.json`。现在由 `thinking_sched.sh` 负责启动和续跑（见下）。12:16 那次是 `thinking_shards.sh` 依次启动的；它和交卡等待脚本 `thinking_wait_cards.sh` 都被调度进程取代，已删。
  - 为什么这样选卡：
    - 卡 2/3/4/5 上同卡的 hbcot 服务峰值分别约 142、125、139、121 GiB，其中卡 5 的服务预算是 40，还可能涨。我们每个服务估计 75–85 GiB，留给对方 30–45 GiB 余量。
    - 没用的卡：卡 1 是 hbcot 的 trainer；卡 6 上的 g2v11-d 预算 40、已经用到 150 GiB；卡 0 是别的用户的，最多用到过 207 GiB。
    - 已通知 hbcot 会话，它要是哪张卡显存不够，会让我们停那一片。
    - **16:20 起的布局（最新）**：
      - 按用户要求停掉了 hbcot 闲着的 4 个评测服务 g2v11-a/b/c/d（卡 2/4/5/6，端口 8721–8724）。停之前核对过：都没有在处理的请求和会话；on1L 四片都是 125/125，SUMMARY 已写；也没有 agent 在用这些端口。用 STOP 文件正常停的，已通知 hbcot 会话。
      - p0 只有 6 行、题又多，是最慢的一片，所以停掉后拆开：两组都跑完和只跑完一组的题留在 p0（23 题，剩 23 个任务臂）；两组都没跑完的题一部分分到新的 p5（11 题，剩 22 个任务臂）。p0 原来的题单备份在 `t100-shards/orig-ids-p0.json`，故意不叫 `ids-p*.json`，免得被调度当成一片。
      - 调度 16:22 重启（PID 1078341，`CANDS="1 2 3 4 5 6 7" STABLE=3 SETTLE_MIN=3`），管 6 片：p1 在卡 1，p2 在卡 3，p4、p3、p0、p5 依次放到卡 2/4/5/6 上，每张 12 行。
      - 汇总脚本 `scripts/swe/think100_report.py`：跨片汇总 keep 和 drop，和 AR r2/r2b 配对比较，给 bootstrap 区间；只读 CPU，约 20 秒。
      - 定时任务：跑的时候有一个每小时触发的 cron（ed9983b7），跑完已删除。
      - **已跑完（12-17 03:22，调度自动退出，卡已全部释放）**：keep 66/100，drop 71/100，AR 不开 thinking 56/55。配对：keep − AR +10.5 [+3.5, +18.0]，drop − AR +15.5 [+8.0, +23.0]，keep − drop −5.0 [−11.0, +1.0]。完整表格和结论见 `experiments/SWE_500.md` 最后一节。
      - **18:34 起看门狗关了**（调度 PID 1180967，`CANDS="1 2 3 4 5 6" MIN_FREE=0`）。原因是卡 1–6 上每张都只有我们自己的一片，看门狗只会停掉我们自己的活：卡 2 上 p4 自己涨到峰值 219 GiB，剩余显存半小时掉 20 GiB，快碰到 10 GiB 的门槛了。服务端遇到显存溢出会自己恢复（`neural/serving.py` 约 1237 行：把请求重新排队、清掉会话缓存、预算乘 0.8），不会丢题。卡 7 有 hbcot 的 g1，已移出候选。定时任务也换成了新的编号 ed9983b7，里面的重启命令同步改了；如果有别人的进程上了卡 1–6，要把看门狗重新打开。
    - **调度进程 `scripts/swe/thinking_sched.sh`（说明；14:48 那次是 PID 1005865，现在是 1078341）**：
      - 它替代了原来的 `thinking_guard.sh` 和 `thinking_resume_wait.sh`（已删）。原来那套出过事：14:29–14:30 卡 7 空出来，4 个各管一片的续跑等待同时选中卡 7，全部在加载时显存溢出。同卡 hbcot 的 g1 没受影响。
      - 每分钟做两件事。第一，看门狗：我们已就绪的服务所在卡如果剩余显存连续两次低于 10 GiB，就先杀那片的 agent、再写 STOP，这张卡 60 分钟内不再用。第二，启动：同一时间只启动一个服务，上一个就绪后等 5 分钟再启动下一个。
      - 选卡规则：连续 5 次（5 分钟）剩余显存 ≥150 GiB、上面没有我们的服务、也没在冷却期，选剩余最多的那张。剩余 ≥230 GiB 就开 12 行、预算 32 GiB，否则 6 行、16 GiB；端口是 8731+片号。剩下题最多的片先起。每片最多启动 8 次；所有片跑完它自己退出。
      - 候选卡：14:39 第一次启动时是 2–7，因为卡 1 上 trainer 的峰值到过约 257 GiB。14:47 前后 hbcot 的 c2g2 trainer（卡 1）和 g0（卡 3）都退出了，14:48 重启调度时把卡 1 加了进去。卡 0 是别的用户的，不用。重启前已有的片照常跑。
      - 日志 `swe/logs/think/t100-shards/sched.log`，每 30 分钟一行状态（每片的 keep 完成数/drop 完成数/题数@卡）。`gpus.map` 记每片最后在哪张卡上。
    - 被看门狗停掉的记录：p1（卡 2，12:43）、p4（卡 5，13:49）、p3（卡 4，13:57）、p0（卡 7，14:24，是被它自己 12 行时涨到 178 GiB 的峰值触发的）。每停一次，在跑的题都要从头重跑，drop 的题常常一跑一两个小时，所以浪费不小。
    - 14:39 时的状态（keep 完成/drop 完成/题数）：p0 14/5/34，p1 0/0/17，p2 8/2/17（卡 3 上在跑），p3 4/2/16，p4 1/0/16。
    - hbcot 的 on1L 500 题 14:20 左右跑完了，它在卡 2/4/5/6 上的评测服务闲着、还占着显存。已发消息问能不能腾出来；腾出来调度会自动用上，还没回复。
    - **别在这些脚本运行时改 `thinking_run.sh`、`thinking_sched.sh` 或分片文件**：bash 是边执行边读脚本的，在跑的实例会读到改过的内容。要改就先停掉在跑的实例。
  - 每片都是一次普通的 `scripts/swe/thinking_run.sh`，TAG 是 `t100-p<k>`（这个脚本替代了 `thinking_smoke.sh` 和 `thinking_smoke_wait.sh`，那两个已删）。
    - 每 2 分钟数结果数，并用 ssh 看 agent 还在不在；agent 没了就停服务。
    - 最多 22 小时，同样参数再跑一遍就接着跑。
    - 续跑某一片：`GPU=<卡> ARMS="keep drop" TAG=t100-p<k> PORT=<端口> ROWS=<行> BUDGET=<预算> IDS_FILE=/jfs/liuhanzuo/cot-research/swe/logs/think/t100-shards/ids-p<k>.json setsid nohup bash scripts/swe/thinking_run.sh &`
  - 位置：日志 `swe/logs/think/t100-p<k>/run.log`（每 30 分钟一行进度）；结果 `swe/results/swe-think-t100-p<k>-keep|drop`；停某一片 `touch swe/serve/swe-think-t100-p<k>/STOP`。
  - 对照：同 100 题上不开 thinking 的 AR r2/r2b（56/55）。
  - 时间（没实测）：冒烟里单路有效速度约 13 token/s（含工具执行时间），keep 每题约 30k token、drop 约 40k。5 片合计 36 行，粗估 5–8 小时；drop 还要多做大量 prefill，而且和别人的服务抢算力。
- 为什么：现在 `thinking: false`，reasoning 只占上下文的 1.5–2%。要知道"只压 reasoning"值不值，先得知道开 thinking 后 AR 本身的准确率，以及 thinking 占上下文多少。
- harness 改动（默认行为不变）：
  - `run_swe_agent.py --thinking-history raw|keep|drop`：keep 把输出在 `</think>` 处拆开，thinking 放进 `reasoning_content` 回传；drop 不回传。原来的 raw 写法在开 thinking 时会渲染出"空 think 块 + thinking 原文 + 多余的 `</think>`"。Qwen3.8 模板把开头那条 issue 当作最后一条 user 消息，所以默认每一轮的 thinking 都会保留，`preserve_thinking` 在 agent 循环里不起作用。
  - `block_server.py --reasoning-effort`：不设就用模板默认的 xhigh。
  - 在 CPU 上核对过：keep 的第二轮前缀和"第一轮提示 + 生成"逐 token 一致。
- 设置（当时的 `thinking_smoke.sh`，现在是 `scripts/swe/thinking_run.sh` 的默认参数）：AR，DPO r1+r2，`--thinking`，`--max-new-tokens 32768`（默认 8192 会在第一次长思考时就结束整题），`--max-context 262144`，采样用模型默认值（T 1.0 / top_p 0.95 / top_k 20），session 预算 24 GiB。3 题（django-11551、django-11149、sympy-21847），keep 和 drop 两组，agent 在 hbcot-eval 上。
- 为什么在开发机上跑：账号现在不在任何平台用户组里（`navers-model-rsi-others` 额度是 0、不是成员；管理员 `yizhechi`），交不了带卡作业。
- 卡：hbcot 会话（"继续 hbcot 任务"）停掉了它在卡 7 上的 GRPO 服务 g1，借给我们跑，11:03 跑完后已经还回去（它在卡 7 上重新起了 g1，端口 8726）。再要卡先问它。按空余显存自动选卡的等卡脚本已经删了。日志在 `swe/logs/think/smoke/`；结果在 `swe/results/swe-think-smoke-keep|drop`；服务端计数在 `swe/serve/swe-think-smoke/FINAL_STATS.json`。

**⚠ 更正（12-16）：Verified-500 的 on1、on1x、on1h 三组都没有挂上 block LoRA，只有 on3 挂上了。** `verified500_job.sh` 在服务目录建好之前就写 `STUDENT.json`，写失败后脚本照常往下跑，服务端于是不加 adapter（机制和证据见 `experiments/SWE_500.md` 页首）。影响如下：
- "K=2 on1 56.6%，−3.0 [−7.0, +1.0]"其实是**不带 block LoRA** 的成绩，不是主设置。同样 100 题上，它对带 LoRA 的三遍是 −4.3 [−11.0, +2.3]。论文 intro 把"500 题 Verified"当作贡献 (iii) 的证据，而方法里写的是"只在压缩位置加 adapter"，两者对不上。
- on1x −8.4、on1h −4.0 只比了 reader 和 MTP 头；"KL 降了、解出掉了"的结论要等带 LoRA 重跑后再定。on3 带了 LoRA，但它比的 on1 没带，两边不对等。
- c2g1/c2g2 的服务通过 `LATEST.json` 换 LoRA，日志里有 `lora_swap`，不受这个 bug 影响。
- **修法**：`start_server` 写文件之前先 `mkdir -p "$D"`，写完检查文件是否存在，不存在就退出；然后带 LoRA 重跑 on1、on1x、on1h 的 500 题（共 12 个 1 卡作业）。**这两步都还没做，等用户定。**

**12-11 之后的结果**（细节见 `experiments/SWE_500.md`；下面 on1/on1x/on1h 的 500 题数都不带 block LoRA）：
- Verified 500 题：AR 59.6%，K=2（on1 的 reader 和 MTP 头，没挂 block LoRA）56.6%，配对 −3.0 [−7.0, +1.0]。
- on1x 48.2%，对 on1 −8.4 [−12.8, −4.2]；on1h 52.6%，−4.0 [−8.0, 0.0]；on3（带 LoRA）51.2%。多出来的失败都是撞到 100 次调用上限的题。
- **on1 为什么比 AR 多生成 token**：用带 LoRA 的老 100 题三遍来比，多 1.23 倍 token，全部来自多出来的调用（66.5 对 54.0）。多出来的调用主要是重复命令（每题约 7 条，AR 0.4 条）。"只改写、历史不压缩"的对照重复只有 0.6 条，所以原因是**读压缩历史**：模型读不全自己以前写过的命令，于是再跑一遍。不挂 LoRA 时更严重（同样 100 题上是 1.53 倍）。
- **为什么重复**（`experiments/SWE_500.md`"为什么会重复调用"一节）：主设置每题约 6 次调用是纯浪费，中间没改过文件、输出也和上次一样。assistant 回复 92–94% 是命令本身，压缩回复就等于压缩自己的命令；`plain_recent 1`（上一轮保持原文）把"紧挨着重复"从约 2 次/题降到 0，但隔两轮以上的不变；重复概率随调用次数上升（第 70 次以后 24.8%）。但 `plain_recent 1` 的解出率没涨（46/100），因为 on1 没在这个布局上训过。省 10% 上下文换来约 23% 的额外调用，这笔账要重算。
- **只压 reasoning 的账**（SWE_500.md 最后一节）：现在 `thinking: false`，reasoning 只占上下文的 1.5–2.0%，命令占 23.5%，工具输出占 71%，所以"只压 reasoning"约等于只改写。服务端计数显示，只改写的前向次数是 AR 的 0.56×，比 hybrid 的 0.62× 还少；hybrid 各次调用的上下文总和是 AR 的 1.26×（只改写 1.03×），连上下文都没省下来。只压 reasoning 要在打开 thinking 时才值钱（Qwen3.8 模板默认保留历史 thinking）；3 题冒烟里，历史 thinking 约占上下文的 46%（见上面的冒烟条目）。
- **100 题上和 AR 分不出的只有两种**：只改写 K=2（53）和带 block LoRA 的主设置（55/51/51）。完整表格在 SWE_500.md。

**GRPO `c2g1` → `c2g2`（在 hybrid K=2 服务布局上做结果级 RL）**
- 目标：reward = 解出 − 0.2 × 调用数/100，每组 2 条（G=2），每步 20 组；`length_norm`，`kl_coef 0.1`（KL 锚点是 on1，`async/KL_REF.pt`）；LoRA rank 64，lr 2e-5；MTP 头和 reader 一起训（lr 1e-5）；`--block-lora`，工具输出不压。题池是 SWE-Gym 的 200 道题，和 `comp_check40` 不重合。
- `c2g1`（12-15，从 on1 起，v1–v10，200 道题各跑一遍）：整遍解出 **221/400 = 55.2%**。每步解出率在 0.30–0.83 之间跳，因为每步的题不同，看不出趋势。峰值显存 158.9 GiB。目录 `/jfs/liuhanzuo/cot-research/antiloop/grpo/c2g1`，最后一个 checkpoint 是 `ckpt/v10`。**还没在任何留出集上评过。**
- `c2g2`（12-16 约 04:00 起，从 `c2g1/ckpt/v10` 起，同 200 道题跑第二遍，v11–v20）：目标和服务设置都和 c2g1 一样，只把 `branch_max` 1024→512、`max_turn_tokens` 1536→768，让训练进程压在每卡约 150 GiB 的空闲以内（实际峰值 121.5 GiB）。
  - 进程位置：训练 `grpo_async_train.py` 在本机卡 1（PID 391896）；采样服务 `block_server.py` 在本机卡 3（PID 526018，端口 8720，`--lora-watch` 会自动换上新版本）；控制器 `grpo_async_driver.sh` 在 `hbcot-eval`（`--concurrency 10`）。启动脚本是 `grpo/c2g2/launch_train.sh` 和 `launch_server.sh`。
  - 进度（06:57）：v12 已发布，v13 收到 16/20 组，400 条采样做完约 110 条。每步 60–70 分钟，**预计 15:00 UTC 前后跑到 v20**。跑完要确认 `async/DONE.json` 已写出、卡 1 和卡 3 上的两个进程都退了（卡是共享的，别挂着）。
  - 看状态：`grpo/c2g2/async/PROGRESS.json`；每步统计 `grep '"stage": "step"' grpo/c2g2/async/train.log`；采样 `logs/grpo-c2g2-async-p0/rollouts.log`；服务 `swe/serve/grpo-c2g2-g0/server.log`；内存 `grpo/c2g2/async/mem.log`。
  - 健康状况：KL 每 token 约 0.01，梯度范数 0.06–0.10，提交率保护没触发过；服务 0 报错、0 OOM；cgroup 实际占用 11 GiB（另外 190 GiB 是页缓存）。
  - **风险**：卡 1、卡 3 上各有别人约 124 GB 的进程，卡 1 只剩约 21 GB、卡 3 约 35 GB 余量。
  - 训练题上两遍的对比：两遍都跑完的 55 道题，c2g1 50.0% → c2g2 67.3%，配对 +17.3 [+5.5, +29.1]，平均调用数 64.8 → 60.2。**这是在训练题上把见过的题再做一遍，说明不了能不能迁移**；要看 Verified。

**"题太少"的初步核对**（12-16，只读了现有文件，没跑新实验）：
1. **训练题和 Verified 一个仓库都不重合。** GRPO 题池的 200 道题都来自 SWE-Gym 的 10 个仓库（pandas 70、moto 31、MONAI 26、dask 18、dvc 16、mypy 16、pydantic 12、conan 8、hydra 2、modin 1）；DPO 用的 `gym-dpo1` 914 道题也是这批仓库（另有 bokeh 6 道）。Verified-500 是另外 12 个仓库（django 231、sympy 75、sphinx 44、matplotlib 34、sklearn 32、astropy 22、xarray 22、pytest 19…），两边交集为空。
2. **我们所有的"留出"都只是同仓库内的留出。** `comp_check40` 的题来自 pandas 13、moto 10、MONAI 9、conan 5、dvc 3；蒸馏用的 eval/eval2（`grpo-r3`、`grpo-c2d1`）也是 SWE-Gym 轨迹。下面几件事都符合"在训练仓库上拟合得更好，换了仓库就不灵"：40 题留出把工具压缩的代价低估了一半（−6.7 对 Verified −12.3）；on1x/on1h 留出 KL 降了，Verified 却掉了。
3. **光加题数没有救回来。** on1x 比 on1 多用了 914 道 gym-dpo1 题（仓库还是那一批），Verified-500 反而 −8.4。所以就算"题少"是问题，更可能是**仓库分布太窄**，而不是题数本身。但 on1x 同时换了轨迹来源（AR 轨迹、teacher-forced 布局），两个因素混在一起，这组数据分不开。
4. **GRPO 的有效信号少。** G=2 时只有"一对一错"的组能给出有分量的优势值；全对的组只剩调用数差带来的 ±0.01 级优势。c2g1 整遍 200 组里，一对一错 61 组、全对 80 组、全错 59 组，每步 20 组里只有 4–8 组是一对一错。

**按仓库拆 + 同构核对（12-16 做完，详见 `experiments/SWE_500.md`；这里的"on1/on1x/on1h"都是不带 block LoRA 的 500 题那几组）**：
- on3（on1 自己在 hybrid 下采样，再做一轮 on-policy 蒸馏）Verified-500 是 51.2%，对 on1 **−5.4 [−9.8, −1.0]**，以前没记。但 on3 带了 LoRA、on1 没带，这个差值不对等，要等 on1 带 LoRA 重跑后再比。
- 按仓库拆分不出"远的仓库掉得多"：压缩对 AR 的丢题率在各仓库都落在换种子的噪声（12–20%）以内；重训多丢的题在 django、sympy 和其它仓库都超过噪声，摊得很开，sympy 最差，大多是撞 100 次调用上限。Verified 的仓库全都不在训练分布里，所以单靠 Verified 检验不了分布偏移。有四分之一的题（128 道）五组都没解出。
- **框架同构，分布不同构**：提示词、模板、工具格式、调用上限完全一样；但仓库零重合，**轨迹形态差很多**——on1 的训练轨迹中位 100 次调用、一半撞上限、提交了的轨迹只占 27% 的 token；Verified 上 AR 是中位 40 次调用、22% 撞上限。on1 在 Verified 上撞上限 43%、平均 74 次调用（没挂 LoRA；带 LoRA 的老 100 题三遍是 37–41%、66.5 次）。"训练数据里什么时候停的信号太少"这个假设，被后面"只改写、历史不压缩时重复和调用都正常"的对照削弱了：主要原因是读压缩历史，而不是训练数据。
- **加速口径（已查清）**：报告里的 0.61× 前向次数是带 LoRA 的主设置在 100 题上的真实数（1.23 倍 token ÷ 2）。500 题那一轮的 1.73 倍 token、0.87× 前向次数，以及同样 100 题上多出的 28% token，都是没挂 LoRA 造成的。带 LoRA 的 500 题数要等重跑。

**下一步（待用户定）**：①（按仓库拆，已做完，见上）；②评 `c2g1/v10`（以及跑完的 `c2g2/v20`）在 Verified 上的成绩，这是唯一能回答 GRPO 有没有迁移的数；③找一个和 Verified 同仓库、但不碰 Verified 的 dev 集（例如 SWE-bench 全集减去 Verified），以后筛选用它而不是 `comp_check40`；④扩大训练分布（SWE-Gym 剩下的题、SWE-smith 这类多仓库数据），并把"加题数"和"加仓库"分开测。

# 2026-12-10 更新

**口径不变**：这是**加速**工作——同一格式下比较 K 槽块解码相对 K=1 AR 的准确率、前向次数、每 token 计算量与 KV。

**现在的主设置**（`--mode hybrid`：这一轮逐词写、写完的轮次按 K 词块进历史；K=2；LoRA 只加在压缩块位置，其余位置按原模型算）：
- SWE-bench Verified 100 题 × **3 遍**（seed 0/1/2）：解出 **52.3**（55、51、51），AR 两遍平均 55.5，配对差 **−3.2 [−8.2, +1.8]**，分不出。
- 上下文变成原来的 **0.90**（只算回复 0.50）；每题生成前向次数 AR 的 **0.61 倍**；同一张卡重放对话 **1.72×**（不压缩对照 1.73×，所以加速全来自"一次写 2 词"，压缩只省上下文不额外提速）。
- 关键的一步是 **LoRA 只加在历史块位置**（`--block-lora`）：LoRA 到处加时解出 40，只加块位置 53（+13 [+5, +21.5]）。

**K=3 / K=4**（速度换质量，还没换来）：
- K=3（`comp-swe-k3c`）留出 59.2%、Verified **41**（对 AR −14.5 [−23.5, −6.0]），速度 2.37×，上下文 0.85；写坏的调用来自"一步写 3 词"（0.54% 重复 `</parameter>`），但把写换回 AR（c3w1，52.5%）并不涨——**掉分在"读"**：一个位置承载 3 个词的中间状态，低秩 reader 还原不出来。
- K=4 速度 3.09×，留出只有 17.5%（不带格式保护）/30.8%（带保护）。

**工具输出压缩**（上下文里 70% 是工具输出，回复只占两成，所以不压工具的话 K 再大也只省一成）：按"新旧"留原文比按"种类"留原文又便宜又好。

| 规则 | 留出 40 题 | Verified | 全部上下文 |
|---|---:|---:|---:|
| 只压回复（主设置） | 65.0% | 52.3（三遍 55/51/51） | 0.90 |
| 工具输出全压 | 20.0% | — | 0.55 |
| 最近 16 轮不压（`--plain-tools 16`） | 57.5% | 45/96 | 0.65 |
| 只压非"读文件"的输出（`--compress-tools reads`） | 34.2% | — | 0.72 |
| 全压 + 每个响应留开头 64 词（`--keep-head 64`） | 35.8% | — | **0.606** |
| 最近 16 轮 + 头 64（`old16 --keep-head 64`） | 61.7% | **50**（100 题） | 0.696 |
| 不压工具输出（同一个 `comp-swe-k2t`） | 67.5% | 45（100 题） | 0.886 |
| **同一规则换到干净 checkpoint**（`comp-swe-k2-on1` + `old16 --keep-head 64`） | **58.3%**（自家主设置 65.0，−6.7 [−17.5, +4.2]） | **40**（同 checkpoint 对主设置 **−12.3 [−20.7, −4.0]**） | **0.691** |

- 诊断：模型看不见工具返回了什么就会**重复同一个调用**（c2r2 里 32/79 条未解出轨迹有 ≥3 次重复，重复最多的命令 17 条是 grep/find 检索、1 条是读文件）。所以 `--keep-head/--keep-tail` 给每个压缩响应留开头/结尾几十个词，只压中间；不用训练。
- 训练端和服务端必须用同一个函数（`neural/comp_history.template_segments`）切同一段文本。**服务器只拿到增量后缀，而产生这批响应的工具调用在上一轮里**——用 `pending_commands(text)` 补齐配对。这个 bug 曾让 `reads` 在服务器上悄悄等于"全压"（12.2% 对 34.2%）。回归测试 `scripts/swe/test_tool_cmds.py`（纯 CPU）在真实对话的每个回合边界切开检查配对与块数，40 条对话 × 160 个切点全过。

**工具压缩这条路到此为止的判断依据**：同一 checkpoint（`comp-swe-k2t`）、同一头、40 题 × 3，全压 20.0%（0.547）→ 全压 + 头 64 **35.8%**（0.606，配对 +15.8 [+7.5, +24.2]）→ 最近 16 轮 57.5%（0.654）。头 64 把循环从 35.0% 压到 16.7%（比 16 轮窗口还低），但撞上限反而升到 66.7%：模型不再原地重复，改成不停地检索、始终不收敛到一个补丁。两种失败模式是分开的——①看不见返回头部就重复调用（头 64 修好），②看不见工具原文正文就改不对代码（只有"最近 N 轮留原文"能修）。`c2t7 = old16 + 头 64`（0.698）是 61.7%，而同一个 checkpoint 不压工具输出（c2t8）是 **67.5%**：工具的代价是 5.8 个点（区间 [−2.5, +13.3] 含 0）、省 22% 上下文，只有 16 轮窗口不带头 64 时是 10.0 个点（[0.0, +19.2]）、省 27%。**Verified 上这 5.8 没有复现，方向还反了**：`old16 + head 64`（0.696 上下文）解出 **50**，同一个 checkpoint 不压工具输出（0.886）解出 **45**，配对 **+5.0 [−3.0, +13.0]**。压缩组对 AR 是 −5.5 [−12.5, +1.0]（分不出），不压组是 −10.5 [−17.0, −4.5]（显著低）。但**不压那 45 分不能读成这个 checkpoint 的上限**——`comp-swe-k2t` 是带工具压缩蒸馏的，reader 和 MTP 头就在这个布局上训，换回不压等于离开训练分布。所以这组数据能说的是"对这个 checkpoint，工具压缩的布局在 0.70 上下文下没有可测代价，甚至还略好"；要问"工具输出压缩普遍贵不贵"，得换一个没在工具压缩上蒸馏过的 checkpoint（`comp-swe-k2-on1`）跑同样的规则。留出 40 题（67.5 对 61.7）和 Verified（45 对 50）方向相反、两个区间都盖住 0，说明 40 题只能当筛子用，不能拿来给 5 分的差下结论。

**修正（12-11 23:45，`swe-hybbl-on1-16h64-r2` 跑完）：上面"对这个 checkpoint 没有可测代价、甚至还略好"的读法是错的，那条 +5.0 是训练分布的假象。** 换成没在工具压缩上蒸馏过的 `comp-swe-k2-on1`、只改工具规则（同 checkpoint、同头、同 LoRA），Verified 100 题解出 **40**，对同一 checkpoint 的主设置三遍（52.3，0.90 上下文）配对 **−12.3 [−20.7, −4.0]**，对 AR 55.5 **−15.5 [−24.0, −7.0]**。两个区间都不含 0。所以：
- **工具输出压到 0.69 上下文现在有定价了：约 −12 分**，不是免费，也不是 3 分。省 23% 上下文换 12 个点，按现在的规则**不划算**。
- 留出 40 题上这个设置是 58.3%（对主设置 −6.7 [−17.5, +4.2]，不显著），到 Verified 点估计翻倍、区间下界离开 0——**留出会把这条规则的代价低估一半左右**，以后这类取舍一律以 Verified 为准。
- 因此"最便宜的上下文压缩"这个说法要撤回。**主结果只剩一行**：只压回复的 K=2（52.3，−3.2 [−8.2, +1.8]，0.90 上下文，1.72×）——它是唯一和 AR 分不出的设置。
- 机制上不矛盾：这个设置均调用 75.0（主设置 67.0）、提交只有 46（主设置 63）。看得见工具原文的正文是 agent 任务的硬需求，压到 0.69 就是让模型不停地再检索、却改不动代码。

状态核对时间：2026-12-11 23:45 UTC（队列空，没有 hbcot 作业占卡）。

**队列已空，cron 已停（三次空转），下一步要用户定。** 12-12 连着三格没有新结果、没有 GPU 作业，按 `experiments/CRON_RUNBOOK.md` 第 7 节把 cron 停了（原作业 id `8bda7d82`，每小时 :07）。**要接着推进，回一句话就行**；重开：`CronCreate`，cron `7 * * * *`，prompt 照 `experiments/CRON_RUNBOOK.md` 开头那一份，但要把里面"当前在跑两组（`c2o1` / `swe-hybbl-on1-dpo-r2c`）"那段改成状态块里的实况（那两组早已结案，别再把它们当在跑的）。原来排的两个候选都做完了：
1. ~~`comp-swe-k2-on1` + `old16 --keep-head 64`~~（12-11 23:45 已做）：Verified 40，−12.3 [−20.7, −4.0]。**工具压缩贵，这条线按现有规则结案。**
2. ~~压缩组第二遍 Verified~~（已做，一路跑到三遍）：52.3，区间从 ±6 只窄到 ±5。再跑种子没用。

剩下的候选，按信息量排（都还没开）：
1. **更便宜的工具压缩规则**：`old16` 不带头 64（0.654，Verified 45/96 ≈ 46.9）、`HEAD=64 TAIL=64`（0.660）、`old8 HEAD=64`。但干净 checkpoint 上 `old16+头64` 已经是 −12.3，先验上这条线调不出"代价 ≤3 分"——除非目标改成"愿意用分数换上下文"。
2. **把主设置的区间压到 ±3**：需要 ~300 题（现在 100 题 × 3 遍是 ±5）。
3. **K=3 的"读"**：加宽/加秩 reader，或在一个位置里编码更多（不止低秩线性读出）。现有证据（写换回 AR 只到 52.5%、槽一致率 0.926）指向读出。
4. **预填充 14×**：`plain-tools N` 的滑窗重算前缀，32.8M 对 2.3M 位置。如果目标是单请求延迟或长会话，这一项比换 K 值钱。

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
