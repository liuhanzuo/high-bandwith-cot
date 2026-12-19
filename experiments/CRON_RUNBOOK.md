# hbcot 每小时推进 runbook（2026-12-11 起）

一个 cron 每小时把本 session 叫醒一次。每次醒来只做一件事：**把项目往前推一步，然后停下来让人能在终端里看懂发生了什么。**
没有新结果时不重复起飞、不重复打分；有结果就记录，没结果就报告一行状态。

---

## 当前状态（每小时 tick 更新这一块）

- 在跑：**没有**。队列空，没有 hbcot 作业占卡（最后一台 Verified 服务器 `hbcot-swe-hybbl-on1-16h64-r2` 已 `finished`，GPU 释放）。
- 已结案（12-11）：
  - `c2o1` 留出 **58.3%**（70/120），fed/flat 实测 0.697（预测 0.698）。
  - `swe-hybbl-on1-dpo-r2c` 主设置第二遍 Verified **51/100**；三遍合并 **52.3**，对 AR −3.2 [−8.2, +1.8]。
  - **`swe-hybbl-on1-16h64-r2`（干净 checkpoint + `old16 HEAD=64`，0.691）Verified 40/100**：对同一 checkpoint 的只压回复（52.3）**−12.3 [−20.7, −4.0]**，对 AR 55.5 **−15.5 [−24.0, −7.0]**。两个区间都不含 0 → **工具输出压缩贵，按现有规则结案**；之前 `comp-swe-k2t` 上的 +5.0 是训练分布假象。0 错误、0 OOM、峰值 66.5 GiB、0.507 前向/词。
- 最近记录：`GSM8K_BLOCKS.md` 末条 = `swe-hybbl-on1-16h64-r2` 40/100 与 −12.3 的解读
- 队列里的下一个：**没有**。候选挂在 `HANDOFF.md` 第一节（更便宜的工具规则 / ~300 题评测集 / K=3 的读 / 预填充 14×），**等用户定，不要自己发明设置**。
- 阻塞：**等用户定下一步**
- **所有作业一律 priority 3**（`priority_user_max` 就是 3）；`submit_server_job.sh` 默认已改成 3，可用 `PRIORITY=N` 覆盖。改已排队作业的优先级要带 `reason`（2–500 字）：`POST /api/v1/tasks/u-$ML_OWNER/<作业名>/priority`。
- 空转计数：**3 → 已按第 7 节停 cron**（作业 id `8bda7d82`，每小时 :07，已 `CronDelete`）。三格都没有新结果、没有 GPU 作业、控制器已退出。候选与重开方法写在 `HANDOFF.md` 第一节；用户一说话就重开（cron `7 * * * *`，prompt 照本文件开头，但先把"当前在跑两组"那段换成状态块的实况）。
  - 注意：cron 的 prompt 还是 12-11 13:56 那一版，说的是"在跑两组（`c2o1` / `swe-hybbl-on1-dpo-r2c`）"——那两组早已结案。**以本块为准**，prompt 只在重开 cron 时照第 7 节重写。

## 0. 每次醒来先读三处（3 分钟）

```bash
sed -n 1,60p HANDOFF.md                      # 当前结论和未决问题
tail -60 experiments/GSM8K_BLOCKS.md         # 最近几条实验记录
sed -n 1,20p experiments/CRON_RUNBOOK.md     # 下面这块"当前状态"
```

然后更新最上面这块状态（每次 tick 结束时改，别留旧值）：

```
## 当前状态（每小时 tick 更新）
- 在跑：<run> — <设置> — <n>/120
- 最近记录：GSM8K_BLOCKS.md 末条 = <run> <解出率>
- 队列里的下一个：<run> — <设置> — <为什么>
- 阻塞：<没有 / 平台没卡 / 等用户定>
```

---

## 1. 检查在跑的 run

```bash
RUN=c2t8                                    # 换成状态块里的 run
D=/jfs/liuhanzuo/cot-research/antiloop/rollouts/grpo-$RUN-async
G=/jfs/liuhanzuo/cot-research/antiloop/grpo/$RUN
find $D -name RESULT.json | wc -l                      # 满 120 就是跑完
ls $G/async/ | tail -3                                 # 控制器的 LATEST.json
tail -5 /jfs/liuhanzuo/cot-research/antiloop/logs/grpo-$RUN-async-p0/rollouts.log
ssh -F ~/.ssh/hbcot_eval_config hbcot-eval 'pgrep -af grpo_async_driver'
curl -s "$(python3 -c "import json;print(json.load(open('/jfs/liuhanzuo/cot-research/swe/serve/grpo-${RUN}a-g0/READY.json'))['url'])")/"
```

`GET /` 返回 `requests / errors / fed_tokens / flat_tokens / peak_gib`。**fed/flat 必须和 `ctx_ratio.py` 的预测对上**，这是抓"规则没生效"的唯一手段（`TOOLS=reads` 就是这么被发现静默失效的）。

判完：

- **没满 120**：只报告一行（n/120、请求数、错误数、fed/flat、有没有 `error`），**不要动**，结束这一小时。
- **满了 120**：进第 2 步。
- **控制器没了、n 停住**：看 `rollouts.log` 最后几十行。平台杀作业（显存/利用率）就照日志里的原因记一句，同一设置原样重交一次；第二次失败就标阻塞、写原因、等用户。

---

## 2. 跑完 → 打分、记录

```bash
# 必须用完整目录名 grpo-<run>-async，短名会静默打 n=0
python3 scripts/swe/antiloop_compare.py grpo-c2t5-async grpo-c2t7-async grpo-c2t8-async
cat /jfs/liuhanzuo/cot-research/swe/serve/grpo-c2t8a-g0/FINAL_STATS.json
```

`antiloop_compare.py` 给每个 run 一行 `rate / submitted / maxcalls / mean_calls / mean_gen / looped / looped10`，以及相对第一个 run 的按题配对 bootstrap 差。

然后写 `experiments/GSM8K_BLOCKS.md` 一条，格式照最后几条：

```
- MM-DD HH:MM：**<run>（<checkpoint> + <工具规则>）：留出 40 题 × 3 解出 X%（a/120）。<和谁比、差多少、区间含不含 0>；上下文 fed/flat = Y。<一句机制解释>。**
  - 次要指标表 / 配对差 / 服务器计数（请求、错误、峰值显存）里只写和上一条不同的。
```

同时：

- `HANDOFF.md` 第一节压工具那张表加一行（规则 / 留出 / Verified / 全部上下文）。
- 不需要改代码就不用改；改了就 `python3 -c "compile(open(f).read(), f, 'exec')"` 过一遍（`py_compile` 会在 root 拥有的 `__pycache__` 上 Permission denied）。

---

## 3. 起下一个 arm（留出快测，`comp_check40.json`）

```bash
TOOLS=old16 HEAD=64 MTP=trained BLOCKLORA=1 \
  bash scripts/antiloop/hyb_check.sh \
  <run> /jfs/liuhanzuo/cot-research/mtp-train/<ckpt> \
  /jfs/liuhanzuo/cot-research/antiloop/tasks/comp_check40.json
```

它交服务器作业，`READY.json` 出现在 `/jfs/liuhanzuo/cot-research/swe/serve/grpo-<run>a-g0/`。然后起控制器：

```bash
ssh -F ~/.ssh/hbcot_eval_config hbcot-eval \
  'cd /home/high-bandwith-cot && setsid nohup bash scripts/antiloop/grpo_async_driver.sh \
   /jfs/liuhanzuo/cot-research/antiloop/grpo/<run>/PLAN.json p0 grpo-<run>a-g0 0 0 1 --max-ahead 100000 \
   > /dev/null 2>&1 < /dev/null &'
```

ssh 有可能在 `setsid` 已经把控制器拉起来之后被超时杀掉——**用 `pgrep -af grpo_async_driver` 确认**，不要看到 ssh 报错就重起第二个。

起完立刻验一次 `fed/flat`（等 ~50 次请求）：

| 设置 | ctx_ratio 预测 |
|---|---:|
| `TOOLS=none` | 0.897（c2t8 实测 0.900） |
| `TOOLS=all` | 0.547 |
| `TOOLS=all HEAD=64` | 0.611 |
| `TOOLS=old16` | 0.654 |
| `TOOLS=old16 HEAD=64` | 0.698 |

对不上就 `STOP`、记原因，别让它白跑 90 分钟。

---

## 4. 队列（按顺序，每 tick 最多推进一格）

**现在是空的。** 12-11 这一轮把两个"要 Verified 拍板"的问题都拍完了：

1. ~~**工具压缩在干净 checkpoint 上贵不贵**~~（12-11 23:45 结案）：`comp-swe-k2-on1` + `old16 HEAD=64`，Verified **40/100**，对同 checkpoint 只压回复 **−12.3 [−20.7, −4.0]**，对 AR **−15.5 [−24.0, −7.0]**。**贵，按现有规则结案。** 之前 `comp-swe-k2t` 上的 +5.0 是训练分布假象（那个 checkpoint 的 reader 就在压缩布局上训过，它的"不压"一臂在分布外）。
2. ~~**把主设置的 ±8 收窄**~~（已做，一路加到三遍）：52.3，−3.2 [−8.2, +1.8]。区间只窄 0.3，**再跑种子没用**，要 ±3 得 ~300 题。

所以第 2 条"跑完按结果定"不再适用。**队列空时不要发明新设置**：候选挂在 `HANDOFF.md` 第一节末尾（更便宜的工具规则 / ~300 题评测集 / K=3 的"读" / 预填充 14×），等用户选。空转超过 3 次按第 7 节处理。

---

## 5. 硬约束

- 一次只占一个节点；非 RSI 作业 ≤ 12 B300；`"group": "navers-model-rsi-others"`。
- **提交时带 priority 3**（用户 12-11 定的，`priority_user_max` 就是 3）。`submit_server_job.sh` 默认已是 3；别的提交路径要自己在请求体里加 `"priority": 3`。运行中的作业不能改优先级，只有排队中的能改。
- **只取消自己提交的作业。**
- **不 commit、不 push**（HANDOFF 的约定，用户没要过）。工作树里未提交的改动是正常的。
- `/home` 只放代码和配置；权重、数据集、checkpoint、大日志一律 `/jfs`；`/scratch`、`/tmp` 会被清空。
- 开发机和沙盒机是共用的：`nvidia-smi` 看空卡，`CUDA_VISIBLE_DEVICES` 限定；长时间跑走训练作业。
- 别在 `server.log` 上等 `{"stats"}` 行（它不落盘），用 `GET /` 或 `FINAL_STATS.json`。

## 6. 启动坑（2026-12-11 踩过，写在前面省一小时）

- **`submit_server_job.sh` 起 hybrid 服务器必须带 `--keep-blocks`**。它不是默认值，漏了服务器启动第一秒就 `AssertionError: hybrid needs --keep-blocks and --reader-weights` 退出，作业状态 `failed`，而 `eval_remote.sh` 那边只会安静地等 READY 两小时。起完 5 分钟内看一眼 `serve/<名字>/server.log`。
- **`eval_remote.sh` 的额外参数里没有 `--seed`**：种子是服务器的 `--seed`（默认 0），传给 `run_swe_agent.py` 会 `unrecognized arguments` 立刻退出，并且**退出路径会写 STOP，把刚起来的服务器一起停掉**。所以先确认 `READY.json` 的 args 对，再起 eval。
- **作业名被占**：失败的作业也会占住名字，`POST /api/v1/jobs` 报「名字已被占用」时先 `DELETE /api/v1/jobs/<name>`（只能删自己提交的），再重交。
- **看进度**：`tail logs/driver_<名字>.log`（eval 的 stdout 重定向在这里，不是 `eval_<名字>.log`）。

## 7. 空转规则（队列空的时候）

队列空、没有作业在跑、用户也没回话时，每个 tick 只报一行、把状态块里的"空转"加一，**不要自己发明设置**。
**连续 3 次空转就停掉 cron**（当前作业 id `8bda7d82`，`CronList` 查最新的那个再 `CronDelete`），在 `HANDOFF.md` 第一节写清楚"cron 已停、候选是哪两个、要重开用什么命令"，然后结束——用户回来一说话就重开：`CronCreate`，cron `7 * * * *`，prompt 照本文件开头那一份（先用 `CronList` 确认没有第二个还在跑）。这样没人看的时候不会一天刷二十几条空消息。
