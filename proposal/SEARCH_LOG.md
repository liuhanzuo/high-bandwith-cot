# 高带宽 CoT：独立研究检索记录

研究日期：2026-11-28。仅本轮材料；未调用子代理、未访问其他轮产物或本地论文库。全文中 paper_count 仅指支撑论文数。原始返回保存在本目录，网页读取范围及哈希见 reading_receipts.jsonl，网络请求及失败见 web_requests.jsonl。

## 1. 开题调研（LitGraph 调用之前）

实际执行至少四组查询：
- arXiv，date：`"multi-token" reasoning`，s1_multitoken.json。读返回的 12 条题目、日期、摘要节选。最新 2026-11-24 Dual-MTP 已研究自生成前缀下的跨块信息损失；2026-10 Soft-MTP 已研究梯度干扰；多项 MTP 工作仍面向投机解码，不能直接视为本任务答案。
- arXiv，date：`"parallel" "chain of thought"`，s1_parallel.json；`"parallel reasoning"`，s1_parallel_retry.json；`"chain of thought" parallel`，s1_parallel_third.json。均遭遇 HTTP 429，不能作为无重合证据。补充 arXiv date 查询 `"multi-token" "reinforcement"` 和 OpenAlex date 查询 `parallel chain thought reasoning`，返回另存。
- OpenAlex，relevance：`efficient reasoning survey 2026`，s1_survey.json。阅读相关摘要。定位近期综述 A Survey on Parallel Reasoning（2026-09-24）、Harnessing the Reasoning Economy（2025 初稿，arXiv 页面实际为 2026-09-08 修订）。后者使用 fetch 读取完整摘要页，未读综述全文。综述仍强调准确率、计算成本与冗余推理的权衡。
- OpenAlex，relevance：`joint token prediction multi token reasoning`，s1_joint.json。返回多项相关方法：MTP+RL 的 OCC、2026-10 Match the Distribution, Not the Compute、MRP、MuToR、latent-token lookahead。长查询的匹配很宽，不视为精确查重。
- OpenAlex，relevance：`"joint token prediction"`，s1_jtp.json。定位 Efficient Joint Prediction of Multiple Future Tokens（2025-03-24）与 How Transformers Learn to Plan via Multi-Token Prediction（2026-04-13）。JTP 摘要说明它使用 future-token teacher forcing 和表示瓶颈，不等同于八个完全独立输出头；后续构思需尊重这一差异。

初步判断：直接组合 MTP 与 RL、一般性动态块长、维持原分布的投机验证都已有强近邻。重点应放在弱相关离散块如何实际承载推理进展，以及读入八个 token 后是否仍保有足够状态。近期论文的声称仅记作文献声称，未经本轮复现实验。


## 2. LitGraph 探索与调用后的联网对照

真实领域定位：domains 查询 reasoning/token/parallel/decoding/efficient/chain，确认采用 speculative-decoding、rlvr-reasoning、chain-of-thought-understanding；跨领域检索得到 causal-structure-identification。没有将任务标识 high-bandwidth-cot 作为领域 ID。API 完整请求与响应哈希见 api_requests.jsonl。

阅读范围：读取 chain-of-thought-understanding 的 6 个 problem、13 个 insight 的 statement/mechanism/supporting_papers；speculative-decoding 的 35 个 problem、25 个 insight 读取了输出范围内的 statement/mechanism；长返回发生截断，未声称完整读该域。随后用 show 单独完整取得拟采用条目 speculative-decoding-P0010、rlvr-reasoning-P0031、speculative-decoding-I0022、chain-of-thought-understanding-I0001、causal-structure-identification-I0167。最终借用 I0022、I0001、I0167 中指定来源支持的窄结论，未将条目所有论文视为已读。

API batch/paper：84330、99162、99406、188176、204757、204770、187145、67089、91092、102117、187706、241437、243640；另 180006、248896、204360、242383。批量卡片很长，主要阅读 title/arxiv/abstract；关键原文再经 web_search.py fetch。扩展搜索 independence、non-autoregressive、bisimulation、counterfactual、CoDA、反事实 重组均保存；未采用的条目不作为最终依据。

逐项交叉核对：
- rlvr-reasoning-P0031 / paper 187145：库称独立并行采样缺少 token 协调。原文 MRO（arXiv:2510.21473，2025-10-24）§4 已用 token verification、AR perplexity 和结果奖励改进相关性；citing 按日期返回 UNCODE、PAPO 等更新。问题已有明显推进，不能提出“首次用 RL 处理并行相关性”。将剩余问题限定为：八个条件独立输出头的成功编码能否经重组仍可用。
- speculative-decoding-P0010 / paper 204757：库摘要称 dual forward/reconstruction 且所有 backbone 都最好；2026-11-24 原文 §4–5 则明确 full/masked history 的同一目标监督、draft-and-verify，四个 backbone 最优，而且 CIL gap 对固定数据与分块不依赖参数 θ。以公开原文为准；不将 CIL 当作可训练的“推理信息增益”，不把 masked history 等同本方案的输出块交叉。
- speculative-decoding-I0022 / papers 91092、67089：原始 PASTA §1–3 已学习 semantic independence、promise/sync 和质量-延迟偏好优化。citing（date）找到 ThreadWeaver、Parason、LCLM（2026-09-07）、LatLM（2026-10-09）、SDDC。淘汰“学分支/学重排即创新”。LCLM 实读 §2.2 的依赖分数；LatLM 实读 §2.1–2.3 的 frontier、defer 与布局。
- chain-of-thought-understanding-I0001 / paper 180006：Iteration Head 原文 §1–2 把 token 空间中间状态视为可迭代工作带；citing（date）找到后续 KNN 理论、counting 与 register-state 工作。只借用显式状态可支撑迭代的机制，不推导八个输出能消除八步因果深度。
- causal-structure-identification-I0167 / paper 242383：CGN 原文摘要、§1–2 描述 shape/texture/background 的机制分解与干预，明确统计独立不等于机制独立。citing（date）含 HullProbe（2026-10-18），提醒同类交换对照和合成伪影。迁移时不假定 token 槽已是独立因果因素，必须执行混合块后重新验证，语义标签不能直接继承。

方向检索（各条真实 query/source/sort/url 会在下面机器生成清单中展开）：OpenAlex relevance 的 multi-token+RL、parallel reasoning+dependency、multi-token+latent variable、reasoning+recombination、factorized policy+coordination+crossover 等多组；Crossref relevance 补充 counterfactual data augmentation 和 parallel decoding。arXiv --sort date 的 multi-token prediction、reasoning crossover、non-autoregressive reinforcement、parallel decoding 多次 429/timeout，另通过 arXiv 网页按 announcement date newest first 成功查询 non-autoregressive reasoning。它读到最近 2026-11 的条目，但初始 18000 字范围并非全部 155 条结果。

最重要的方向修正：
1. 仅 MTP+RL：MRO、DiFFPO、OCC 已覆盖核心想法，淘汰。
2. 独立分支重排/延迟提交：PASTA、LCLM、LatLM、ThreadWeaver 已覆盖，淘汰。
3. 八入八出压缩作为核心：PIPO（2026-05-26，v2 05-29）已经 pair-in/pair-out、轻量置信头与 OPD，实读 §3.1–3.3；不能以从 2 改到 8 认领新机制。其组件可做底座。
4. 保留并发展：成功条件下的槽位交叉闭包作为诊断与训练目标。区别于一般重组数据增强：未经成功筛选的交叉对乘积分布无影响；只有验证两个父块后对交叉子块再验证，才直接检验成功集合的不可分解性。CGN/CoDA 给出机制重组的启发和有效性边界；本方案不继承它们的因果保证。

其他最近近邻：CoDA（2020）已有局部独立因素交换、TROPIC（2026-10-01）已有在共同状态拼接成功前后缀、MA-USFA（2026-08-12）已指出独立组合策略可能失效。本方案不声称首次反事实交换、首次发现协调失败或首次轨迹重组。

## 3. 定稿前终查

完整机制先写入 CORE_DRAFT.md，然后执行下列查询；最终仅保留同一个核心候选。查新新增了GRAFT、MRRL、图tokenization后续及涌现通信的限制，已收窄贡献，不把组件或组合性理论认作原创。

### F1 — 具体构造：多token输出中的反事实操作

- `abs:"multi-token" AND abs:"counterfactual"`；来源 arxiv；排序 date；状态 failed；[请求](https://export.arxiv.org/api/query?search_query=abs%3A%22multi-token%22+AND+abs%3A%22counterfactual%22&sortBy=submittedDate&sortOrder=descending)；原始 `f1_mtp_counter.json`。 错误：HTTPError: HTTP Error 429: Unknown Error。
- `multi-token counterfactual`；来源 arXiv website；排序 announcement date descending; order=-announced_date_first；状态 success；[请求](https://arxiv.org/search/?query=multi-token+counterfactual&searchtype=all&abstracts=show&order=-announced_date_first&size=50)；原始 `f1b_arxiv_web.json`。
- `"multi-token" "counterfactual"`；来源 crossref；排序 relevance；状态 success；[请求](https://api.crossref.org/works?query.bibliographic=%22multi-token%22+%22counterfactual%22&rows=6)；原始 `f1c_counter_crossref.json`。

相关候选：RoleFlow: Self-Evolving Multi-Role Agentic Collaboration via Structural Adaptation。

判断：API 429；网页倒序成功，读到RoleFlow等2026-10/11条目并fetch其摘要。RoleFlow做同状态单编辑对照信用分配，未显示两个成功父块的横向交叉；不能泛称反事实RL首创。Crossref部分条目仅书目，仍有未读风险。

### F2 — 具体操作：推理中重组成功路径或内容

- `"reasoning" "recombination"`；来源 arxiv；排序 date；状态 failed；[请求](https://export.arxiv.org/api/query?search_query=%22reasoning%22+%22recombination%22&sortBy=submittedDate&sortOrder=descending)；原始 `f2_recombination.json`。 错误：HTTPError: HTTP Error 429: Unknown Error。
- `reasoning recombination`；来源 arXiv website；排序 announcement date descending; order=-announced_date_first；状态 success；[请求](https://arxiv.org/search/?query=reasoning+recombination&searchtype=all&abstracts=show&order=-announced_date_first&size=50)；原始 `f2b_arxiv_web.json`。

相关候选：GRAFT: Execution-Guided Genetic Recombination for Agent Design；Tropical Reinforcement Learning。

判断：API 429；网页倒序成功并发现2026-11-17 GRAFT，实读摘要。GRAFT的父执行证据指导整程序交叉与本方案有思想重合，操作单位和部署机制不同；TROPIC共同状态拼接路径不等于同时间步槽位混合。

### F3 — 具体估计量：success-conditioned token crossover

- `success conditioned token crossover reasoning`；来源 openalex；排序 relevance；状态 failed；[请求](https://api.openalex.org/works?search=success+conditioned+token+crossover+reasoning)；原始 `f3_success_crossover.json`。 错误：HTTPError: HTTP Error 429: Too Many Requests。

相关候选：没有取得足以确认直接重合的候选。

判断：OpenAlex 429，未能完成此精确措辞查询；由F1/F2/F8同机制近义检索补充，不能称已排除同名/同构前作。

### F4 — 相邻学科一：遗传算法、重组闭包与高阶上位性

- `recombination closure epistasis estimation distribution`；来源 openalex；排序 relevance；状态 failed；[请求](https://api.openalex.org/works?search=recombination+closure+epistasis+estimation+distribution)；原始 `f4_epistasis.json`。 错误：HTTPError: HTTP Error 429: Too Many Requests。
- `linkage learning recombination epistasis`；来源 crossref；排序 relevance；状态 success；[请求](https://api.crossref.org/works?query.bibliographic=linkage+learning+recombination+epistasis&rows=8)；原始 `f4b_epistasis.json`。
- `recombination robustness genetic algorithms`；来源 crossref；排序 relevance；状态 success；[请求](https://api.crossref.org/works?query.bibliographic=recombination+robustness+genetic+algorithms&rows=6)；原始 `f10_recomb_robust.json`。
- `"estimation of distribution" "univariate"`；来源 crossref；排序 relevance；状态 success；[请求](https://api.crossref.org/works?query.bibliographic=%22estimation+of+distribution%22+%22univariate%22&rows=6)；原始 `f12_eda.json`。

相关候选：Recombination Distributions for Genetic Algorithms；On the relationship between high-order linkage disequilibrium and epistasis。

判断：OpenAlex 429；Crossref检出经典遗传重组与epistasis书目。前者DOI fetch仅得Redirecting，无摘要；未据标题排除机制重合。组合集合/高阶互作并非新理论，本方案只主张其在八头CoT约束下的训练与实证增量；经典进化理论仍是未排除风险。

### F5 — 相邻学科二：涌现离散通信的组合性与泛化

- `emergent communication recombination compositionality`；来源 openalex；排序 relevance；状态 failed；[请求](https://api.openalex.org/works?search=emergent+communication+recombination+compositionality)；原始 `f5_emergent.json`。 错误：HTTPError: HTTP Error 429: Too Many Requests。
- `emergent communication compositionality`；来源 openalex；排序 relevance；状态 failed；[请求](https://api.openalex.org/works?search=emergent+communication+compositionality)；原始 `f5b_emergent.json`。 错误：HTTPError: HTTP Error 429: Too Many Requests。
- `compositionality generalization emergent languages`；来源 crossref；排序 relevance；状态 success；[请求](https://api.crossref.org/works?query.bibliographic=compositionality+generalization+emergent+languages&rows=6)；原始 `f5c_emergent.json`。

相关候选：Compositionality and Generalization In Emergent Languages；Emergent Language Generalization and Acquisition Speed are not tied to Compositionality。

判断：两次OpenAlex均429，Crossref成功定位ACL/BlackboxNLP原文并fetch摘要。已有结果不支持组合性自动带来泛化；因此把可用带宽、任务因果利用和真实延迟作为判据，而非组合性分数。

### F6 — 相邻NAR任务：用RL使目标适应并行预测

- `non autoregressive reinforcement learning factorized`；来源 openalex；排序 relevance；状态 failed；[请求](https://api.openalex.org/works?search=non+autoregressive+reinforcement+learning+factorized)；原始 `f6_nat_rl.json`。 错误：HTTPError: HTTP Error 429: Too Many Requests。
- `non autoregressive reinforcement learning`；来源 crossref；排序 relevance；状态 success；[请求](https://api.crossref.org/works?query.bibliographic=non+autoregressive+reinforcement+learning&rows=8)；原始 `f6b_nat_rl.json`。

相关候选：MRRL: Modifying the Reference via Reinforcement Learning for Non-Autoregressive Joint Multiple Intent Detection and Slot Filling。

判断：OpenAlex 429；Crossref命中MRRL，实读ACL摘要。RL改reference已经做过；剩余增量仅限成功条件重组及递归八槽CoT的验证。

### F7 — 相邻学科三：因子化策略的成功动作组合

- `factorized policy successful action recombination`；来源 crossref；排序 relevance；状态 success；[请求](https://api.crossref.org/works?query.bibliographic=factorized+policy+successful+action+recombination&rows=8)；原始 `f7_factorized.json`。

相关候选：Factorized Asymptotic Bayesian Policy Search for POMDPs。

判断：Crossref返回宽泛因子化策略书目，未读取该POMDP论文正文，不能据标题排除；结合第二轮已读MA-USFA摘要，承认跨分量协调失败已有结论。

### F8 — 具体对象：scratchpad中的反事实交叉

- `language model scratchpad counterfactual crossover`；来源 crossref；排序 relevance；状态 success；[请求](https://api.crossref.org/works?query.bibliographic=language+model+scratchpad+counterfactual+crossover&rows=8)；原始 `f8_scratchpad.json`。

相关候选：没有取得足以确认直接重合的候选。

判断：Crossref可用但命中多为非目标书目。未获得核心同构候选，不将此结果当作新颖性证明。

### F9 — 最接近接口前作的最新后续

- `citing Pair-In, Pair-Out: Latent Multi-Token Prediction for Efficient LLMs`；来源 openalex；排序 publication_date descending；状态 success；[请求](http://openalex.relay/works?filter=cites%3AW7162513292&sort=publication_date%3Adesc&per-page=8)；原始 `f9_citing_pipo.json`。
- `"Pair-In, Pair-Out"`；来源 openalex；排序 relevance；状态 failed；[请求](https://api.openalex.org/works?search=%22Pair-In%2C+Pair-Out%22)；原始 `f11_pipo_oa.json`。 错误：HTTPError: HTTP Error 429: Too Many Requests。

相关候选：Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale；IronLLM: Forging Compact Edge-Native Language Models for Real-Time Embodied Intelligence。

判断：OpenAlex citing按日期成功；额外标题检索429。实读前者§1与§5（推理使用NTP）、后者摘要。表示改造+MTP、轻量验证都不是剩余贡献；没有看到成功条件逐槽交叉目标。

### F10 — 最近12个月MTP与RL方向复查

- `"multi-token" "reinforcement"`；来源 arXiv website；排序 announcement date descending; order=-announced_date_first；状态 success；[请求](https://arxiv.org/search/?query=%22multi-token%22+%22reinforcement%22&searchtype=all&abstracts=show&order=-announced_date_first&size=50)；原始 `f13_mtp_rl_recent.json`。
- `"multi-token" "reinforcement"（续读）`；来源 arXiv website；排序 announcement date descending; order=-announced_date_first；状态 success；[请求](https://arxiv.org/search/?query=%22multi-token%22+%22reinforcement%22&searchtype=all&abstracts=show&order=-announced_date_first&size=50)；原始 `f13_mtp_rl_recent2.json`。

相关候选：Joint Training of Multi-Token Prediction in Reinforcement Learning via Optimal Coefficient Calibration；Reinforced Fast Weights via Next-Sequence Prediction；OmniOPD: Logit-Free On-Policy Distillation via Speculative Verification。

判断：arXiv网页按公告时间倒序成功，分段读0–36000字符，覆盖2026-11至2026-01；未声称读完全部26条。OCC已处理联合优化，ReFINE做序列奖励，OmniOPD做chunk语义监督；均限制“chunk奖励/联合训练”为独有贡献的表述。

## 4. 前两轮实际查询清单

### 开题调研

- `joint token prediction multi token reasoning` | openalex | relevance | success | [URL](http://openalex.relay/works?search=joint+token+prediction+multi+token+reasoning&per-page=12) | `s1_joint.json`
- `"joint token prediction"` | openalex | relevance | success | [URL](http://openalex.relay/works?search=%22joint+token+prediction%22&per-page=8) | `s1_jtp.json`
- `"multi-token" reasoning` | arxiv | date | success | [URL](https://export.arxiv.org/api/query?search_query=all%3A%22multi-token%22+AND+all%3Areasoning&start=0&max_results=12&sortBy=submittedDate&sortOrder=descending) | `s1_multitoken.json`
- `"parallel" "chain of thought"` | arxiv | date | failed | [URL](https://export.arxiv.org/api/query?search_query=%22parallel%22+%22chain+of+thought%22&sortBy=submittedDate&sortOrder=descending) | `s1_parallel.json` | HTTPError: HTTP Error 429: Unknown Error
- `parallel chain thought reasoning` | openalex | date | success | [URL](http://openalex.relay/works?search=parallel+chain+thought+reasoning&per-page=12&sort=publication_date%3Adesc) | `s1_parallel_oa.json`
- `"parallel reasoning"` | arxiv | date | failed | [URL](https://export.arxiv.org/api/query?search_query=%22parallel+reasoning%22&sortBy=submittedDate&sortOrder=descending) | `s1_parallel_retry.json` | HTTPError: HTTP Error 429: Unknown Error
- `"chain of thought" parallel` | arxiv | date | failed | [URL](https://export.arxiv.org/api/query?search_query=%22chain+of+thought%22+parallel&sortBy=submittedDate&sortOrder=descending) | `s1_parallel_third.json` | HTTPError: HTTP Error 429: Unknown Error
- `"multi-token" "reinforcement"` | arxiv | date | failed | [URL](https://export.arxiv.org/api/query?search_query=%22multi-token%22+%22reinforcement%22&sortBy=submittedDate&sortOrder=descending) | `s1_rl.json` | HTTPError: HTTP Error 429: Unknown Error
- `efficient reasoning survey 2026` | openalex | relevance | success | [URL](http://openalex.relay/works?search=efficient+reasoning+survey+2026&per-page=12) | `s1_survey.json`
### LitGraph之后

- `non-autoregressive reasoning` | arXiv website | announcement date descending; order=-announced_date_first | success | [URL](https://arxiv.org/search/?query=non-autoregressive+reasoning&searchtype=all&abstracts=show&order=-announced_date_first&size=50) | `s2_arxiv_web.json`
- `"chain of thought" "bundling"` | openalex | relevance | success | [URL](http://openalex.relay/works?search=%22chain+of+thought%22+%22bundling%22&per-page=8) | `s2_bundling.json`
- `"Counterfactual Generative Networks"` | arxiv | date | failed | [URL](https://export.arxiv.org/api/query?search_query=%22Counterfactual+Generative+Networks%22&sortBy=submittedDate&sortOrder=descending) | `s2_cgn_date.json` | HTTPError: HTTP Error 429: Unknown Error
- `citing Counterfactual Generative Networks` | openalex | publication_date descending | success | [URL](http://openalex.relay/works?filter=cites%3AW3121939794&sort=publication_date%3Adesc&per-page=8) | `s2_citing_cgn.json`
- `citing On the Information Loss of Multi-Token Prediction: Origin and Solution` | openalex | publication_date descending | success | [URL](http://openalex.relay/works?filter=cites%3AW7239897616&sort=publication_date%3Adesc&per-page=10) | `s2_citing_dual.json`
- `citing Iteration Head: A Mechanistic Study of Chain-of-Thought` | openalex | publication_date descending | success | [URL](http://openalex.relay/works?filter=cites%3AW4399417123&sort=publication_date%3Adesc&per-page=8) | `s2_citing_iteration.json`
- `citing MRO: Enhancing Reasoning in Diffusion Language Models via Multi-Reward Optimization` | openalex | publication_date descending | success | [URL](http://openalex.relay/works?filter=cites%3AW4417326923&sort=publication_date%3Adesc&per-page=10) | `s2_citing_mro.json`
- `citing Learning to Keep a Promise: Scaling Language Model Decoding Parallelism with Learned Asynchronous Decoding` | openalex | publication_date descending | success | [URL](http://openalex.relay/works?filter=cites%3AW4407713252&sort=publication_date%3Adesc&per-page=10) | `s2_citing_pasta.json`
- `"counterfactual data augmentation"` | openalex | relevance | failed | [URL](https://api.openalex.org/works?search=%22counterfactual+data+augmentation%22) | `s2_coda.json` | HTTPError: HTTP Error 429: Too Many Requests
- `counterfactual data augmentation reinforcement learning Pitis` | crossref | relevance | success | [URL](https://api.crossref.org/works?query.bibliographic=counterfactual+data+augmentation+reinforcement+learning+Pitis&rows=6) | `s2_coda_crossref.json`
- `"non-autoregressive" "common information"` | openalex | relevance | success | [URL](http://openalex.relay/works?search=%22non-autoregressive%22+%22common+information%22&per-page=8) | `s2_common.json`
- `"multi-token" "copula"` | openalex | relevance | success | [URL](http://openalex.relay/works?search=%22multi-token%22+%22copula%22&per-page=8) | `s2_copula.json`
- `"counterfactual" "parallel decoding"` | crossref | relevance | success | [URL](https://api.crossref.org/works?query.bibliographic=%22counterfactual%22+%22parallel+decoding%22&rows=8) | `s2_counter_parallel.json`
- `"token" "crossover" "reasoning"` | openalex | relevance | failed | [URL](https://api.openalex.org/works?search=%22token%22+%22crossover%22+%22reasoning%22) | `s2_cross_exact.json` | HTTPError: HTTP Error 429: Too Many Requests
- `"reasoning" "crossover"` | arxiv | date | failed | [URL](https://export.arxiv.org/api/query?search_query=%22reasoning%22+%22crossover%22&sortBy=submittedDate&sortOrder=descending) | `s2_crossover.json` | HTTPError: HTTP Error 429: Unknown Error
- `"parallel reasoning" "dependency"` | openalex | relevance | success | [URL](http://openalex.relay/works?search=%22parallel+reasoning%22+%22dependency%22&per-page=10) | `s2_dependency.json`
- `factorized policy coordination crossover` | openalex | relevance | success | [URL](http://openalex.relay/works?search=factorized+policy+coordination+crossover&per-page=10) | `s2_factorized.json`
- `"multi-token" "latent variable"` | openalex | relevance | success | [URL](http://openalex.relay/works?search=%22multi-token%22+%22latent+variable%22&per-page=8) | `s2_latent.json`
- `"reasoning" "mixture of products"` | openalex | relevance | success | [URL](http://openalex.relay/works?search=%22reasoning%22+%22mixture+of+products%22&per-page=8) | `s2_mixture.json`
- `"multi-token prediction"` | arxiv | date | failed | [URL](https://export.arxiv.org/api/query?search_query=%22multi-token+prediction%22&sortBy=submittedDate&sortOrder=descending) | `s2_mtp_date.json` | TimeoutError: The read operation timed out
- `"multi-token" "reasoning" "reinforcement"` | openalex | relevance | success | [URL](http://openalex.relay/works?search=%22multi-token%22+%22reasoning%22+%22reinforcement%22&per-page=10) | `s2_mtp_rl.json`
- `"non-autoregressive" "reinforcement"` | arxiv | date | failed | [URL](https://export.arxiv.org/api/query?search_query=%22non-autoregressive%22+%22reinforcement%22&sortBy=submittedDate&sortOrder=descending) | `s2_nat_date.json` | HTTPError: HTTP Error 429: Unknown Error
- `"parallel decoding"` | arxiv | date | failed | [URL](https://export.arxiv.org/api/query?search_query=%22parallel+decoding%22&sortBy=submittedDate&sortOrder=descending) | `s2_parallel_date.json` | HTTPError: HTTP Error 429: Unknown Error
- `reasoning token recombination reinforcement` | openalex | relevance | success | [URL](http://openalex.relay/works?search=reasoning+token+recombination+reinforcement&per-page=10) | `s2_recombine.json`

## 5. 关键原始来源阅读范围

### 库外检索来源：Pair-In, Pair-Out: Latent Multi-Token Prediction for Efficient LLMs

[原始来源](https://arxiv.org/abs/2605.27255)；深度：原文部分章节；实际依据：摘要、§1、§2.2、§3.1–3.2；§3.3开头。

- `read_pipo_full1.json`：字符 [0, 18000)；source SHA256 `4000865e27074aced33630163b3906c5ab4be2978dab8ad3b50b35ad77c6035a`。

重合：已把两输入token压成一位置，同时输出两个token；用OPD训练轻量置信头替代重型验证器。这与本方案接口高度重合。

差异：PIPO第二个token条件于第一个token，训练仍对齐教师续写与接受概率。本方案不认领八入八出接口首创；新增的是成功条件逐槽重组目标，联合改造可被八个独立头写入的离散工作带。

### 《187145》MRO: Enhancing Reasoning in Diffusion Language Models via Multi-Reward Optimization

[原始来源](https://arxiv.org/abs/2510.21473)；深度：原文部分章节；实际依据：摘要、§1、§4.1–4.3，§5.1开头。

- `read_mro_full1.json`：字符 [0, 18000)；source SHA256 `5711ac13eb8e3113110670be5c9c09a144eaa31ad88cf669ddaa17c2ce9b7765`。
- `read_mro_full2.json`：字符 [18000, 31000)；source SHA256 `5711ac13eb8e3113110670be5c9c09a144eaa31ad88cf669ddaa17c2ce9b7765`。

重合：已分析并行独立token的协调问题，并用token verification、AR perplexity、最终质量奖励及SGRO优化；不能声称首次用RL解决相关性。

差异：MRO奖励同一序列中的条件可预测性和流畅性。本方案保留条件独立头，改变成功表示的可重组性；不奖励模仿AR联合分布，也不把统计相关性增大视为目标。

### 《204757》On the Information Loss of Multi-Token Prediction: Origin and Solution

[原始来源](https://arxiv.org/abs/2611.31966)；深度：原文部分章节；实际依据：摘要、§4.2 Theorem 1/Remark 2、§5.1–5.2、§6.1。

- `read_dual_abs.json`：字符 [0, 4899)；source SHA256 `b4ac87622771f212c0f2813beb6eaadff9583d34bd6fd0a7cab16f0b565d83d6`。
- `read_dual_full2.json`：字符 [17500, 28500)；source SHA256 `505b256510070ebb627028c7806459b222c201c2b25a3532f76a090f33111495`。

重合：研究MTP跨块误差，并用full/masked历史的双视图目标训练共享头；推理仍draft-and-verify。

差异：本方案干预的是同前缀输出块的坐标组合，并重新执行后续推理。不是历史掩码正则。原文CIL gap固定数据和分块时不依赖参数，本方案不把它误用为可优化的带宽指标。

### 库外检索来源：Line-Coupled Language Model

[原始来源](https://arxiv.org/abs/2609.07129)；深度：原文部分章节；实际依据：摘要、§1、§2.1–2.2；§3开头。

- `read_lclm_full1.json`：字符 [0, 18000)；source SHA256 `97ba4fead3cf2ec7cfced9baa0add8351c42b111ce9213c03697fafc8c50cc9b`。

重合：已通过跨行重排获得依赖较弱的并行目标，并用reveal/mask损失差测量依赖。

差异：本方案不声称首次选择低依赖目标；每个主干位置只有一个状态和八个浅头，重点是成功条件重组的训练压力，而非多行多位置排程。

### 库外检索来源：LatLM: Line-Parallel Language Models with Deferred Commitment

[原始来源](https://arxiv.org/abs/2610.23951)；深度：原文部分章节；实际依据：摘要、§2.1–2.3。

- `read_latlm_full1.json`：字符 [0, 18000)；source SHA256 `84f0e8d5ee422b4f46f891d5a60605fc2b74726a4d6c504e1bd4d15dcb0104d2`。

重合：已按frontier置信度延迟未准备好token，保留可并行部分；实证覆盖混合依赖链。

差异：LatLM适配提交时间以等待依赖。本方案先固定八槽接口，尝试训练表达去适应独立同时写入；若只能靠退回单槽或等待恢复性能，就未超过这一前作所揭示的边界。

### 《91092》Learning to Keep a Promise: Scaling Language Model Decoding Parallelism with Learned Asynchronous Decoding

[原始来源](https://arxiv.org/abs/2502.11517)；深度：原文部分章节；实际依据：摘要、§1–2、§3的promise/sync和缓存布局说明。

- `read_pasta_full1.json`：字符 [0, 16000)；source SHA256 `b7e0444ba4fc15fccdc1eb6df00d85c90f4eba4e6996f99e341c4bc20b0c3c4f`。

重合：PASTA已学习语义独立片段与质量—延迟优化，并协调异步线程。

差异：本方案不新增线程、promise/sync或并行任务图。被干预的单位是同一主干位置的八个离散槽，而非各自自回归的文本片段。

### 库外检索来源：Counterfactual Data Augmentation using Locally Factored Dynamics

[原始来源](https://proceedings.neurips.cc/paper/2020/hash/294e09f267683c7ddc6cc5134a7e68a8-Abstract.html)；深度：原文部分章节；实际依据：摘要、PDF §1、§2.1–2.2前部，Figure 1；未读完整算法及全部实验。

- `read_coda_trial.json`：字符 [0, 1999)；source SHA256 `5247782c0664bf40062836dc7d1cbb763f9fb6dacce96ff974c0298bb1f86038`。
- `read_coda_full1.json`：字符 [0, 17000)；source SHA256 `7b7c0aa81fd0485c6915e199c5a241c10f2f93fce921cfd14be0069264ad1844`。

重合：CoDA已交换局部独立转移分量来合成反事实经验；交换与重组不是新发明。

差异：CoDA先确认局部因果分解，再推导合成经验有效。本方案起初没有token独立性的保证，混合块必须重跑并验真，目标是学出支持低成本八头生成的表示，而非假定交换有效。

### 《242383》Counterfactual Generative Networks

[原始来源](https://arxiv.org/abs/2101.06046)；深度：原文部分章节；实际依据：PDF摘要、§1–2.2、§2.3开头。

- `read_cgn_full1.json`：字符 [0, 16000)；source SHA256 `57c3c0980f0799302eaf781b8b3a2550a175a99e6cf1acf31f2f602e66dcfcd5`。

重合：已有形状/纹理/背景机制分解、反事实重组与下游鲁棒性训练，启发学习可独立操纵的组成部分。

差异：图像机制的先验划分不能直接搬到token槽。本方案靠同前缀验证、混合后的执行结果与有用性对照检验可组合性，不声称识别出了真实因果变量。

### 《180006》Iteration Head: A Mechanistic Study of Chain-of-Thought

[原始来源](https://arxiv.org/abs/2406.02128)；深度：原文部分章节；实际依据：摘要、§1–2；迭代任务与token工作带说明。

- `read_iteration_full1.json`：字符 [0, 14000)；source SHA256 `465289fa4307a99d62169cc087b7b0c97a8755192725bde04ffc963efc2c9acc`。

重合：证明性构造和受控实验已展示中间离散状态支持反复应用局部计算。

差异：它不研究一个位置的八个独立输出头。本方案以此保证研究对象仍是可被读取的中间计算，不把输出词数视为推理步数。

### 库外检索来源：Efficient Joint Prediction of Multiple Future Tokens

[原始来源](https://arxiv.org/abs/2503.21801)；深度：原文部分章节；实际依据：摘要、§2.1–2.3，特别是单瓶颈与Fetch的teacher-forcing结构。

- `read_jtp_full1.json`：字符 [0, 18000)；source SHA256 `0632ba108520f885ef8b31cf4c871088f5e75abf8a14b2824e2f4fff269a4130`。

重合：JTP已用轻量因果Fetch在单隐藏状态之上建模未来token联合分布。

差异：JTP不是八个独立头。本方案实验必须保留JTP式浅层串行联合头作为竞争基线，以检验训练表达的独立化是否比廉价建模依赖更值得。

### 库外检索来源：Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale

[原始来源](https://arxiv.org/abs/2610.31439)；深度：原文部分章节；实际依据：摘要、§1–1.2、§5 Methodology（明确inference使用NTP）与§6部分。

- `read_graph_tokens_full1.json`：字符 [0, 18000)；source SHA256 `a8a3cb133232ca38173bf28586e047691db1b28ed649e4a29dd22adfcedb8e66`。
- `read_graph_tokens_method.json`：字符 [30986, 37986)；source SHA256 `a8a3cb133232ca38173bf28586e047691db1b28ed649e4a29dd22adfcedb8e66`。

重合：终查发现：MTP与替代tokenization已被结合来改善图搜索学习；不能把改表示+MTP当作新贡献。

差异：原文主要改输入tokenization及监督，§5明确推理用NTP。本方案直接研究推理期八头同时输出和块读回，并用成功条件交叉训练，而不是图tokenization改良。

### 库外检索来源：Tropical Reinforcement Learning

[原始来源](https://arxiv.org/abs/2610.02478)；深度：摘要；实际依据：arXiv摘要与提交日期。

- `read_tropic_abs.json`：字符 [0, 4853)；source SHA256 `e9de00aed194e93b74613ae11b55c171c22f4e5ed528b8f180d9dc52951c60ef`。

重合：TROPIC已将不同rollout在共同状态的最佳前缀和后缀拼接用于训练。

差异：这是沿时间轴拼接具有相同接合状态的路径；本方案在同一时间步横向混合不同父块的槽位，混合通常不合法，故需额外验证和不同目标。

### 库外检索来源：Compositionality and Generalization In Emergent Languages

[原始来源](https://aclanthology.org/2020.acl-main.407/)；深度：摘要；实际依据：ACL摘要及出版元数据。

- `read_emergent_abs.json`：字符 [0, 8500)；source SHA256 `91c74fbf44ae004d45083c3c0a7bedeae4475ce04e2ae2331d3f48d486b17e94`。

重合：已有任务驱动离散通信及组合性度量；原文发现组合性不必与泛化相关。

差异：本方案不以组合性自动推出泛化；目标是受因子化生成硬件约束的有效带宽，并要求延迟、状态利用和降熵对照。

### 库外检索来源：MRRL: Modifying the Reference via Reinforcement Learning for Non-Autoregressive Joint Multiple Intent Detection and Slot Filling

[原始来源](https://aclanthology.org/2023.findings-emnlp.704/)；深度：摘要；实际依据：ACL摘要及出版元数据。

- `read_mrrl_abs.json`：字符 [0, 10000)；source SHA256 `fdba56c88d6f5f0bf838719c2cb4074e0eb19c3e4a0660c36b48b5655bb4ef25`。

重合：已用RL修改训练reference以处理非自回归多模态/对齐困难，覆盖“让目标适应NAR”的一般方向。

差异：MRRL有reference modifier、suitability与compromise rewards；已读摘要未给出成功条件交叉闭包或递归CoT块接口。需要避免把泛化的目标重写当作本方案独有。

### 库外检索来源：GRAFT: Execution-Guided Genetic Recombination for Agent Design

[原始来源](https://arxiv.org/abs/2611.23509)；深度：摘要；实际依据：arXiv摘要及2026-11-17提交记录。

- `read_graft_abs.json`：字符 [0, 4753)；source SHA256 `c18bcabc0940d58c374b40a9cb5e292160044de6c9385d34799f9babbfef3c3d`。

重合：终查发现近期工作已用父候选成功/失败执行证据指导遗传交叉，执行反馈指导重组并非首次。

差异：GRAFT交叉的是完整agent程序设计并做进化搜索。本方案交叉当前策略单个CoT块的离散动作，直接训练共享模型，部署不运行进化搜索。

## 6. 限制、失败与最终取舍

三个检索时点都实际执行。arXiv API 的多组日期检索429/超时；OpenAlex后期关键词检索大面积429。成功的日期排序arXiv网页、OpenAlex引文检索、Crossref与原始站点阅读补足部分覆盖，不能把失败改写为无命中。部分Crossref条目只有书目；Recombination Distributions for Genetic Algorithms的DOI读取只返回Redirecting，不能视作已读摘要。所有原始失败见各JSON和web_requests.jsonl。

OpenAlex开题date查询出现2027日期元数据，未用作截至2026-11-28的已发表证据。PIPO/LCLM/LatLM在by-arxiv查询返回404（原始stdout文件为空，错误见api_requests.jsonl）；同一API查询MRO成功返回187145，故仅说明本次API未检出三者，不推断整个库绝对不存在。没有读取本轮之外的产物。

最终观点：不是“检索无结果所以新”。接口、RL、重排、反事实交换均已有前作；独立增量须落实为成功条件逐槽重组对八头CoT有效带宽的可复现影响。若仅降熵/重复/增加训练样本有效，则本方案不够支撑所声称的论文。遗传算法和涌现通信中的更强等价仍未完全排除。

## 7. 同会话补正：引用 URL 与阅读凭据逐字匹配

用户校验指出8项 previous_work 的主引用URL为 arXiv `/abs/` 页面，原有实际阅读凭据主要对应同一论文的 `/html/` 或 `/pdf/` URL。此前检查验证了正文阅读范围，但未强制主引用URL逐字匹配。本次继续同一研究，保留原有正文证据与全部研究内容，使用 web_search.py fetch 实际取得并阅读这8个引用URL的摘要与元数据；不是手工补写或伪造 reading_receipts.jsonl。

- `python3 tools/web_search.py fetch https://arxiv.org/abs/2605.27255 --chars 12000`；[来源](https://arxiv.org/abs/2605.27255)；状态：成功；实际范围：[0, 4945)，页面共4945字符；深度：完整摘要页面，非论文全文；原始返回：`read_cited_abs_2605.27255.json`；源文本SHA256：`d57d1e3593ac4d65352da644e9063f747296b4b44447d5dd8c48a55797a559ba`；凭据时间：`2026-11-28T07:22:49.960474+00:00`。
- `python3 tools/web_search.py fetch https://arxiv.org/abs/2510.21473 --chars 12000`；[来源](https://arxiv.org/abs/2510.21473)；状态：成功；实际范围：[0, 4812)，页面共4812字符；深度：完整摘要页面，非论文全文；原始返回：`read_cited_abs_2510.21473.json`；源文本SHA256：`e951004b3cbbeec3801b6503f23b4b0986545eb184c5689a51810ab5582bed41`；凭据时间：`2026-11-28T07:22:52.024261+00:00`。
- `python3 tools/web_search.py fetch https://arxiv.org/abs/2609.07129 --chars 12000`；[来源](https://arxiv.org/abs/2609.07129)；状态：成功；实际范围：[0, 4591)，页面共4591字符；深度：完整摘要页面，非论文全文；原始返回：`read_cited_abs_2609.07129.json`；源文本SHA256：`43e26d3a5818cd7846da773988ebedd795ff17503660b3c079666ab9d4d8b6c3`；凭据时间：`2026-11-28T07:22:44.014588+00:00`。
- `python3 tools/web_search.py fetch https://arxiv.org/abs/2610.23951 --chars 12000`；[来源](https://arxiv.org/abs/2610.23951)；状态：成功；实际范围：[0, 4766)，页面共4766字符；深度：完整摘要页面，非论文全文；原始返回：`read_cited_abs_2610.23951.json`；源文本SHA256：`c998a9f3581d1f2b7b203ef4196e7175183b0a3aabd749fb2814a00c8316d7f2`；凭据时间：`2026-11-28T07:22:48.033387+00:00`。
- `python3 tools/web_search.py fetch https://arxiv.org/abs/2502.11517 --chars 12000`；[来源](https://arxiv.org/abs/2502.11517)；状态：成功；实际范围：[0, 5233)，页面共5233字符；深度：完整摘要页面，非论文全文；原始返回：`read_cited_abs_2502.11517.json`；源文本SHA256：`b567fcc4336b1582f39b96fa464b0b6b5df841fd15677e88eb14a4f7c3f7e7cc`；凭据时间：`2026-11-28T07:22:45.954912+00:00`。
- `python3 tools/web_search.py fetch https://arxiv.org/abs/2101.06046 --chars 12000`；[来源](https://arxiv.org/abs/2101.06046)；状态：成功；实际范围：[0, 4606)，页面共4606字符；深度：完整摘要页面，非论文全文；原始返回：`read_cited_abs_2101.06046.json`；源文本SHA256：`6441665bcfed6b4b57c0a74da5b1da3d816e7cf7085f161dcb1ede64cfe66d1a`；凭据时间：`2026-11-28T07:22:54.029842+00:00`。
- `python3 tools/web_search.py fetch https://arxiv.org/abs/2406.02128 --chars 12000`；[来源](https://arxiv.org/abs/2406.02128)；状态：成功；实际范围：[0, 4237)，页面共4237字符；深度：完整摘要页面，非论文全文；原始返回：`read_cited_abs_2406.02128.json`；源文本SHA256：`8130d276d0fa2093a4b9659822f3b2c26d95f7aa5d598b204c99a7964f843220`；凭据时间：`2026-11-28T07:22:55.966634+00:00`。
- `python3 tools/web_search.py fetch https://arxiv.org/abs/2610.31439 --chars 12000`；[来源](https://arxiv.org/abs/2610.31439)；状态：成功；实际范围：[0, 4336)，页面共4336字符；深度：完整摘要页面，非论文全文；原始返回：`read_cited_abs_2610.31439.json`；源文本SHA256：`0081846031986eaccf93ce0d08b4fc358fdf3f5799d5a79d2aca38bab716f889`；凭据时间：`2026-11-28T07:22:57.971428+00:00`。

补读摘要未改变原有重合与差异判断。IDEAS.json保留原字段内容，仅扩充source_location与准确的read_depth；全部15项前作现在均有与主引用URL逐字匹配的实际读取凭据。此轮是来源核验补正，不另算新一轮研究或终查。
