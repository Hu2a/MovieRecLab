> 历史归档：保留当时的学习、设计或验收状态；当前实现与结果请以项目根 README 和最终实验报告为准。归档整理日期：2026-11-11。

# Day07 练习指南

2026-10-28更新：练习1–4已完成源码验收，21项Day07学习测试及完整230项检查通过；small/1M真实重训、C四λ评估和Chrome验收已完成。下文保留初始练习契约，当前结果及固定编号见私人Plan&Document/历史归档/学习记录/Day07的2026-10-28记录。

依据原设计方案4.3节、第7天“MMR与四阶段追踪”和E6实验。Day01–Day06已有实现保留；本日新增框架，核心算法由你填写。先读私人 `Plan&Document/历史归档/学习记录/Day07/2026-10-27-Day07任务清单.md`，再按四份手把手教程实现。每份教程包含架构位置、上游依赖、核心职责、下游影响、手算、完整注释答案和面试关联。

## 先看调用链 再从底层实现

```text
HTTP / CLI → RecommendationService(strategy=mmr)
  → 原RankingPipeline：三路召回与RRF最多400 → LR最多200 → 树最多80
  → apply_mmr → rerank → _greedy_mmr → 百分位相关性 + 类型余弦
  → 请求TopK与逐步解释

evaluate-mmr → A冻结模型 + B训练排序模型 → C查询
  → 每用户完整排序一次 → 同一Top80扫描λ=1/.8/.5/.2
  → Recall/NDCG + ILD + 类型/物品覆盖 + 延迟 → 外部成功run
  → 管理员Experiments页面只读该run
```

| 顺序 | 文件 相对backend/src/moviereclab | 函数 | 测试关键字 |
|---|---|---|---|
| 1 | recsys/rerank/mmr.py | genre_cosine | cosine |
| 2 | 同上 | percentile_relevance | percentile |
| 3 | 同上 | _greedy_mmr | greedy |
| 4 | recsys/evaluation/diversity.py | ild_at_k、genre_coverage_at_k | ild or coverage or diversity |

仅填写五个函数的核心区域，保留rerank入口的参数与重复ID校验、RerankStep、元数据转换和工程计时。第一阶段只需项目backend/.venv，无需启动API、前端或数据库。

```powershell
# backend
uv run --locked pytest -m "learning and day07" -k cosine --tb=short
uv run --locked pytest -m "learning and day07" -k percentile --tb=short
uv run --locked pytest -m "learning and day07" -k greedy --tb=short
uv run --locked pytest -m "learning and day07" -k "ild or coverage or diversity" --tb=short
uv run --locked pytest -m "learning and day07" --tb=short
uv run --locked python ../scripts/demo-mmr.py
uv run --locked ruff check . ../scripts/demo-mmr.py
uv run --locked pytest -m "not day07" --tb=short
```

根目录入口 `./scripts/check-learning.ps1 -Day Day07`。初始21项学习检查为7项核心未完成、14项校验通过；demo退出2。默认pytest只检查工程，不能据此声称MMR已完成。

## 公式和确定性约定

MMR每次选剩余候选中 `λ*rel(i) - (1-λ)*max_sim(i, 已选集合)` 最大者。空已选集合的惩罚为0；每次选择后增量更新最大相似度。精确同分依次比较rel降序、MovieLens原始ID升序。目标值允许负数，选完后不能再按该值排序。

rel采用已排好候选池的百分位秩：N≥2时零基位置i对应 `(N-1-i)/(N-1)`；N=1时为1；N=0返回空。上游同分早已按原始ID排序。不是对每个概率做min-max，也不是直接用树概率。因此λ=1恢复上游前K项；降低λ不保证每个用户的ILD或NDCG单调变化。

相似度为固定18维类型multi-hot余弦，沿用Day05词表和Children别名。全零表示类型缺失，与任何向量余弦记0，必须报告缺失数。未知候选ID报错，不以未知ID冒充空类型。输入候选必须唯一；重复ID直接拒绝，避免悄悄去重改百分位分母。短列表返回实际数量，不重复补齐。保持Candidate对象及全部来源、路内名次、ItemCF证据和fallback。

关闭粗排：同一融合池进入相同树模型，再以最多80项重排。关闭精排：同一LR结果截到最多80项后重排。两者都关返回422，改用fusion。原ranking策略保持无MMR路径，用来比较关闭重排；λ=1是最直接的同池对照。

贪心核心O(K*C*G)，缓存O(C)，不建全库两两矩阵；目录multi-hot及校验有额外O(I*G)成本，工程入口不应将其说成零开销。

## 多样性指标的分母

- ILD@K：实际前K部的无序对 `mean(1-cosine)`，实际少于2部记NA。全零类型参与对数分母，同时单列缺失数；缺失多可能虚增ILD。
- 类型覆盖：前K部出现的类型数 / 全局I_A出现的类型数，不能按每用户Top80重设分母。全目录无类型记NA，正常目录下空推荐为0。
- 物品Coverage@K：全部查询推荐ID并集 / |I_A|，工程汇总已给出，与类型覆盖区别。
- Recall/NDCG只对完整合法相关集非空的用户宏平均。多样性对全部查询中该指标可计算者宏平均，各自报告人数。未召回/粗排删掉的正例仍在相关性分母。

## 写完后 small 到 1M

新增后端文件会改变全包code_hash，旧Day06启动编号仍是历史记录。完成源码并固定后，按Day06指南依次重训三路、重建B特征、训练排序；保留旧产物，不改manifest绕过。原prepare可按明确编号复用。MMR不训练新权重，但当前统一版本契约仍要求已有模型与源码匹配。

在backend先完成上述重建，再执行：

```powershell
$config = '../configs/small.local.yaml' # small通过后改为../configs/base.yaml并换用1M编号
$prepareRun = '成功prepare编号'
$popRun = '当前源码热门编号'
$itemcfRun = '当前源码ItemCF编号'
$mfRun = '当前源码MF编号'
$rankRun = '当前源码完整ranking-model编号'
uv run --locked python -m moviereclab.cli evaluate-mmr --config $config --prepare-run $prepareRun --model-run $popRun --itemcf-model-run $itemcfRun --mf-model-run $mfRun --ranking-model-run $rankRun
uv run --locked python -m moviereclab.cli recommend --strategy mmr --mmr-lambda 0.8 --config $config --prepare-run $prepareRun --model-run $popRun --itemcf-model-run $itemcfRun --mf-model-run $mfRun --ranking-model-run $rankRun --user-id 1955 --k 20
```

E6固定完整排序及λ四组，不接受--disable-coarse/fine或--mmr-lambda改单组扫描；单请求参数属于recommend。只在C选择默认值并记录理由，不自动选“ILD最高”为最佳；本日没有D评估入口。读取prepare时仍会校验D文件完整性hash，但不读取D标签表用于计算或选择。

输出外部 `runs/mmr-evaluation-{编号}/`：comparison.json/csv、per-user.json、resources.json、manifest.json。逐用户保留同一pool_ids、selected_ids、ranking_scores、rerank_steps、各阶段正例保留/损失和两种延迟。manifest记录全部来源hash、原排序包manifest hash、配置与选择边界；失败为failed/learning_incomplete，不生成成功曲线。耗时为未预热单进程离线查询，不等于API承诺。

## 网页检查

根目录使用原start-local.ps1，显式传同一prepare、三路和RankingModelRun；另开前端终端。选择“四阶段与MMR多样性”，λ滑块改变真实API参数。推荐默认Top10；离线E6固定Top20，前10项应与相同条件的Top20前缀一致。

接口：`/api/recommendations?strategy=mmr&k=20&mmr_lambda=0.8`。越界、NaN、非法字符串返回422；无模型/不兼容返回503；核心未完成返回learning_incomplete。CLI与HTTP对比raw_id、来源、ranking_scores、rerank、λ和阶段，时间/request_id可不同。MMR值允许负数且不保证跨步骤降序，页面名次以贪心顺序为准。

管理员增加“MMR配置对比”，输入成功mmr-evaluation编号读取校验后的真实C汇总与NDCG–ILD散点。普通账户403，匿名401；不会自动给现有账户提升权限。该页可显示历史run，明确列出其数据、模型、源码和切分；不把旧实验冒充当前网页模型。没有结果就没有图。

## 阅读与复盘

MMR的相关性与冗余权衡参见[Carbonell 与 Goldstein 原论文](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf)。本项目的百分位秩、类型余弦、缺失口径和固定候选预算来自项目方案约定。

能从请求讲到五个函数，手算三部电影的选择，解释λ=1、百分位与概率区别、最大冗余更新、ILD分母、缺失偏差、上游漏召回与离线实验边界，才完成本日学习。真实数据曲线和浏览器效果须在你实现核心后验收。


## 完成后的真实网页检查入口

`frontend/scripts/verify-browser-day07.mjs`连接已加载当前模型的真实API，在专用普通QA账户上核对CLI/HTTP、λ=1、滑块、阶段开关、类型过滤、详情和手机布局；结束解除QA绑定并退出。根目录本机固定入口为被忽略的`./scripts/start-day07.local.ps1`，另一个终端加`-Service Frontend`。页面链接`http://127.0.0.1:5173/?strategy=mmr#recommendations`直接选择MMR；绑定1M用户1955可复现本次记录。

工程目录容器现在可复用验证后的只读类型映射；普通dict仍完整校验。C结果的完整上游打分/候选在lambda_1保存一份，其余λ通过upstream_ref按user_id引用，MMR本身步骤各自保留。B训练报告仅保存阶段计数与耗时。
