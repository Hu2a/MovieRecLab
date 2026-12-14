> 历史归档：保留当时的学习、设计或验收状态；当前实现与结果请以项目根 README 和最终实验报告为准。归档整理日期：2026-11-11。

# Day06 练习指南

2026-10-27更新：五组源码已由学习者完成，16项Day06学习检查及176项其余回归通过。下文保留初始练习与复现流程；真实训练、模型编号和网页新增功能的当前验收记录位于私人Plan&Document/历史归档/学习记录/Day06。

依据原Word第6天“粗排与精排贯通”及4.3节，接通三路融合 → LR粗排 → LightGBM精排。原Word和Day01–Day05核心算法保留。本次交付学习框架；核心只留中文契约、TODO与NotImplementedError，不附完整答案。

## 从哪里开始

先读私人目录 `Plan&Document/历史归档/学习记录/Day06/2026-10-26-Day06任务清单.md`，然后按五份“练习编号主题手把手”完成。算法练习只用backend/.venv，不用启动API、前端或数据库。

| 练习 | 填写位置 相对backend/src/moviereclab | 定向测试关键字 |
|---|---|---|
| 1 特征子集与交叉 | recsys/ranking/features.py 的 select_features | feature_subset |
| 2 LR标准化与加权训练 | recsys/ranking/coarse_lr.py 的 CoarseLR._fit | lr_fit |
| 3 LR冻结参数打分 | 同文件 CoarseLR._score | lr_frozen |
| 4 LightGBM训练与打分 | recsys/ranking/fine_lgbm.py 的 FineLGBM._fit / _score | tree |
| 5 稳定排序与截断 | recsys/ranking/pipeline.py 的 rank_candidates | truncation |

从backend执行：

```powershell
uv sync --locked --system-certs
uv run --locked pytest -m "learning and day06" -k feature_subset --tb=short
uv run --locked pytest -m "learning and day06" --tb=short
uv run --locked python ../scripts/demo-rankers.py
uv run --locked ruff check .
uv run --locked pytest
uv run --locked pytest -m "not day06" --tb=short
```

根目录也可运行 `./scripts/check-learning.ps1 -Day Day06`。初始Day06的16项学习检查应在TODO处失败，demo退出2；默认pytest只验收工程。最后一条含既有Day01–Day05学习检查，验证前置功能。不要改测试掩盖留白。

## 特征与训练契约

训练输入必须经feature_store.load_features校验：成功Day05包、40列float32、内容hash、数据/切分/映射/源码/锁版本、prepare编号、三路模型编号及manifest hash都一致。生成包时的召回预算、seed、负采样比例也须一致，不得改变样本池却沿用旧编号。

LR固定12列：A物品热度与正反馈率、类型匹配/缺失、已算好的CF/MF分数与缺失、RRF、来源数、热门缺失与fallback。只在B训练矩阵拟合StandardScaler，常数列scale=1；LR的fit必须传原sample_weight。正例和显式负例权重1，采样负例.25，不再额外平衡类别。模型使用lbfgs，未收敛应报错。score复用冻结mean/scale和参数，不在请求时fit。

精排固定43列：Day05原40列，加历史物品Embedding均值与候选向量点积、genre_cosine×mf_score、log1p(user_positive_count)×genre_cosine。历史向量仅取严格早于as_of的最近正状态电影；不使用用户向量或bias，没有种子时为0（已有user_cold/recent_history_length辅助识别）。同一个history_scores函数用于B训练与C/在线，不另写公式。树模型不标准化；CPU、固定seed、单线程，fit传相同sample_weight。参数来自configs/experiments/ranking.yaml，不把该文件作为--config传入。

LR目标是采样监督下的加权BCE及库默认正则；分数只称“采样偏好分”，不是校准CTR。树同样是二分类。标签、sample_weight和原始ID不能进特征。所有排序输入校验固定列序、dtype与有限值；缺失采用Day05的0+missing标记，不接受NaN。

## 早停与C选择

本日先使用方案建议的固定树数200，num_leaves=15、max_depth=5、learning_rate=.05、min_child_samples=30；训练B，C只做对照及选择。了解早停的含义：需要独立验证集和验证指标；训练loss下降不能证明泛化，不能把训练B同时传成eval_set冒充早停。当前CLI没有早停/调参自动搜索，也没有读取D的入口。

若以后要早停，先建立使用tB画像的独立C验证特征、传对应验证权重并记录best_iteration；不得直接使用tA画像的B行随机拆分后称为C验证，也不得在D早停。当前固定配置是可复现基线，不声称已选最优树数。

## 排序阶段与关闭

三路各200，过滤/去重/RRF后最多400，LR按偏好分降序截200，LightGBM截80，最后返回请求TopK。候选不足返回实际数量，不重复补齐。相同分按MovieLens原始ID升序；保留Candidate原分、来源名次、evidence与fallback。MMR属于Day07，当前不显示MMR阶段。

关闭粗排时，同一融合400候选直接进入同一个精排模型，精排仍保留80；关闭精排时从同一个LR结果直接取TopK。两者都关请使用fusion策略。阶段关闭不改模型、不重新采样或训练；缺少启用阶段的模型明确返回503，不偷换热门。

RankingPipeline复用Day05的FeatureBuilder.transform。当前工程先计算同一个base特征矩阵，再为进入精排的候选计算历史Embedding扩展；base矩阵包含既有全库分数计算成本。报告单列features耗时，不能把该成本藏入“LR很快”的结论。

## 完成练习后 small 到 1M

后端新增与依赖更新会使旧召回包code_hash/lock_hash失效；保留旧产物，不编辑manifest绕过校验。先完成全部Day06 TODO，再按Day05指南重训三路、重新build-ranking；若之后再次修改后端源码，需重新走该顺序。已有完整prepare可按明确编号复用。旧start-day05.local.ps1仍记录历史编号，不能作为当前模型已加载的证据。

先用small配置（feature_version必须day05-v1），成功后切换base.yaml并使用1M独立编号。所有变量只填成功命令输出的最后一级目录名，不填整个路径，不使用latest。以下在backend执行：

```powershell
$config = '../configs/small.local.yaml'
$prepareRun = '成功prepare编号'
uv run --locked python -m moviereclab.cli train --config $config --prepare-run $prepareRun
$popRun = '本次popularity编号'
uv run --locked python -m moviereclab.cli train --strategy itemcf --config $config --prepare-run $prepareRun
$itemcfRun = '本次itemcf编号'
uv run --locked python -m moviereclab.cli train --strategy mf --device cpu --config $config --prepare-run $prepareRun
$mfRun = '本次mf编号'
uv run --locked python -m moviereclab.cli build-ranking --config $config --prepare-run $prepareRun --model-run $popRun --itemcf-model-run $itemcfRun --mf-model-run $mfRun
$featureRun = '本次ranking-features编号'
uv run --locked python -m moviereclab.cli train-ranking --config $config --prepare-run $prepareRun --model-run $popRun --itemcf-model-run $itemcfRun --mf-model-run $mfRun --feature-run $featureRun --ranking-config ../configs/experiments/ranking.yaml --ranker both
$rankRun = '成功ranking-model编号'
uv run --locked python -m moviereclab.cli evaluate-ranking --config $config --prepare-run $prepareRun --model-run $popRun --itemcf-model-run $itemcfRun --mf-model-run $mfRun --ranking-model-run $rankRun
```

只完成LR想先检查接口时可用 --ranker lr，并在推荐时 --disable-fine；精排仍列未完成。只训练树用 --ranker lightgbm、推荐时 --disable-coarse。默认both会依次触达所有学习函数，不会用替身生成真实模型。

## 产物与对照

外部 `runs/ranking-model-{编号}/`：coarse.npz（float64均值、尺度、权重、截距）、fine.txt（原生LightGBM）、schema.json、manifest.json、resources.json。LR-only包没有fine.txt。拒绝pickle；校验固定子集、文件集合与hash、版本和召回来源。训练失败标failed/learning_incomplete；即使目录中有中间文件，也不能当成功包加载。

外部 `runs/ranking-evaluation-{编号}/`：comparison.json、paired-rank-results.json、各策略per-user.json、manifest与resources。一次缓存同一用户的融合候选，比较rrf、lr_only、fine_only和full（仅列实际有模型的组合）。这是E3和无MMR的E4局部对照；完整项目消融后续再做。

C历史=A+B冻结在tB，统计和模型仍只A；真值分母是全I_A合法未评分正例，未召回电影仍在分母，相关集为空记NA。报告K10/20宏平均、同用户NDCG@20差值、每阶段保留正例/损失、阶段p50/p95和资源。耗时是单进程离线查询，未预热、无网络和数据库开销，不能当API延迟承诺。多个配置查看C后需冻结选择，不能把D变成新验证集。

## 网页与CLI核对

训练完成后在backend先import-movies，同一快照数据库可沿用。根目录两个终端：

```powershell
./scripts/start-local.ps1 -Config configs/small.local.yaml -PrepareRun 'prepare编号' -ModelRun 'popularity编号' -ItemCFModelRun 'itemcf编号' -MFModelRun 'mf编号' -RankingModelRun 'ranking-model编号'
./scripts/start-local.ps1 -Service Frontend
```

选择“LR粗排与LightGBM精排”，绑定历史画像；阶段表展示真实输入/输出数、分数及耗时，可分别关闭一个阶段。health包含ranking_status。调用 `/api/recommendations?strategy=ranking&k=10&coarse_enabled=true&fine_enabled=true`；用户来自本账户绑定，不能传任意user_id。用CLI recommend --strategy ranking、相同全部模型参数、--user-id、--k及类型条件核对raw_id、ranking_scores、rrf_score、source_scores/ranks、score_type；时间和request_id允许不同。关闭开关分别对应 --disable-coarse/--disable-fine。

本次只有工程测试与前端构建，未完成真实排序训练及浏览器操作，不把页面可编译写成Day06真实效果。

## 官方资料

- [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [LightGBM LGBMClassifier](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html)
- [LightGBM early_stopping](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.early_stopping.html)

## 复盘

LR为何要标准化而树不需要？采样权重改变了什么？为什么这些概率不是CTR？关闭粗排后精排输入400是否一定更好？粗排删掉的正例能否被下游找回？如何区分模型排序收益与不同候选预算带来的变化？


## 完成源码后的网页检查脚本

`frontend/scripts/verify-browser-day06.mjs`使用真实Chrome和已加载排序模型，核对完整排序、仅粗排、仅精排与CLI/HTTP结果、类型过滤、阶段分数、刷新绑定和390px布局。先启动同一prepare下匹配当前源码/锁的三路及排序模型，再在frontend运行`node scripts/verify-browser-day06.mjs 你的仓库外绝对证据目录 你的历史用户ID`。脚本仅创建独立QA普通账户，结束时解除该QA画像并退出；不修改已有账户角色。
