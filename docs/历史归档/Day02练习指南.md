> 历史归档：保留当时的学习、设计或验收状态；当前实现与结果请以项目根 README 和最终实验报告为准。归档整理日期：2026-11-11。

# Day02 练习指南

进度说明：Day02核心实现现已通过验收，本指南保留原有练习步骤。Day03已展开后，`pytest -m learning`也会选中新ItemCF练习；仅验收本日请用`pytest -m "learning and day02"`或根目录`./scripts/check-learning.ps1 -Day Day02`。

目标：你手写 Popularity 和评估逻辑，现有数据库、API 与网页负责把结果展示出来。当前算法留白时，电影浏览可用，推荐显示 learning_incomplete；不要把它当作安装失败。

## 从哪里开始

1. 确认 Day01：根目录运行 `./scripts/check-learning.ps1 -Day Day01`。
2. 打开 `backend/src/moviereclab/recsys/recall/popularity.py`，按练习1—4逐个实现。
3. 打开 `backend/src/moviereclab/recsys/evaluation/protocol.py`，完成练习5—6。
4. 运行合成示范，再按 small → 1M 完成真实训练与 C 评估。
5. 开两个终端启动服务和页面；选择真实历史画像，核对 CLI/HTTP。

不要修改测试期望来绕过失败。保留函数签名与返回结构。只替换自己理解的 TODO；无需修改服务层、数据库或前端来实现算法。

## 六组练习

| 顺序 | 函数 | 独立检查（在 backend） |
|---|---|---|
| 1 | fit_counts | `uv run --locked pytest -m "learning and day02" -k fit` |
| 2 | rank_movies | `uv run --locked pytest -m "learning and day02" -k rank_stable` |
| 3 | build_seen | `uv run --locked pytest -m "learning and day02" -k seen_uses` |
| 4 | select_candidates | `uv run --locked pytest -m "learning and day02" -k "filter_scans or short_empty or invalid_limit or wrapper"` |
| 5 | build_queries | `uv run --locked pytest -m "learning and day02" -k "queries or validation_window"` |
| 6 | summarize | `uv run --locked pytest -m "learning and day02" -k "macro_mean or aggregation or eligible_users"` |

合成 A：用户1对10先5分后2分，对20为4分；用户2对10和20为4分；用户3对30为2分、40为4分。最终计数10=1、20=2、30=0、40=1；顺序20、10、40、30。用户1的 seen 含10和20，故返回40、30；请求20部也只返回这两部。相同秒按source_row破同分。

这里的热门是“最后状态为正反馈的用户数”，不是平均评分、事件条数或点击率。原始电影ID可能很大且不连续，不能当数组位置。零计数电影仍属于 I_A。

## 评估口径

C中每个用户一个查询，历史取A+B，截点tB；候选为 I_A 减全部已评分电影。C正例与候选相交得到相关集合，去重后计分。未召回正例仍在分母。A中无历史标冷用户，相关集为空不进指标宏平均，但保留诊断行。

每用户结果含 user_id、relevant_count、candidate_count、unavailable_positive_count、cold_user，以及 recall@10/20、ndcg@10/20。汇总返回 queries、eligible_users、excluded_users、cold_users、unavailable_positive_count、mean_candidate_count 和四个指标。候选均值对所有查询，主指标仅对有相关电影者。空平均为None，JSON为null。

本日不使用D选择参数。每个用户历史在窗口起点冻结，不能一边读C评分一边更新seen。

## 合成演示与完整检查

```powershell
# 在 backend
uv run --locked python ../scripts/demo-popularity.py
uv run --locked python ../scripts/demo-evaluation.py
uv run --locked pytest -m "learning and day02" --tb=short
uv run --locked pytest -m learning --tb=short
```

TODO未写时演示退出2，学习测试失败是预期状态。默认pytest仅查工程，不能据此宣称Day02算法完成。

## 真实数据与显式运行编号

以下命令在backend执行。先使用small配置，之后把$config改回`../configs/base.yaml`重复。small配置从base复制，只改dataset.name为ml-latest-small，命名为被Git忽略的`configs/small.local.yaml`。

```powershell
$config = '../configs/small.local.yaml'
uv run --locked python -m moviereclab.cli prepare --config $config
# 从上一条成功输出抄写run_id，不包含整个路径；不要照抄占位文字。
$prepareRun = '填入成功prepare运行编号'
uv run --locked python -m moviereclab.cli import-movies --config $config --prepare-run $prepareRun
uv run --locked python -m moviereclab.cli train --config $config --prepare-run $prepareRun
$modelRun = '填入训练命令输出的popularity运行编号'
uv run --locked python -m moviereclab.cli evaluate --config $config --prepare-run $prepareRun --model-run $modelRun
uv run --locked python -m moviereclab.cli recommend --config $config --prepare-run $prepareRun --model-run $modelRun --k 10
```

命令均不隐式选择最新目录。数据库拒绝替换为不同数据/时间切分；若确需另一快照，使用新的产物根目录，不删除原数据库绕过。模型保存后若修改后端源文件或依赖锁，版本核验会拒绝旧模型，请重新训练。

## 启动网页

根目录第一个终端：

```powershell
./scripts/start-local.ps1 -PrepareRun '你的prepare编号'
# 算法完成且训练成功后：
./scripts/start-local.ps1 -PrepareRun '你的prepare编号' -ModelRun '你的模型编号'
```

根目录第二个终端：

```powershell
# 前端通过/api代理连接本地8000端口
./scripts/start-local.ps1 -Service Frontend
```

默认配置1M。后端若用small，加`-Config configs/small.local.yaml`。打开 http://127.0.0.1:5173 ，API文档在 http://127.0.0.1:8000/docs 。后端绑定127.0.0.1；两个终端各Ctrl+C关闭。

页面中注册3—32位英文数字用户名（可含_ . -）及8—128位密码，再选择页面实际列出的历史用户ID。不同用户在全球时间线上活跃时期不同，不能假设任意ID在当前截点前存在历史。入口只允许A/B/C出现过的用户；历史评分表只导入A+B。绑定不复制C评分，不改变模型，不提供收藏评分功能。解除后回到冷启动热门。

## CLI与HTTP核对

先在页面绑定一个实际可用的历史用户，记其原始ID。在backend运行recommend命令并增加`--user-id 实际ID --k 10`。浏览器请求`/api/recommendations?k=10`，相同类型条件下比较items的raw_id顺序；request_id每次不同、账户画像版本可不同。HTTP中的movie_id是数据库ID，CLI/HTTP的raw_id才是MovieLens ID，均不同于Embedding索引。

无模型或坏模型为503；未知电影404；参数非法422；未登录绑定401。正常候选不足仍为200并带shortfall_reason。未完成、NA和数值0不可混用。

## 复盘

为什么最新低分能撤销此前正反馈？为什么低分也进入seen？为什么不能先取TopK再过滤？无相关集为什么不记0？为何热门模型只用A、C的用户历史却可包含B？这些问题能独立解释后，再进入Day03。
