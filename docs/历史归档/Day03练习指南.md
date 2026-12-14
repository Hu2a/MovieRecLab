> 历史归档：保留当时的学习、设计或验收状态；当前实现与结果请以项目根 README 和最终实验报告为准。归档整理日期：2026-11-11。

# Day03 练习指南

目标：亲手实现 ItemCF，并通过已有数据、评估、CLI、API 和网页检查个性化召回及逐种子贡献。2026-10-21：四个算法函数已由学习者完成，67项学习测试与51项工程测试通过，small/1M真实训练、C对照与1M真实网页解释验收通过。今天不需要 GPU，不增加第三方依赖。

本机当前启动编号和人工检查步骤见私人目录 `Plan&Document/历史归档/学习记录/Day03/2026-10-21-Day03网页启动与检查.md`；完整结果见同目录 `2026-10-21-Day03学习与真实数据验收记录.md`。下文保留从练习到复现的流程；不必重新填写已经完成的函数。

## 从哪里开始

1. 根目录运行 `./scripts/check-learning.ps1 -Day Day01` 和 `./scripts/check-learning.ps1 -Day Day02`。
2. 打开 `backend/src/moviereclab/recsys/recall/itemcf.py`，只填写四个核心函数，不改测试期望。
3. 按下表逐组完成，再运行合成演示；这一阶段不用启动前后端服务或数据库。
4. small → 1M 训练邻居包，在同一 C 协议下与重新训练的热门基线比较。
5. 启动网页、绑定历史画像、切换策略，核对贡献、过滤与 CLI/HTTP 顺序。

| 顺序 | 你要写的函数 | 在 backend 的定向检查 |
|---|---|---|
| 1 | build_positive_histories | `uv run --locked pytest -m "learning and day03" -k positive --tb=short` |
| 2 | build_neighbors | `uv run --locked pytest -m "learning and day03" -k neighbors --tb=short` |
| 3 | select_seeds | `uv run --locked pytest -m "learning and day03" -k seeds --tb=short` |
| 4 | score_history | `uv run --locked pytest -m "learning and day03" -k score --tb=short` |
| 联调 | ItemCF.recall 工程外壳 | `uv run --locked pytest -m "learning and day03" -k wrapper --tb=short` |

## 固定契约与手算

训练输入只能是 A。每个用户电影先按 `(event_time_utc, source_row)` 取最后状态，再保留评分达到阈值的电影，训练矩阵为二值。I_A 包含 A 中全部电影，零正反馈电影也保留空邻居行。

设两个用户正历史分别为 `{10,20}` 和 `{10,30}`。频次为 n10=2、n20=n30=1，共现 c10,20=c10,30=1，所以 s10,20=s10,30=1/√2，s20,30=0。清对角；只存正相似度；按相似度降序、原始 ID 升序逐行截 TopL。L 默认100。未裁剪时相似度对称；独立裁剪后邻接表可以不对称，不能为了通过对称测试强行补边超过预算。

使用字典、集合或 CSR 构造正历史与共现。若使用 CSR，必须先建立连续索引再建矩阵；原始 ID 不是数组下标。不要将完整用户×物品矩阵或全共现矩阵转为稠密数组。中间共现最坏仍为 O(I²)，TopL只约束最终邻居表；记录实测资源后再判断预算。

查询画像只使用严格早于 as_of 的历史。先取最新状态再筛正例，按时间降序、source_row降序、电影ID升序选最近 H=100 部。默认4分权重1、5分权重2；一般公式为 rating-threshold+1。该查询权重与训练二值计数不同，是本项目固定的可复现约定。

`score_history` 返回 `dict[int, CandidateScore]`。每条贡献用 `Contribution(seed_movie_id, similarity, weight, contribution)`，总分等于贡献和，evidence 保留种子输入顺序。比如种子10权重2、种子20权重1，对候选30相似度分别 .5、.25，则贡献1和.25，总分1.25。未知种子忽略，重复种子报错，空画像返回空字典。

外壳统一按总分降序、原始ID升序排列，再复用 Day02 的 seen/候选过滤。低分电影也属于 seen。类型过滤在合法目录中限制候选，不能删除用于解释的历史种子邻居。候选不足返回短列表；ItemCF本日不自动混入热门，便于单路公平对比。冷画像可以主动切换热门策略。

## 合成验收

在 backend：

```powershell
uv run --locked python ../scripts/demo-itemcf.py
uv run --locked pytest -m "learning and day03" --tb=short
uv run --locked pytest -m learning --tb=short
```

未填写时演示退出2；学习失败应来自四个明确的 NotImplementedError。全部写完后示范中用户1应只剩候选30，贡献来自种子10，分数约 .70710678；冷画像为空，电影99只有低分所以邻居为空。工程默认 pytest 通过不能替代学习验收。

## 真实训练与对照

所有命令在 backend，先使用 small 配置。已有成功 prepare 可以显式复用；不要自动选择最新目录。若没有 small 配置，复制 base.yaml 为被忽略的 small.local.yaml，仅改 dataset.name 为 ml-latest-small。

```powershell
$config = '../configs/small.local.yaml'
uv run --locked python -m moviereclab.cli prepare --config $config
$prepareRun = '填入成功prepare编号'
uv run --locked python -m moviereclab.cli import-movies --config $config --prepare-run $prepareRun
# 后端源码已扩展，旧模型代码哈希将失效；先重新训练热门基线
uv run --locked python -m moviereclab.cli train --config $config --prepare-run $prepareRun
$popularityRun = '填入新popularity模型编号'
uv run --locked python -m moviereclab.cli train --strategy itemcf --config $config --prepare-run $prepareRun
$itemcfRun = '填入成功itemcf模型编号'
uv run --locked python -m moviereclab.cli evaluate --strategy itemcf --config $config --prepare-run $prepareRun --model-run $itemcfRun --baseline-model-run $popularityRun
uv run --locked python -m moviereclab.cli recommend --strategy itemcf --config $config --prepare-run $prepareRun --itemcf-model-run $itemcfRun --user-id 18 --k 10
```

用户18只是命令示例，必须确认其存在且有截点前正反馈。small通过后将 `$config` 改为 `../configs/base.yaml`，使用1M对应的显式编号重复完整流程。修改L/H时更新配置的itemcf字段，不读C/D调训练状态。small本地旧配置没有itemcf字段时采用默认100/100。

模型目录 `runs/itemcf-{编号}/` 保存 neighbors.json、manifest.json、resources.json；核验数据、映射、切分、阈值、源代码、锁文件和邻居SHA256。resources中 wall_seconds/cpu_seconds 为训练外壳实测；Windows峰值工作集包含原生分配，统计范围为该Python进程整个生命周期，不冒充算法增量内存。失败运行明确标 failed，未完成不会生成成功邻居包。

评估目录 `runs/itemcf-evaluation-{编号}/` 保存 metrics.json、per-user.json、可选 baseline-metrics.json、baseline-per-user.json 和 comparison.json。两模型复用同一 C 窗口、A+B画像、全候选真值、K=10/20；不根据召回结果缩小相关集分母。对照差值为ItemCF减Popularity，负数也照实记录。D不用于选参。

2026-10-21实测结果（均为离线C窗口，L=H=100）：

| 数据集 | 指标 | ItemCF | Popularity | ItemCF减Popularity |
|---|---|---:|---:|---:|
| small | Recall@20 | 0.020853 | 0.125472 | -0.104619 |
| small | NDCG@20 | 0.017270 | 0.281951 | -0.264681 |
| 1M | Recall@20 | 0.041220 | 0.104381 | -0.063161 |
| 1M | NDCG@20 | 0.060651 | 0.244906 | -0.184255 |

链路验收成功，效果未超过热门。补充诊断发现1M的1103个有效评估用户中611个在冻结截点前没有正种子，单路ItemCF为空；这是解释差距的一个因素，不能据此归因全部差距，也不能把这些用户删出主指标。该诊断不等同于协议中的cold_users（A期冷用户）。完整K=10/20、资源、编号与证据见私人验收记录。

## 网页与解释验收

根目录两个终端：

```powershell
./scripts/start-local.ps1 -PrepareRun '成功prepare编号' -ModelRun '新popularity编号' -ItemCFModelRun '成功itemcf编号'
./scripts/start-local.ps1 -Service Frontend
```

small后端另加 `-Config configs/small.local.yaml`。打开 http://127.0.0.1:5173 ，注册登录并绑定有正反馈的历史用户。推荐策略切换为ItemCF；展开“阶段诊断与来源贡献”，每个候选应能追溯种子、相似度、权重和乘积。点击候选打开详情，也显示同一请求的贡献。目录中未入当前推荐的电影明确显示暂无本次贡献。

CLI与HTTP应使用同一数据、模型、用户、K和类型。HTTP查询为 `/api/recommendations?strategy=itemcf&k=10`；用户来自当前账户绑定，不接受任意user_id。比较raw_id顺序、raw_score与evidence，request_id每次不同。类型参数可重复传genres；CLI用 `--genres Drama`。清除画像后ItemCF返回空列表，切回热门仍可使用；旧/损坏模型返回503，不偷偷换策略。

管理员阶段表格仅对已有role=admin账户显示；`/api/admin/stages`对未登录返回401，普通账户403，管理员仅查看自己的绑定画像。注册始终创建普通账户，不提供网页提权入口。本地数据库角色由项目操作者明确维护；交付不会提升既有账户权限。Day03只有召回阶段，不展示尚未执行的粗排、精排或MMR。

真实浏览器验收脚本：`frontend/scripts/verify-browser-day03.mjs`。在frontend执行 `node scripts/verify-browser-day03.mjs '你的仓库外绝对证据目录' 635`，须先启动真实API和前端，并加载同一prepare下的新热门与ItemCF模型。默认画像635适用于本次1M；small使用18。脚本创建普通测试账户，绑定画像，检查CLI/HTTP完整items（含分数和evidence）一致、贡献乘积及求和、首页与详情种子标题、Drama过滤、切换策略、刷新保留绑定、390px无横向溢出和零JS异常；最后解除测试账户绑定并退出登录，不修改已有账户或角色。1M实测通过。管理员接口401/403已检查；未创建管理员，也未把管理员成功页面算作本次浏览器验收。

## 复盘

能独立解释：二值训练为何还需要查询权重？余弦如何缓解热门偏置但不能消除它？为什么TopL后不必对称？为什么先取最新状态再筛正例？为什么过滤后要继续取候选？为什么B可以更新C画像但不能更新邻居？全局时间划分下冷用户比例如何影响ItemCF与热门的对照？
