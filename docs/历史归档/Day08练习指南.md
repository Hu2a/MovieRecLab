> 历史归档：保留当时的学习、设计或验收状态；当前实现与结果请以项目根 README 和最终实验报告为准。归档整理日期：2026-11-11。

# Day08 账户行为反馈闭环练习指南

2026-10-29更新：四个学习函数已由学习者完成。修正merge_history中nt误写为int后，33项Day08学习检查及全部282项源码检查通过。下文留白描述保留为初始练习契约；当前模型编号和网页启动步骤见私人Day08的2026-10-29记录，使用scripts/start-day08.local.ps1。

依据原设计方案第8天、3.1行为反馈和5.1账户隔离。Day01–Day07已完成代码保留。Day08工程框架已搭建，四个核心函数由学习者填写，完整注释答案在私人Plan&Document/历史归档/学习记录/Day08的2026-10-28清单与四份手把手中。先从请求理解模块，再按底层依赖逐个实现。

## 自顶向下 先看完整路径

```text
Profile/详情 → API本人会话 → apply_event
  → BEGIN IMMEDIATE → 幂等与expected_version检查 → reduce_state
  → 事件 + 当前状态 + profile_bindings.version 原子提交
下一次推荐 → read_snapshot（同一读事务） → context_from_snapshot
  → merge_history → effective_weight → 原UserContext
  → 原三路/RRF/LR/LightGBM/MMR → 响应版本与解释
操作前后真实raw_id列表 → compare_lists → 新增/移除/换序展示
```

services/profile.py不操作SQL；services/interactions.py管理事务与快照；api/interactions.py负责鉴权和请求校验；db/models.py提供不可变MovieState与增量表；frontend/pages/Profile.tsx负责个人中心、乐观更新与失败回滚。RecommendationService._context将本人覆盖层接入原推荐路径，CLI无account_id时仍使用冻结历史。

## 自底向上 实现顺序

以下位置相对backend/src/moviereclab，四个函数都在services/profile.py。

| 顺序 | 函数 | 职责 | 定向测试 |
|---|---|---|---|
| 1 | effective_weight | 低分优先，评分/赞/收藏取最大权重 | weight |
| 2 | reduce_state | 单字段绝对设置，独立撤销 | reduce |
| 3 | merge_history | 冻结历史与本人覆盖层生成在线画像 | merge or feedback |
| 4 | compare_lists | 实际raw_id序列差值与换序 | compare |

练习3依赖1；2和4可独立。只替换四个函数的TODO体，不改已完成的算法、测试期望、数据库外壳或接口校验。

```powershell
# backend
uv run --locked pytest -m "learning and day08" -k weight --tb=short
uv run --locked pytest -m "learning and day08" -k reduce --tb=short
uv run --locked pytest -m "learning and day08" -k "merge or feedback" --tb=short
uv run --locked pytest -m "learning and day08" -k compare --tb=short
uv run --locked pytest -m "learning and day08" --tb=short
uv run --locked python ../scripts/demo-profile.py
uv run --locked ruff check . ../scripts/demo-profile.py
uv run --locked pytest -m "learning or not learning" --tb=short
```

根目录可用 `./scripts/check-learning.ps1 -Day Day08`。默认pytest只检查工程；学习函数留白时，学习检查失败、demo退出2、写接口返回503 learning_incomplete均是明确的未完成状态。

## 状态与权重契约

- 网站状态是liked、favorited、rating三个独立字段。设置为绝对值，取消点赞/收藏传false，撤销网站评分传null；click只写审计，不改变画像或seen。
- 网站rating非null时覆盖底层最新历史rating；撤销后恢复底层。有效rating<=2压制正反馈；>=4取rating-3，点赞1、收藏1.5，同电影取max。3/3.5本身没有正权重，但不压制独立赞/收藏。
- seen为历史全部已评分 + 有效赞/收藏 + 网站评分；低评分也seen。取消全部网站状态后，若无历史评分，电影重新可推荐；有底层评分则继续seen。
- 在线代理表把正权重w编码为rating=3+w，无正权重的活跃网站状态编码为3，复用旧seen和rating-3种子接口。真实网站评分仍保存在user_movie_state，代理值不是新的MovieLens评分，不写回ml_ratings或训练数据。
- ItemCF使用种子权重；Day05类型画像、MF历史均值仍按既有算法等权。已知MF用户向量冻结，未知用户仍用history_embedding；不承诺每次收藏都会改变TopK。
- 历史始终只读A+B并冻结到tB；网站状态使用真实UTC时钟，活跃覆盖时as_of大于已读状态时间，不能把2026行为假装成历史C评估输入。API响应和个人中心分别显示实际as_of与historical_as_of。

## 事务与版本

复用现有profile_bindings.version作为唯一画像版本，避免复制第二套user_profiles版本。新表interaction_events保存审计与幂等结果，user_movie_state保存当前状态。启动时CREATE TABLE IF NOT EXISTS增量建表，不清空原库。

唯一键为(account_id,idempotency_key)。同键同payload重试返回原结果及replayed=true，即使expected_version已旧仍先重放；同键不同payload返回409。不同键设置相同值可以新增审计，但状态和version不变。click不增version。expected_version不匹配返回409，刷新后用新键发起新操作；网络失败重试必须保留原键和原payload。

BEGIN IMMEDIATE串行化写入；事件、状态、版本在同一事务内完成，任一步失败全回滚。绑定和反馈共用version，读推荐时绑定、状态、历史在同一个读事务内抓取；不在服务对象保存可变“当前用户画像”。

## 接口与手工检查

| 接口 | 用途 |
|---|---|
| POST /api/interactions | 本人动作；movie_id用数据库ID |
| GET /api/me/interactions/{movie_id} | 本人某电影网站当前状态 |
| GET /api/me/profile | 本人状态、最近100操作、seen、种子、历史截点与版本 |
| POST /api/me/recommendation-diff | 两份真实raw_id列表的展示对比，不作为可信审计来源 |

写入示例：`{"movie_id":1,"kind":"favorite","value":true,"idempotency_key":"fav-001","expected_version":0}`。相同请求用相同键重试；撤销用新键和值false。请求不能携带account_id或user_id，身份只取登录Cookie。匿名401、未知电影404、非法字段/动作422、键或版本冲突409、学习未完成503。变更接口沿用Origin检查。

页面电影详情提供赞、收藏和0.5–5半星评分；状态提交前乐观显示，失败恢复旧状态并允许同键重试或重新读取。个人中心查看网站状态和操作记录；刷新后仍从SQLite恢复。成功保存会刷新推荐并展示实际列表差值、前后画像版本和模型版本。对比时保持策略、K、类型条件与绑定一致。

## 完成源码后 small 到 1M

本次新增后端使旧Day07模型code_hash不兼容。完成四函数并固定源码后，按Day06指南显式选择prepare，依次重训Popularity/ItemCF/MF、重建B特征、训练排序模型。prepare可复用；不改旧manifest或自动选latest。旧Day07启动脚本保留历史用途。

根目录启动已重建版本：

```powershell
./scripts/start-local.ps1 -Config configs/small.local.yaml -PrepareRun '成功prepare编号' -ModelRun '当前热门编号' -ItemCFModelRun '当前ItemCF编号' -MFModelRun '当前MF编号' -RankingModelRun '当前排序编号'
# 另一终端
./scripts/start-local.ps1 -Service Frontend
# frontend 真实服务启动并全部loaded后，输出必须在仓库外
node scripts/verify-browser-day08.mjs '你的仓库外绝对证据目录' 1
```

small通过后换configs/base.yaml、1M各编号和历史用户1955。脚本创建两个专用QA账户，绑定同一历史画像，核对收藏/低分/撤销、隔离、幂等、版本、冻结历史和手机布局；只解除自己的QA绑定并退出，不提升管理员。真实模型浏览器结果必须另存，工程替身或答案临时挂接不能冒充small/1M验收。

本日不把网站事件加入C/D评估，也不做Day09的冻结D主实验。重点是记录画像、种子、特征/贡献如何变化以及模型权重不变；列表不变可接受，缺证据不写“效果提升”。
