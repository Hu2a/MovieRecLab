> 历史归档：保留当时的学习、设计或验收状态；当前实现与结果请以项目根 README 和最终实验报告为准。归档整理日期：2026-11-11。

# Day05 练习指南

根据原设计方案第5天“多路融合与排序样本”、第2.2节和第4节，完成 Popularity / ItemCF / MF 三路融合，冻结B排序样本，为Day06提供可校验的特征包。原Word保留。学习者实现五组核心计算，工程壳负责CLI、存储、版本、页面与失败状态。本日不训练LR或LightGBM，不提前实现Swing。

2026-10-25当前状态：五组源码已完成并修复，20项Day05学习检查、全套163项测试、Ruff及前端构建通过。small/1M已重新训练三路，各生成两份内容hash一致的B数据包；1M矩阵596,795×40。真实Chrome已检查融合策略、原分/排名、阶段计数、CLI/HTTP一致及移动端。下文“初始未填写”描述原学习起点，不代表当前源码状态。

1M C窗口1,103个有效用户，融合Recall@20/NDCG@20为0.108873/0.252370，热门为0.104381/0.244906；small融合Recall更高而NDCG略低。只报告本次离线结果。私人固定运行编号和启动入口见`Plan&Document/历史归档/学习记录/Day05/2026-10-25-Day05网页启动与检查.md`，不将私人编号或本机路径写入公共配置。

## 开始与修改范围

你已完成Day01–Day04，原有核心实现保留。先阅读私人目录 `Plan&Document/历史归档/学习记录/Day05/2026-10-24-Day05任务清单.md`，五份手把手按下表对应。算法练习只需要backend/.venv，无需启动API、前端或数据库服务。

| 顺序 | 填写位置（相对backend/src/moviereclab） | 定向测试 |
|---|---|---|
| 1 | recsys/pipeline.py 的 fuse_rrf | rrf |
| 2 | recsys/data/ranking_samples.py 的 build_ranking_samples | ranking_samples |
| 3 | recsys/features/builder.py 的 fit_item_stats | item_stats |
| 4 | 同文件 build_user_profile | profile |
| 5 | 同文件 FeatureBuilder._transform | features |

在backend执行：

```powershell
uv run --locked pytest -m "learning and day05" -k rrf --tb=short
uv run --locked pytest -m "learning and day05" --tb=short
uv run --locked python ../scripts/demo-fusion.py
uv run --locked python ../scripts/demo-ranking.py
uv run --locked ruff check .
uv run --locked pytest
```

根目录入口 `./scripts/check-learning.ps1 -Day Day05`。初始学习测试应在五个NotImplementedError处失败，演示退出2；默认pytest是工程验收，不证明算法完成。不要改测试来掩盖留白。

## 三路融合

单路仍沿用原协议。多路模式每路先按I_A、全部已评分seen与类型过滤，再取200；mf的history_embedding仍归属mf路。Candidate合并保留source_scores、source_ranks、ItemCF evidence，缺席来源不写键；真实0分可以存在。RRF默认等权 `sum(1/(60+rank))`，不相加原始分，按RRF降序、原始ID升序裁400。参数由函数契约固定，不能隐式调权。

Popularity电影10名次1、20名次2；ItemCF电影20名次1；MF电影30名次1。电影20得1/62+1/61，优于10和30；后两者同分按ID排序。单一路内重复ID/名次应报错，避免重复贡献。

不足400从合法热门余项补足，来源明确为fallback，RRF记0且置于已融合候选之后；source_count不计fallback。记录实际补足数，不重复电影。单路不自动补热门。source_report报告路内数量、两两交集、独有候选、并集和融合数；没有标签的在线报告不声称独有正例。

为让练习阶段过滤清晰，工程外壳全库请求后过滤再裁预算；本项目电影规模可接受。其额外全库排序成本应计入实际资源，后续优化保持结果一致。本日不承诺性能或效果提升。

## B样本与时间来源

I_A包含A中全部电影。每个用户A中已评分电影无论高低分都不能成为B新推荐目标。B按(time,source_row)取最新状态：>=threshold为正例，<=2为显式负例，中性不作负例；B冷电影不纳入主训练。只存在显式负例的用户仍保留。采样池排除该用户A/B所有已评分电影，包括被后续评分撤销的旧状态；不读C/D。

每用户最多按正例数×4无放回采负，池不足取全池；固定seed、用户与池排序。输出按原始用户ID/电影ID排序，列为 `user_raw_id,movie_raw_id,label,sample_weight,sampled_negative`。正例/显式负例权重1，采样负例.25。这里只是偏好监督，不是CTR。

B标签可以使用完整B；预测B的特征只能来自A冻结模型与tA前画像。C评估才允许A+B画像。本日不把B评分逐条更新到B特征，不从C/D拟合任何统计或标准化器。

## 固定特征与缺失

schema位于recsys/features/schema.py，版本day05-v1，固定列序、float32、有限值。来源说明随schema保存。A物品统计先取最新评分状态再数人数，平滑正反馈率=(positive+1)/(count+2)。用户画像严格早于as_of，先最新状态再正例，全部正例数与最近100历史长度分别保留；类型累计后L2归一化。small的Children映射为Children's；未知类型无贡献。

FeatureBuilder.transform为训练/推理共用接口，调用必须携带feature_version、model_version；后续在线排序也用此入口。当前Day05网页展示融合来源和计数，不运行尚未训练的排序特征或模型。

_transform每用户只计算一次ItemCF全贡献和MF全库分数。未命中TopN仍可有有效分数；缺席rank=0+来源标记，缺失MF分数=0+mf_missing。itemcf_missing描述ItemCF TopN缺席，mf_missing描述全库分数不可用，mf_rank=0单独表明MF TopN缺席。source_mask按popularity=1、itemcf=2、mf=4按位或，fallback不占位。电影类型multi-hot、年份及missing、空画像、冷用户、未知电影均按函数docstring编码，不能用NaN或动态增删列。空候选返回固定列float32空表。

## small 到 1M

后端源码新增会使旧模型code_hash失效；不要改旧manifest绕过。按Day04指南用当前源码重新训练同一prepare对应的三路包，原包保留。small先通过，再用base.yaml与1M各自编号复现。base.yaml已使用feature_version: day05-v1；已有small.local.yaml也须将该字段改为day05-v1（本次不覆盖你的本地配置），否则build-ranking会明确拒绝。下列命令均在backend：

```powershell
$config = '../configs/small.local.yaml'
$prepareRun = '你的成功prepare编号'
# 每个命令成功后，把打印的最后一级目录编号填到对应变量
uv run --locked python -m moviereclab.cli train --config $config --prepare-run $prepareRun
$popRun = '新popularity编号'
uv run --locked python -m moviereclab.cli train --strategy itemcf --config $config --prepare-run $prepareRun
$itemcfRun = '新itemcf编号'
uv run --locked python -m moviereclab.cli train --strategy mf --config $config --prepare-run $prepareRun --device cpu
$mfRun = '新mf编号'
uv run --locked python -m moviereclab.cli build-ranking --config $config --prepare-run $prepareRun --model-run $popRun --itemcf-model-run $itemcfRun --mf-model-run $mfRun
uv run --locked python -m moviereclab.cli evaluate --strategy fusion --config $config --prepare-run $prepareRun --model-run $popRun --itemcf-model-run $itemcfRun --mf-model-run $mfRun
```

build-ranking读取A/B，不读取C/D内容（prepare整体完整性仍会校验文件hash）。输出外部 `runs/ranking-features-{编号}/`：samples.csv、features.npy、schema.json、item-stats.json、recall-report.json、manifest.json、resources.json。manifest包含数据/切分/映射/代码/锁hash、三路模型编号和manifest hash、seed与配置；失败标failed/learning_incomplete，不生成成功特征包。Day06用feature_store.load_features并传期望版本加载，不能直接读取损坏或旧版本矩阵。

同配置运行两次，比较manifest.files中五个内容hash应一致；时间戳、run_id、资源记录不要求一致。测试会检查合成存储重复性，真实数据重复性待你填完算法后验收。recall-report按B样本用户记录来源计数、交集、融合正例命中；训练正例不以是否被召回作为保留条件，即使被400预算裁掉也保留原TopN名次。

融合C评估保存四路各自per-user.json与comparison.json，使用相同用户、A+B冻结画像、I_A候选真值和K=10/20。召回遗漏正例仍在分母；D不参与选择。真实效果、成本、独有正例增益应以实际运行报告为准。

## 页面与CLI核对

先完成算法、重训三路、import-movies。根目录两个终端：

```powershell
./scripts/start-local.ps1 -Config configs/small.local.yaml -PrepareRun 'prepare编号' -ModelRun 'popularity编号' -ItemCFModelRun 'itemcf编号' -MFModelRun 'mf编号'
./scripts/start-local.ps1 -Service Frontend
```

页面绑定历史用户，选择“三路RRF融合”，查看真实各路计数、fusion、fallback、topk与原分/名次。HTTP `/api/recommendations?strategy=fusion&k=10` 与CLI `recommend --strategy fusion` 使用同样prepare、三路参数、用户与类型；比较raw_id、source_scores、source_ranks和RRF分。缺少任一模型或包无效返回503，未填写RRF返回learning_incomplete；不生成虚构的粗排/精排/MMR阶段。浏览器可用性需实际打开检查，构建通过不等于真实浏览器验收。

## 复盘

解释RRF为何只依赖名次，缺席为何不同于0分，B采样为何允许完整B而特征不允许，训练分布与召回分布为何不同，模型变更为何要重建全部B特征，以及相同hash能证明什么、不能证明什么。
