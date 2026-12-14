> 历史归档：保留当时的学习、设计或验收状态；当前实现与结果请以项目根 README 和最终实验报告为准。归档整理日期：2026-11-11。

# Day04 练习指南

目标：按项目设计方案第4天和4.2节，亲手实现 BPR-MF 并完成训练闭环。已有 Day01–Day03 实现保留。本日使用独立 backend/.venv 的 CPU PyTorch；无需启动数据库、API 或前端即可完成算法练习。

## 从哪里开始

先阅读本页，再阅读私人目录 `Plan&Document/历史归档/学习记录/Day04/2026-10-23-Day04任务清单.md`。每份私人教程对应一个练习，初始交付不附核心答案。

| 顺序 | 你填写的入口 | 定向测试关键字 |
|---|---|---|
| 1 | recsys/data/sampling.py 的 sample_negative | sampling |
| 2 | recsys/recall/mf.py 的 MF.forward | forward |
| 3 | 同文件 bpr_loss | bpr |
| 4 | 同文件 train_epoch | train |
| 5 | 同文件 score_all | score |

以下命令在 backend 执行：

```powershell
uv sync --locked --system-certs
uv run --locked pytest -m "learning and day04" -k sampling --tb=short
uv run --locked pytest -m "learning and day04" --tb=short
uv run --locked python ../scripts/demo-mf.py
uv run --locked ruff check .
uv run --locked pytest
```

根目录也可运行 `./scripts/check-learning.ps1 -Day Day04`。未填写时学习测试失败，demo退出2；默认pytest仅验证工程，不代表学习完成。完成后应通过负采样、手算前向、稳定损失与梯度、极小过拟合、冷用户与全库打分检查。

## 数据与模型契约

负采样函数输入输出使用原始ID，DataLoader映射为本次模型的连续0起始索引。此映射单独保存在模型包 ids.json；与Day01带UNK的映射不能混用。训练用户只保留A期存在最新正状态的用户，物品全集包含A期所有出现电影。低分和中性评分也必须进入seen。每个正例采1个A中未评分负例，不读取B/C/D排除未来正例。没有负例的饱和用户从训练对排除，并在模型卡计数；所有用户均不可采时明确失败。

模型包含用户Embedding、电影Embedding和物品bias，分数 `p_u·q_i+b_i`，不是CTR或评分回归。BPR使用稳定softplus，正则为本批查到的用户、正负物品向量及正负bias平方和除以batch；Adam不额外设置weight_decay，避免重复正则。

训练仅从A内部最早约80%事件拟合参数，最后约20%用于NDCG@20选轮；同秒整体归右窗。验证候选与画像仅使用内部训练段，冷物品不进入主分母，K=10/20；无有效用户或空窗直接报错。平局取最早轮数，重新初始化后在全部A重训选定轮数。B/C/D都不参与该选择。冻结包随后用于C全候选对照及后续B排序特征。

已知用户使用冻结A用户向量，B历史只用于seen过滤。未知用户按严格早于as_of的最近100个最新正状态电影，取可映射物品向量的未加权均值，明确标为history_embedding；无可用历史返回空列表。该启发式不等同于训练用户向量。MF单路不自动混热门，不伪造逐种子余弦贡献；返回source、raw_score、score_type。已评分电影全部过滤，同分按原始电影ID升序，候选不足返回短列表。

## small 到 1M

先将base.yaml复制到被忽略的small.local.yaml，仅修改dataset.name为ml-latest-small；路径通过本地.env配置。以下都在backend执行：

```powershell
$config = '../configs/small.local.yaml'
uv run --locked python -m moviereclab.cli prepare --config $config
$prepareRun = '填入成功prepare目录名'
uv run --locked python -m moviereclab.cli train --strategy mf --device cpu --config $config --prepare-run $prepareRun
$mfRun = '填入成功mf训练目录名'
# 后端代码和锁文件变更，旧模型将被版本校验拒绝，重新训练基线
uv run --locked python -m moviereclab.cli train --config $config --prepare-run $prepareRun
$popularityRun = '填入新popularity目录名'
uv run --locked python -m moviereclab.cli evaluate --strategy mf --config $config --prepare-run $prepareRun --model-run $mfRun --baseline-model-run $popularityRun
uv run --locked python -m moviereclab.cli import-movies --config $config --prepare-run $prepareRun
uv run --locked python -m moviereclab.cli recommend --strategy mf --config $config --prepare-run $prepareRun --mf-model-run $mfRun --user-id 18 --k 10
```

18只是small示例用户，请核对其历史是否适合检查。small完成后将$config改为base.yaml，用1M对应编号重复。只传目录最后一级编号，不能传完整路径或隐式latest。准备快照校验不包含当前代码哈希，可以显式复用完整的旧prepare；模型必须匹配当前代码和锁文件。

## 产物与资源

`runs/mf-{编号}/`包含manifest.json、training-curve.json（selection/refit损失与验证指标）、selection.json、model-card.json、resources.json和checkpoint/。checkpoint含weights.npz、ids.json、manifest.json，不使用pickle；加载核对checksum、版本、映射、形状、dtype及有限值。checkpoint是冻结推理包，不支持恢复Adam状态继续训练。失败记录为failed/learning_incomplete，不冒充成功模型。

默认维度64、batch1024、Adam学习率.001、正则1e-5、最多20轮。配置只改mf字段；CPU为默认。CLI提供--device cuda，但当前安装CPU轮子，选cuda会明确报不可用；本次不宣称GPU验证成功。如后续改用GPU版，须在本项目环境内重新锁定依赖并重新训练，先做小批次烟测。

资源日志记录实际耗时和Windows进程生命周期峰值工作集（不是训练增量）；GPU版本记录进程CUDA峰值分配。预算目标仍是方案中的进程6GB、显存4GB、离线30分钟，尚无真实训练性能结论。

C评估输出metrics.json、per-user.json及可选baseline-metrics.json、baseline-per-user.json、comparison.json。两路使用相同C协议、A+B冻结画像和K=10/20，全候选真值不随召回改变。效果低于热门也如实保留，不根据D选参。

## 页面检查

学习与small训练通过后，在根目录：

```powershell
./scripts/start-local.ps1 -Config configs/small.local.yaml -PrepareRun '成功prepare编号' -ModelRun '新popularity编号' -MFModelRun '成功mf训练编号'
# 另一个终端
./scripts/start-local.ps1 -Service Frontend
```

打开本地5173页面，登录并绑定与CLI相同的历史用户，切换MF；对比 `/api/recommendations?strategy=mf&k=10` 与CLI的raw_id、raw_score、sources及source_rank。HTTP使用账户自己的绑定，不允许任意user_id。检查类型过滤、短列表、解除画像、损坏包503、health中的mf_status；阶段诊断只显示已执行召回阶段。MF未加载时返回503，首页不会伪造推荐。现阶段没有真实MF模型，构建和API工程测试不等同真实浏览器验收。

## 自我解释

为什么A低分电影也不能作随机负例？为什么不能排除C未来正例？Embedding与one-hot线性层是什么关系？为什么loss下降不证明NDCG提升？为什么A内部选轮后需要全A重训？未知用户的history_embedding为何只是启发式？修改MF后为什么必须重建B排序特征？
