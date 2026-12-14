> 历史归档：保留当时的学习、设计或验收状态；当前实现与结果请以项目根 README 和最终实验报告为准。归档整理日期：2026-11-11。

# Day09 实验冻结与离线对照练习指南

依据原设计方案第9天与E1–E10。框架已经搭建；五个核心函数仍由学习者填写。参考答案在私人Plan&Document/历史归档/学习记录/Day09，公共源码保留TODO与NotImplementedError。

## 自顶向下

`python -m moviereclab.day09 compare` → 快照与模型身份校验 → C查询 → 原三路/RRF/排序/MMR → 每用户结果 → 分组/配对统计 → 导出。
成功C → `freeze`登记选择理由 → `test`核验相同配置、源码、模型及C证据 → D查询。网站行为不进入离线实验。API仅管理员读取成功且校验通过的实验。

## 自底向上

在`backend/src/moviereclab/recsys/evaluation/experiments.py`依次完成：build_window_queries、paired_bootstrap、activity_group、source_diagnostics、stage_positive_loss。五份私人手把手分别提供架构位置、依赖、职责、下游影响、手算、完整注释答案和面试追问。

```powershell
# backend目录
uv run --locked pytest -m "learning and day09" --tb=short
uv run --locked python ../scripts/demo-experiments.py
uv run --locked python "../Plan&Document/历史归档/学习记录/Day09/2026-10-29-Day09参考答案验证.py"
uv run --locked python -m moviereclab.day09 --help
```

默认工程pytest排除学习检查。留白时demo退出2，批量实验会写failed/learning_incomplete；不能把它填成0指标。

## 运行顺序

本次后端源码变化会改变code_hash。先完成五题并固定源码，再沿Day06指南重训三路、重建B特征与排序包。可复用校验通过的prepare，不改旧manifest。所有运行产物写仓库外。

在backend PowerShell中把下列编号替换为当前兼容产物：

```powershell
$models = @('--config','../configs/base.yaml','--prepare-run','PREPARE_ID','--model-run','POPULARITY_ID','--itemcf-model-run','ITEMCF_ID','--mf-model-run','MF_ID','--ranking-model-run','RANKING_ID')
uv run --locked python -m moviereclab.day09 compare @models
uv run --locked python -m moviereclab.day09 freeze --config ../configs/base.yaml --run-id C_RUN_ID --selected-lambda 0.8 --reason '根据C的相关性与多样性取舍选择'
uv run --locked python -m moviereclab.day09 test @models --freeze-run FREEZE_ID
uv run --locked python -m moviereclab.day09 show --config ../configs/base.yaml --run-id D_RUN_ID
```

先用small.local.yaml走通，再用base.yaml跑1M。0.8只是命令示例，必须由C证据选择。默认矩阵在configs/experiments/day09.yaml；预登记的全部lambda在D仅作报告，不再选择。

## 产物与边界

每个run保存manifest、summary.json、per-user.json、paired.json、report.csv、report.md。manifest含数据/切分/映射/源码/锁文件/模型身份、冻结引用及文件哈希。逐用户保留完整真值数量、来源独有命中、阶段正例损失和分组。未召回正例仍在分母。

E1三路单独Top200召回诊断；E2融合与来源互补；E3同融合池直接LR/树排序；E4/E5/E7关闭单阶段及单路；E6四lambda同模型同候选确定性对照；E8 A期正反馈活跃度。默认full使用lambda列表首值，D改为冻结值。无精排时先裁固定80再MMR。无热门消融连热门fallback一起关闭。

E2严格同总候选预算敏感性、E9暖用户隐藏0/1/5条与禁用已学用户向量、E10预热20次和至少200查询的独立成本测量仍是后续人工实验任务，不能标作已运行。自然冷用户字段和A正反馈zero组不同，须区分。Swing与额外种子保留P1。当前诊断计时排除共享召回，不能称端到端p95。

管理员可用`/api/admin/experiments/day09?run_id=...`读取结果，普通用户403，匿名401。实验页面提供独立Day09读取入口。没有真实运行不展示虚构数值。

完成定义：五题学习通过、全部回归通过、small和1M真实C冻结D报告、至少三个失败案例、成本范围与未完成项明确、管理员页面真实浏览器验收另留证据。框架/合成检查不代表这些真实验收完成。
