> 历史归档：保留当时的学习、设计或验收状态；当前实现与结果请以项目根 README 和最终实验报告为准。归档整理日期：2026-11-11。

# Day01练习指南

目标是你亲自写出数据链路，并能解释每个决定。AI已提供接口、TODO和独立测试，本次没有完整参考实现。先读函数docstring，再按下面顺序完成；不要为使测试通过而改掉人工期望值。

## 先做一个独立示范

在backend的交互解释器或本项目Notebook运行：

```python
line = "9::42::4::100"
user_text, movie_text, rating_text, time_text = line.split("::")
print(int(user_text), int(movie_text), float(rating_text), int(time_text))
# 9 42 4.0 100

relevant = {1, 3}
returned = [1, 2]
print(set(returned) & relevant)  # {1}
```

这仅示范解析与集合运算，不包含加载器、划分或指标的完整答案。测试中的tiny_frames为10条合成评分：先阅读，确认每行含义。

## 练习顺序与验收

所有命令在backend执行。默认pytest只查工程，下面命令显式选择learning。

| 顺序 | 修改位置（相对src/moviereclab/recsys） | 需要完成 | 定向检查 |
|---|---|---|---|
| 1 | data/load.py | 两种格式读取、规范列、原始ID与来源行 | `uv run --locked pytest -m learning -k loader` |
| 2 | data/quality.py | 统计与问题报告，不修改输入 | `uv run --locked pytest -m learning -k 'quality or duplicate'` |
| 3 | data/mapping.py | 仅A拟合、连续索引、哈希、UNK | `uv run --locked pytest -m learning -k mapping` |
| 4 | data/split.py | 全局时间边界、同秒不拆、互斥完整 | `uv run --locked pytest -m learning -k 'split or same_second or quantiles'` |
| 5 | evaluation/metrics.py | Recall/NDCG、空集合与错误输入 | `uv run --locked pytest -m learning tests/unit/test_learning_metrics.py` |

映射练习用测试提供的A片段；真实prepare先时间划分，再建立A映射。建议每个函数先写最小正确版本，再考虑向量化。

## 分步提示

读取：先确认小样例列名，再读取small。CSV中电影标题可含逗号，不能简单split(',')。1M电影标题可能含非ASCII字符。评分保留全部事件，UTC秒不要转成本地无时区时间。

统计：用唯一值计数，不用最大ID。完全重复排除source_row这一来源字段；相同用户电影但时间或评分变化是另一类问题。遇到非法评分先报告，不截断成5分。

映射：写下原始ID[10,42]应对应[1,2]，新电影99对应UNK=0和missing=True。打乱输入顺序，结果与哈希不应改变。

划分：对时间[10,20,30,40,50,60,70,80,90,100]手算边界70/90/100，窗口行数6/2/1/1。把70、80都改为60后，60秒三条应一起进入B，比例自然变化。

指标：先算Recall=1/2，再算IDCG=1+1/log2(3)，NDCG约0.613147。返回列表只有[1]时，相关集仍为{1,3}，IDCG不应减少为1。

## 完成后的真实运行

1. 定向测试逐组通过，随后 `uv run --locked pytest -m learning --tb=short`。
2. 从根目录复制公共配置为被忽略的 `configs/small.local.yaml`，只把dataset.name改为ml-latest-small；root仍使用环境变量。
3. 在backend执行 `uv run --locked python -m moviereclab.cli prepare --config ../configs/small.local.yaml`。
4. small成功后执行 `uv run --locked python -m moviereclab.cli prepare`，读取1M。
5. 检查产物根目录runs中的质量报告、边界、映射与manifest；数据问题需先审查，不应直接删行绕过。
6. 更新私人今日清单中的实际结果、耗时和未通过项。所有学习测试通过也不能替代实际1M运行。

## 今天需要能回答

- 为什么最大MovieID不等于电影数量？
- 为什么同秒不能为了凑比例拆开？
- 为什么不能用全量数据热度预测历史？
- B/C/D新电影为什么不直接加入I_A？
- 为什么无相关集是NA，而不是零分？
- 为什么NDCG的理想分母不随返回短列表缩小？
