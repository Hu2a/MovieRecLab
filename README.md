# MovieRecLab

**一条推荐如何产生？一个方案为什么值得发布？**

基于 MovieLens 的传统电影推荐项目，贯通多路召回、RRF融合、LR/LightGBM排序、MMR重排、离线评估与账户反馈。深色电影网站服务用户，浅色分析工作台帮助解释每一次推荐及其选型依据。

[在线 Demo（图文演示）](docs/在线演示.md) · [架构图](#系统架构) · [实验报告](docs/最终实验报告-1m.md) · [本地复现步骤](#本地复现)

![推荐分析工作台](docs/assets/workbench.png)

<details><summary>用户端与诊断、实验截图</summary>

![电影网站](docs/assets/user-home.png)
![推荐诊断](docs/assets/diagnosis.png)
![实验对比](docs/assets/experiments.png)

</details>

## 看什么

- **推荐诊断**：明确的请求ID、画像版本与模型集合；逐片检查来源、路内排名和阶段变化。
- **实验判断**：C选型→冻结→D验证，比较精度、多样性、覆盖率、配对区间与用户分组。
- **反馈闭环**：可见曝光与归因点击、收藏评分、衰减兴趣；区分推理输入更新和模型训练。
- **服务管理**：显式策略发布/回退、模型状态、TMDB本地缓存与人工复核。

## 系统架构

![MovieRecLab 系统架构，包含离线训练和评估、在线推荐、账户反馈与管理工作台](docs/assets/architecture.png)

[架构与接口说明](docs/推荐网站架构.md)

## 历史离线结果

MovieLens 1M：在C上冻结选定RRF，以D作独立验证，1187名合格用户。

| D窗口指标 | 热门基线 | RRF | 相对变化 |
|---|---:|---:|---:|
| Recall@20 | 0.093445 | 0.107178 | +14.70% |
| NDCG@20 | 0.205817 | 0.231371 | +12.42% |

两项用户配对Bootstrap 95%差值区间均为正。以上为历史离线结果，不代表真实线上CTR或商业收益。本轮展示改造保留原算法、源码兼容契约和实验协议，不重新选择D窗口最优方案。

[完整实验报告](docs/最终实验报告-1m.md) · [结果边界与简历表述](docs/简历与面试说明.md)

## 本地复现

以下命令用于 Windows PowerShell。准备 Python 3.12、uv 和 Node.js 22.12 或更高版本。下载 [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)，将 `ml-1m` 目录解压到数据根目录，确保其中有 `movies.dat` 和 `ratings.dat`。

```powershell
Copy-Item .env.example .env
# 编辑 .env，填写 MOVIERECLAB_DATA_ROOT（ml-1m 的上级目录）及 MOVIERECLAB_ARTIFACT_ROOT（可写目录）。
# 如需同步 TMDB 资料，另外填写自己的 Token 和缓存目录。
Push-Location frontend
npm.cmd ci
Pop-Location
Push-Location backend
uv sync --locked --system-certs
./.venv/Scripts/python.exe -m moviereclab.cli prepare
# 将下面的字符串换成 prepare 输出路径的最后一段（运行编号）。
$prepareRun = '填入准备数据的运行编号'
./.venv/Scripts/python.exe -m moviereclab.cli import-movies --prepare-run $prepareRun
Pop-Location
./backend/.venv/Scripts/python.exe ./scripts/finalize-project.py --dataset 1m --prepare-run $prepareRun
./Start-MovieRecLab.ps1
```

收尾脚本依次训练模型、在 C 窗口选型并冻结、在 D 窗口评估，然后发布本机策略。完成后到 `http://127.0.0.1:5173/` 注册普通账户，即可选兴趣、浏览推荐和提交反馈。

当前本机已准备好数据、模型及配置时，双击 `启动MovieRecLab.cmd`，自动打开用户端和管理端。双击 `停止MovieRecLab.cmd` 停止网页服务。管理员需按启动说明初始化，没有公开默认密码。

新环境需自行准备合法数据、填写 `.env`、安装 backend/frontend 依赖，并显式准备、导入数据与训练模型。数据、模型、账户数据库、凭据和本机运行选择不入Git；仓库中的实验快照只含MovieLens汇总结果，无法替代模型包。

- [首次配置与本机启动](docs/本机启动与验收.md)
- [本轮展示改造验收](docs/2026-11-09-展示改造验收.md)
- [7分钟面试演示路线](docs/面试演示路线.md)
- [展示改造设计与页面分工](docs/展示改造设计.md)
- [新旧架构与接口](docs/推荐网站架构.md)
- [历史学习与验收入口](docs/历史学习与验收入口.md)

用户端 `http://127.0.0.1:5173/`，工作台 `/admin`，在同一个React工程内共享FastAPI。侧边栏默认项目总览，独立进入诊断、实验、行为和系统管理。

## 数据与验证

电影基础评分来自 [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)。电影展示资料使用TMDB官方API，本地缓存与人工匹配复核不进入离线训练特征。Token只在本机配置，页面不依赖实时外网下载。

后端检查：在backend执行 `.venv/Scripts/python.exe -m pytest -o addopts= -q`。
前端构建：在frontend执行 `npm.cmd run build`。
真实浏览器验收：根目录执行 `node frontend/scripts/verify-showcase.mjs <仓库外证据绝对目录> 1m`，连接实际API和模型，不模拟推荐结果。

若本机已保存release选择，可执行 `backend/.venv/Scripts/python.exe scripts/export-showcase.py`，校验指定C/D产物的哈希后更新 `frontend/public/evidence.json`。该文件只含历史汇总指标，页面会明确标记来源窗口和运行编号。

## 当前边界

本项目面向本机演示与技术分析，未开展真实公网流量A/B实验。网站统计与调试流量分开；无足够数据时不伪造趋势。完整链路是可选能力，当前发布策略以实时服务配置为准。缺失候选轨迹和资料如实标注，不补造解释。

## 文件整理与完整说明

完整中文说明位于本机 `Plan&Document/README.md`（该目录按现有规则不入 Git）。历史资料见 [历史导航](docs/历史学习与验收入口.md)，维护规则见 [文件管理说明](docs/文件管理说明.md)，当前协议见 [实验协议](docs/实验协议.md)。
