# 中国国债量化研究与风险管理

**China Government Bond Research · FICC · Reproducible Evidence**

[![Public evidence and contracts](https://github.com/INNOCUITY/chinadebt/actions/workflows/ci.yml/badge.svg)](https://github.com/INNOCUITY/chinadebt/actions/workflows/ci.yml)

[中文研究报告](reports/zh/final_report.md) · [English report](reports/en/final_report.md) · [Dashboard 使用指南](docs/15_dashboard_guide.md) · [验收差距与收口顺序](docs/14_acceptance_closeout.md) · [复现指南](docs/09_reproduction.md)

从国债曲线、债券定价到固定券账本、交易执行、风险归因，再到机器学习与 PPO 的研究系统。所有策略用同一套成本、结算、换券与风险约束核对，保留失败结果和来源证据。

> **当前状态 · 2026-11-30**
>
> 账本工程与 PPO 训练流程已有验收证据，双语报告及四页 Dashboard 可用。**尚无稳健的成本后超额证据，原计划完整验收仍未完成。** 暂不追加 PPO、不在旧窗口反复调参，保留独立前瞻期。

## 先看结果

- **金融账本**：已归档三套验收 **71/71、92/92、92/92**，涵盖对账、归因、换券与未来扰动；不是本轮重新运行。
- **PPO**：已完成 22 个滚动折、5 个 seed 的评估。同期间、同执行带下，相对零倾斜的累计成本后净超额中位数为 **2 lot −3.93 bp，1 lot −33.31 bp**，非年化。
- **后续研究**：奖励、动作、价值估计等消融未通过扩展门槛；期货新增特征与资金公告五日收益率预测增量也未过门。结果支持暂停原方案追加训练。
- **当前数据审计**：DR001/DR007 近期口径核对通过，完整历史、历史可用时点与修订证据仍未准入。新增公开档案中发现演示数据混入和来源口径错链；**资金压力预测尚未冻结或运行**。[核验记录与替代方向](docs/13_dr_data_audit.md)

![同期间、同执行带的累计成本后净超额](reports/delivery_baselines.png)

图表按执行带分别比较；PPO 展示 seed 分布。完整数值见[统一基线](reports/unified_baselines.csv)，试验范围及未完成项见[RL 消融汇总](reports/rl_ablation.csv)。零倾斜、持续持有与买入持有是不同策略。

## 打开 Dashboard

已经配置好本项目环境时，在项目根目录运行：

```bash
make serve
```

浏览器打开 **http://127.0.0.1:8501**。保持终端运行，用 `Ctrl+C` 停止；端口占用时运行 `make serve PORT=8502`，然后打开对应端口。

首次克隆可用 Python 3.11 创建独立环境：

```bash
git clone https://github.com/INNOCUITY/chinadebt.git
cd chinadebt
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[dashboard]'
make serve
```

界面直接读取仓库里的归档结果。默认只监听本机地址，GitHub 仓库页面本身不会运行 Streamlit。完整启动、停止与排错见[使用指南](docs/15_dashboard_guide.md)。

**左侧四个页面：**

1. **曲线与数据 / Data**：曲线覆盖、期货与资金数据审计、DR 准入状态。
2. **基线与回测 / Baselines**：切换 2/1 lot，查看同口径净超额与成交指标，下载汇总。
3. **RL 与消融 / RL**：训练方案、动作/价值诊断、配对消融和扩展门槛。
4. **风险与验收 / Risk**：风险报告、三套账本验收和原计划未完成项。

Dashboard 当前为**只读研究证据展示**：切换执行带是在查看不同归档，不会实时训练、交易或重算任意日期。原计划的任意日期账本复现仍是缺项。

## 距离完整验收还差什么

当前清单共 14 项：**5 项已有证据、6 项部分完成、3 项暂缓**。这些项目权重不同，不能换算成完成百分比。[逐项状态](reports/acceptance_status.json)

- **研究对照**：SAC、显式风险惩罚及去惩罚对照、RL 去成本训练尚未完成；成本加回诊断不能替代去成本重训。维持训练预算冻结。
- **评估协议**：原年代切分与已执行滚动协议需正式说明差异；随机、持有、规则、ML、RL 的完整五方同样本对照仍缺部分账本。
- **解释与统计**：已有持仓、执行和动作概率诊断；因子回归、状态—动作热图及计入自适应试验选择的 DSR 尚未完整交付，独立前瞻结果尚不存在。
- **复现与展示**：公开报告可离线重建；完整研究需配套原始快照、标签和 checkpoint。任意日期的交互重算尚未接入 Dashboard。

建议先完成不增加训练的协议整理、解释性和复现核对，再决定原计划哪些对照需要补做或正式调整范围。**范围调整须明确记录；负收益结果可以成为研究结论，但不能自动豁免未完成项目。** [收口路线](docs/14_acceptance_closeout.md)

## 复现与检查

```bash
make reproduce       # 从公开汇总重建双语报告和四张 Python 图
make delivery-check  # 核验来源散列及汇总一致性
make lint            # 源码、测试、脚本、Dashboard 的静态检查
make test-public     # 公开契约测试；需另装开发依赖与 Torch
```

公开测试环境安装见[复现指南](docs/09_reproduction.md)。GitHub CI 检查公开契约、四页 Dashboard、lint 和报告漂移；完整真实数据集成与三套金融验收是独立层次。当前本地公开测试基线为 238 项，后续增量以 CI 为准。

`make fetch`、`make pipeline`、`make acceptance*` 属于数据/研究入口，使用前先读冻结配置和复现边界。`make reproduce` 与 `make repro` 不同：前者重建交付材料，后者是原曲线流水线；都不是从零重训全部研究的一键命令。

## 数据与研究边界

- 主数据为中债国债收益率曲线；2026-11-06 的归档实测为 6,204 个交易日、114,779 行。历史覆盖详情见[可得性记录](docs/00_data_feasibility.md)，不把该次快照称作实时行情。
- 个券估值不可得部分采用合成债券；模拟执行不能证明真实个券流动性。
- 旧账本以 FDR007 代理融资利率，**FDR007 不等同于 DR007**。当前尚无准入的新 DR 历史目标集。
- 原始行情、公告快照、标签、模型权重及项目私有配置保存在 Git 忽略目录。公开仓库仅分发代码、规则和派生研究汇总，不包含服务器连接信息或凭据。
- 信号、标准化与选模遵守时间截止；保留失败门槛，前瞻数据不用于选特征、调参或选择研究方向。

## 代码与文档

```text
src/ficc/        数据、曲线、定价、组合账本、回测、风险、ML、RL、报告
config/         金融口径、冻结实验、数据来源和验收规则
scripts/        采集、审计、研究运行与公开报告入口
apps/dashboard/ 四页只读 Streamlit
reports/        派生结果、统一基线、消融、双语报告与 Python 图
tests/          金融契约、时序、防泄漏与工程测试
docs/           计划、方法、审查、复现及数据边界
```

- [项目计划](docs/01_project_plan.md) · [金融惯例](docs/00_market_conventions.md) · [数据字典](docs/02_data_dictionary.md) · [方法论](docs/03_methodology.md)
- [PPO 设计与历次实验](docs/07_ppo_training_design.md) · [研究转向](docs/10_research_pivot.md) · [合同及余额审计](docs/12_funding_contract_audit.md)
- [服务器运行指南](docs/04_server_guide.md) · [归档实跑记录](docs/05_server_execution_20261126.md) · [演示与问答](docs/05_defense_qa.md)
- [代码变更与历史审查](docs/code.md)：保留各轮修复、历史失败与验收证据；首页只展示当前状态。

## English overview

A reproducible Chinese government-bond research system with pricing, whole-lot execution, settlement, financing, risk attribution, ML and PPO in a common ledger. **No robust post-cost alpha has been established.** The read-only dashboard and bilingual evidence reports are available; full original-plan acceptance is incomplete. PPO expansion is paused, and the reserved forward period remains untouched. See the [English report](reports/en/final_report.md) and [reproduction guide](docs/09_reproduction.md).
