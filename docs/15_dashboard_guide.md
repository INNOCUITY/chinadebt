# Dashboard 使用指南

## 本项目已配置环境

在 VS Code 打开项目文件夹，再用“终端 → 新建终端”，确认当前目录是项目根目录，运行：

```bash
make serve
```

浏览器打开 **http://127.0.0.1:8501**。服务默认只监听本机。终端需保持运行；停止时在该终端按 `Ctrl+C`。再次使用时重新运行同一命令。

若 8501 被占用，用 `make serve PORT=8502`，打开 **http://127.0.0.1:8502**。不要为了展示而改成监听公网地址。

## 新电脑或首次克隆

推荐独立 Python 3.11 环境，仅展示时安装 dashboard 依赖即可：

```bash
git clone https://github.com/INNOCUITY/chinadebt.git
cd chinadebt
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[dashboard]'
make serve
```

图表、汇总和报告已随仓库提供；这条启动流程读取归档，不下载原始数据，也不加载训练权重。完整研究运行另见[复现指南](09_reproduction.md)。不要在已有 `.venv` 上反复运行创建命令；缺少 Streamlit 时，在项目目录执行 `.venv/bin/python -m pip install -e '.[dashboard]'`。

## 四页怎么读

- **曲线与数据 / Data**：先看覆盖日期与数据口径；期货价差、资金公告、合同/余额、DR 审计分别展示。`data_gate_passed=false` 表示未准入，HTTP 200 或下载成功本身不代表可训练。
- **基线与回测 / Baselines**：选择 2 lot 主配置，再看 1 lot 敏感性。柱图显示相对同执行带零倾斜的累计成本后净超额；先对齐样本期，再比较模型。CSV 的缺失指标保留空值。
- **RL 与消融 / RL**：查看配对结果和是否达到扩展门槛；下拉菜单选择价值误差、训练净超额、动作概率图。不同窗口、不同状态分布的指标不要混排。
- **风险与验收 / Risk**：风险表来自归档 2020-12-31 组合；检查三套历史账本验收和原计划逐项状态。网页可运行不等于研究全项验收通过。

侧栏“**双语报告 / Reports**”可下载中文/英文 Markdown 报告；基线页和 RL 页可下载相应 CSV。图表来自既有证据，选择执行带不会启动回测或训练。

## 常见情况

- **浏览器打不开**：先看终端是否已打印本地 URL，确认命令没有退出。GitHub README 或 GitHub Pages 不会自动启动 Python/Streamlit；当前交付是本机应用。
- **缺少 streamlit**：使用上面的项目 `.venv/bin/python` 安装，避免把包装到另一个 Python。
- **报告缺失或刚更新源码**：先 `git pull --ff-only` 取得配套文件；已有完整依赖时，运行 `make reproduce` 和 `make delivery-check`。不要通过改写数据散列“修复”不一致。
- **需要任意历史日期**：当前只读界面没有任意日期重算。需先按冻结配置离线生成账本，这项交互能力仍列在验收差距中。
- **需要完整测试**：展示不需要 Torch；`make test-public` 需要开发依赖和 Torch，按[复现指南](09_reproduction.md)配置。

## English quick start

Run `make serve` in the repository root and open `http://127.0.0.1:8501`. Use `PORT=8502` if needed and `Ctrl+C` to stop. The four pages show archived Data, Baselines, RL ablations and Risk/Acceptance. This is a local read-only evidence viewer, not a live trading or training application.
