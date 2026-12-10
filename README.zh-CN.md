# riskill · 量化风险管理

[English](README.md) · **简体中文**

**杜克大学 FinTech 545** · 罗沛霖（Peilin Luo）

我把课程中实现的定价、模拟与组合风险模型整理成了 Python 库 `riskill`。下面三个案例可以直接查看模型如何应用于具体问题。

| 案例 | 关注的问题 | 查看分析 |
| --- | --- | --- |
| **期权组合估值** | 用 AR(1) 模拟 AAPL 未来十天的收益，再对期权组合重新估值。 | [报告](Week06/Week6Project_Peilin.pdf) · [Notebook](Week06/w6solutions.ipynb) |
| **投资组合优化** | 根据预期收益和协方差构建有效前沿，比较不同目标收益下的组合风险。 | [报告](Week07/Week7Project_Peilin.pdf) · [Notebook](Week07/w7solutions.ipynb) |
| **分散化与尾部风险** | 分别估计单项资产、两项资产组合及完整组合的 VaR，观察分散化的影响。 | [报告](Final/Final_Solution_Peilin_Luo.pdf) · [Notebook](Final/Final_Solution.ipynb) |

## 功能

| 模块 | 内容 |
| --- | --- |
| [`covmatrix`](risk_mgt_lib/riskill/covmatrix.py) | 指数加权协方差与相关系数矩阵；含缺失值的协方差估计 |
| [`to_psd`](risk_mgt_lib/riskill/to_psd.py) | 近似半正定矩阵修正（`near_psd`）与 Higham 方法 |
| [`sim`](risk_mgt_lib/riskill/sim.py) | Cholesky 与 PCA 模拟；t 边缘分布的高斯 Copula |
| [`fitted_model`](risk_mgt_lib/riskill/fitted_model.py) | OLS 回归与 t 分布误差回归（极大似然估计） |
| [`risk`](risk_mgt_lib/riskill/risk.py) | VaR 与预期尾部损失（ES）：正态、t 分布、AR(1)、历史模拟与蒙特卡洛模拟 |
| [`option`](risk_mgt_lib/riskill/option.py) | 广义 Black-Scholes-Merton（欧式）、二叉树（美式，支持离散股利）、隐含波动率、Greeks |
| [`portfolio`](risk_mgt_lib/riskill/portfolio.py) | 均值-方差与夏普比率优化、风险平价（波动率与 ES）、收益与风险归因（含因子归因） |

## 安装

```bash
git clone https://github.com/Peilin200010/Peilin545.git
cd Peilin545
python -m pip install ./risk_mgt_lib
```

依赖：NumPy、pandas、SciPy、statsmodels。

## 快速开始

```python
import numpy as np
import pandas as pd
from riskill.option import gbsm, bt_american, find_iv, Greeks
from riskill.risk import BySim

# 期权定价（持有成本 b = rf 表示无股利）
S, K, T, rf, vol = 100, 100, 0.5, 0.05, 0.2
call = gbsm(True, S, K, T, rf, rf, vol)               # 欧式看涨期权
put = bt_american(False, S, K, T, rf, rf, vol, 200)   # 美式看跌期权，200 步
iv = find_iv(True, S, K, T, rf, rf, call)             # 隐含波动率
delta = Greeks(True, S, K, T, rf, rf, vol).delta()

print(f"看涨期权: {call:.2f}, 看跌期权: {put:.2f}, 隐含波动率: {iv:.1%}")

# 投资组合 VaR / ES，以美元计（模拟数据）
rng = np.random.default_rng(0)
prices = pd.DataFrame(
    100 * np.cumprod(1 + rng.normal(0, 0.01, (250, 2)), axis=0),
    columns=["AAPL", "MSFT"],
)
prices.insert(0, "Date", pd.date_range("2022-01-03", periods=250, freq="B"))
var, es = BySim.portfolio_VaR_ES(prices, {"AAPL": 100, "MSFT": 50}, model="H")
```

VaR 与 ES 以正数表示损失，默认 `alpha = 0.05`。

## 目录结构

```
risk_mgt_lib/
  riskill/    库源码
  tests/      单元测试
Week02/ - Week07/   每周作业
Final/              期末考试 / 项目
```
