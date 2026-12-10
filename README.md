# riskill · Quantitative Risk Management

**English** · [简体中文](README.zh-CN.md)

**Duke University · FinTech 545** · Peilin Luo

I built `riskill` from the pricing, simulation, and portfolio risk models I implemented for FinTech 545. Three worked examples show how the models fit together.

| Case study | What the analysis does | Explore |
| --- | --- | --- |
| **Repricing an options portfolio** | Simulates ten days of AAPL returns with an AR(1) model and reprices the options portfolio. | [Report](Week06/Week6Project_Peilin.pdf) · [Notebook](Week06/w6solutions.ipynb) |
| **Tracing the efficient frontier** | Uses expected returns and covariance to compare portfolio risk across target returns. | [Report](Week07/Week7Project_Peilin.pdf) · [Notebook](Week07/w7solutions.ipynb) |
| **Measuring diversification** | Estimates VaR for individual assets, pairs, and the full portfolio to examine how diversification affects tail risk. | [Report](Final/Final_Solution_Peilin_Luo.pdf) · [Notebook](Final/Final_Solution.ipynb) |

## Features

| Module | What it covers |
| --- | --- |
| [`covmatrix`](risk_mgt_lib/riskill/covmatrix.py) | Exponentially weighted covariance and correlation; covariance with missing data |
| [`to_psd`](risk_mgt_lib/riskill/to_psd.py) | Nearest PSD matrix (`near_psd`) and Higham's method |
| [`sim`](risk_mgt_lib/riskill/sim.py) | Cholesky and PCA simulation; Gaussian copula with Student-t marginals |
| [`fitted_model`](risk_mgt_lib/riskill/fitted_model.py) | OLS and regression with Student-t errors (MLE) |
| [`risk`](risk_mgt_lib/riskill/risk.py) | VaR and Expected Shortfall: normal, Student-t, AR(1), historical and Monte Carlo |
| [`option`](risk_mgt_lib/riskill/option.py) | Generalized Black-Scholes-Merton (European), binomial trees (American, with discrete dividends), implied volatility, Greeks |
| [`portfolio`](risk_mgt_lib/riskill/portfolio.py) | Mean-variance and Sharpe optimization, risk parity (volatility and ES), return and risk attribution (including factor-based) |

## Installation

```bash
git clone https://github.com/Peilin200010/Peilin545.git
cd Peilin545
python -m pip install ./risk_mgt_lib
```

Dependencies: NumPy, pandas, SciPy, statsmodels.

## Quick Start

```python
import numpy as np
import pandas as pd
from riskill.option import gbsm, bt_american, find_iv, Greeks
from riskill.risk import BySim

# Option pricing (cost of carry b = rf: no dividends)
S, K, T, rf, vol = 100, 100, 0.5, 0.05, 0.2
call = gbsm(True, S, K, T, rf, rf, vol)               # European call
put = bt_american(False, S, K, T, rf, rf, vol, 200)   # American put, 200 steps
iv = find_iv(True, S, K, T, rf, rf, call)             # implied volatility
delta = Greeks(True, S, K, T, rf, rf, vol).delta()

print(f"Call: {call:.2f}, put: {put:.2f}, implied volatility: {iv:.1%}")

# Portfolio VaR / ES in dollars (simulated data)
rng = np.random.default_rng(0)
prices = pd.DataFrame(
    100 * np.cumprod(1 + rng.normal(0, 0.01, (250, 2)), axis=0),
    columns=["AAPL", "MSFT"],
)
prices.insert(0, "Date", pd.date_range("2022-01-03", periods=250, freq="B"))
var, es = BySim.portfolio_VaR_ES(prices, {"AAPL": 100, "MSFT": 50}, model="H")
```

VaR and ES are reported as positive losses at `alpha = 0.05` by default.

## Repository Structure

```
risk_mgt_lib/
  riskill/    library source
  tests/      unit tests
Week02/ - Week07/   weekly assignments
Final/              final exam / project
```
