# riskill

`riskill` is a Python library for derivatives pricing, portfolio optimization, and risk measurement. Peilin Luo developed it for Duke University's FinTech 545 course in Quantitative Risk Management. The [project overview](../README.md) links to notebooks and reports that apply the library to market data.

## Installation

From the repository root, install the local package into your Python environment.

```bash
python -m pip install ./risk_mgt_lib
```

## Example

Price a six-month European call on a stock that pays no dividends. The stock price and strike are both $100, the annual risk-free rate is 5%, and annualized volatility is 20%. For this stock, the cost of carry equals the risk-free rate.

```python
from riskill.option import gbsm

price = gbsm(
    call=True,
    underlying=100,
    strike=100,
    ttm=0.5,
    rf=0.05,
    b=0.05,
    ivol=0.20,
)
print(f"Call price: ${price:.2f}")  # Call price: $6.89
```

## Modules

| Module | Functionality |
| --- | --- |
| [option](riskill/option.py) | European and American option pricing, implied volatility, and Greeks |
| [risk](riskill/risk.py) | Value at Risk (VaR) and Expected Shortfall (ES) estimation |
| [portfolio](riskill/portfolio.py) | Mean-variance optimization, risk parity, and performance attribution |
| [covmatrix](riskill/covmatrix.py) | Covariance and correlation estimation with exponential weighting |
| [to_psd](riskill/to_psd.py) | Repair of covariance and correlation matrices to restore positive semidefiniteness |
| [sim](riskill/sim.py) | Cholesky, principal component, and Gaussian copula simulation |
| [fitted_model](riskill/fitted_model.py) | Ordinary least squares and regression with Student-t errors |
