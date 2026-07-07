# Kou Jump-Diffusion Option Pricing

Python implementation of the **Kou (2002) double-exponential jump-diffusion model** — a model that captures the fat tails and volatility smile that Black-Scholes misses, while still admitting closed-form option prices.

Built as part of my MSc in Finance (Financial Markets Track) at ESSEC Business School.

## What's inside

| File | Description |
|---|---|
| [`kou_model.py`](kou_model.py) | The model: Monte Carlo simulation, closed-form European call/put pricing via the Hh-function series solution, and jump-parameter estimation from historical returns |
| [`kou_pricing_demo.ipynb`](kou_pricing_demo.ipynb) | Walkthrough notebook: simulation validated against theoretical moments, pricing examples, calibration on real AAPL data, and model-vs-market price comparison |
| [`dashboard.py`](dashboard.py) | Interactive Tkinter app: enter a ticker, expiry, and strike — it fetches live market data, calibrates the model, and compares the Kou price to the market quote |

## Highlights

- **Closed-form pricing** — the full Kou (2002) series solution (Hh, P, Q, Pi, I functions), pricing options in milliseconds with no simulation, verified against put-call parity to machine precision
- **Validated simulation** — vectorized NumPy Monte Carlo whose sample moments converge to the model's theoretical expectation and variance
- **Real-data calibration** — jump intensity and double-exponential parameters estimated from historical log returns via a threshold estimator, then benchmarked against live option quotes

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook kou_pricing_demo.ipynb   # the full walkthrough
python dashboard.py                        # the interactive pricer
```

Minimal usage:

```python
from kou_model import kou_european_call

price = kou_european_call(
    s0=100, k=98, t=0.5,        # spot, strike, maturity (years)
    r=0.05, delta=0.0,          # risk-free rate, dividend yield
    sigma=0.16,                 # diffusion volatility
    lambd=1.0, p=0.4,           # jump intensity, up-jump probability
    eta1=10, eta2=5)            # up / down jump rates
# 9.1473
```

## Model background

Under Kou (2002), the log return follows

```
dX = (μ − σ²/2) dt + σ dW + Z dN
```

where `N` is a Poisson process and jump sizes `Z` are asymmetric double-exponential: upward with probability `p` and rate `η₁`, downward with rate `η₂`. The double-exponential distribution's memorylessness is what makes closed-form solutions possible — not just for European options, but also for barriers and lookbacks.

**Reference:** Kou, S.G. (2002). *A Jump-Diffusion Model for Option Pricing*. Management Science, 48(8), 1086–1101.

## Possible improvements

- Risk-neutral calibration: fit parameters by minimizing pricing errors against the observed option chain, rather than estimating from historical returns
- Maximum-likelihood estimation of jump parameters on the full mixture density
- Analytical Greeks from the series solution
- Barrier and lookback option pricing
