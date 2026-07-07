"""
Kou (2002) double-exponential jump-diffusion model.

Implements:
- Monte Carlo simulation of the Kou jump-diffusion process
- Closed-form pricing of European calls and puts via the Hh-function
  series solution from Kou (2002), "A Jump-Diffusion Model for Option
  Pricing", Management Science 48(8)
- Estimation of jump parameters from historical log returns

Author: Ana (github.com/Ana-stesiia)
"""

import math

import numpy as np
import pandas as pd
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Monte Carlo simulation
# ---------------------------------------------------------------------------

class KouJumpDiffusionProcess:
    """Simulates the log-return process of the Kou jump-diffusion model:

        dX_t = (mu - sigma^2 / 2) dt + sigma dW_t + Z dN_t

    where N is a Poisson process with intensity ``lambda_n`` and the
    jump sizes Z follow an asymmetric double-exponential distribution
    (upward with probability p and rate eta1, downward with rate eta2).

    Parameters
    ----------
    mu : float
        Drift of the diffusion component (annualized).
    sigma : float
        Volatility of the diffusion component (annualized).
    lambda_n : float
        Intensity of the Poisson jump-arrival process (jumps per year).
    eta1 : float
        Rate of the exponential distribution of upward jumps (eta1 > 1).
    eta2 : float
        Rate of the exponential distribution of downward jumps (eta2 > 0).
    p : float
        Probability that a jump is upward (0 <= p <= 1).
    n_paths : int
        Number of simulated paths.
    n_steps : int
        Number of time steps per path.
    horizon : float
        Simulation horizon in years.
    s0 : float
        Starting value of the process.
    """

    def __init__(self, mu, sigma, lambda_n, eta1, eta2, p,
                 n_paths, n_steps, horizon, s0):
        self.mu = mu
        self.sigma = sigma
        self.lambda_n = lambda_n
        self.eta1 = eta1
        self.eta2 = eta2
        self.p = p
        self.n_paths = n_paths
        self.n_steps = n_steps
        self.horizon = horizon
        self.s0 = s0
        self.dt = horizon / n_steps
        self.time_grid = np.linspace(0.0, horizon, n_steps + 1)

    def get_paths(self, seed=None):
        """Simulate paths. Returns an array of shape (n_steps + 1, n_paths)."""
        rng = np.random.default_rng(seed)

        # Diffusion increments
        dx = ((self.mu - 0.5 * self.sigma ** 2) * self.dt
              + self.sigma * np.sqrt(self.dt)
              * rng.standard_normal((self.n_steps, self.n_paths)))

        # Poisson jump counts per step
        dp = rng.poisson(self.lambda_n * self.dt,
                         (self.n_steps, self.n_paths))

        # Double-exponential jump sizes via inverse-CDF sampling (vectorized)
        u = rng.uniform(0.0, 1.0, (self.n_steps, self.n_paths))
        z = np.where(
            u >= self.p,
            (-1.0 / self.eta1) * np.log((1.0 - u) / self.p),
            (1.0 / self.eta2) * np.log(u / (1.0 - self.p)),
        )

        dj = z * dp
        ds = np.vstack([np.full((1, self.n_paths), self.s0), dx + dj])
        return np.cumsum(ds, axis=0)

    def get_expectation(self):
        """Expected value of the process along the time grid."""
        drift = (self.mu - 0.5 * self.sigma ** 2
                 + self.lambda_n * (self.p / self.eta1
                                    - (1.0 - self.p) / self.eta2))
        return drift * self.time_grid + self.s0

    def get_variance(self):
        """Variance of the process along the time grid."""
        var_rate = (self.sigma ** 2
                    + 2.0 * self.lambda_n * (self.p / self.eta1 ** 2
                                             + (1.0 - self.p) / self.eta2 ** 2))
        return var_rate * self.time_grid


# ---------------------------------------------------------------------------
# Closed-form European option pricing — Kou (2002) series solution
# ---------------------------------------------------------------------------

def _hh(n, x):
    """Hh functions computed by the recursion in Kou (2002), Appendix B."""
    if n == -1:
        return math.sqrt(2.0 * math.pi) * norm.pdf(x)
    if n == 0:
        return math.sqrt(2.0 * math.pi) * norm.cdf(-x)
    v = [0.0] * (n + 2)
    v[0] = math.sqrt(2.0 * math.pi) * norm.pdf(x)
    v[1] = math.sqrt(2.0 * math.pi) * norm.cdf(-x)
    for i in range(2, n + 2):
        v[i] = (v[i - 2] - x * v[i - 1]) / (i - 1)
    return v[n + 1]


def _p_coeff(n, k, p, q, eta1, eta2):
    """P_{n,k} coefficients (probability weights for upward overshoot)."""
    if k == n:
        return p ** n
    total = 0.0
    for i in range(k, n):
        total += (p ** i * q ** (n - i)
                  * math.comb(n - k - 1, i - k) * math.comb(n, i)
                  * (eta1 / (eta1 + eta2)) ** (i - k)
                  * (eta2 / (eta1 + eta2)) ** (n - i))
    return total


def _q_coeff(n, k, p, q, eta1, eta2):
    """Q_{n,k} coefficients (probability weights for downward overshoot)."""
    if k == n:
        return q ** n
    total = 0.0
    for i in range(k, n):
        total += (q ** i * p ** (n - i)
                  * math.comb(n - k - 1, i - k) * math.comb(n, i)
                  * (eta2 / (eta1 + eta2)) ** (i - k)
                  * (eta1 / (eta1 + eta2)) ** (n - i))
    return total


def _pi_poisson(n, lambd, t):
    """Poisson probability of n jumps over horizon t."""
    return math.exp(-lambd * t) * (lambd * t) ** n / math.factorial(n)


def _i_integral(n, h, alpha, beta, delta):
    """I_n integrals expressed through Hh functions, Kou (2002) Appendix B."""
    total = 0.0
    for i in range(1, n + 2):
        total += (beta / alpha) ** (n - (i - 1)) * _hh(i - 1, beta * h - delta)

    if beta > 0 and alpha != 0:
        return (-(math.exp(alpha * h) / alpha) * total
                + (beta / alpha) ** (n + 1)
                * (math.sqrt(2.0 * math.pi) / beta)
                * math.exp(alpha * delta / beta + alpha ** 2 / (2.0 * beta ** 2))
                * norm.cdf(-beta * h + delta + alpha / beta))
    if beta < 0 and alpha < 0:
        return (-(math.exp(alpha * h) / alpha) * total
                - (beta / alpha) ** (n + 1)
                * (math.sqrt(2.0 * math.pi) / beta)
                * math.exp(alpha * delta / beta + alpha ** 2 / (2.0 * beta ** 2))
                * norm.cdf(beta * h - delta - alpha / beta))
    if beta > 0 and alpha == 0:
        return (1.0 / beta) * _hh(n + 1, beta * h - delta)
    if beta == 0 and alpha < 0:
        return _hh(n, -delta) * math.exp(alpha * h)
    return 0.0


# Kou (2002, p. 1094): the first 10-15 terms of the series suffice
# for most applications.
_N_SERIES_TERMS = 15


def kou_european_call(s0, k, t, r, delta, sigma, lambd, p, eta1, eta2):
    """Price of a European call under the Kou model (closed-form series).

    Parameters
    ----------
    s0 : float          Spot price.
    k : float           Strike.
    t : float           Time to maturity in years.
    r : float           Risk-free rate (continuously compounded).
    delta : float       Continuous dividend yield.
    sigma : float       Diffusion volatility.
    lambd : float       Jump intensity.
    p : float           Probability of an upward jump.
    eta1, eta2 : float  Rates of upward / downward exponential jump sizes.
    """
    q = 1.0 - p
    zeta = p * eta1 / (eta1 - 1.0) + q * eta2 / (eta2 + 1.0) - 1.0

    b_plus = ((math.log(s0 / k)
               + (r - delta + sigma ** 2 / 2.0 - lambd * zeta) * t)
              / (sigma * math.sqrt(t)))
    b_minus = ((math.log(s0 / k)
                + (r - delta - sigma ** 2 / 2.0 - lambd * zeta) * t)
               / (sigma * math.sqrt(t)))
    h = math.log(k / s0) + (lambd * zeta - r + delta + sigma ** 2 / 2.0) * t

    d1 = (math.exp((sigma * eta1) ** 2 * t / 2.0)
          / (sigma * math.sqrt(2.0 * math.pi * t)))
    d2 = (math.exp((sigma * eta2) ** 2 * t / 2.0)
          / (sigma * math.sqrt(2.0 * math.pi * t)))
    a1 = math.exp(-(delta + lambd * zeta + sigma ** 2 / 2.0) * t) * d1
    a2 = math.exp(-(delta + lambd * zeta + sigma ** 2 / 2.0) * t) * d2

    sqrt_t = sigma * math.sqrt(t)

    sum_p1 = sum_p2 = sum_p3 = sum_p4 = 0.0
    for n in range(1, _N_SERIES_TERMS + 1):
        s1 = s2 = s3 = s4 = 0.0
        for j in range(1, n + 1):
            pc = _p_coeff(n, j, p, q, eta1, eta2) * (sqrt_t * eta1) ** j
            qc = _q_coeff(n, j, p, q, eta1, eta2) * (sqrt_t * eta2) ** j
            s1 += pc * _i_integral(j - 1, h, 1.0 - eta1, -1.0 / sqrt_t,
                                   -sqrt_t * eta1)
            s2 += pc * _i_integral(j - 1, h, -eta1, -1.0 / sqrt_t,
                                   -sqrt_t * eta1)
            s3 += qc * _i_integral(j - 1, h, 1.0 + eta2, 1.0 / sqrt_t,
                                   -sqrt_t * eta2)
            s4 += qc * _i_integral(j - 1, h, eta2, 1.0 / sqrt_t,
                                   -sqrt_t * eta2)
        pi_n = _pi_poisson(n, lambd, t)
        sum_p1 += pi_n * s1
        sum_p2 += pi_n * s2
        sum_p3 += pi_n * s3
        sum_p4 += pi_n * s4

    p1 = s0 * a1 * sum_p1
    p2 = k * math.exp(-r * t) * d1 * sum_p2
    p3 = s0 * a2 * sum_p3
    p4 = k * math.exp(-r * t) * d2 * sum_p4
    p5 = _pi_poisson(0, lambd, t) * (
        s0 * math.exp(-(delta + lambd * zeta) * t) * norm.cdf(b_plus)
        - k * math.exp(-r * t) * norm.cdf(b_minus))

    return p1 - p2 + p3 - p4 + p5


def kou_european_put(s0, k, t, r, delta, sigma, lambd, p, eta1, eta2):
    """Price of a European put via put-call parity (dividend-adjusted)."""
    call = kou_european_call(s0, k, t, r, delta, sigma, lambd, p, eta1, eta2)
    return call + k * math.exp(-r * t) - s0 * math.exp(-delta * t)


# ---------------------------------------------------------------------------
# Parameter estimation from historical returns
# ---------------------------------------------------------------------------

def estimate_jump_parameters(log_returns, threshold_std=2.0,
                             trading_days=252):
    """Estimate Kou jump parameters from a series of daily log returns.

    Returns whose absolute value exceeds ``threshold_std`` standard
    deviations are classified as jumps; the rest as diffusion.

    Parameters
    ----------
    log_returns : pandas.Series
        Daily log returns (NaNs are dropped).
    threshold_std : float
        Jump-detection threshold in standard deviations.
    trading_days : int
        Trading days per year used for annualization.

    Returns
    -------
    dict with keys: lambda (annualized jump intensity), p, eta1, eta2,
    mu (annualized mean), sigma (annualized volatility of all returns).
    """
    log_returns = pd.Series(log_returns).dropna()
    std_dev = log_returns.std()
    threshold = threshold_std * std_dev

    jumps = log_returns[np.abs(log_returns) > threshold]
    up_jumps = jumps[jumps > 0]
    down_jumps = jumps[jumps < 0]

    lambda_daily = len(jumps) / len(log_returns)
    return {
        "lambda": lambda_daily * trading_days,
        "p": len(up_jumps) / len(jumps) if len(jumps) > 0 else 0.0,
        "eta1": 1.0 / up_jumps.mean() if len(up_jumps) > 0 else float("inf"),
        "eta2": 1.0 / (-down_jumps.mean()) if len(down_jumps) > 0 else float("inf"),
        "mu": log_returns.mean() * trading_days,
        "sigma": log_returns.std() * math.sqrt(trading_days),
    }
