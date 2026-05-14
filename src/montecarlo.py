"""Monte Carlo simulations.

Two flavors:
  - prior_samples: Dirichlet posterior over the true outcome probabilities,
    anchored to market mid-prices with a concentration parameter.
  - simulate_pnl: realized P&L distribution of a chosen allocation, optionally
    with slippage on each leg.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .optimize import Leg, _payout_matrix


def prior_samples(
    market_mids: np.ndarray,
    concentration: float = 50.0,
    n_samples: int = 5000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Dirichlet samples around the implied market probabilities.

    market_mids: implied YES prices for each child outcome (will be normalized).
    concentration: higher → tighter around the market estimate.
    Returns array of shape (n_samples, n_outcomes).
    """
    rng = rng or np.random.default_rng()
    mids = np.maximum(np.asarray(market_mids, dtype=float), 1e-6)
    mids = mids / mids.sum()
    alpha = concentration * mids
    return rng.dirichlet(alpha, size=n_samples)


@dataclass
class PnLStats:
    mean: float
    median: float
    std: float
    p05: float
    p95: float
    win_prob: float
    samples: np.ndarray


def simulate_pnl(
    legs: list[Leg],
    n_outcomes: int,
    shares_per_leg: list[float],
    cost: float,
    outcome_probs: np.ndarray,
    fee: float = 0.02,
    slippage_bps: float = 0.0,
    n_samples: int = 10_000,
    rng: np.random.Generator | None = None,
) -> PnLStats:
    """Simulate realized profit given allocation and a (sample of) probability vector(s).

    outcome_probs: either shape (n_outcomes,) or (M, n_outcomes); we average across rows.
    slippage_bps: per-leg cost is inflated by N(0, sigma) bps; modeled as
      cost' = cost * (1 + slippage_bps/1e4 * |z|).
    """
    rng = rng or np.random.default_rng()
    P = _payout_matrix(legs, n_outcomes)
    shares = np.asarray(shares_per_leg, dtype=float)
    gross_by_outcome = P @ shares  # (n_outcomes,)

    if outcome_probs.ndim == 1:
        prob_rows = outcome_probs[None, :]
    else:
        prob_rows = outcome_probs

    pnl = np.empty(n_samples)
    for i in range(n_samples):
        p = prob_rows[rng.integers(0, len(prob_rows))]
        omega = rng.choice(n_outcomes, p=p)
        gross = gross_by_outcome[omega]
        slip_mult = 1.0
        if slippage_bps > 0:
            slip_mult = 1.0 + (slippage_bps / 1e4) * abs(rng.standard_normal())
        realized_cost = cost * slip_mult
        pnl[i] = (1.0 - fee) * gross - realized_cost

    return PnLStats(
        mean=float(pnl.mean()),
        median=float(np.median(pnl)),
        std=float(pnl.std()),
        p05=float(np.percentile(pnl, 5)),
        p95=float(np.percentile(pnl, 95)),
        win_prob=float((pnl > 0).mean()),
        samples=pnl,
    )
