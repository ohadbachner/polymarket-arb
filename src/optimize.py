"""cvxpy optimizers.

Two modes:
  - maximin_arb: max guaranteed profit across outcomes, respecting per-level depth.
  - kelly: max expected log-wealth given a probability vector over outcomes.

Both operate on a 'Leg' abstraction so we can mix YES and NO legs across child
markets of a mutually-exclusive event.
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from .book import Ladder


@dataclass
class Leg:
    """A single buy leg: a token's ask ladder, plus which outcome(s) it pays in."""
    name: str
    side: str           # 'YES' or 'NO'
    outcome_idx: int    # which child-market this leg belongs to
    ladder: Ladder

    def prices(self) -> np.ndarray:
        return np.array([l.price for l in self.ladder.levels], dtype=float)

    def sizes(self) -> np.ndarray:
        return np.array([l.size for l in self.ladder.levels], dtype=float)


def _payout_matrix(legs: list[Leg], n_outcomes: int) -> np.ndarray:
    """P[omega, l] = 1 if leg l pays $1 when outcome omega wins, else 0."""
    P = np.zeros((n_outcomes, len(legs)))
    for l_idx, leg in enumerate(legs):
        if leg.side == "YES":
            P[leg.outcome_idx, l_idx] = 1.0
        elif leg.side == "NO":
            P[:, l_idx] = 1.0
            P[leg.outcome_idx, l_idx] = 0.0
        else:
            raise ValueError(f"Unknown side: {leg.side}")
    return P


@dataclass
class ArbSolution:
    status: str
    shares_per_leg: list[float]                 # total shares per leg
    fills_per_level: list[list[float]]          # per-leg, per-level shares bought
    cost: float
    worst_profit: float
    payout_by_outcome: list[float]
    profit_by_outcome: list[float]


def solve_maximin_arb(
    legs: list[Leg],
    n_outcomes: int,
    budget: float,
    fee: float = 0.02,
) -> ArbSolution:
    """Maximize the worst-case (over outcomes) profit.

    Variables y[l][k] >= 0 are shares bought at level k of leg l, bounded by depth.
    Cost = sum_{l,k} price_{l,k} * y_{l,k}.
    Gross payout in outcome omega = sum_l P[omega, l] * (sum_k y_{l,k}).
    Net payout = (1 - fee) * gross (fee modeled on gross winnings).
    Profit_omega = net_payout_omega - cost. Maximize t s.t. profit_omega >= t.
    """
    if not legs:
        raise ValueError("No legs provided")
    P = _payout_matrix(legs, n_outcomes)

    y_vars: list[cp.Variable | None] = []
    constraints: list = []
    cost_expr: cp.Expression = cp.Constant(0.0)
    total_shares: list[cp.Expression] = []
    for leg in legs:
        prices = leg.prices()
        sizes = leg.sizes()
        if len(prices) == 0:
            y_vars.append(None)
            total_shares.append(cp.Constant(0.0))
            continue
        y = cp.Variable(len(prices), nonneg=True)
        y_vars.append(y)
        constraints.append(y <= sizes)
        cost_expr = cost_expr + prices @ y
        total_shares.append(cp.sum(y))

    constraints.append(cost_expr <= budget)

    t = cp.Variable()
    gross = [sum(P[omega, l] * total_shares[l] for l in range(len(legs)))
             for omega in range(n_outcomes)]
    for omega in range(n_outcomes):
        net = (1.0 - fee) * gross[omega]
        constraints.append(net - cost_expr >= t)

    prob = cp.Problem(cp.Maximize(t), constraints)
    prob.solve()

    shares = [
        (float(cp.sum(y).value) if y is not None else 0.0) for y in y_vars
    ]
    fills = [
        ([float(v) for v in y.value.tolist()] if y is not None else [])
        for y in y_vars
    ]
    cost = float(cost_expr.value) if cost_expr.value is not None else 0.0
    payouts = []
    profits = []
    for omega in range(n_outcomes):
        g = sum(P[omega, l] * shares[l] for l in range(len(legs)))
        net = (1.0 - fee) * g
        payouts.append(float(g))
        profits.append(float(net - cost))

    return ArbSolution(
        status=prob.status,
        shares_per_leg=shares,
        fills_per_level=fills,
        cost=cost,
        worst_profit=float(t.value) if t.value is not None else float("nan"),
        payout_by_outcome=payouts,
        profit_by_outcome=profits,
    )


@dataclass
class KellySolution:
    status: str
    shares_per_leg: list[float]
    fills_per_level: list[list[float]]
    cost: float
    expected_log_wealth: float
    expected_profit: float


def solve_kelly(
    legs: list[Leg],
    n_outcomes: int,
    probs: np.ndarray,
    bankroll: float,
    fee: float = 0.02,
    max_bet_fraction: float = 1.0,
) -> KellySolution:
    """Maximize E[log(wealth)] over outcomes given a probability vector.

    Wealth in outcome omega = bankroll - cost + (1 - fee) * gross_payout_omega.
    Equivalent to a concave program; cvxpy solves with ECOS/SCS.
    """
    if not legs:
        raise ValueError("No legs provided")
    if abs(probs.sum() - 1.0) > 1e-6:
        raise ValueError(f"probs must sum to 1, got {probs.sum()}")
    P = _payout_matrix(legs, n_outcomes)

    y_vars: list[cp.Variable | None] = []
    constraints: list = []
    cost_expr: cp.Expression = cp.Constant(0.0)
    total_shares: list[cp.Expression] = []
    for leg in legs:
        prices = leg.prices()
        sizes = leg.sizes()
        if len(prices) == 0:
            y_vars.append(None)
            total_shares.append(cp.Constant(0.0))
            continue
        y = cp.Variable(len(prices), nonneg=True)
        y_vars.append(y)
        constraints.append(y <= sizes)
        cost_expr = cost_expr + prices @ y
        total_shares.append(cp.sum(y))

    constraints.append(cost_expr <= bankroll * max_bet_fraction)

    wealth = []
    for omega in range(n_outcomes):
        gross = sum(P[omega, l] * total_shares[l] for l in range(len(legs)))
        wealth.append(bankroll - cost_expr + (1.0 - fee) * gross)

    objective = sum(probs[omega] * cp.log(wealth[omega]) for omega in range(n_outcomes))
    prob = cp.Problem(cp.Maximize(objective), constraints)
    prob.solve()

    shares = [
        (float(cp.sum(y).value) if y is not None else 0.0) for y in y_vars
    ]
    fills = [
        ([float(v) for v in y.value.tolist()] if y is not None else [])
        for y in y_vars
    ]
    cost = float(cost_expr.value) if cost_expr.value is not None else 0.0
    exp_profit = 0.0
    for omega in range(n_outcomes):
        g = sum(P[omega, l] * shares[l] for l in range(len(legs)))
        exp_profit += probs[omega] * ((1.0 - fee) * g - cost)

    return KellySolution(
        status=prob.status,
        shares_per_leg=shares,
        fills_per_level=fills,
        cost=cost,
        expected_log_wealth=float(prob.value) if prob.value is not None else float("nan"),
        expected_profit=float(exp_profit),
    )
