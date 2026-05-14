"""Quick deterministic arbitrage check on top-of-book prices."""
from __future__ import annotations

from dataclasses import dataclass

from .book import Ladder


@dataclass
class ArbCheck:
    n_outcomes: int
    sum_yes_ask: float
    sum_no_ask: float
    yes_arb_edge: float  # > 0 if buying YES on all is risk-free per $1 unit
    no_arb_edge: float   # > 0 if buying NO on all is risk-free
    verdict: str


def check_arb(yes_ladders: list[Ladder], no_ladders: list[Ladder]) -> ArbCheck:
    """For a mutually-exclusive event with N child markets.

    Pure arb conditions (top-of-book, ignoring depth & fees):
      Σ best_ask(YES_i) < 1            → bet YES on all, win $1
      Σ best_ask(NO_i)  < N - 1        → bet NO on all, win $(N-1)
    Tolerant of missing asks: reports each side independently.
    """
    n = len(yes_ladders)
    yes_asks = [l.best_ask for l in yes_ladders]
    no_asks = [l.best_ask for l in no_ladders]

    yes_available = all(a is not None for a in yes_asks)
    no_available = all(a is not None for a in no_asks)

    sy = float(sum(a for a in yes_asks if a is not None))
    sn = float(sum(a for a in no_asks if a is not None))
    yes_edge = (1.0 - sy) if yes_available else float("nan")
    no_edge = ((n - 1) - sn) if no_available else float("nan")

    flags: list[str] = []
    if yes_available and yes_edge > 0:
        flags.append("yes-arb")
    if no_available and no_edge > 0:
        flags.append("no-arb")
    if not flags:
        miss_y = sum(1 for a in yes_asks if a is None)
        miss_n = sum(1 for a in no_asks if a is None)
        parts = []
        if miss_y:
            parts.append(f"YES side missing on {miss_y} legs")
        if miss_n:
            parts.append(f"NO side missing on {miss_n} legs")
        if not parts:
            parts.append("no-arb-detected")
        flags = parts
    return ArbCheck(n, sy, sn, yes_edge, no_edge, " | ".join(flags))
