"""Read-only wallet tracking via the Polymarket Data API.

Takes a public address only — never asks for a private key. The Data API
returns the user's open positions and aggregated portfolio value.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import api


@dataclass
class Position:
    market_question: str
    outcome: str
    size: float
    avg_price: float
    cur_price: float
    cash_pnl: float
    percent_pnl: float

    @property
    def market_value(self) -> float:
        return self.size * self.cur_price


def normalize_position(raw: dict) -> Position:
    """Map a Data-API position record to our dataclass; tolerant of field naming."""
    g = lambda *keys, default=0.0: next(  # noqa: E731
        (raw[k] for k in keys if k in raw and raw[k] is not None), default
    )
    return Position(
        market_question=str(g("title", "question", "market", default="")),
        outcome=str(g("outcome", "outcomeName", default="")),
        size=float(g("size", "shares", default=0.0)),
        avg_price=float(g("avgPrice", "averagePrice", default=0.0)),
        cur_price=float(g("curPrice", "currentPrice", "price", default=0.0)),
        cash_pnl=float(g("cashPnl", "cashPnL", "pnl", default=0.0)),
        percent_pnl=float(g("percentPnl", "percentPnL", default=0.0)),
    )


def get_positions(address: str) -> list[Position]:
    raw = api.fetch_positions(address)
    if not isinstance(raw, list):
        return []
    return [normalize_position(p) for p in raw]


def get_value(address: str) -> dict:
    return api.fetch_value(address)
