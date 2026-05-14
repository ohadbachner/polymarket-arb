"""Order book parsing — convert CLOB book payloads into ask ladders we can buy from."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Level:
    price: float
    size: float


@dataclass
class Ladder:
    """Ask ladder for a single token: ascending prices, the depth available at each."""
    levels: list[Level]

    @property
    def best_ask(self) -> float | None:
        return self.levels[0].price if self.levels else None

    @property
    def total_size(self) -> float:
        return sum(l.size for l in self.levels)

    def as_arrays(self) -> tuple[list[float], list[float]]:
        return [l.price for l in self.levels], [l.size for l in self.levels]


def ask_ladder(book: dict, max_levels: int = 10) -> Ladder:
    """Build a buy-side ladder from a CLOB book response.

    CLOB returns 'asks' that may be in descending price order; we sort ascending.
    """
    raw = book.get("asks", []) or []
    parsed = [Level(price=float(a["price"]), size=float(a["size"])) for a in raw]
    parsed.sort(key=lambda l: l.price)
    return Ladder(levels=parsed[:max_levels])


def best_bid(book: dict) -> float | None:
    raw = book.get("bids", []) or []
    if not raw:
        return None
    return max(float(b["price"]) for b in raw)
