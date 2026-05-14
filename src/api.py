"""Read-only Polymarket API clients: Gamma (metadata), CLOB (order books), Data (positions)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com"


@dataclass
class ChildMarket:
    condition_id: str
    question: str
    outcomes: list[str]
    yes_token_id: str
    no_token_id: str
    active: bool
    closed: bool


@dataclass
class Event:
    slug: str
    title: str
    neg_risk: bool
    markets: list[ChildMarket]


def _parse_token_ids(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        return [str(x) for x in json.loads(raw)]
    return []


def _parse_outcomes(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        return [str(x) for x in json.loads(raw)]
    return []


def fetch_event(slug_or_url: str, client: httpx.Client | None = None) -> Event:
    """Fetch an event and its child markets from the Gamma API."""
    slug = slug_or_url.rstrip("/").split("/")[-1]
    own_client = client is None
    client = client or httpx.Client(timeout=15.0)
    try:
        r = client.get(f"{GAMMA}/events", params={"slug": slug})
        r.raise_for_status()
        events = r.json()
        if not events:
            raise ValueError(f"No event found for slug '{slug}'")
        ev = events[0]
        children: list[ChildMarket] = []
        for m in ev.get("markets", []):
            tids = _parse_token_ids(m.get("clobTokenIds"))
            outs = _parse_outcomes(m.get("outcomes"))
            if len(tids) < 2 or len(outs) < 2:
                continue
            yes_idx = 0 if outs[0].lower().startswith("y") else 1
            no_idx = 1 - yes_idx
            children.append(
                ChildMarket(
                    condition_id=str(m.get("conditionId", "")),
                    question=str(m.get("question", "")),
                    outcomes=outs,
                    yes_token_id=tids[yes_idx],
                    no_token_id=tids[no_idx],
                    active=bool(m.get("active", False)),
                    closed=bool(m.get("closed", False)),
                )
            )
        return Event(
            slug=str(ev.get("slug", slug)),
            title=str(ev.get("title", "")),
            neg_risk=bool(ev.get("negRisk", False)),
            markets=children,
        )
    finally:
        if own_client:
            client.close()


def fetch_book(token_id: str, client: httpx.Client | None = None) -> dict:
    """Fetch a CLOB order book for a single token id."""
    own_client = client is None
    client = client or httpx.Client(timeout=15.0)
    try:
        r = client.get(f"{CLOB}/book", params={"token_id": token_id})
        r.raise_for_status()
        return r.json()
    finally:
        if own_client:
            client.close()


def fetch_positions(address: str, client: httpx.Client | None = None) -> list[dict]:
    """Fetch open positions for a wallet address (read-only)."""
    own_client = client is None
    client = client or httpx.Client(timeout=15.0)
    try:
        r = client.get(f"{DATA}/positions", params={"user": address})
        r.raise_for_status()
        return r.json()
    finally:
        if own_client:
            client.close()


def fetch_value(address: str, client: httpx.Client | None = None) -> dict:
    """Fetch portfolio value summary for a wallet address."""
    own_client = client is None
    client = client or httpx.Client(timeout=15.0)
    try:
        r = client.get(f"{DATA}/value", params={"user": address})
        r.raise_for_status()
        return r.json()
    finally:
        if own_client:
            client.close()
