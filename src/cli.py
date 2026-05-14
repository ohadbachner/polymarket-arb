"""CLI entry point.

Usage examples:
  python -m src.cli analyze eurovision-2026-winner --budget 1000
  python -m src.cli analyze https://polymarket.com/event/eurovision-2026-winner \
      --budget 1000 --fee 0.02 --mode arb --mc 5000
  python -m src.cli wallet 0xYourPublicAddress
"""
from __future__ import annotations

import json

import httpx
import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from . import api, wallet
from .arb import check_arb
from .book import ask_ladder, best_bid
from .montecarlo import prior_samples, simulate_pnl
from .optimize import Leg, solve_kelly, solve_maximin_arb

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


def _gather_legs(
    event: api.Event,
) -> tuple[list[api.ChildMarket], list[Leg], list[Leg], list[float], list[float]]:
    """Pull books for tradable child markets and build YES/NO legs + market mids.

    Skips markets that are closed or inactive (resolved or placeholder slots
    without a live order book). Returns the *filtered* market list so outcome
    indexes line up with the legs.
    """
    tradable = [m for m in event.markets if m.active and not m.closed]
    yes_legs: list[Leg] = []
    no_legs: list[Leg] = []
    yes_mids: list[float] = []
    no_mids: list[float] = []
    with httpx.Client(timeout=20.0) as client:
        for i, m in enumerate(tradable):
            try:
                yb = api.fetch_book(m.yes_token_id, client=client)
                nb = api.fetch_book(m.no_token_id, client=client)
            except httpx.HTTPStatusError as e:
                console.print(f"[yellow]Skipping '{m.question[:40]}' — book unavailable ({e.response.status_code})[/yellow]")
                continue
            yl = ask_ladder(yb)
            nl = ask_ladder(nb)
            yes_legs.append(Leg(name=f"YES:{m.question[:40]}", side="YES", outcome_idx=i, ladder=yl))
            no_legs.append(Leg(name=f"NO:{m.question[:40]}", side="NO", outcome_idx=i, ladder=nl))
            y_bid, n_bid = best_bid(yb), best_bid(nb)
            y_ask, n_ask = yl.best_ask, nl.best_ask
            yes_mids.append(((y_bid or 0) + (y_ask or 0)) / 2 if y_ask else (y_bid or 0.5))
            no_mids.append(((n_bid or 0) + (n_ask or 0)) / 2 if n_ask else (n_bid or 0.5))
    return tradable, yes_legs, no_legs, yes_mids, no_mids


def _print_markets(event: api.Event, tradable: list[api.ChildMarket], yes_legs, no_legs):
    t = Table(title=f"{event.title}  (slug={event.slug}, tradable={len(tradable)}/{len(event.markets)}, negRisk={event.neg_risk})")
    t.add_column("#", justify="right")
    t.add_column("Question")
    t.add_column("YES ask", justify="right")
    t.add_column("YES depth", justify="right")
    t.add_column("NO ask", justify="right")
    t.add_column("NO depth", justify="right")
    for i, m in enumerate(tradable):
        yl, nl = yes_legs[i].ladder, no_legs[i].ladder
        t.add_row(
            str(i),
            m.question[:60],
            f"{yl.best_ask:.3f}" if yl.best_ask else "-",
            f"{yl.total_size:.0f}",
            f"{nl.best_ask:.3f}" if nl.best_ask else "-",
            f"{nl.total_size:.0f}",
        )
    console.print(t)


@app.command()
def analyze(
    event: str = typer.Argument(..., help="Event slug or polymarket.com URL"),
    budget: float = typer.Option(1000.0, help="Maximum USDC to deploy"),
    fee: float = typer.Option(0.02, help="Fee fraction on winnings (default 2%)"),
    mode: str = typer.Option("arb", help="arb | kelly | both"),
    mc: int = typer.Option(5000, help="Monte Carlo samples for P&L distribution"),
    concentration: float = typer.Option(50.0, help="Dirichlet concentration around mids"),
    slippage_bps: float = typer.Option(0.0, help="Per-leg slippage stdev in bps"),
):
    """Fetch a Polymarket event, run arb check + cvxpy + Monte Carlo."""
    console.print(f"[bold]Fetching event[/bold] {event}...")
    ev = api.fetch_event(event)
    if not ev.markets:
        console.print("[red]No child markets found for that event.[/red]")
        raise typer.Exit(1)

    console.print(f"Found {len(ev.markets)} child markets. Fetching order books...")
    tradable, yes_legs, no_legs, yes_mids, no_mids = _gather_legs(ev)
    if not tradable:
        console.print("[red]No tradable markets after filtering. Exiting.[/red]")
        raise typer.Exit(1)
    _print_markets(ev, tradable, yes_legs, no_legs)

    yes_ladders = [l.ladder for l in yes_legs]
    no_ladders = [l.ladder for l in no_legs]
    chk = check_arb(yes_ladders, no_ladders)
    console.print()
    console.print(f"[bold]Arb check[/bold] (top-of-book, before fees):")
    console.print(f"  N outcomes        : {chk.n_outcomes}")
    console.print(f"  Σ YES best_ask    : {chk.sum_yes_ask:.4f}    (edge = {chk.yes_arb_edge:+.4f} per $1)")
    console.print(f"  Σ NO  best_ask    : {chk.sum_no_ask:.4f}    (edge = {chk.no_arb_edge:+.4f} per $1)")
    console.print(f"  Verdict           : [bold]{chk.verdict}[/bold]")

    if mode in ("arb", "both"):
        console.print()
        console.print("[bold]Running cvxpy maximin LP over depth ladders...[/bold]")
        legs = yes_legs + no_legs
        sol = solve_maximin_arb(legs, n_outcomes=len(tradable), budget=budget, fee=fee)
        console.print(f"  status        : {sol.status}")
        console.print(f"  capital used  : ${sol.cost:.2f}")
        console.print(f"  worst profit  : ${sol.worst_profit:.2f}")
        console.print(f"  worst ROI     : {(sol.worst_profit/sol.cost*100 if sol.cost > 0 else 0):.2f}%")
        _print_allocation(legs, sol.shares_per_leg)

        if mc > 0 and sol.cost > 0:
            mids = np.array(yes_mids)
            samples = prior_samples(mids, concentration=concentration, n_samples=mc)
            stats = simulate_pnl(
                legs, len(tradable), sol.shares_per_leg, sol.cost,
                samples, fee=fee, slippage_bps=slippage_bps, n_samples=mc,
            )
            _print_mc(stats)

    if mode in ("kelly", "both"):
        console.print()
        console.print("[bold]Running cvxpy Kelly (expected log wealth)...[/bold]")
        mids = np.array(yes_mids)
        if mids.sum() <= 0:
            console.print("[yellow]Cannot run Kelly: market mids are zero.[/yellow]")
        else:
            probs = mids / mids.sum()
            legs = yes_legs + no_legs
            sol = solve_kelly(legs, len(tradable), probs=probs, bankroll=budget, fee=fee)
            console.print(f"  status         : {sol.status}")
            console.print(f"  capital used   : ${sol.cost:.2f}")
            console.print(f"  E\\[profit]     : ${sol.expected_profit:.2f}")
            console.print(f"  E\\[log wealth] : {sol.expected_log_wealth:.4f}")
            _print_allocation(legs, sol.shares_per_leg)


def _print_allocation(legs: list[Leg], shares: list[float]) -> None:
    t = Table(title="Allocation")
    t.add_column("Leg")
    t.add_column("Shares", justify="right")
    t.add_column("Best ask", justify="right")
    t.add_column("Cost", justify="right")
    nz = 0
    for leg, s in zip(legs, shares):
        if s < 1e-6:
            continue
        nz += 1
        ba = leg.ladder.best_ask or 0.0
        t.add_row(leg.name, f"{s:.2f}", f"{ba:.3f}", f"${s*ba:.2f}")
    if nz == 0:
        t.add_row("(none — optimizer chose to bet nothing)", "", "", "")
    console.print(t)


def _print_mc(stats) -> None:
    t = Table(title=f"Monte Carlo P&L ({len(stats.samples)} samples)")
    t.add_column("metric")
    t.add_column("value", justify="right")
    t.add_row("mean",      f"${stats.mean:.2f}")
    t.add_row("median",    f"${stats.median:.2f}")
    t.add_row("std",       f"${stats.std:.2f}")
    t.add_row("p05",       f"${stats.p05:.2f}")
    t.add_row("p95",       f"${stats.p95:.2f}")
    t.add_row("P(profit)", f"{stats.win_prob*100:.1f}%")
    console.print(t)


@app.command()
def wallet_track(address: str = typer.Argument(..., help="Public 0x… address")):
    """Show read-only positions and value for a wallet."""
    console.print(f"[bold]Wallet[/bold] {address}")
    try:
        val = wallet.get_value(address)
        console.print("Portfolio value:", json.dumps(val, indent=2))
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]value endpoint failed: {e}[/yellow]")

    positions = wallet.get_positions(address)
    if not positions:
        console.print("No open positions.")
        return
    t = Table(title=f"Open positions ({len(positions)})")
    t.add_column("Market")
    t.add_column("Outcome")
    t.add_column("Size", justify="right")
    t.add_column("Avg", justify="right")
    t.add_column("Now", justify="right")
    t.add_column("Value", justify="right")
    t.add_column("PnL$", justify="right")
    t.add_column("PnL%", justify="right")
    for p in positions:
        t.add_row(
            p.market_question[:50],
            p.outcome,
            f"{p.size:.2f}",
            f"{p.avg_price:.3f}",
            f"{p.cur_price:.3f}",
            f"${p.market_value:.2f}",
            f"${p.cash_pnl:.2f}",
            f"{p.percent_pnl*100:.1f}%",
        )
    console.print(t)


if __name__ == "__main__":
    app()
