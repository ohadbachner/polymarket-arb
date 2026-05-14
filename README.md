# Polymarket Arb Scanner

A read-only tool that scans Polymarket prediction-market events for arbitrage and computes optimal share allocations. It pulls live order books from the public Polymarket APIs, runs a depth-aware optimizer, and shows you the worst-case profit you can lock in — or tells you no risk-free trade exists.

No private keys. No order placement. No signing. Just analysis.

## What it does

Given a multi-outcome Polymarket event (e.g. *"Who will win Eurovision 2026?"* with N candidates), the tool:

1. **Fetches metadata** for the event and every child market via the Gamma API.
2. **Pulls live CLOB order books** for the YES and NO token on each child market.
3. **Runs a top-of-book arb check** — instant verdict using the classic conditions:
   - `Σ best_ask(YES_i) < 1` ⇒ buy YES on all outcomes for a risk-free $1 payout.
   - `Σ best_ask(NO_i) < N - 1` ⇒ buy NO on all outcomes for a risk-free $(N-1) payout.
4. **Solves a maximin LP** ([cvxpy](https://www.cvxpy.org/)) over the full depth ladder, respecting fees and your budget — maximizes the worst-case profit across outcomes.
5. **Optionally runs Kelly** to maximize expected log-wealth given a probability vector (market mids by default).
6. **Monte Carlo** simulates the realized P&L distribution using Dirichlet samples around market-implied probabilities, with optional slippage.

## Features

- Top-of-book arb verdict (YES side and NO side, independently)
- Depth-aware maximin LP — uses every level of the order book up to your budget
- Kelly optimizer (concave program over wealth in log space)
- Monte Carlo P&L with slippage modeling
- Flask web UI for interactive exploration
- Typer CLI for scripting / automation
- Read-only wallet tracker (positions + portfolio value from the Data API)

## Architecture

| Layer | File | Role |
|---|---|---|
| API | `src/api.py` | httpx clients for Gamma (events), CLOB (books), Data (positions) |
| Book parsing | `src/book.py` | Raw CLOB JSON → sorted ask ladder |
| Quick arb | `src/arb.py` | Top-of-book arbitrage verdict |
| Optimization | `src/optimize.py` | cvxpy maximin LP + Kelly programs |
| Monte Carlo | `src/montecarlo.py` | Dirichlet prior + realized P&L distribution |
| Wallet | `src/wallet.py` | Read-only positions and portfolio value |
| CLI | `src/cli.py` | Typer command-line interface |
| Web UI | `server.py` + `templates/` | Flask form + results page |

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/<you>/polymarket-arb.git
cd polymarket-arb
python -m venv .venv
.venv/bin/pip install -e .
```

## Usage

### Web UI

```bash
.venv/bin/python server.py
```

Open http://localhost:5000, paste an event slug or full polymarket.com URL, pick a budget and mode, and hit **Analyze**.

### CLI

```bash
# analyze an event
.venv/bin/python -m src.cli analyze eurovision-2026-winner --budget 1000

# full URL works too
.venv/bin/python -m src.cli analyze https://polymarket.com/event/<slug> \
    --budget 1000 --fee 0.02 --mode both --mc 5000

# read-only wallet snapshot
.venv/bin/python -m src.cli wallet-track 0xYourPublicAddress
```

### Modes

- `arb` — run the maximin LP only
- `kelly` — run the Kelly optimizer using market mids as the probability prior
- `both` — run both

## How the math works

For an event with N mutually-exclusive outcomes, each leg `l` buys some amount of either a YES or NO token. Let `y_{l,k}` be the shares bought at level `k` of leg `l`'s ask ladder, bounded by the depth available at that level. Then:

- **Cost** = `Σ_{l,k} price_{l,k} * y_{l,k}` — must be ≤ budget
- **Gross payout in outcome ω** = `Σ_l P[ω, l] * (Σ_k y_{l,k})`, where `P[ω, l] = 1` if leg `l` pays in outcome ω
- **Net payout** = `(1 - fee) * gross`
- **Profit in outcome ω** = `net_payout_ω - cost`

The maximin LP maximizes `t` subject to `profit_ω ≥ t` for every outcome ω. If `t > 0` at the optimum, there's a guaranteed profit regardless of which outcome wins.

The Kelly program instead maximizes `E[log(wealth_ω)]` where `wealth_ω = bankroll - cost + (1 - fee) * gross_ω` and the expectation is over a probability vector you supply (defaults to market mids).

## Disclaimer

This is an analysis tool. It does not place orders, sign transactions, or interact with your wallet beyond reading public on-chain position data via the Polymarket Data API. Markets move fast — by the time you see an arb in the UI, it may already be gone. Use at your own risk. Not financial advice.

## License

MIT
