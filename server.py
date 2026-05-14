"""Flask server for the Polymarket arb scanner.

Run with:
    .venv/bin/python server.py
Then open http://localhost:5000
"""
from __future__ import annotations

import httpx
import numpy as np
from flask import Flask, render_template, request

from src import api
from src.arb import check_arb
from src.book import ask_ladder, best_bid
from src.montecarlo import prior_samples, simulate_pnl
from src.optimize import Leg, solve_kelly, solve_maximin_arb

app = Flask(__name__)


def gather_legs(ev: api.Event):
    tradable = [m for m in ev.markets if m.active and not m.closed]
    yes_legs: list[Leg] = []
    no_legs: list[Leg] = []
    yes_mids: list[float] = []
    skipped: list[str] = []
    with httpx.Client(timeout=20.0) as client:
        for i, m in enumerate(tradable):
            try:
                yb = api.fetch_book(m.yes_token_id, client=client)
                nb = api.fetch_book(m.no_token_id, client=client)
            except httpx.HTTPStatusError as e:
                skipped.append(f"{m.question[:40]} ({e.response.status_code})")
                continue
            yl = ask_ladder(yb)
            nl = ask_ladder(nb)
            yes_legs.append(Leg(name=f"YES:{m.question[:40]}", side="YES", outcome_idx=i, ladder=yl))
            no_legs.append(Leg(name=f"NO:{m.question[:40]}", side="NO", outcome_idx=i, ladder=nl))
            y_bid, y_ask = best_bid(yb), yl.best_ask
            yes_mids.append(((y_bid or 0) + (y_ask or 0)) / 2 if y_ask else (y_bid or 0.5))
    return tradable[:len(yes_legs)], yes_legs, no_legs, yes_mids, skipped


def build_markets_rows(tradable, yes_legs, no_legs):
    rows = []
    for i, m in enumerate(tradable):
        yl, nl = yes_legs[i].ladder, no_legs[i].ladder
        rows.append({
            "i": i,
            "question": m.question,
            "yes_ask": f"{yl.best_ask:.3f}" if yl.best_ask else "-",
            "yes_depth": f"{yl.total_size:.0f}",
            "no_ask": f"{nl.best_ask:.3f}" if nl.best_ask else "-",
            "no_depth": f"{nl.total_size:.0f}",
        })
    return rows


def build_alloc_rows(legs, shares):
    rows = []
    for leg, s in zip(legs, shares):
        if s < 1e-6:
            continue
        ba = leg.ladder.best_ask or 0.0
        rows.append({
            "name": leg.name,
            "shares": f"{s:.2f}",
            "best_ask": f"{ba:.3f}",
            "cost": f"${s * ba:.2f}",
        })
    return rows


@app.get("/")
def index():
    return render_template("index.html", form=default_form())


@app.post("/analyze")
def analyze():
    form = {
        "event": request.form.get("event", "").strip(),
        "budget": request.form.get("budget", "1000"),
        "fee": request.form.get("fee", "2.0"),
        "mode": request.form.get("mode", "arb"),
    }
    if not form["event"]:
        return render_template("index.html", form=form, error="Event slug or URL is required.")

    try:
        budget = float(form["budget"])
        fee = float(form["fee"]) / 100.0
    except ValueError:
        return render_template("index.html", form=form, error="Budget and fee must be numbers.")

    try:
        ev = api.fetch_event(form["event"])
    except Exception as e:
        return render_template("index.html", form=form, error=f"Failed to fetch event: {e}")

    if not ev.markets:
        return render_template("index.html", form=form, error="No child markets found for that event.")

    tradable, yes_legs, no_legs, yes_mids, skipped = gather_legs(ev)
    if not tradable:
        return render_template("index.html", form=form, error="No tradable markets after filtering.")

    chk = check_arb([l.ladder for l in yes_legs], [l.ladder for l in no_legs])
    all_legs = yes_legs + no_legs
    n_out = len(tradable)

    result = {
        "title": ev.title,
        "slug": ev.slug,
        "neg_risk": ev.neg_risk,
        "n_tradable": len(tradable),
        "n_total": len(ev.markets),
        "skipped": skipped,
        "markets": build_markets_rows(tradable, yes_legs, no_legs),
        "arb": {
            "n": chk.n_outcomes,
            "sum_yes": f"{chk.sum_yes_ask:.4f}",
            "sum_no": f"{chk.sum_no_ask:.4f}",
            "yes_edge": f"{chk.yes_arb_edge:+.4f}",
            "no_edge": "n/a" if np.isnan(chk.no_arb_edge) else f"{chk.no_arb_edge:+.4f}",
            "verdict": chk.verdict,
            "has_arb": (chk.yes_arb_edge > 0) or (not np.isnan(chk.no_arb_edge) and chk.no_arb_edge > 0),
        },
        "arb_sol": None,
        "kelly_sol": None,
    }

    if form["mode"] in ("arb", "both"):
        sol = solve_maximin_arb(all_legs, n_outcomes=n_out, budget=budget, fee=fee)
        roi = (sol.worst_profit / sol.cost * 100) if sol.cost > 1e-3 else 0.0
        result["arb_sol"] = {
            "status": sol.status,
            "cost": f"${sol.cost:.2f}",
            "worst_profit": f"${sol.worst_profit:.2f}",
            "roi": f"{roi:.2f}%",
            "alloc": build_alloc_rows(all_legs, sol.shares_per_leg),
        }

    if form["mode"] in ("kelly", "both"):
        mids = np.array(yes_mids)
        if mids.sum() <= 0:
            result["kelly_sol"] = {"error": "Market mids are zero — cannot run Kelly."}
        else:
            probs = mids / mids.sum()
            ksol = solve_kelly(all_legs, n_out, probs=probs, bankroll=budget, fee=fee)
            result["kelly_sol"] = {
                "status": ksol.status,
                "cost": f"${ksol.cost:.2f}",
                "expected_profit": f"${ksol.expected_profit:.2f}",
                "expected_log_wealth": f"{ksol.expected_log_wealth:.4f}",
                "alloc": build_alloc_rows(all_legs, ksol.shares_per_leg),
            }

    return render_template("index.html", form=form, result=result)


def default_form():
    return {"event": "", "budget": "1000", "fee": "2.0", "mode": "arb"}


if __name__ == "__main__":
    app.run(debug=True, port=5000)
