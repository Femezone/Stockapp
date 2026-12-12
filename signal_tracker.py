"""Shadow signal tracker for AI Desk recommendations.

Records every BUY/SELL recommendation (entry / stop-loss / target) and
later tallies the real outcome against actual market bars. This module
never places orders and never touches the portfolio — it only measures
how accurate the app's recommendations turned out to be.

Outcome rules (deliberately conservative, no look-ahead):
- Bars are checked only AFTER the recording date (daily bars, so moves
  that happened before the scan was run never count).
- If a single bar touches both SL and target, SL is assumed first.
- After `horizon_days` trading bars with no hit -> TIME_EXIT at close.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any


def _f(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _signal_id(date_str: str, ticker: str, action: str, entry: float, sl: float, target: float) -> str:
    raw = f"{date_str}|{ticker}|{action}|{entry:.2f}|{sl:.2f}|{target:.2f}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_signal_records(bundles, *, recorded_at: str, horizon_days: int, timeframe: str = "") -> list[dict[str, Any]]:
    """Turn AI-Desk candidate bundles into trackable signal records.

    Only BUY/SELL actions with valid entry/SL/target geometry are kept.
    """
    date_str = str(recorded_at or "")[:10]
    records: list[dict[str, Any]] = []
    for bundle in bundles or []:
        if not isinstance(bundle, dict):
            continue
        plan = bundle.get("strategist") or {}
        risk = bundle.get("risk") or {}
        action = str(plan.get("action") or "").upper().strip()
        if action not in ("BUY", "SELL"):
            continue
        ticker = str(bundle.get("ticker") or "").strip().upper()
        entry = round(_f(plan.get("entry_price") or bundle.get("live")), 2)
        sl = round(_f(plan.get("stop_loss")), 2)
        target = round(_f(plan.get("target_price")), 2)
        if not ticker or entry <= 0 or sl <= 0 or target <= 0:
            continue
        if action == "BUY" and not (sl < entry < target):
            continue
        if action == "SELL" and not (target < entry < sl):
            continue
        qty = int(_f(risk.get("recommended_qty")) or 0)
        records.append({
            "id": _signal_id(date_str, ticker, action, entry, sl, target),
            "recorded_at": str(recorded_at or ""),
            "recorded_date": date_str,
            "ticker": ticker,
            "name": str(bundle.get("name") or ticker),
            "action": action,
            "entry": entry,
            "stop_loss": sl,
            "target": target,
            "qty": qty,
            "conviction": plan.get("conviction"),
            "verdict": str(risk.get("verdict") or ""),
            "timeframe": timeframe,
            "horizon_days": int(horizon_days or 10),
            "status": "OPEN",
            "exit_price": None,
            "exit_date": "",
            "bars_held": 0,
            "pnl_per_share": None,
            "net_pnl": None,
            "r_multiple": None,
            "mark_price": None,
            "mfe_pct": 0.0,
            "mae_pct": 0.0,
            "checked_at": "",
        })
    return records


def merge_records(existing, new_records) -> tuple[list[dict[str, Any]], int]:
    """Append new records, skipping ids already present. Returns (merged, added_count)."""
    merged = [dict(r) for r in (existing or []) if isinstance(r, dict)]
    known = {r.get("id") for r in merged}
    added = 0
    for rec in new_records or []:
        if not isinstance(rec, dict) or rec.get("id") in known:
            continue
        known.add(rec.get("id"))
        merged.append(dict(rec))
        added += 1
    return merged, added


def _pnl_per_share(action: str, entry: float, exit_price: float) -> float:
    return (exit_price - entry) if action == "BUY" else (entry - exit_price)


def _close_record(rec, status: str, exit_price: float, exit_date: str, action: str, entry: float, sl: float) -> None:
    rec["status"] = status
    rec["exit_price"] = round(exit_price, 2)
    rec["exit_date"] = exit_date
    pps = round(_pnl_per_share(action, entry, exit_price), 2)
    risk = abs(entry - sl)
    rec["pnl_per_share"] = pps
    rec["net_pnl"] = round(pps * int(rec.get("qty") or 0), 2)
    rec["r_multiple"] = round(pps / risk, 2) if risk > 0 else None


def evaluate_records(records, bars_by_ticker: dict[str, list[dict[str, Any]]], *, checked_at: str = "") -> list[dict[str, Any]]:
    """Update OPEN records against actual bars ({date, high, low, close} dicts).

    Only bars strictly after `recorded_date` are considered (no look-ahead).
    Closed records are returned unchanged.
    """
    out = copy.deepcopy(records or [])
    for rec in out:
        if rec.get("status") != "OPEN":
            continue
        ticker = rec.get("ticker")
        action = rec.get("action")
        entry, sl, target = _f(rec.get("entry")), _f(rec.get("stop_loss")), _f(rec.get("target"))
        horizon = int(rec.get("horizon_days") or 10)
        bars = [b for b in (bars_by_ticker.get(ticker) or []) if str(b.get("date") or "") > str(rec.get("recorded_date") or "")]
        bars.sort(key=lambda b: str(b.get("date") or ""))

        rec["checked_at"] = checked_at
        held = 0
        closed = False
        for bar in bars[:horizon]:
            hi, lo, cl = _f(bar.get("high")), _f(bar.get("low")), _f(bar.get("close"))
            if hi <= 0 or lo <= 0:
                continue
            held += 1
            rec["bars_held"] = held
            if cl > 0:
                rec["mark_price"] = round(cl, 2)
            if action == "BUY":
                rec["mfe_pct"] = max(rec.get("mfe_pct") or 0.0, round((hi / entry - 1) * 100, 2) if entry else 0.0)
                rec["mae_pct"] = min(rec.get("mae_pct") or 0.0, round((lo / entry - 1) * 100, 2) if entry else 0.0)
                hit_sl, hit_tg = lo <= sl, hi >= target
            else:
                rec["mfe_pct"] = max(rec.get("mfe_pct") or 0.0, round((1 - lo / entry) * 100, 2) if entry else 0.0)
                rec["mae_pct"] = min(rec.get("mae_pct") or 0.0, round((1 - hi / entry) * 100, 2) if entry else 0.0)
                hit_sl, hit_tg = hi >= sl, lo <= target

            if hit_sl:  # conservative: SL assumed first when both touch
                _close_record(rec, "SL_HIT", sl, str(bar.get("date") or ""), action, entry, sl)
                closed = True
                break
            if hit_tg:
                _close_record(rec, "TARGET_HIT", target, str(bar.get("date") or ""), action, entry, sl)
                closed = True
                break

        if not closed and held >= horizon and bars:
            last = bars[min(held, len(bars)) - 1]
            last_close = _f(last.get("close"))
            if last_close > 0:
                _close_record(rec, "TIME_EXIT", last_close, str(last.get("date") or ""), action, entry, sl)
    return out


def summarize(records) -> dict[str, Any]:
    """Accuracy tally over tracked records (gross, before brokerage costs)."""
    recs = [r for r in (records or []) if isinstance(r, dict)]
    closed = [r for r in recs if r.get("status") in ("TARGET_HIT", "SL_HIT", "TIME_EXIT")]
    wins = [r for r in closed if (_f(r.get("pnl_per_share")) or 0) > 0]
    return {
        "recorded": len(recs),
        "open": len([r for r in recs if r.get("status") == "OPEN"]),
        "closed": len(closed),
        "target_hits": len([r for r in recs if r.get("status") == "TARGET_HIT"]),
        "sl_hits": len([r for r in recs if r.get("status") == "SL_HIT"]),
        "time_exits": len([r for r in recs if r.get("status") == "TIME_EXIT"]),
        "win_rate_pct": round(len(wins) / len(closed) * 100, 1) if closed else None,
        "net_pnl": round(sum(_f(r.get("net_pnl")) for r in closed), 2),
        "net_r": round(sum(_f(r.get("r_multiple")) for r in closed), 2),
    }
